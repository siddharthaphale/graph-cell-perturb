"""Fit expression selection, scaling, PCA, and response offsets within training partitions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold


def drug_means(y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Estimate one drug offset from observed fitting responses per treatment.

    Args:
        y (np.ndarray): Response matrix shaped [fitting cells, eligible treatments].
        mask (np.ndarray): Boolean matrix marking which entries were measured.

    Returns:
        np.ndarray: Mean response for each treatment in the supplied column order.
    """
    counts = mask.sum(0)
    if (counts == 0).any():
        raise ValueError("Each comparison drug must have fitting observations.")
    return np.where(mask, y, 0).sum(0) / counts


class ExpressionTransform:
    """Store fitting-cell gene selection, scaling, and a PCA basis."""

    def __init__(self, genes: int, components: int) -> None:
        """Set the upper bounds on the feature and context dimensions.

        Args:
            genes (int): Maximum number of expression columns to retain by variance.
            components (int): Maximum number of principal components to fit.

        Returns:
            None: Store the requested dimensions for fitting.
        """
        self.genes, self.components = genes, components

    def fit(self, values: np.ndarray) -> Any:
        """Select high-variance genes, standardize them, and fit PCA on training cells.

        Args:
            values (np.ndarray): Pretreatment expression shaped [fitting cells, source genes].

        Returns:
            ExpressionTransform: This transform with selected columns, scaling, and PCA fitted.
        """
        self.columns = np.argsort(-values.var(0), kind="stable")[: min(self.genes, values.shape[1])]
        selected = values[:, self.columns]
        self.mean, self.scale = selected.mean(0), selected.std(0)
        self.scale[self.scale < np.finfo(np.float32).eps] = 1
        components = min(self.components, len(values) - 1, len(self.columns))
        self.pca = PCA(n_components=components, svd_solver="full").fit(
            (selected - self.mean) / self.scale
        )
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Apply the fitted gene selection and standardization.

        Args:
            values (np.ndarray): Cell-by-gene expression in the original source column order.

        Returns:
            np.ndarray: Standardized expression shaped [cells, selected genes].
        """
        return (values[:, self.columns] - self.mean) / self.scale

    def context(self, values: np.ndarray) -> np.ndarray:
        """Project standardized expression onto the fitting-cell PCA basis.

        Args:
            values (np.ndarray): Cell-by-gene expression in the original source column order.

        Returns:
            np.ndarray: Float32 context features shaped [cells, fitted components].
        """
        return self.pca.transform(self.transform(values)).astype(np.float32)

    def save(self, path: Path | str) -> None:
        """Save the fitted expression transform for later scoring or inspection.

        Args:
            path (Path | str): Destination NPZ archive.

        Returns:
            None: Write the selected columns, scaling statistics, and PCA parameters.
        """
        np.savez_compressed(
            path,
            selected_columns=self.columns,
            mean=self.mean,
            scale=self.scale,
            pca_components=self.pca.components_,
            pca_mean=self.pca.mean_,
        )


def fitting_inputs(
    data: Any, config: dict[str, Any]
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit feature transforms and drug offsets using the full fitting partition.

    Args:
        data (Benchmark): Frozen response and feature arrays in cell and treatment order.
        config (dict[str, Any]): Settings for the number of expression genes and components.

    Returns:
        tuple: Fitted expression transform, scaled graph-node expression for all cells,
            the fitting node means and scales, and the fitting drug means, in that order.
    """
    transform = ExpressionTransform(config["context_genes"], config["context_components"]).fit(
        data.expression[data.fit]
    )
    node_mean = data.node_expression[data.fit].mean(0)
    node_scale = data.node_expression[data.fit].std(0)
    node_scale[node_scale < np.finfo(np.float32).eps] = 1
    node = ((data.node_expression - node_mean) / node_scale).astype(np.float32)
    y, mask = data.labels("fit")
    means = drug_means(y, mask)
    return transform, node, node_mean, node_scale, means


def inner_scopes(data: Any, config: dict[str, Any]) -> list[dict[str, Any]]:
    """Build tissue-disjoint inner folds and fit features independently in each fold.

    Args:
        data (Benchmark): Frozen dataset supplying cell tissues and eligible treatments.
        config (dict[str, Any]): Requested fold count and feature dimensions.

    Returns:
        list[dict[str, Any]]: Cell indices, standardized expression, responses, masks,
            and fitting drug means for each inner fold.
    """
    fit = data.fit
    groups = data.groups[fit]
    folds = min(config["inner_folds"], len(np.unique(groups)))
    if folds < 2:
        raise ValueError("Nested baseline selection needs at least two fitting tissue groups.")
    scopes = []
    for train, validation in GroupKFold(folds).split(fit, groups=groups):
        train, validation = fit[train], fit[validation]
        transform = ExpressionTransform(config["context_genes"], config["context_components"]).fit(
            data.expression[train]
        )
        y_train = data.y[np.ix_(train, data.drug_indices)]
        y_validation = data.y[np.ix_(validation, data.drug_indices)]
        mask_train, mask_validation = np.isfinite(y_train), np.isfinite(y_validation)
        means = drug_means(y_train, mask_train)
        scopes.append(
            {
                "train_cells": train,
                "validation_cells": validation,
                "x_train": transform.transform(data.expression[train]),
                "x_validation": transform.transform(data.expression[validation]),
                "y_train": y_train,
                "y_validation": y_validation,
                "mask_train": mask_train,
                "mask_validation": mask_validation,
                "means": means,
            }
        )
    return scopes

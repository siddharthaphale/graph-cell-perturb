"""Expose the fixed PRISM graph axes and reject holdout-label access by training workflows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from graphperturb.data_loaders.prism_graph_artifacts import response_key, verify_manifest
from graphperturb.utils.array_io import load_arrays, read_csv


class Benchmark:
    """Load strict, explicit axes; expose fitting/validation labels only to model code."""

    def __init__(
        self, root: Path | str, expected: dict[str, int] | None = None, verify: bool = True
    ) -> None:
        """Load and align the frozen graph, expression, compound, and response arrays.

        Args:
            root (Path | str): Directory containing the bundle manifest and data files.
            expected (dict[str, int] | None): Required cell, split, and drug counts.
            verify (bool): Check each file against the bundle's manifest.

        Returns:
            None: Initialize aligned arrays with the reserved response rows masked.
        """
        self.root = Path(root).resolve()
        self.manifest = (
            verify_manifest(self.root)
            if verify
            else json.loads((self.root / "manifest.json").read_text())
        )
        self.cells = read_csv(self.root / "data/cells.csv")
        self.drugs = read_csv(self.root / "data/drugs.csv")
        self.nodes = read_csv(self.root / "data/nodes.csv")
        self.splits = json.loads((self.root / "data/split_references.json").read_text())
        self.fit = np.asarray(self.splits["fit_indices"], dtype=np.int64)
        self.validation = np.asarray(self.splits["validation_indices"], dtype=np.int64)
        self.holdout = np.asarray(self.splits["holdout_indices"], dtype=np.int64)
        n, d = len(self.cells), len(self.drugs)
        for rows in (self.fit, self.validation, self.holdout):
            if (
                not len(rows)
                or len(np.unique(rows)) != len(rows)
                or rows.min() < 0
                or rows.max() >= n
            ):
                raise ValueError("Split indices must be nonempty, unique, and in range.")
        if (
            len(set(self.fit) | set(self.validation) | set(self.holdout)) != n
            or sum(map(len, (self.fit, self.validation, self.holdout))) != n
        ):
            raise ValueError("Existing split must partition all cells without overlaps.")
        if (
            len({r["depmap_id"] for r in self.cells}) != n
            or len({r["broad_id"] for r in self.drugs}) != d
        ):
            raise ValueError("Cell and drug identifiers must be unique.")
        features = load_arrays(self.root / "data/cell_features.npz")
        candidates = [
            k
            for k, v in features.items()
            if v.ndim == 2 and v.shape[0] == n and v.shape[1] > len(self.nodes)
        ]
        # v1 contains one full-expression matrix and separate node-aligned matrices.
        if "expression" in candidates:
            key = "expression"
        elif "expression_full" in candidates:
            key = "expression_full"
        elif len(candidates) == 1:
            key = candidates[0]
        else:
            raise ValueError(
                f"Declare the full-expression key explicitly; candidates: {candidates}"
            )
        self.expression_key = key
        self.expression = features[key].astype(np.float64)
        if not np.isfinite(self.expression).all():
            raise ValueError("Expression must be finite; zeros are valid and retained.")
        columns = np.asarray([int(row["expression_index"]) for row in self.nodes])
        if (
            len(np.unique(columns)) != len(columns)
            or columns.min() < 0
            or columns.max() >= self.expression.shape[1]
        ):
            raise ValueError("Graph expression columns must align uniquely.")
        self.node_expression = self.expression[:, columns]
        drug = load_arrays(self.root / "data/drug_features.npz")
        self.fingerprints = drug["fingerprints"].astype(np.float32)
        if self.fingerprints.ndim != 2 or self.fingerprints.shape[0] != d:
            raise ValueError("Fingerprint rows must match the frozen drug axis.")
        if not np.isfinite(self.fingerprints).all():
            raise ValueError("Fingerprints must be finite.")
        self.eligible = drug["graph_eligible"].astype(bool)
        self.drug_indices = np.flatnonzero(self.eligible)
        self.target_ptr, self.target_indices = drug["target_ptr"], drug["target_indices"]
        if (
            self.target_ptr.shape != (d + 1,)
            or self.target_ptr.dtype.kind not in "iu"
            or self.target_indices.ndim != 1
            or self.target_indices.dtype.kind not in "iu"
            or self.target_ptr[0] != 0
            or self.target_ptr[-1] != len(self.target_indices)
            or (self.target_ptr[:-1] > self.target_ptr[1:]).any()
        ):
            raise ValueError("Drug targets require a valid CSR node-index lookup.")
        if not np.array_equal(
            self.eligible, np.asarray([r["graph_eligible"] == "True" for r in self.drugs])
        ):
            raise ValueError("CSV and array eligibility flags disagree.")
        graph = load_arrays(self.root / "data/graph.npz")
        self.edge_index, self.edge_type = graph["edge_index"], graph["edge_type"]
        if (
            self.edge_index.shape != (2, len(self.edge_type))
            or self.edge_index.dtype != np.int64
            or self.edge_type.dtype != np.int64
        ):
            raise ValueError(
                "Graph must use aligned int64 PyG-style edge indices and relation IDs."
            )
        if (
            self.edge_index.min() < 0
            or self.edge_index.max() >= len(self.nodes)
            or self.edge_type.min() < 0
        ):
            raise ValueError("Graph indices are out of range.")
        self.relations = max(8, int(self.edge_type.max()) + 1)
        responses = load_arrays(self.root / "data/responses.npz")
        self.y = responses[response_key(responses, (n, d))]
        self.mask = responses["common_graph_evaluation_mask"].astype(bool)
        if not np.array_equal(self.mask, np.isfinite(self.y) & self.eligible[None]):
            raise ValueError("Every model must use the same finite observation mask.")
        # The input archive retains the reserve. Never expose its outcomes through the loader.
        self.y[self.holdout] = np.nan
        self.mask[self.holdout] = False
        self.groups = np.asarray([r.get("primary_tissue", "") for r in self.cells])
        if not all(self.groups[self.fit]):
            raise ValueError("Fitting cells need primary-tissue groups for nested selection.")
        if set(self.groups[self.fit]) & set(self.groups[self.validation]):
            raise ValueError("Existing tissue-group validation overlaps fitting tissues.")
        if expected:
            actual = {
                "cells": n,
                "fit": len(self.fit),
                "validation": len(self.validation),
                "holdout": len(self.holdout),
                "drugs": d,
                "eligible_drugs": int(self.eligible.sum()),
            }
            if actual != expected:
                raise ValueError(f"Dataset count contract failed: {actual}, expected {expected}")

    def labels(self, role: str) -> Any:
        """Return the observed response grid for fitting or development validation.

        Args:
            role (str): Either ``fit`` or ``validation``.

        Returns:
            tuple[np.ndarray, np.ndarray]: Response values and the boolean observation mask,
                both shaped [cells in the requested split, eligible treatments].
        """
        if role not in ("fit", "validation"):
            raise ValueError("Only fitting and development-validation labels are available.")
        rows = self.fit if role == "fit" else self.validation
        return self.y[np.ix_(rows, self.drug_indices)], self.mask[np.ix_(rows, self.drug_indices)]

    def target_pool(self) -> np.ndarray:
        """Construct uniform target-pooling weights in the fixed eligible-drug order.

        Returns:
            np.ndarray: Drug-by-node target weights, each eligible row summing to one.
        """
        matrix = np.zeros((len(self.drug_indices), len(self.nodes)), dtype=np.float32)
        for i, d in enumerate(self.drug_indices):
            targets = np.unique(self.target_indices[self.target_ptr[d] : self.target_ptr[d + 1]])
            if not len(targets) or targets.min() < 0 or targets.max() >= len(self.nodes):
                raise ValueError("Each eligible drug needs valid graph targets.")
            matrix[i, targets] = 1 / len(targets)
        return matrix

    def cell_graph(self, cell_index: int) -> Any:
        """Construct a PyG graph with raw pretreatment features and no responses.

        Args:
            cell_index (int): Index in the frozen cell order.

        Returns:
            Data: Raw expression and typed edges; fitted transforms belong to training.
        """
        import torch
        from torch_geometric.data import Data

        if isinstance(cell_index, bool) or not isinstance(cell_index, int):
            raise TypeError("Cell index must be an integer.")
        if not 0 <= cell_index < len(self.cells):
            raise ValueError("Cell index is outside the frozen cohort.")
        return Data(
            x=torch.as_tensor(self.node_expression[cell_index, :, None], dtype=torch.float32),
            edge_index=torch.as_tensor(self.edge_index),
            edge_type=torch.as_tensor(self.edge_type),
            context=torch.as_tensor(self.expression[cell_index], dtype=torch.float32),
            node_id=torch.arange(len(self.nodes)),
        )

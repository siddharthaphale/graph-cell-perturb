"""Fit K562 perturbation-transfer baselines and select them on validation responses only.

Every predictor returns one mean response change per perturbation. Group-wise predictors
(ridge and MLP) predict each perturbation-batch group from its GenePT embedding and its
batch-control mean, then average groups within perturbation using observed cell counts.
Retrieval predictors average rows of the released training response table, shrunk toward the
training-response mean. Fitting reads only training and validation responses; test
predictions are produced from metadata, embeddings, controls and the graph.
"""

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Self

import numpy as np
import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt, model_validator
from scipy import sparse
from scipy.sparse import csgraph
from torch import nn

from graphperturb.data_loaders.genetic_perturbation import (
    PREDICTION_SPLITS,
    K562PreparedData,
    K562SplitResponses,
    group_aggregation_matrix,
    load_k562_prepared,
    load_responses,
    prepared_file_sha256,
)
from graphperturb.utils.artifacts import save_run_metadata, start_run, write_json
from graphperturb.utils.validation import StrictModel

METHODS: tuple[str, ...] = (
    "training_mean",
    "ridge",
    "mlp",
    "genept_retrieval",
    "graph_retrieval",
    "rewired_retrieval",
)
NONGRAPH_REFERENCES: tuple[str, ...] = ("training_mean", "ridge", "mlp", "genept_retrieval")
RIDGE_NORMALISATION = (
    "Minimise sum_g w_g ||y_g - b - x_g B||^2 + penalty ||B||_F^2 with w_g = n_g / N_p / "
    "P_train (weights sum to one within each training perturbation, then to one overall), "
    "features standardised by w-weighted training mean and standard deviation (zero-deviation "
    "columns keep scale one), intercept b unpenalised, solved by weighted centring and one "
    "eigendecomposition of the weighted feature Gram matrix."
)


class SeedSettings(StrictModel):
    """Declare the master seed and the independent random streams derived from it."""

    master_seed: Annotated[int, Field(strict=True, ge=0)] = 42
    optimization_seed: Annotated[int, Field(strict=True, ge=0)] | None = None
    mlp_stream: PositiveInt = 1
    rewiring_stream: PositiveInt = 2
    bootstrap_stream: PositiveInt = 3

    @model_validator(mode="after")
    def validate_streams(self) -> Self:
        """Require distinct stream identifiers.

        Returns:
            Self: Seed settings.
        """
        streams = (self.mlp_stream, self.rewiring_stream, self.bootstrap_stream)
        if len(set(streams)) != len(streams):
            raise ValueError("Random streams must be distinct.")
        return self


class RidgeSettings(StrictModel):
    """Fix the ridge penalty grid and the zero-scale rule for standardisation."""

    penalties: Annotated[list[PositiveFloat], Field(min_length=1)] = Field(
        default_factory=lambda: [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    )
    zero_scale_tolerance: NonNegativeFloat = 1e-12

    @model_validator(mode="after")
    def validate_grid(self) -> Self:
        """Reject duplicate penalties.

        Returns:
            Self: Ridge settings.
        """
        if len(set(self.penalties)) != len(self.penalties):
            raise ValueError("Ridge penalties must be unique.")
        return self


class MLPSettings(StrictModel):
    """Fix the MLP search grid, optimiser schedule and fitting-limit diagnostic."""

    widths: Annotated[list[PositiveInt], Field(min_length=1)] = Field(default_factory=lambda: [128, 256])
    learning_rates: Annotated[list[PositiveFloat], Field(min_length=1)] = Field(default_factory=lambda: [0.001, 0.0003])
    seed_indices: Annotated[list[PositiveInt], Field(min_length=1)] = Field(default_factory=lambda: [1])
    weight_decay: NonNegativeFloat = 0.0001
    batch_size: PositiveInt = 64
    max_updates: PositiveInt = 3000
    validation_every: PositiveInt = 50
    patience_checks: PositiveInt = 20
    fitting_limit_window: PositiveInt = 500
    fitting_limit_relative_improvement: PositiveFloat = 0.01
    checkpoint_every_checks: PositiveInt = 10

    @model_validator(mode="after")
    def validate_schedule(self) -> Self:
        """Require a unique grid and validation checks that bracket the diagnostic window.

        Returns:
            Self: MLP settings.
        """
        for values in (self.widths, self.learning_rates, self.seed_indices):
            if len(set(values)) != len(values):
                raise ValueError("MLP grid values and seed indices must be unique.")
        if self.max_updates % self.validation_every:
            raise ValueError("max_updates must be a multiple of validation_every.")
        start = self.max_updates - self.fitting_limit_window
        if start < self.validation_every or start % self.validation_every:
            raise ValueError("The fitting-limit window must start at a validation check.")
        return self


class RetrievalSettings(StrictModel):
    """Fix the neighbourhood and shrinkage grids shared by the retrieval families."""

    genept_neighbours: Annotated[list[PositiveInt], Field(min_length=1)] = Field(default_factory=lambda: [5, 10, 20, 50])
    graph_hops: Annotated[list[PositiveInt], Field(min_length=1)] = Field(default_factory=lambda: [1, 2, 3])
    shrinkage: Annotated[list[Annotated[float, Field(ge=0, le=1)]], Field(min_length=1)] = Field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])

    @model_validator(mode="after")
    def validate_grids(self) -> Self:
        """Require unique, ascending grids so the tie order is explicit.

        Returns:
            Self: Retrieval settings.
        """
        for values in (self.genept_neighbours, self.graph_hops, self.shrinkage):
            if list(values) != sorted(set(values)):
                raise ValueError("Retrieval grids must be unique and ascending.")
        return self


class RewiringSettings(StrictModel):
    """Fix the number of degree-preserving rewires and their swap budget."""

    count: PositiveInt = 5
    swaps_per_edge: PositiveInt = 10
    max_attempts_per_edge: PositiveInt = 100

    @model_validator(mode="after")
    def validate_budget(self) -> Self:
        """Require at least as many attempts as accepted swaps.

        Returns:
            Self: Rewiring settings.
        """
        if self.max_attempts_per_edge < self.swaps_per_edge:
            raise ValueError("Attempts per edge must be at least the accepted swaps per edge.")
        return self


class K562TransferFitSettings(StrictModel):
    """Declare every adjustable fitting and selection setting for the K562 baselines."""

    seeds: SeedSettings = Field(default_factory=SeedSettings)
    ridge: RidgeSettings = Field(default_factory=RidgeSettings)
    mlp: MLPSettings = Field(default_factory=MLPSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    rewiring: RewiringSettings = Field(default_factory=RewiringSettings)


class RewiringError(RuntimeError):
    """Signal that a rewire did not reach its requested accepted swaps within budget."""


def stream_integer_seeds(master_seed: int, stream: int, count: int, words: int) -> list[list[int]]:
    """Derive reproducible integer seeds from one stream of the master seed.

    Args:
        master_seed (int): Master seed for independent random streams.
        stream (int): Stream identifier appended to the master seed entropy.
        count (int): Number of spawned children.
        words (int): Integers generated per child.

    Returns:
        list[list[int]]: ``count`` lists of ``words`` unsigned 63-bit integers.
    """
    children = np.random.SeedSequence([master_seed, stream]).spawn(count)
    return [
        [int(value >> np.uint64(1)) for value in child.generate_state(words, dtype=np.uint64)]
        for child in children
    ]


def _variant_label(value: float) -> str:
    """Format a grid value compactly for a variant directory name.

    Args:
        value (float): Grid value.

    Returns:
        str: Shortest general representation.
    """
    return format(value, "g")


def perturbation_rmse(prediction: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Compute the root mean squared error across genes for each perturbation.

    Args:
        prediction (np.ndarray): Predicted changes ``[P, G]``.
        observed (np.ndarray): Observed changes ``[P, G]``.

    Returns:
        np.ndarray: Per-perturbation RMSE ``[P]``.
    """
    return np.sqrt(np.mean((prediction - observed) ** 2, axis=1))


def save_prediction(
    output_dir: Path, method: str, variant: str, split: str, rows: np.ndarray, change: np.ndarray
) -> Path:
    """Save one variant's perturbation-level mean change for one split.

    Args:
        output_dir (Path): Fit output directory.
        method (str): Method name.
        variant (str): Variant name within the method.
        split (str): ``val`` or ``test``.
        rows (np.ndarray): perturbations.parquet row indices.
        change (np.ndarray): Predicted mean changes ``[P_split, G]``.

    Returns:
        Path: Saved archive path.
    """
    if not np.isfinite(change).all():
        raise FloatingPointError(f"{method}/{variant} produced nonfinite {split} predictions.")
    path = output_dir / "predictions" / method / variant / f"{split}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, perturbation_index=rows.astype(np.int64), mean_change=change.astype(np.float64))
    return path


def group_features(
    data: K562PreparedData, groups: np.ndarray, embedding_mean: np.ndarray
) -> np.ndarray:
    """Assemble raw ridge/MLP features for perturbation-batch groups.

    Features are the perturbation's GenePT embedding (missing rows replaced by the mean
    available training embedding), a missing-embedding indicator and the group's batch-control
    mean expression.

    Args:
        data (K562PreparedData): Prepared inputs.
        groups (np.ndarray): groups.parquet row indices.
        embedding_mean (np.ndarray): Mean available training embedding ``[D_e]``.

    Returns:
        np.ndarray: Float64 features ``[len(groups), D_e + 1 + G]``.
    """
    owner = data.groups["perturbation_index"].to_numpy()[groups]
    available = data.perturbations["genept_available"].to_numpy()[owner]
    embedding = data.genept[owner].astype(np.float64)
    embedding[~available] = embedding_mean
    controls = data.control_means[data.groups["control_index"].to_numpy()[groups]]
    return np.concatenate([embedding, (~available).astype(np.float64)[:, None], controls], axis=1)


def training_group_weights(data: K562PreparedData) -> np.ndarray:
    """Weight training groups to sum to one within perturbation and one overall.

    Args:
        data (K562PreparedData): Prepared inputs.

    Returns:
        np.ndarray: Weights ``n_g / N_p / P_train`` in training group order.
    """
    matrix = group_aggregation_matrix(data, "train")
    return matrix.sum(axis=0) / matrix.shape[0]


def standardise_features(
    features: np.ndarray, weights: np.ndarray, zero_scale_tolerance: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted training means and standard deviations for standardisation.

    Args:
        features (np.ndarray): Training features ``[N, D]``.
        weights (np.ndarray): Training weights summing to one ``[N]``.
        zero_scale_tolerance (float): Deviations at or below this keep scale one.

    Returns:
        tuple[np.ndarray, np.ndarray]: Feature centre and scale ``[D]``.
    """
    centre = weights @ features
    scale = np.sqrt(weights @ (features - centre) ** 2)
    scale[scale <= zero_scale_tolerance] = 1.0
    return centre, scale


class _GroupDesign:
    """Hold standardised group features, weights and aggregation for one fit."""

    def __init__(self, data: K562PreparedData, settings: K562TransferFitSettings) -> None:
        """Build standardised features for training, validation and test groups.

        Args:
            data (K562PreparedData): Prepared inputs.
            settings (K562TransferFitSettings): Fitting settings.

        Returns:
            None: Store features, weights, aggregation matrices and split rows.
        """
        train_rows = data.split_rows("train")
        available = data.perturbations["genept_available"].to_numpy()[train_rows]
        self.embedding_mean = data.genept[train_rows[available]].astype(np.float64).mean(axis=0)
        self.groups = {split: data.split_groups(split) for split in ("train", *PREDICTION_SPLITS)}
        self.weights = training_group_weights(data)
        raw = {
            split: group_features(data, rows, self.embedding_mean)
            for split, rows in self.groups.items()
        }
        self.centre, self.scale = standardise_features(
            raw["train"], self.weights, settings.ridge.zero_scale_tolerance
        )
        self.features = {split: (value - self.centre) / self.scale for split, value in raw.items()}
        self.aggregation = {
            split: group_aggregation_matrix(data, split) for split in PREDICTION_SPLITS
        }
        self.rows = {split: data.split_rows(split) for split in PREDICTION_SPLITS}


def fit_weighted_ridge(
    features: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    penalties: list[float],
    queries: dict[str, torch.Tensor],
) -> tuple[
    dict[float, dict[str, torch.Tensor]], Callable[[float], tuple[torch.Tensor, torch.Tensor]]
]:
    """Solve weighted ridge for all penalties with one eigendecomposition.

    Minimises ``sum_g w_g ||y_g - b - x_g B||^2 + penalty ||B||_F^2`` with ``b`` unpenalised.

    Args:
        features (torch.Tensor): Standardised training features ``[N, D]``.
        targets (torch.Tensor): Training targets ``[N, G]``.
        weights (torch.Tensor): Training weights summing to one ``[N]``.
        penalties (list[float]): Ridge penalties.
        queries (dict[str, torch.Tensor]): Standardised features to predict, by split.

    Returns:
        tuple[dict[float, dict[str, torch.Tensor]], Callable]: Group predictions by penalty and
            split, and a function returning ``(coefficients, intercept)`` for one penalty.
    """
    feature_mean = weights @ features
    target_mean = weights @ targets
    root = weights.sqrt()[:, None]
    centred = (features - feature_mean) * root
    gram = centred.T @ centred
    cross = centred.T @ ((targets - target_mean) * root)
    del centred
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    eigenvalues = eigenvalues.clamp_min(0.0)
    rotated = eigenvectors.T @ cross
    projected = {split: (value - feature_mean) @ eigenvectors for split, value in queries.items()}
    predictions = {}
    for penalty in penalties:
        scaled = rotated / (eigenvalues + penalty)[:, None]
        predictions[penalty] = {
            split: target_mean + value @ scaled for split, value in projected.items()
        }

    def coefficients(penalty: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Recover coefficients and intercept for one penalty.

        Args:
            penalty (float): Ridge penalty.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Coefficients ``[D, G]`` and intercept ``[G]``.
        """
        beta = eigenvectors @ (rotated / (eigenvalues + penalty)[:, None])
        return beta, target_mean - feature_mean @ beta

    return predictions, coefficients


def _select_ridge_penalty(scores: dict[float, float]) -> float:
    """Select the penalty with minimum validation RMSE, ties toward stronger penalties.

    Args:
        scores (dict[float, float]): Validation RMSE by penalty.

    Returns:
        float: Selected penalty.
    """
    return min(sorted(scores, reverse=True), key=lambda penalty: scores[penalty])


def build_response_mlp(input_dim: int, width: int, output_dim: int) -> nn.Sequential:
    """Build the two-hidden-layer GELU MLP mapping group features to response changes.

    Args:
        input_dim (int): Standardised feature dimension.
        width (int): Hidden width.
        output_dim (int): Number of output genes.

    Returns:
        nn.Sequential: Untrained network.
    """
    return nn.Sequential(
        nn.Linear(input_dim, width),
        nn.GELU(),
        nn.Linear(width, width),
        nn.GELU(),
        nn.Linear(width, output_dim),
    )


def _validation_rmse(
    model: nn.Module, features: torch.Tensor, aggregation: torch.Tensor, observed: torch.Tensor
) -> tuple[float, np.ndarray]:
    """Score validation groups after aggregating predictions to perturbations.

    Args:
        model (nn.Module): Network in evaluation mode.
        features (torch.Tensor): Standardised validation group features (float32).
        aggregation (torch.Tensor): Float64 group-to-perturbation weights.
        observed (torch.Tensor): Float64 observed perturbation changes.

    Returns:
        tuple[float, np.ndarray]: Mean per-perturbation RMSE and the float64 predictions.
    """
    with torch.no_grad():
        prediction = aggregation @ model(features).double()
    rmse = torch.sqrt(torch.mean((prediction - observed) ** 2, dim=1)).mean()
    return float(rmse), prediction.cpu().numpy()


def _save_atomic(value: dict, path: Path) -> None:
    """Write a torch checkpoint through a temporary file.

    Args:
        value (dict): Checkpoint contents.
        path (Path): Destination.

    Returns:
        None: Replace ``path`` atomically.
    """
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def fit_mlp_candidate(
    design: _GroupDesign,
    tensors: dict[str, torch.Tensor],
    width: int,
    learning_rate: float,
    seeds: list[int],
    settings: MLPSettings,
    fit_dir: Path,
) -> dict:
    """Fit one MLP configuration and seed with validation early stopping and resumption.

    Args:
        design (_GroupDesign): Standardised features and weights.
        tensors (dict[str, torch.Tensor]): Device tensors for features, targets and validation.
        width (int): Hidden width.
        learning_rate (float): AdamW learning rate.
        seeds (list[int]): Initialisation and batch-sampling integer seeds.
        settings (MLPSettings): MLP schedule.
        fit_dir (Path): Directory for checkpoints and the fit record.

    Returns:
        dict: Fit record with trajectory, best update, best RMSE and the best state.
    """
    fit_dir.mkdir(parents=True, exist_ok=True)
    device = tensors["train_x"].device
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seeds[0])
        model = build_response_mlp(tensors["train_x"].shape[1], width, tensors["train_y"].shape[1])
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=settings.weight_decay
    )
    generator = torch.Generator().manual_seed(seeds[1])
    sampling = torch.from_numpy(design.weights)
    state = {
        "update": 0,
        "trajectory": [],
        "best_rmse": float("inf"),
        "best_update": 0,
        "best_state": None,
        "stale_checks": 0,
        "stopped": False,
    }
    checkpoint = fit_dir / "checkpoint.pt"
    if checkpoint.exists():
        # Load on CPU: the batch generator is a CPU generator, and the optimizer moves its
        # restored state to the parameters' device.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state"])
        optimizer.load_state_dict(saved["optimizer_state"])
        generator.set_state(saved["generator_state"])
        state = saved["progress"]
    checks = 0
    while not state["stopped"] and state["update"] < settings.max_updates:
        model.train()
        index = torch.multinomial(
            sampling, settings.batch_size, replacement=True, generator=generator
        )
        index = index.to(device)
        loss = torch.mean((model(tensors["train_x"][index]) - tensors["train_y"][index]) ** 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        state["update"] += 1
        if state["update"] % settings.validation_every:
            continue
        model.eval()
        rmse, _ = _validation_rmse(model, tensors["val_x"], tensors["val_agg"], tensors["val_y"])
        if not np.isfinite(rmse):
            raise FloatingPointError(f"MLP validation RMSE became nonfinite at {state['update']}.")
        state["trajectory"].append(
            {"update": state["update"], "rmse": rmse, "loss": float(loss.detach())}
        )
        if rmse < state["best_rmse"]:
            state.update(best_rmse=rmse, best_update=state["update"], stale_checks=0)
            state["best_state"] = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        else:
            state["stale_checks"] += 1
            state["stopped"] = state["stale_checks"] >= settings.patience_checks
        checks += 1
        if checks % settings.checkpoint_every_checks == 0:
            _save_atomic(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "generator_state": generator.get_state(),
                    "progress": state,
                },
                checkpoint,
            )
    final = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "generator_state": generator.get_state(),
        "progress": state,
    }
    _save_atomic(final, checkpoint)
    torch.save(state["best_state"], fit_dir / "best_state.pt")
    return state


def mlp_fitting_limited(trajectories: dict[str, list[list[dict]]], settings: MLPSettings) -> dict:
    """Flag configurations whose seed-mean best validation RMSE still improved late.

    For each seed, the best-so-far validation RMSE is evaluated at the start and end of the
    final window; seeds stopped by patience carry their best score forward.

    Args:
        trajectories (dict[str, list[list[dict]]]): Validation trajectories by configuration,
            one list per seed.
        settings (MLPSettings): MLP schedule.

    Returns:
        dict: Per-configuration relative improvements and the overall flag.
    """
    start = settings.max_updates - settings.fitting_limit_window
    configurations = {}
    for name, seeds in trajectories.items():
        best_start = [min(c["rmse"] for c in seed if c["update"] <= start) for seed in seeds]
        best_end = [min(c["rmse"] for c in seed) for seed in seeds]
        mean_start, mean_end = float(np.mean(best_start)), float(np.mean(best_end))
        improvement = (mean_start - mean_end) / mean_start
        configurations[name] = {
            "seed_mean_best_at_window_start": mean_start,
            "seed_mean_best_at_window_end": mean_end,
            "relative_improvement": improvement,
            "flagged": improvement >= settings.fitting_limit_relative_improvement,
        }
    return {
        "window_start_update": start,
        "window_end_update": settings.max_updates,
        "threshold": settings.fitting_limit_relative_improvement,
        "configurations": configurations,
        "fitting_limited": any(item["flagged"] for item in configurations.values()),
    }


def symmetrised_simple_edges(edges: np.ndarray, n_nodes: int) -> np.ndarray:
    """Symmetrise directed edges and drop self-edges and duplicates.

    Args:
        edges (np.ndarray): Directed edges ``[2, E]``.
        n_nodes (int): Number of graph nodes.

    Returns:
        np.ndarray: Unique undirected edges ``[E_u, 2]`` with the smaller node first, sorted.
    """
    low = np.minimum(edges[0], edges[1]).astype(np.int64)
    high = np.maximum(edges[0], edges[1]).astype(np.int64)
    keep = low != high
    keys = np.unique(low[keep] * n_nodes + high[keep])
    return np.stack([keys // n_nodes, keys % n_nodes], axis=1)


def undirected_adjacency(edges: np.ndarray, n_nodes: int) -> sparse.csr_matrix:
    """Build a symmetric unweighted adjacency from unique undirected edges.

    Args:
        edges (np.ndarray): Undirected edges ``[E_u, 2]``.
        n_nodes (int): Number of graph nodes.

    Returns:
        sparse.csr_matrix: Symmetric adjacency with unit entries.
    """
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    return sparse.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n_nodes, n_nodes))


def rewire_undirected_edges(
    edges: np.ndarray,
    n_nodes: int,
    seed: int,
    swaps_per_edge: int,
    max_attempts_per_edge: int,
    draw_chunk: int = 1_048_576,
) -> tuple[np.ndarray, dict]:
    """Randomise an undirected simple graph by degree-preserving double-edge swaps.

    Each attempt draws two edges ``(a, b)`` and ``(c, d)`` and an orientation, proposing
    ``(a, c), (b, d)`` or ``(a, d), (b, c)``; proposals creating a self-edge or an existing
    edge are rejected.

    Args:
        edges (np.ndarray): Unique undirected edges ``[E, 2]`` with the smaller node first.
        n_nodes (int): Number of graph nodes.
        seed (int): Integer seed of this rewire's generator.
        swaps_per_edge (int): Accepted swaps requested per edge.
        max_attempts_per_edge (int): Maximum attempts per edge.
        draw_chunk (int): Random draws generated per vectorised batch.

    Returns:
        tuple[np.ndarray, dict]: Rewired edges ``[E, 2]`` and the swap record.

    Raises:
        RewiringError: If the attempt budget ends before the requested accepted swaps.
    """
    rng = np.random.default_rng(seed)
    count = edges.shape[0]
    target, budget = swaps_per_edge * count, max_attempts_per_edge * count
    first_nodes, second_nodes = edges[:, 0].tolist(), edges[:, 1].tolist()
    present = set((edges[:, 0] * n_nodes + edges[:, 1]).tolist())
    accepted = attempts = 0
    while accepted < target and attempts < budget:
        size = min(draw_chunk, budget - attempts)
        draws = zip(
            rng.integers(0, count, size).tolist(),
            rng.integers(0, count, size).tolist(),
            rng.integers(0, 2, size).tolist(),
            strict=True,
        )
        for i, j, orientation in draws:
            attempts += 1
            if i == j:
                continue
            a, b = first_nodes[i], second_nodes[i]
            c, d = (
                (first_nodes[j], second_nodes[j])
                if orientation
                else (second_nodes[j], first_nodes[j])
            )
            if a == c or b == d:
                continue
            new_first = (a, c) if a < c else (c, a)
            new_second = (b, d) if b < d else (d, b)
            key_first = new_first[0] * n_nodes + new_first[1]
            key_second = new_second[0] * n_nodes + new_second[1]
            if key_first in present or key_second in present:
                continue
            present.remove(first_nodes[i] * n_nodes + second_nodes[i])
            present.remove(first_nodes[j] * n_nodes + second_nodes[j])
            present.add(key_first)
            present.add(key_second)
            first_nodes[i], second_nodes[i] = new_first
            first_nodes[j], second_nodes[j] = new_second
            accepted += 1
            if accepted == target:
                break
    record = {
        "requested_swaps": target,
        "accepted_swaps": accepted,
        "attempts": attempts,
        "max_attempts": budget,
    }
    if accepted < target:
        raise RewiringError(f"Rewire reached {accepted} of {target} swaps in {attempts} attempts.")
    rewired = np.stack([np.asarray(first_nodes), np.asarray(second_nodes)], axis=1)
    original_degree = np.bincount(edges.ravel(), minlength=n_nodes)
    rewired_degree = np.bincount(rewired.ravel(), minlength=n_nodes)
    keys = rewired[:, 0] * n_nodes + rewired[:, 1]
    if (
        not np.array_equal(original_degree, rewired_degree)
        or np.any(rewired[:, 0] >= rewired[:, 1])
        or np.unique(keys).size != count
    ):
        raise RewiringError("Rewiring changed degrees or created self-edges or multi-edges.")
    original_keys = edges[:, 0] * n_nodes + edges[:, 1]
    record["edge_overlap"] = float(np.isin(keys, original_keys).mean())
    record["edge_count"] = count
    order = np.argsort(keys)
    return rewired[order], record


def component_counts(edges: np.ndarray, n_nodes: int) -> dict:
    """Count connected components over all nodes and over non-isolated nodes.

    Args:
        edges (np.ndarray): Undirected edges ``[E, 2]``.
        n_nodes (int): Number of graph nodes.

    Returns:
        dict: Component counts and isolated-node count.
    """
    count, labels = csgraph.connected_components(
        undirected_adjacency(edges, n_nodes), directed=False
    )
    degree = np.bincount(edges.ravel(), minlength=n_nodes)
    isolated = int(np.sum(degree == 0))
    return {
        "components_all_nodes": int(count),
        "components_non_isolated": int(count) - isolated,
        "isolated_nodes": isolated,
        "largest_component_nodes": int(np.bincount(labels).max()),
    }


def hop_neighbourhoods(
    adjacency: sparse.csr_matrix,
    query_nodes: np.ndarray,
    candidate_nodes: np.ndarray,
    hops: list[int],
) -> dict[int, list[np.ndarray]]:
    """Find candidate positions within each hop limit of every query node.

    All graph nodes may be intermediate path nodes; the query node itself is excluded.

    Args:
        adjacency (sparse.csr_matrix): Symmetric unweighted adjacency.
        query_nodes (np.ndarray): Query graph nodes, ``-1`` for absent nodes.
        candidate_nodes (np.ndarray): Candidate-pool graph nodes in pool order.
        hops (list[int]): Hop limits.

    Returns:
        dict[int, list[np.ndarray]]: Candidate positions by hop limit and query.
    """
    neighbourhoods = {hop: [np.zeros(0, dtype=np.int64)] * query_nodes.size for hop in hops}
    present = np.flatnonzero(query_nodes >= 0)
    if present.size == 0:
        return neighbourhoods
    distances = csgraph.dijkstra(
        adjacency, directed=False, indices=query_nodes[present], unweighted=True, limit=max(hops)
    )
    candidate_distance = distances[:, candidate_nodes]
    for hop in hops:
        for row, query in enumerate(present.tolist()):
            values = candidate_distance[row]
            neighbourhoods[hop][query] = np.flatnonzero((values >= 1) & (values <= hop))
    return neighbourhoods


def genept_neighbourhoods(
    query_embeddings: np.ndarray,
    query_available: np.ndarray,
    pool_embeddings: np.ndarray,
    sizes: list[int],
) -> dict[int, list[np.ndarray]]:
    """Find the most cosine-similar pool embeddings for every query.

    Ties keep pool order (stable sort); queries without embeddings have no neighbours.

    Args:
        query_embeddings (np.ndarray): Query embeddings ``[Q, D]`` (NaN rows when missing).
        query_available (np.ndarray): Boolean availability ``[Q]``.
        pool_embeddings (np.ndarray): Candidate-pool embeddings ``[C, D]``.
        sizes (list[int]): Neighbourhood sizes ``k``.

    Returns:
        dict[int, list[np.ndarray]]: Candidate positions by size and query.
    """
    pool = pool_embeddings / np.linalg.norm(pool_embeddings, axis=1, keepdims=True)
    neighbourhoods = {size: [np.zeros(0, dtype=np.int64)] * query_available.size for size in sizes}
    present = np.flatnonzero(query_available)
    if present.size == 0:
        return neighbourhoods
    queries = query_embeddings[present] / np.linalg.norm(
        query_embeddings[present], axis=1, keepdims=True
    )
    order = np.argsort(-(queries @ pool.T), axis=1, kind="stable")
    for size in sizes:
        for row, query in enumerate(present.tolist()):
            neighbourhoods[size][query] = order[row, : min(size, pool.shape[0])]
    return neighbourhoods


def shrunk_retrieval(
    neighbourhoods: list[np.ndarray],
    pool_table: np.ndarray,
    training_mean: np.ndarray,
    shrinkage: float,
) -> np.ndarray:
    """Mix each query's neighbour mean with the training mean.

    Args:
        neighbourhoods (list[np.ndarray]): Candidate positions per query.
        pool_table (np.ndarray): Candidate-pool response rows ``[C, G]``.
        training_mean (np.ndarray): Mean training response ``[G]``.
        shrinkage (float): Weight on the neighbour mean.

    Returns:
        np.ndarray: Predicted changes ``[Q, G]``; the training mean without neighbours.
    """
    prediction = np.tile(training_mean, (len(neighbourhoods), 1))
    for query, positions in enumerate(neighbourhoods):
        if positions.size:
            prediction[query] = (
                shrinkage * pool_table[positions].mean(axis=0) + (1 - shrinkage) * training_mean
            )
    return prediction


def select_retrieval_variant(scores: dict[tuple[int, float], float]) -> tuple[int, float]:
    """Select neighbourhood size and shrinkage jointly with a fixed tie order.

    Exact ties prefer smaller shrinkage weight (more shrinkage toward the mean), then the
    smaller neighbourhood.

    Args:
        scores (dict[tuple[int, float], float]): Validation RMSE by ``(size, shrinkage)``.

    Returns:
        tuple[int, float]: Selected ``(size, shrinkage)``.
    """
    ordered = sorted(scores, key=lambda key: (key[1], key[0]))
    return min(ordered, key=lambda key: scores[key])


def _neighbour_summary(neighbourhoods: dict[int, list[np.ndarray]]) -> dict:
    """Summarise neighbour coverage and candidate counts per neighbourhood size.

    Args:
        neighbourhoods (dict[int, list[np.ndarray]]): Candidate positions by size and query.

    Returns:
        dict: Coverage fraction and count quantiles keyed by size.
    """
    summary = {}
    for size, values in neighbourhoods.items():
        counts = np.array([value.size for value in values])
        summary[str(size)] = {
            "queries": int(counts.size),
            "coverage": float(np.mean(counts > 0)),
            "queries_without_neighbours": int(np.sum(counts == 0)),
            "candidates_min": int(counts.min()),
            "candidates_median": float(np.median(counts)),
            "candidates_mean": float(counts.mean()),
            "candidates_max": int(counts.max()),
        }
    return summary


class _FitContext:
    """Share validated inputs, responses and paths across method fits."""

    def __init__(
        self,
        data: K562PreparedData,
        train: K562SplitResponses,
        val: K562SplitResponses,
        output_dir: Path,
        settings: K562TransferFitSettings,
        device: torch.device,
    ) -> None:
        """Bind the inputs of one fitting run.

        Args:
            data (K562PreparedData): Prepared inputs.
            train (K562SplitResponses): Training responses.
            val (K562SplitResponses): Validation responses.
            output_dir (Path): Fit output directory.
            settings (K562TransferFitSettings): Fitting settings.
            device (torch.device): Device for ridge and MLP.

        Returns:
            None: Store the inputs, training table, candidate pool and its embeddings.
        """
        self.data, self.train, self.val = data, train, val
        self.output_dir, self.settings, self.device = output_dir, settings, device
        self.rows = {split: data.split_rows(split) for split in PREDICTION_SPLITS}
        train_rows = data.split_rows("train")
        self.training_table = data.training_effect_table()
        self.training_mean = self.training_table.mean(axis=0)
        available = data.perturbations["genept_available"].to_numpy()
        self.pool = np.flatnonzero(available[train_rows])
        self.pool_table = self.training_table[self.pool]
        self.pool_nodes = data.perturbations["node_id"].to_numpy()[train_rows[self.pool]]
        self.pool_embeddings = data.genept[train_rows[self.pool]].astype(np.float64)

    def save_and_score(
        self, method: str, variant: str, predictions: dict[str, np.ndarray]
    ) -> float:
        """Save val/test predictions for one variant and return its validation RMSE.

        Args:
            method (str): Method name.
            variant (str): Variant name.
            predictions (dict[str, np.ndarray]): Predicted changes by split.

        Returns:
            float: Mean per-perturbation validation RMSE.
        """
        for split in PREDICTION_SPLITS:
            save_prediction(
                self.output_dir, method, variant, split, self.rows[split], predictions[split]
            )
        return float(
            perturbation_rmse(predictions["val"], self.val.perturbation_mean_change).mean()
        )


def _fit_training_mean(context: _FitContext) -> dict:
    """Save the training-response mean predictor.

    Args:
        context (_FitContext): Fitting inputs.

    Returns:
        dict: Method record.
    """
    predictions = {
        split: np.tile(context.training_mean, (rows.size, 1))
        for split, rows in context.rows.items()
    }
    score = context.save_and_score("training_mean", "mean", predictions)
    table_gap = float(
        np.max(np.abs(context.training_table - context.train.perturbation_mean_change))
    )
    return {
        "variants": {"mean": {"val_rmse": score}},
        "selected": ["mean"],
        "val_rmse": score,
        "effect_table_max_abs_difference_from_train_responses": table_gap,
    }


def _fit_ridge(context: _FitContext, design: _GroupDesign) -> dict:
    """Fit ridge for every penalty, save predictions and select on validation RMSE.

    Args:
        context (_FitContext): Fitting inputs.
        design (_GroupDesign): Standardised group features.

    Returns:
        dict: Method record.
    """
    dtype, device = torch.float64, context.device
    started = time.perf_counter()
    predictions, coefficients = fit_weighted_ridge(
        torch.as_tensor(design.features["train"], dtype=dtype, device=device),
        torch.as_tensor(context.train.group_mean_change, dtype=dtype, device=device),
        torch.as_tensor(design.weights, dtype=dtype, device=device),
        context.settings.ridge.penalties,
        {
            split: torch.as_tensor(design.features[split], dtype=dtype, device=device)
            for split in PREDICTION_SPLITS
        },
    )
    variants = {}
    for penalty, by_split in predictions.items():
        change = {
            split: design.aggregation[split] @ value.cpu().numpy()
            for split, value in by_split.items()
        }
        name = f"lambda{_variant_label(penalty)}"
        variants[name] = {
            "penalty": penalty,
            "val_rmse": context.save_and_score("ridge", name, change),
        }
    selected_penalty = _select_ridge_penalty(
        {value["penalty"]: value["val_rmse"] for value in variants.values()}
    )
    beta, intercept = coefficients(selected_penalty)
    fits = context.output_dir / "models"
    fits.mkdir(exist_ok=True)
    torch.save(
        {
            "penalty": selected_penalty,
            "coefficients": beta.cpu(),
            "intercept": intercept.cpu(),
            "feature_centre": torch.from_numpy(design.centre),
            "feature_scale": torch.from_numpy(design.scale),
            "embedding_mean": torch.from_numpy(design.embedding_mean),
        },
        fits / "ridge_selected.pt",
    )
    selected = f"lambda{_variant_label(selected_penalty)}"
    return {
        "variants": variants,
        "selected": [selected],
        "val_rmse": variants[selected]["val_rmse"],
        "normalisation": RIDGE_NORMALISATION,
        "tie_rule": "minimum validation RMSE; exact ties prefer the larger penalty",
        "seconds": time.perf_counter() - started,
        "device": str(device),
    }


def _fit_mlp(context: _FitContext, design: _GroupDesign) -> dict:
    """Fit every MLP configuration and seed, save predictions and select a configuration.

    Args:
        context (_FitContext): Fitting inputs.
        design (_GroupDesign): Standardised group features.

    Returns:
        dict: Method record including the fitting-limited diagnostic.
    """
    settings, device = context.settings.mlp, context.device
    seeds = context.settings.seeds
    resolved = stream_integer_seeds(
        seeds.master_seed if seeds.optimization_seed is None else seeds.optimization_seed,
        seeds.mlp_stream,
        len(settings.seed_indices),
        2,
    )
    tensors = {
        "train_x": torch.as_tensor(design.features["train"], dtype=torch.float32, device=device),
        "train_y": torch.as_tensor(
            context.train.group_mean_change, dtype=torch.float32, device=device
        ),
        "val_x": torch.as_tensor(design.features["val"], dtype=torch.float32, device=device),
        "val_agg": torch.as_tensor(design.aggregation["val"], dtype=torch.float64, device=device),
        "val_y": torch.as_tensor(
            context.val.perturbation_mean_change, dtype=torch.float64, device=device
        ),
    }
    test_x = torch.as_tensor(design.features["test"], dtype=torch.float32, device=device)
    test_agg = torch.as_tensor(design.aggregation["test"], dtype=torch.float64, device=device)
    variants, trajectories = {}, {}
    for width in settings.widths:
        for learning_rate in settings.learning_rates:
            configuration = f"width{width}_lr{_variant_label(learning_rate)}"
            trajectories[configuration] = []
            for seed_index, seed_pair in zip(settings.seed_indices, resolved, strict=True):
                name = f"{configuration}_seed{seed_index}"
                started = time.perf_counter()
                state = fit_mlp_candidate(
                    design,
                    tensors,
                    width,
                    learning_rate,
                    seed_pair,
                    settings,
                    context.output_dir / "models" / "mlp" / name,
                )
                model = build_response_mlp(
                    design.features["train"].shape[1], width, len(context.data.genes)
                )
                model.load_state_dict(state["best_state"])
                model = model.to(device).eval()
                _, val_change = _validation_rmse(
                    model, tensors["val_x"], tensors["val_agg"], tensors["val_y"]
                )
                with torch.no_grad():
                    test_change = (test_agg @ model(test_x).double()).cpu().numpy()
                score = context.save_and_score(
                    "mlp", name, {"val": val_change, "test": test_change}
                )
                variants[name] = {
                    "configuration": configuration,
                    "width": width,
                    "learning_rate": learning_rate,
                    "seed_index": seed_index,
                    "initialisation_seed": seed_pair[0],
                    "batch_seed": seed_pair[1],
                    "best_update": state["best_update"],
                    "updates_run": state["update"],
                    "stopped_by_patience": state["stopped"],
                    "best_val_rmse": state["best_rmse"],
                    "val_rmse": score,
                    "seconds": time.perf_counter() - started,
                }
                write_json(
                    context.output_dir / "models" / "mlp" / name / "trajectory.json",
                    {"trajectory": state["trajectory"]},
                )
                trajectories[configuration].append(state["trajectory"])
    configuration_scores = {
        configuration: float(
            np.mean(
                [v["val_rmse"] for v in variants.values() if v["configuration"] == configuration]
            )
        )
        for configuration in trajectories
    }
    selected_configuration = min(configuration_scores, key=lambda key: configuration_scores[key])
    selected = [
        name for name, value in variants.items() if value["configuration"] == selected_configuration
    ]
    return {
        "variants": variants,
        "configuration_val_rmse": configuration_scores,
        "selected_configuration": selected_configuration,
        "selected": selected,
        "val_rmse": configuration_scores[selected_configuration],
        "tie_rule": (
            "minimum seed-mean validation RMSE; exact ties keep the first grid configuration"
        ),
        "fitting_limit": mlp_fitting_limited(trajectories, settings),
        "device": str(device),
    }


def _retrieval_record(
    context: _FitContext,
    method: str,
    prefix: str,
    size_name: str,
    neighbourhoods: dict[str, dict[int, list[np.ndarray]]],
) -> dict:
    """Save every retrieval variant and select size and shrinkage on validation RMSE.

    Args:
        context (_FitContext): Fitting inputs.
        method (str): Method name.
        prefix (str): Variant-name prefix (for rewires).
        size_name (str): ``k`` or ``hops``.
        neighbourhoods (dict[str, dict[int, list[np.ndarray]]]): Neighbourhoods by split and size.

    Returns:
        dict: Variant scores, selection and coverage.
    """
    variants, scores = {}, {}
    sizes = list(neighbourhoods["val"])
    for size in sizes:
        for shrinkage in context.settings.retrieval.shrinkage:
            name = f"{prefix}{size_name}{size}_shrink{_variant_label(shrinkage)}"
            predictions = {
                split: shrunk_retrieval(
                    neighbourhoods[split][size],
                    context.pool_table,
                    context.training_mean,
                    shrinkage,
                )
                for split in PREDICTION_SPLITS
            }
            score = context.save_and_score(method, name, predictions)
            variants[name] = {size_name: size, "shrinkage": shrinkage, "val_rmse": score}
            scores[(size, shrinkage)] = score
    size, shrinkage = select_retrieval_variant(scores)
    selected = f"{prefix}{size_name}{size}_shrink{_variant_label(shrinkage)}"
    return {
        "variants": variants,
        "selected": [selected],
        "val_rmse": variants[selected]["val_rmse"],
        "tie_rule": (
            "minimum validation RMSE; exact ties prefer smaller shrinkage weight, "
            "then smaller neighbourhood"
        ),
        "coverage": {
            split: _neighbour_summary(neighbourhoods[split]) for split in PREDICTION_SPLITS
        },
    }


def _fit_genept_retrieval(context: _FitContext) -> dict:
    """Run GenePT cosine retrieval for every k and shrinkage.

    Args:
        context (_FitContext): Fitting inputs.

    Returns:
        dict: Method record.
    """
    data = context.data
    available = data.perturbations["genept_available"].to_numpy()
    neighbourhoods = {
        split: genept_neighbourhoods(
            data.genept[rows].astype(np.float64),
            available[rows],
            context.pool_embeddings,
            context.settings.retrieval.genept_neighbours,
        )
        for split, rows in context.rows.items()
    }
    record = _retrieval_record(context, "genept_retrieval", "", "k", neighbourhoods)
    record["candidate_pool_size"] = int(context.pool.size)
    record["queries_missing_embedding"] = {
        split: int(np.sum(~available[rows])) for split, rows in context.rows.items()
    }
    return record


def _graph_neighbourhoods(
    context: _FitContext, edges: np.ndarray
) -> dict[str, dict[int, list[np.ndarray]]]:
    """Find pool neighbours within each hop limit for validation and test queries.

    Args:
        context (_FitContext): Fitting inputs.
        edges (np.ndarray): Undirected simple edges ``[E, 2]``.

    Returns:
        dict[str, dict[int, list[np.ndarray]]]: Neighbourhoods by split and hop limit.
    """
    n_nodes = len(context.data.graph_nodes)
    adjacency = undirected_adjacency(edges, n_nodes)
    node_ids = context.data.perturbations["node_id"].to_numpy()
    return {
        split: hop_neighbourhoods(
            adjacency, node_ids[rows], context.pool_nodes, context.settings.retrieval.graph_hops
        )
        for split, rows in context.rows.items()
    }


def _fit_graph_retrieval(context: _FitContext, edges: np.ndarray) -> dict:
    """Run biological graph retrieval for every hop limit and shrinkage.

    Args:
        context (_FitContext): Fitting inputs.
        edges (np.ndarray): Symmetrised simple edges.

    Returns:
        dict: Method record.
    """
    record = _retrieval_record(
        context, "graph_retrieval", "", "hops", _graph_neighbourhoods(context, edges)
    )
    n_nodes = len(context.data.graph_nodes)
    record["graph"] = {
        "directed_edges_supplied": int(context.data.graph_edges.shape[1]),
        "undirected_edges": int(edges.shape[0]),
        "nodes": n_nodes,
        **component_counts(edges, n_nodes),
    }
    record["candidate_pool_size"] = int(context.pool.size)
    return record


def _fit_rewired_retrieval(context: _FitContext, edges: np.ndarray) -> dict:
    """Rewire the symmetrised graph and run retrieval separately on every valid rewire.

    Args:
        context (_FitContext): Fitting inputs.
        edges (np.ndarray): Symmetrised simple edges.

    Returns:
        dict: Method record with one entry per rewire.
    """
    settings, seeds = context.settings.rewiring, context.settings.seeds
    n_nodes = len(context.data.graph_nodes)
    resolved = stream_integer_seeds(seeds.master_seed, seeds.rewiring_stream, settings.count, 1)
    rewires, variants, selected = {}, {}, []
    for index, (seed,) in enumerate(resolved, start=1):
        label = f"rewire{index}"
        started = time.perf_counter()
        try:
            rewired, swap_record = rewire_undirected_edges(
                edges, n_nodes, seed, settings.swaps_per_edge, settings.max_attempts_per_edge
            )
        except RewiringError as failure:
            rewires[label] = {"seed": seed, "valid": False, "failure": str(failure)}
            continue
        swap_record["seconds"] = time.perf_counter() - started
        record = _retrieval_record(
            context,
            "rewired_retrieval",
            f"{label}_",
            "hops",
            _graph_neighbourhoods(context, rewired),
        )
        np.save(context.output_dir / "models" / f"{label}_edges.npy", rewired)
        rewires[label] = {
            "seed": seed,
            "valid": True,
            "swaps": swap_record,
            "components": component_counts(rewired, n_nodes),
            "selected": record["selected"][0],
            "val_rmse": record["val_rmse"],
            "coverage": record["coverage"],
        }
        variants.update(
            {name: {**value, "rewire": label} for name, value in record["variants"].items()}
        )
        selected.extend(record["selected"])
    valid = [value["val_rmse"] for value in rewires.values() if value["valid"]]
    return {
        "variants": variants,
        "rewires": rewires,
        "selected": selected,
        "valid_rewires": len(valid),
        "val_rmse": float(np.mean(valid)) if valid else float("nan"),
        "original_components": component_counts(edges, n_nodes),
    }


def resolve_device(name: str) -> torch.device:
    """Resolve a device name, using CUDA when ``auto`` finds it.

    Args:
        name (str): ``auto``, ``cpu`` or a torch device string.

    Returns:
        torch.device: Selected device.
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run_k562_transfer_fit(
    prepared_dir: Path,
    output_dir: Path,
    settings: K562TransferFitSettings,
    *,
    methods: list[str] | None = None,
    device: str = "auto",
    resume: bool = False,
) -> dict:
    """Fit the requested methods, save val/test predictions and per-method selection records.

    Only training and validation responses are read; test predictions use metadata alone.

    Args:
        prepared_dir (Path): Prepared K562 directory.
        output_dir (Path): New fit directory, or an existing one with ``resume``.
        settings (K562TransferFitSettings): Fitting settings.
        methods (list[str] | None): Methods to run; all methods when omitted.
        device (str): ``auto``, ``cpu`` or a torch device string for ridge and MLP.
        resume (bool): Continue an existing directory whose saved settings match.

    Returns:
        dict: Validation RMSE and selected variants by completed method.
    """
    requested = list(METHODS) if methods is None else methods
    if not set(requested) <= set(METHODS):
        raise ValueError(f"Unknown methods: {sorted(set(requested) - set(METHODS))}.")
    resolved_settings = settings.model_dump(mode="json")
    identity = prepared_file_sha256(prepared_dir, ("train", "val"))
    if resume and (output_dir / "settings.json").exists():
        saved = json.loads((output_dir / "settings.json").read_text())
        if saved["settings"] != resolved_settings:
            raise ValueError("Resumed fits must use the saved settings.")
        if saved["prepared_sha256"] != identity:
            raise ValueError("Resumed fits must use the same prepared files.")
    else:
        start_run(output_dir)
        seeds = settings.seeds
        write_json(
            output_dir / "settings.json",
            {
                "prepared": str(prepared_dir),
                "prepared_sha256": identity,
                "settings": resolved_settings,
                "ridge_normalisation": RIDGE_NORMALISATION,
                "resolved_seeds": {
                    "mlp_initialisation_and_batch": stream_integer_seeds(
                        seeds.master_seed
                        if seeds.optimization_seed is None
                        else seeds.optimization_seed,
                        seeds.mlp_stream,
                        len(settings.mlp.seed_indices),
                        2,
                    ),
                    "rewiring": stream_integer_seeds(
                        seeds.master_seed, seeds.rewiring_stream, settings.rewiring.count, 1
                    ),
                },
            },
        )
        save_run_metadata(output_dir)
    (output_dir / "methods").mkdir(exist_ok=True)
    (output_dir / "models").mkdir(exist_ok=True)
    data = load_k562_prepared(prepared_dir)
    context = _FitContext(
        data,
        load_responses(data, "train"),
        load_responses(data, "val"),
        output_dir,
        settings,
        resolve_device(device),
    )
    design = None
    edges = symmetrised_simple_edges(data.graph_edges, len(data.graph_nodes))
    summary = {}
    for method in requested:
        record_path = output_dir / "methods" / f"{method}.json"
        if record_path.exists():
            record = json.loads(record_path.read_text())
        else:
            if method in ("ridge", "mlp") and design is None:
                design = _GroupDesign(data, settings)
            if method == "training_mean":
                record = _fit_training_mean(context)
            elif method == "ridge":
                record = _fit_ridge(context, design)
            elif method == "mlp":
                record = _fit_mlp(context, design)
            elif method == "genept_retrieval":
                record = _fit_genept_retrieval(context)
            elif method == "graph_retrieval":
                record = _fit_graph_retrieval(context, edges)
            else:
                record = _fit_rewired_retrieval(context, edges)
            record["method"] = method
            write_json(record_path, record)
        summary[method] = {"val_rmse": record["val_rmse"], "selected": record["selected"]}
    completed = sorted(path.stem for path in (output_dir / "methods").glob("*.json"))
    write_json(
        output_dir / "status.json",
        {
            "status": "complete" if set(completed) == set(METHODS) else "partial",
            "methods": completed,
        },
    )
    return summary

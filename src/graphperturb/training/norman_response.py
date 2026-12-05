"""Select mean-response transfer predictors using training-target leave-one-out folds."""

from pathlib import Path
from typing import Annotated, Self

import numpy as np
import polars as pl
from pydantic import Field, FilePath, NonNegativeInt, PositiveFloat, PositiveInt, model_validator
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from graphperturb.data_loaders.norman import (
    NormanPreparedData,
    condition_targets,
    load_norman,
)
from graphperturb.data_loaders.norman_response import load_genept_rows, load_response_graphs
from graphperturb.metrics.genetic_perturbation import (
    average_rank_discrimination,
    error_metrics,
    top_gene_recovery,
)
from graphperturb.training.perturbation_transfer import shrunk_retrieval
from graphperturb.utils.artifacts import (
    compute_file_sha256,
    save_run_metadata,
    start_run,
    write_json,
)
from graphperturb.utils.validation import StrictModel


class NormanResponseSettings(StrictModel):
    """Declare finite training-only selection grids and conditional inference settings."""

    shrinkage: list[Annotated[float, Field(ge=0, le=1)]] = Field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    genept_neighbours: list[PositiveInt] = Field(default_factory=lambda: [1, 3, 5, 10, 20])
    ridge_penalties: list[PositiveFloat] = Field(default_factory=lambda: [0.001, 0.01, 0.1, 1.0, 10.0, 100.0])
    zero_scale_tolerance: PositiveFloat = 1e-12
    bootstrap_draws: PositiveInt = 10000
    confidence_level: Annotated[float, Field(gt=0, lt=1)] = 0.95
    bootstrap_seed: NonNegativeInt = 42
    shuffle_draws: PositiveInt = 1000
    shuffle_seed: NonNegativeInt = 43
    top_genes: PositiveInt = 50

    @model_validator(mode="after")
    def validate_grids(self) -> Self:
        """Require nonempty unique ordered grids before any artifact is read.

        Returns:
            Self: Validated scientific settings.
        """
        for values in (self.shrinkage, self.genept_neighbours, self.ridge_penalties):
            if not values or values != sorted(set(values)):
                raise ValueError("Selection grids must be nonempty, unique and ascending.")
        return self


class NormanResponseInputs(StrictModel):
    """Bind response-free priors and the existing development-only expression artifact."""

    prepared: Path
    graph_nodes: FilePath
    graph_edges: FilePath
    rewired_edges: Annotated[list[FilePath], Field(min_length=1)]
    genept_pickle: FilePath
    genept_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]

    @model_validator(mode="after")
    def validate_rewire_paths(self) -> Self:
        """Reject repeated rewire paths that would silently duplicate a control.

        Returns:
            Self: Distinct graph control inputs.
        """
        if len({path.resolve() for path in self.rewired_edges}) != len(self.rewired_edges):
            raise ValueError("Each rewired graph must have its own input file.")
        return self


def ridge_grid_predictions(
    training: np.ndarray,
    responses: np.ndarray,
    queries: np.ndarray,
    penalties: list[float],
    tolerance: float,
) -> dict[float, np.ndarray]:
    """Fit standardized ridge in the small sample-space dual for every penalty.

    The objective is mean squared vector error plus penalty times squared coefficient
    norm, with an unpenalized intercept. Missing embeddings use the training mean
    prediction. Standardisation uses only available training embeddings.

    Args:
        training (np.ndarray): Training embeddings, entirely NaN when unavailable.
        responses (np.ndarray): Training mean changes with one equal-weight row per target.
        queries (np.ndarray): Query embeddings with the same missing-row convention.
        penalties (list[float]): Positive regularisation grid.
        tolerance (float): Feature deviations at or below this use scale one.

    Returns:
        dict[float, np.ndarray]: Query predictions by penalty.
    """
    available = np.isfinite(training).all(axis=1)
    present = np.isfinite(queries).all(axis=1)
    fallback = responses.mean(axis=0)
    predictions = {alpha: np.tile(fallback, (len(queries), 1)) for alpha in penalties}
    if available.sum() < 2 or not present.any():
        return predictions
    x, y = training[available], responses[available]
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale <= tolerance] = 1.0
    x = (x - center) / scale
    q = (queries[present] - center) / scale
    mean = y.mean(axis=0)
    kernel = x @ x.T / len(x)
    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    eigenvalues = np.maximum(eigenvalues, 0)
    projection = (q @ x.T / len(x)) @ eigenvectors
    target = eigenvectors.T @ (y - mean)
    for alpha in penalties:
        predictions[alpha][present] = mean + projection @ (target / (eigenvalues + alpha)[:, None])
    return predictions


def transfer_candidates(
    pool_rows: np.ndarray,
    query_rows: np.ndarray,
    embeddings: np.ndarray,
    response_table: np.ndarray,
    adjacencies: dict[str, sparse.csr_matrix],
    settings: NormanResponseSettings,
) -> dict[str, dict[str, np.ndarray]]:
    """Predict held targets using only explicitly eligible response-pool rows.

    Args:
        pool_rows (np.ndarray): Eligible training-target positions.
        query_rows (np.ndarray): Query positions disjoint from the eligible pool.
        embeddings (np.ndarray): Embeddings aligned to all training and validation targets.
        response_table (np.ndarray): Training responses only, indexed by training positions.
        adjacencies (dict[str, scipy.sparse.csr_matrix]): Target-restricted one-hop adjacency.
        settings (NormanResponseSettings): Explicit candidate grids.

    Returns:
        dict[str, dict[str, np.ndarray]]: Predictions indexed by method and variant.
    """
    if np.intersect1d(pool_rows, query_rows).size:
        raise ValueError("A query's response cannot occur in its retrieval pool.")
    pool = response_table[pool_rows]
    mean = pool.mean(axis=0)
    candidates = {"training_mean": {"mean": np.tile(mean, (len(query_rows), 1))}}
    for name, adjacency in adjacencies.items():
        restricted = adjacency[query_rows][:, pool_rows]
        neighbours = [restricted.getrow(row).indices for row in range(len(query_rows))]
        candidates[name] = {
            f"weight_{weight:g}": shrunk_retrieval(neighbours, pool, mean, weight)
            for weight in settings.shrinkage
        }
    valid_pool = np.flatnonzero(np.isfinite(embeddings[pool_rows]).all(axis=1))
    available_query = np.isfinite(embeddings[query_rows]).all(axis=1)
    candidates["genept_retrieval"] = {}
    order = np.empty((available_query.sum(), 0), dtype=int)
    if valid_pool.size:
        distances = cdist(
            embeddings[query_rows[available_query]], embeddings[pool_rows[valid_pool]], "cosine"
        )
        order = np.argsort(distances, axis=1, kind="stable")
    for weight in settings.shrinkage:
        for size in settings.genept_neighbours:
            neighbours = [np.empty(0, dtype=int) for _ in query_rows]
            for row, positions in zip(np.flatnonzero(available_query), order, strict=True):
                neighbours[row] = valid_pool[positions[:size]]
            candidates["genept_retrieval"][f"weight_{weight:g}_k_{size}"] = shrunk_retrieval(
                neighbours, pool, mean, weight
            )
    candidates["ridge"] = {
        f"penalty_{penalty:g}": prediction
        for penalty, prediction in ridge_grid_predictions(
            embeddings[pool_rows],
            pool,
            embeddings[query_rows],
            settings.ridge_penalties,
            settings.zero_scale_tolerance,
        ).items()
    }
    return candidates


def select_training_variants(
    embeddings: np.ndarray,
    responses: np.ndarray,
    adjacencies: dict[str, sparse.csr_matrix],
    settings: NormanResponseSettings,
) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    """Select candidates by leave-one-training-target-out mean RMSE.

    Args:
        embeddings (np.ndarray): All target embeddings; validation responses are absent.
        responses (np.ndarray): Equally weighted training-target mean changes.
        adjacencies (dict[str, scipy.sparse.csr_matrix]): Fixed target adjacency maps.
        settings (NormanResponseSettings): Declared candidate grids.

    Returns:
        tuple[dict[str, str], dict[str, dict[str, float]]]: Selected variants and all CV scores.
    """
    scores: dict[str, dict[str, list[float]]] = {}
    rows = np.arange(len(responses))
    for held in rows:
        candidates = transfer_candidates(
            rows[rows != held], np.array([held]), embeddings, responses, adjacencies, settings
        )
        for method, variants in candidates.items():
            method_scores = scores.setdefault(method, {})
            for variant, prediction in variants.items():
                value = float(np.sqrt(np.mean((prediction[0] - responses[held]) ** 2)))
                method_scores.setdefault(variant, []).append(value)
    means = {
        method: {variant: float(np.mean(values)) for variant, values in variants.items()}
        for method, variants in scores.items()
    }
    selected = {method: min(variants, key=variants.get) for method, variants in means.items()}
    return selected, means


def _target_responses(data: NormanPreparedData, role: str) -> tuple[list[str], np.ndarray]:
    """Average only single-target conditions from an existing development artifact.

    Args:
        data (NormanPreparedData): Validated development-only data.
        role (str): Training or validation role.

    Returns:
        tuple[list[str], np.ndarray]: Target symbols and one cell-averaged response per target.
    """
    conditions = getattr(data.metadata, f"{role}_conditions")
    indices = getattr(data, f"{role}_condition_index")
    values = getattr(data, f"x_{role}")
    memberships: dict[str, list[int]] = {}
    control = data.controls_fit.mean(axis=0, dtype=np.float64)
    for index, condition in enumerate(conditions):
        members = condition_targets(condition)
        if len(members) == 1:
            memberships.setdefault(members[0], []).append(index)
    if not memberships:
        raise ValueError(f"The {role} response bank has no single-target conditions.")
    responses = [
        values[np.isin(indices, members)].mean(axis=0, dtype=np.float64) - control
        for members in memberships.values()
    ]
    return list(memberships), np.stack(responses)


def _interval(values: np.ndarray, draws: np.ndarray, level: float) -> list[float]:
    """Compute a paired percentile interval over fixed target resamples.

    Args:
        values (np.ndarray): One finite score per validation target.
        draws (np.ndarray): Shared target bootstrap indices.
        level (float): Coverage probability.

    Returns:
        list[float]: Lower and upper percentile limits.
    """
    tail = (1 - level) / 2
    return np.quantile(np.nanmean(values[draws], axis=1), [tail, 1 - tail]).tolist()


def fit_norman_response(
    inputs: NormanResponseInputs, settings: NormanResponseSettings, output: Path
) -> dict:
    """Fit and score the bounded mean-level comparison without raw or test expression access.

    Args:
        inputs (NormanResponseInputs): Explicit existing artifact locations.
        settings (NormanResponseSettings): Validated finite design and scoring settings.
        output (Path): Fresh output directory.

    Returns:
        dict: Conditional validation results, coverage and training-only selection.
    """
    data = load_norman(inputs.prepared)
    training_genes, training = _target_responses(data, "train")
    validation_genes, observed = _target_responses(data, "validation")
    genes = training_genes + validation_genes
    if len(training) < 3 or len(observed) < 2:
        raise ValueError(
            "Training-only selection needs three targets and ranking needs two queries."
        )
    if settings.top_genes > training.shape[1]:
        raise ValueError("Top-gene count exceeds the prepared gene panel.")
    embeddings = load_genept_rows(inputs.genept_pickle, inputs.genept_sha256, genes)
    adjacencies, coverage = load_response_graphs(
        inputs.graph_nodes, inputs.graph_edges, inputs.rewired_edges, genes, len(training)
    )
    files = {"graph_retrieval": inputs.graph_edges} | {
        f"rewire_{i + 1}": path for i, path in enumerate(inputs.rewired_edges)
    }
    coverage["genept"] = {
        "training_available": int(np.isfinite(embeddings[: len(training)]).all(axis=1).sum()),
        "validation_available": int(np.isfinite(embeddings[len(training) :]).all(axis=1).sum()),
    }
    status = start_run(output)
    save_run_metadata(output)
    identities = {
        str(path): compute_file_sha256(path)
        for path in [inputs.graph_nodes, *files.values(), inputs.prepared / "integrity.json"]
    }
    identities[str(inputs.genept_pickle)] = inputs.genept_sha256
    write_json(
        output / "settings.json",
        {
            "settings": settings.model_dump(mode="json"),
            "inputs": inputs.model_dump(mode="json"),
            "source_sha256": identities,
            "test_expression_accessed": False,
        },
    )
    selected, selection_scores = select_training_variants(
        embeddings, training, adjacencies, settings
    )
    write_json(output / "selection.json", {"selected": selected, "loo_rmse": selection_scores})
    candidates = transfer_candidates(
        np.arange(len(training)),
        np.arange(len(training), len(genes)),
        embeddings,
        training,
        adjacencies,
        settings,
    )
    predictions = {method: variants[selected[method]] for method, variants in candidates.items()}
    np.savez_compressed(output / "predictions.npz", observed=observed, **predictions)
    rng = np.random.default_rng(settings.bootstrap_seed)
    draws = rng.integers(0, len(observed), (settings.bootstrap_draws, len(observed)))
    shuffle_rng = np.random.default_rng(settings.shuffle_seed)
    shuffles = np.stack(
        [shuffle_rng.permutation(len(observed)) for _ in range(settings.shuffle_draws)]
    )
    np.save(output / "shuffle_mappings.npy", shuffles)
    records, summaries, per_method = [], {}, {}
    for method, prediction in predictions.items():
        scores = error_metrics(prediction, observed)
        scores.update(top_gene_recovery(prediction, observed, settings.top_genes))
        scores["discrimination"] = average_rank_discrimination(prediction, observed)
        distances = cdist(prediction, observed, "cityblock")
        rank_scores = (len(observed) - rankdata(distances, method="average", axis=1)) / (
            len(observed) - 1
        )
        shuffled = rank_scores[shuffles, np.arange(len(observed))].mean(axis=0)
        scores["specificity"] = scores["discrimination"] - shuffled
        per_method[method] = scores
        summaries[method] = {
            metric: {
                "mean": float(np.nanmean(values)),
                "interval": _interval(values, draws, settings.confidence_level),
            }
            for metric, values in scores.items()
        }
        for index, gene in enumerate(validation_genes):
            records.append(
                {
                    "method": method,
                    "gene": gene,
                    **{metric: float(values[index]) for metric, values in scores.items()},
                }
            )
    contrasts = {}
    for comparator in ("training_mean", "genept_retrieval", "ridge"):
        differences = per_method[comparator]["rmse"] - per_method["graph_retrieval"]["rmse"]
        contrasts[comparator] = {
            "rmse_gain": float(differences.mean()),
            "interval": _interval(differences, draws, settings.confidence_level),
        }
    rewire_rmse = np.mean(
        [per_method[name]["rmse"] for name in files if name != "graph_retrieval"], axis=0
    )
    differences = rewire_rmse - per_method["graph_retrieval"]["rmse"]
    contrasts["mean_rewire_score"] = {
        "rmse_gain": float(differences.mean()),
        "interval": _interval(differences, draws, settings.confidence_level),
    }
    pl.DataFrame(records).write_parquet(output / "per_target_scores.parquet")
    summary = {
        "training_targets": training_genes,
        "validation_targets": validation_genes,
        "output_genes": data.metadata.genes,
        "coverage": coverage,
        "selected": selected,
        "metrics": summaries,
        "graph_rmse_contrasts": contrasts,
        "test_expression_accessed": False,
        "evaluation_scope": "inspected development validation",
        "selection_scope": (
            "Leave-one-training-target-out mean RMSE; validation not used for selection."
        ),
        "retrieval_pools": (
            "Graph retrieval uses training singles; GenePT retrieval uses embedding-available "
            "training singles. Missing query embeddings and empty neighbourhoods use the "
            "mean over all training singles."
        ),
        "selection_ties": "Ascending grids: lower shrinkage, fewer neighbours, then lower penalty.",
        "averaging": (
            "Equal weight per target; cells are averaged within each target before fitting."
        ),
    }
    write_json(output / "summary.json", summary)
    write_json(output / "status.json", status | {"status": "complete"})
    return summary

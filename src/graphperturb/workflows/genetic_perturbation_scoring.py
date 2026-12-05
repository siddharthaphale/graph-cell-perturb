"""Freeze K562 transfer selections and score saved predictions with paired bootstrap contrasts.

``freeze_k562_selection`` checks saved validation predictions against the fitting records,
identifies the strongest nongraph reference and fingerprints every prediction file that
scoring will use. ``score_k562_transfer`` reads test responses only with explicit test access,
scores saved predictions per test perturbation and forms paired bootstrap intervals.
"""

import json
from pathlib import Path
from typing import Annotated, Self

import numpy as np
import polars as pl
from pydantic import Field, PositiveInt, model_validator

from graphperturb.data_loaders.genetic_perturbation import (
    PREDICTION_SPLITS,
    K562PreparedData,
    load_k562_prepared,
    load_responses,
    prepared_file_sha256,
)
from graphperturb.metrics.genetic_perturbation import (
    LOWER_IS_BETTER,
    average_rank_discrimination,
    paired_contrast,
    perturbation_scores,
    summarise_metric,
)
from graphperturb.training.perturbation_transfer import (
    METHODS,
    NONGRAPH_REFERENCES,
    SeedSettings,
    perturbation_rmse,
    stream_integer_seeds,
)
from graphperturb.utils.artifacts import (
    compute_file_sha256,
    save_run_metadata,
    start_run,
    write_json,
)
from graphperturb.utils.validation import StrictModel

ADAPERT = "adapert"


ADAPERT_CHECKPOINTS: tuple[str, ...] = ("seed1", "seed2", "seed3")


CONTRAST_METRICS: tuple[str, ...] = (
    "rmse",
    "discrimination",
    "rmse_target_excluded",
    "discrimination_target_excluded",
    "mae",
    "pearson",
    "top_gene_overlap",
    "top_gene_direction",
    "pearson_delta_ce",
    "mae_ce",
    "discrimination_l1_ce",
)


class K562TransferScoreSettings(StrictModel):
    """Declare scoring and paired-bootstrap settings."""

    seeds: SeedSettings = Field(default_factory=SeedSettings)
    bootstrap_draws: PositiveInt = 10000
    pointwise_level: Annotated[float, Field(gt=0, lt=1)] = 0.95
    primary_contrast_count: PositiveInt = 3
    top_genes: PositiveInt = 50

    @model_validator(mode="after")
    def validate_family(self) -> Self:
        """Require the three declared primary contrasts.

        Returns:
            Self: Scoring settings.
        """
        if self.primary_contrast_count != 3:
            raise ValueError("The comparison declares exactly three primary RMSE contrasts.")
        return self


def load_prediction(path: Path, rows: np.ndarray, n_genes: int) -> np.ndarray:
    """Read one saved prediction and require full aligned finite coverage of its split.

    Args:
        path (Path): Saved archive with ``perturbation_index`` and ``mean_change``.
        rows (np.ndarray): Expected perturbations.parquet rows of the split.
        n_genes (int): Output gene count.

    Returns:
        np.ndarray: Predicted changes in stored split order ``[P_split, G]``.

    Raises:
        ValueError: If any perturbation is missing, duplicated, misaligned or nonfinite.
    """
    with np.load(path, allow_pickle=False) as source:
        index = np.asarray(source["perturbation_index"])
        change = np.asarray(source["mean_change"], dtype=np.float64)
    if not np.array_equal(np.sort(index), rows) or change.shape != (rows.size, n_genes):
        raise ValueError(f"{path} must predict every perturbation of its split exactly once.")
    if not np.isfinite(change).all():
        raise ValueError(f"{path} contains nonfinite predictions.")
    return change[np.argsort(index)]


def _selected_units(records: dict[str, dict], adapert: list[str]) -> dict[str, list[str]]:
    """List the scored prediction units of every method.

    Args:
        records (dict[str, dict]): Fitting records by method.
        adapert (list[str]): Available AdaPert checkpoint directories.

    Returns:
        dict[str, list[str]]: ``method/variant`` units by method.
    """
    units = {
        method: [f"{method}/{name}" for name in records[method]["selected"]] for method in METHODS
    }
    if adapert:
        units[ADAPERT] = [f"{ADAPERT}/{name}" for name in adapert]
    return units


def freeze_k562_selection(
    prepared_dir: Path, fit_dir: Path, *, allow_missing_adapert: bool = False
) -> dict:
    """Verify saved validation selections and fingerprint every prediction scoring will use.

    Args:
        prepared_dir (Path): Prepared K562 directory.
        fit_dir (Path): Fit directory holding method records and predictions.
        allow_missing_adapert (bool): Freeze without AdaPert, marking its contrast incomplete.

    Returns:
        dict: Frozen selection record, also written to ``fit_dir/selection.json``.
    """
    destination = fit_dir / "selection.json"
    if destination.exists():
        raise FileExistsError(f"The selection is already frozen: {destination}")
    data = load_k562_prepared(prepared_dir)
    val = load_responses(data, "val")
    records = {}
    for method in METHODS:
        path = fit_dir / "methods" / f"{method}.json"
        if not path.exists():
            raise FileNotFoundError(f"Fit {method} before freezing: {path} is missing.")
        records[method] = json.loads(path.read_text())
    rows = {split: data.split_rows(split) for split in PREDICTION_SPLITS}
    n_genes = len(data.genes)
    for method, record in records.items():
        for name, variant in record["variants"].items():
            change = load_prediction(
                fit_dir / "predictions" / method / name / "val.npz", rows["val"], n_genes
            )
            score = float(perturbation_rmse(change, val.perturbation_mean_change).mean())
            if not np.isclose(score, variant["val_rmse"], rtol=1e-9, atol=1e-12):
                raise ValueError(
                    f"Saved {method}/{name} validation predictions differ from the record."
                )
    adapert_dir = fit_dir / "predictions" / ADAPERT
    adapert = [name for name in ADAPERT_CHECKPOINTS if (adapert_dir / name / "test.npz").exists()]
    if len(adapert) != len(ADAPERT_CHECKPOINTS) and not allow_missing_adapert:
        raise FileNotFoundError(f"Supply AdaPert predictions under {adapert_dir}/seed1..seed3.")
    references = {method: records[method]["val_rmse"] for method in NONGRAPH_REFERENCES}
    strongest = min(NONGRAPH_REFERENCES, key=lambda method: references[method])
    units = _selected_units(records, adapert)
    files, diagnostics = {}, {}
    for method, names in units.items():
        for unit in names:
            for split in PREDICTION_SPLITS:
                path = fit_dir / "predictions" / unit / f"{split}.npz"
                if not path.exists():
                    if method == ADAPERT and split == "val":
                        continue
                    raise FileNotFoundError(path)
                change = load_prediction(path, rows[split], n_genes)
                files[f"{unit}/{split}.npz"] = compute_file_sha256(path)
                if split == "val":
                    diagnostics[unit] = {
                        "val_rmse": float(
                            perturbation_rmse(change, val.perturbation_mean_change).mean()
                        ),
                        "val_discrimination": float(
                            average_rank_discrimination(change, val.perturbation_mean_change).mean()
                        ),
                        "candidates": int(rows["val"].size),
                    }
    mlp_limit = records["mlp"]["fitting_limit"]
    identity = prepared_file_sha256(prepared_dir, ("train", "val"))
    fitted = json.loads((fit_dir / "settings.json").read_text())["prepared_sha256"]
    if identity != fitted:
        raise ValueError("The prepared files changed after fitting.")
    selection = {
        "prepared": str(prepared_dir),
        "prepared_sha256": identity,
        "units": units,
        "validation_rmse": {method: records[method]["val_rmse"] for method in METHODS},
        "nongraph_reference_val_rmse": references,
        "strongest_nongraph_reference": strongest,
        "strongest_nongraph_rule": (
            "minimum validation RMSE; exact ties follow training_mean, ridge, mlp, genept_retrieval"
        ),
        "retrieval_coverage": {
            "genept_retrieval": records["genept_retrieval"]["coverage"],
            "graph_retrieval": records["graph_retrieval"]["coverage"],
            "rewired_retrieval": {
                label: rewire.get("coverage")
                for label, rewire in records["rewired_retrieval"]["rewires"].items()
            },
        },
        "rewiring": {
            label: {key: value for key, value in rewire.items() if key != "coverage"}
            for label, rewire in records["rewired_retrieval"]["rewires"].items()
        },
        "original_graph": records["graph_retrieval"]["graph"],
        "mlp_selected_configuration": records["mlp"]["selected_configuration"],
        "mlp_fitting_limited": mlp_limit["fitting_limited"],
        "mlp_fitting_limit": mlp_limit,
        "valid_rewires": records["rewired_retrieval"]["valid_rewires"],
        "adapert_checkpoints": adapert,
        "adapert_complete": len(adapert) == len(ADAPERT_CHECKPOINTS),
        "validation_diagnostics": diagnostics,
        "prediction_sha256": files,
    }
    with destination.open("x") as stream:
        stream.write("")
    write_json(destination, selection)
    return {
        key: selection[key]
        for key in (
            "strongest_nongraph_reference",
            "mlp_fitting_limited",
            "valid_rewires",
            "adapert_complete",
        )
    }


def bootstrap_indices(count: int, settings: K562TransferScoreSettings) -> tuple[np.ndarray, int]:
    """Draw shared whole-perturbation bootstrap resamples.

    Args:
        count (int): Number of test perturbations.
        settings (K562TransferScoreSettings): Scoring settings.

    Returns:
        tuple[np.ndarray, int]: Index draws ``[B, count]`` and the resolved integer seed.
    """
    seeds = settings.seeds
    (seed,) = stream_integer_seeds(seeds.master_seed, seeds.bootstrap_stream, 1, 1)[0]
    rng = np.random.default_rng(seed)
    return rng.integers(0, count, size=(settings.bootstrap_draws, count)), seed


def _target_disagreements(data: K562PreparedData, rows: np.ndarray) -> int:
    """Count queries whose index-based and name-based target identification disagree.

    Args:
        data (K562PreparedData): Prepared inputs.
        rows (np.ndarray): perturbations.parquet rows of the split.

    Returns:
        int: Queries whose ``target_panel_index`` does not name a panel gene equal to the
            perturbation gene, or that are marked outside the panel while the name is present.
    """
    names = set(data.genes)
    targets = data.perturbations["target_panel_index"].to_numpy()
    genes = data.perturbations["gene"].to_list()
    count = 0
    for row in rows.tolist():
        index, gene = int(targets[row]), genes[row]
        count += (index >= 0) != (gene in names) or (index >= 0 and data.genes[index] != gene)
    return count


def _markdown_report(summary: dict) -> str:
    """Render a compact Markdown table of method scores and primary contrasts.

    Args:
        summary (dict): Scoring summary.

    Returns:
        str: Markdown text.
    """

    def cell(entry: dict) -> str:
        """Format a mean with its interval.

        Args:
            entry (dict): Metric summary.

        Returns:
            str: Formatted cell.
        """
        low, high = entry["interval"]
        return f"{entry['mean']:.4f} [{low:.4f}, {high:.4f}]"

    metrics = (
        "rmse",
        "discrimination",
        "rmse_target_excluded",
        "discrimination_target_excluded",
        "mae",
        "pearson",
        "discrimination_l1_ce",
    )
    lines = [
        "| Method | " + " | ".join(metrics) + " |",
        "| --- | " + " | ".join("---" for _ in metrics) + " |",
    ]
    for method, entry in summary["methods"].items():
        lines.append(
            f"| {method} | " + " | ".join(cell(entry[metric]) for metric in metrics) + " |"
        )
    lines += [
        "",
        "| Primary RMSE contrast | Effect | 95% | Bonferroni |",
        "| --- | --- | --- | --- |",
    ]
    for name, contrast in summary["primary_contrasts"].items():
        label = name if contrast["complete"] else f"{name} (incomplete)"
        if "metrics" not in contrast:
            lines.append(f"| {label} | missing | | |")
            continue
        rmse = contrast["metrics"]["rmse"]
        intervals = [f"[{a:.4f}, {b:.4f}]" for a, b in rmse["intervals"].values()]
        lines.append(f"| {label} | {rmse['effect']:.4f} | {intervals[0]} | {intervals[1]} |")
    lines += ["", "| Unit | rmse | discrimination |", "| --- | --- | --- |"]
    for unit, entry in summary["units"].items():
        lines.append(f"| {unit} | {cell(entry['rmse'])} | {cell(entry['discrimination'])} |")
    return "\n".join(lines) + "\n"


def score_k562_transfer(
    prepared_dir: Path,
    fit_dir: Path,
    output_dir: Path,
    settings: K562TransferScoreSettings,
    *,
    test_access: bool,
) -> dict:
    """Score frozen saved predictions on test responses with paired bootstrap contrasts.

    Args:
        prepared_dir (Path): Prepared K562 directory.
        fit_dir (Path): Fit directory with ``selection.json`` and predictions.
        output_dir (Path): New scoring directory.
        settings (K562TransferScoreSettings): Scoring settings.
        test_access (bool): Explicit declaration that test responses may be read.

    Returns:
        dict: Compact summary of method RMSE and the primary contrasts.

    Raises:
        PermissionError: Without ``test_access``.
        ValueError: If a frozen prediction file changed after the freeze.
    """
    if not test_access:
        raise PermissionError("Scoring reads test responses only with explicit test access.")
    selection = json.loads((fit_dir / "selection.json").read_text())
    for name, digest in selection["prediction_sha256"].items():
        if compute_file_sha256(fit_dir / "predictions" / name) != digest:
            raise ValueError(f"Prediction {name} changed after the freeze.")
    if prepared_file_sha256(prepared_dir, ("train", "val")) != selection["prepared_sha256"]:
        raise ValueError("The prepared files changed after the freeze.")
    start_run(output_dir)
    save_run_metadata(output_dir)
    data = load_k562_prepared(prepared_dir)
    test = load_responses(data, "test", test_access=True)
    rows, n_genes = data.split_rows("test"), len(data.genes)
    observed = test.perturbation_mean_change
    test_genes = [str(gene) for gene in data.perturbations["gene"].to_numpy()[rows]]
    unit_scores, method_scores, tables = {}, {}, []
    for method, units in selection["units"].items():
        per_unit = []
        for unit in units:
            prediction = load_prediction(fit_dir / "predictions" / unit / "test.npz", rows, n_genes)
            scores = perturbation_scores(prediction, observed, data, rows, settings.top_genes)
            unit_scores[unit] = scores
            per_unit.append(scores)
            tables.append(
                pl.DataFrame(
                    {
                        "level": "unit",
                        "method": method,
                        "unit": unit,
                        "perturbation_index": rows,
                        "gene": test_genes,
                        **scores,
                    }
                )
            )
        method_scores[method] = {
            metric: np.mean([s[metric] for s in per_unit], axis=0) for metric in LOWER_IS_BETTER
        }
        tables.append(
            pl.DataFrame(
                {
                    "level": "method",
                    "method": method,
                    "unit": method,
                    "perturbation_index": rows,
                    "gene": test_genes,
                    **method_scores[method],
                }
            )
        )
    table = pl.concat(tables)
    table.write_parquet(output_dir / "per_perturbation_scores.parquet")
    table.write_csv(output_dir / "per_perturbation_scores.csv")
    draws, seed = bootstrap_indices(rows.size, settings)
    level = settings.pointwise_level
    adjusted = 1 - (1 - level) / settings.primary_contrast_count
    strongest = selection["strongest_nongraph_reference"]
    method_scores["strongest_nongraph_reference"] = method_scores[strongest]
    pairs = {
        "adapert_vs_strongest_nongraph": (ADAPERT, "strongest_nongraph_reference"),
        "graph_vs_rewired_mean": ("graph_retrieval", "rewired_retrieval"),
        "graph_vs_genept_retrieval": ("graph_retrieval", "genept_retrieval"),
    }
    contrasts = {}
    for name, (first, second) in pairs.items():
        if first not in method_scores or second not in method_scores:
            contrasts[name] = {"first": first, "second": second, "complete": False}
            continue
        contrasts[name] = {
            "first": first,
            "second": second,
            "complete": not (
                (first == ADAPERT and not selection["adapert_complete"])
                or (
                    "rewired_retrieval" in (first, second)
                    and selection["valid_rewires"] < len(selection["rewiring"])
                )
            ),
            "metrics": {
                metric: paired_contrast(
                    method_scores[first][metric],
                    method_scores[second][metric],
                    metric,
                    draws,
                    {"pointwise": level, "bonferroni": adjusted}
                    if metric == "rmse"
                    else {"pointwise": level},
                )
                for metric in CONTRAST_METRICS
            },
        }
    summary = {
        "test_perturbations": int(rows.size),
        "targets_outside_panel": int(
            np.sum(data.perturbations["target_panel_index"].to_numpy()[rows] < 0)
        ),
        "target_name_index_disagreements": _target_disagreements(data, rows),
        "strongest_nongraph_reference": strongest,
        "mlp_fitting_limited": selection["mlp_fitting_limited"],
        "retrieval_coverage": selection["retrieval_coverage"],
        "rewiring": selection["rewiring"],
        "bootstrap": {
            "draws": settings.bootstrap_draws,
            "seed": seed,
            "pointwise_level": level,
            "bonferroni_level": adjusted,
        },
        "methods": {
            method: {
                metric: summarise_metric(values[metric], draws, level) for metric in LOWER_IS_BETTER
            }
            for method, values in method_scores.items()
        },
        "units": {
            unit: {
                metric: summarise_metric(values[metric], draws, level) for metric in LOWER_IS_BETTER
            }
            for unit, values in unit_scores.items()
        },
        "primary_contrasts": contrasts,
        "settings": settings.model_dump(mode="json"),
        "selection_sha256": compute_file_sha256(fit_dir / "selection.json"),
        "responses_test_sha256": compute_file_sha256(prepared_dir / "responses_test.npz"),
    }
    write_json(output_dir / "summary.json", summary)
    (output_dir / "summary.md").write_text(_markdown_report(summary))
    write_json(output_dir / "status.json", {"status": "complete"})
    return {
        "rmse": {method: entry["rmse"]["mean"] for method, entry in summary["methods"].items()},
        "primary_contrasts": {
            name: (value["metrics"]["rmse"]["effect"] if "metrics" in value else None)
            for name, value in contrasts.items()
        },
    }

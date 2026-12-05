"""Audit the released AdaPert predictors in an isolated upstream interpreter.

The four diagnostic calculations retain the archived replay formulas. The
release-inference and release-score operations delegate to the pinned upstream
scripts; differential-expression metrics are never reimplemented here.
"""

import argparse
import hashlib
import inspect
import itertools
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import anndata
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr
import yaml


def read_audit_settings(config: Path) -> dict:
    """Read editable tolerance and frozen identities without importing graphperturb.

    This script runs in the pinned upstream environment, where the research package
    and its Pydantic dependency need not be installed.
    """
    values = yaml.safe_load(config.read_text())
    if not isinstance(values, dict) or set(values) - {"inference_tolerance"}:
        raise ValueError("The audit configuration must contain only inference_tolerance.")
    tolerance = values.get("inference_tolerance", 0.0001)
    if type(tolerance) not in (int, float) or tolerance != 0.0001:
        raise ValueError("The release inference tolerance must remain 0.0001.")
    directory = Path(__file__).resolve().parents[1] / "data"
    settings = json.loads((directory / "adapert_evaluation_sources.json").read_text())
    source = json.loads((directory / "genetic_perturbation_sources.json").read_text())
    return {**settings, "inference_tolerance": tolerance, "checkpoints": source["k562"]["checkpoint_sha256"]}


def file_digest(path: Path) -> str:
    """Hash one explicit input or implementation file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_inputs(parser: argparse.ArgumentParser, argv: list[str]) -> argparse.Namespace:
    """Require a fresh diagnostic output without overwriting historical evidence."""
    arguments = parser.parse_args(argv)
    arguments.output = arguments.output.expanduser().resolve()
    if arguments.output.exists() or arguments.output.with_suffix(".provenance.json").exists():
        raise FileExistsError(arguments.output)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    return arguments

def pseudobulk(adata, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Average cells within each label.

    Args:
        adata: AnnData with labels in ``obs[column]``.
        column (str): Label column.

    Returns:
        tuple[np.ndarray, np.ndarray]: Sorted labels and float64 means [labels, genes].
    """
    labels = adata.obs[column].astype(str).to_numpy()
    keys, codes = np.unique(labels, return_inverse=True)
    indicator = sp.csr_matrix(
        (np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(keys), len(codes))
    )
    matrix = adata.X if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
    sums = np.asarray((indicator @ matrix.astype(np.float64)).todense())
    return keys, sums / np.bincount(codes)[:, None]


def pseudobulk_main(argv: list[str]) -> None:
    """Score one checkpoint's release predictions.

    Returns:
        None: Write per-perturbation and mean values as JSON.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parse_inputs(parser, argv)
    pred = anndata.read_h5ad(arguments.pred)
    real = anndata.read_h5ad(arguments.real)
    keep = set(pred.obs["pert_name"].astype(str)) | {"non-targeting"}
    real = real[real.obs["gene_name"].astype(str).isin(keep)]
    if list(pred.var_names) != list(real.var_names):
        raise ValueError("Gene order differs.")
    pred_keys, pred_means = pseudobulk(pred, "pert_name")
    real_keys, real_means = pseudobulk(real, "gene_name")
    if not np.array_equal(pred_keys, real_keys):
        raise ValueError("Perturbation sets differ.")
    control = np.flatnonzero(real_keys == "non-targeting")[0]
    perts = np.array([i for i in range(len(real_keys)) if i != control])
    names = real_keys[perts]
    pred_delta = pred_means[perts] - pred_means[control]
    real_delta = real_means[perts] - real_means[control]
    genes = np.asarray(real.var_names.astype(str))
    distances = np.abs(pred_delta[:, None, :] - real_delta[None, :, :]).sum(-1)
    own = np.diag(distances)
    rank = 1 + (distances < own[:, None]).sum(1)
    pds = 1 - (rank - 1) / len(perts)
    pearson = np.array([pearsonr(p, r)[0] for p, r in zip(pred_delta, real_delta, strict=True)])
    mae = np.abs(pred_means[perts] - real_means[perts]).mean(1)
    abs_pred, abs_real = np.abs(pred_delta), np.abs(real_delta)
    discrimination = []
    for i, name in enumerate(names):
        include = np.flatnonzero(genes != name)
        d = np.abs(abs_real[:, include] - abs_pred[i, include]).sum(1)
        position = np.flatnonzero(np.argsort(d) == i)[0]
        discrimination.append(1 - position / len(perts))
    record = {
        "perturbations": int(len(perts)),
        "table_1_pds": float(pds.mean()),
        "check_pearson_delta": float(np.nanmean(pearson)),
        "check_mae": float(mae.mean()),
        "check_discrimination_score_l1": float(np.mean(discrimination)),
        "per_perturbation": {
            str(n): {"pds": float(a), "pearson_delta": float(b), "mae": float(c), "disc_l1": float(d)}
            for n, a, b, c, d in zip(names, pds, pearson, mae, discrimination, strict=True)
        },
    }
    arguments.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "per_perturbation"}))


def group_means(matrix, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average rows within labels.

    Args:
        matrix: Sparse or dense cell-by-gene matrix.
        labels (np.ndarray): Label per row.

    Returns:
        tuple[np.ndarray, np.ndarray]: Sorted labels and float64 means.
    """
    keys, codes = np.unique(labels, return_inverse=True)
    indicator = sp.csr_matrix(
        (np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(keys), len(codes))
    )
    matrix = matrix if sp.issparse(matrix) else sp.csr_matrix(matrix)
    return keys, np.asarray((indicator @ matrix.astype(np.float64)).todense()) / np.bincount(
        codes
    )[:, None]


def references(adata, pert_col: str, batch_col: str) -> dict:
    """Compute pseudobulk means and both control references for every perturbation.

    Args:
        adata: Cells with perturbation and batch labels; controls are ``non-targeting``.
        pert_col (str): Perturbation column.
        batch_col (str): Batch column.

    Returns:
        dict: Perturbation names, means and overall/batch-matched control references.
    """
    perts = adata.obs[pert_col].astype(str).to_numpy()
    batches = adata.obs[batch_col].astype(str).to_numpy()
    control = perts == "non-targeting"
    batch_keys, batch_means = group_means(adata.X[np.flatnonzero(control)], batches[control])
    batch_index = {b: i for i, b in enumerate(batch_keys)}
    overall = np.asarray(adata.X[np.flatnonzero(control)].astype(np.float64).mean(0)).ravel()
    names, means = group_means(adata.X[np.flatnonzero(~control)], perts[~control])
    matched_cells = batch_means[[batch_index[b] for b in batches[~control]]]
    _, matched = group_means(matched_cells, perts[~control])
    return {"names": names, "means": means, "overall": overall, "matched": matched}


def discrimination(pred: np.ndarray, real: np.ndarray, exclude: list, strict: bool) -> np.ndarray:
    """Score each perturbation's rank among all observed effects.

    Args:
        pred (np.ndarray): Predicted effects [P, G].
        real (np.ndarray): Observed effects [P, G].
        exclude (list): Gene indices to drop for each perturbation (may be empty).
        strict (bool): Use the strict-count rank instead of the argsort position.

    Returns:
        np.ndarray: Scores ``1 - rank/P`` with 0-based rank.
    """
    scores = np.empty(len(pred))
    for i in range(len(pred)):
        keep = np.setdiff1d(np.arange(pred.shape[1]), exclude[i])
        d = cdist(pred[i : i + 1, keep], real[:, keep], metric="cityblock").ravel()
        rank = (d < d[i]).sum() if strict else np.flatnonzero(np.argsort(d) == i)[0]
        scores[i] = 1 - rank / len(pred)
    return scores


def conventions_main(argv: list[str]) -> None:
    """Compute all declared convention variants for one checkpoint.

    Returns:
        None: Write the variant table as JSON.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parse_inputs(parser, argv)
    pred = anndata.read_h5ad(arguments.pred)
    real = anndata.read_h5ad(arguments.real)
    keep = set(pred.obs["pert_name"].astype(str)) | {"non-targeting"}
    real = real[real.obs["gene_name"].astype(str).isin(keep)].copy()
    p = references(pred, "pert_name", "gem_group")
    r = references(real, "gene_name", "batch")
    if not np.array_equal(p["names"], r["names"]):
        raise ValueError("Perturbation sets differ.")
    genes = np.asarray(real.var_names.astype(str))
    targets = [np.flatnonzero(genes == name) for name in r["names"]]
    none = [np.zeros(0, dtype=int)] * len(targets)
    record = {"perturbations": int(len(r["names"])), "variants": {}}
    for control in ("overall", "matched"):
        dp, dr = p["means"] - p[control], r["means"] - r[control]
        pearson = [pearsonr(a, b)[0] for a, b in zip(dp, dr, strict=True)]
        record["variants"][f"pearson_delta|control={control}"] = float(np.mean(pearson))
        for form, target, strict in itertools.product(
            ("absolute", "signed"), ("excluded", "included"), (False, True)
        ):
            a, b = (np.abs(dp), np.abs(dr)) if form == "absolute" else (dp, dr)
            score = discrimination(a, b, targets if target == "excluded" else none, strict)
            key = f"discrimination_l1|control={control}|effect={form}|target={target}|rank={'strict' if strict else 'argsort'}"
            record["variants"][key] = float(score.mean())
    record["mae"] = float(np.abs(p["means"] - r["means"]).mean())
    arguments.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


def cell_check_main(argv: list[str]) -> None:
    """Check every predicted test cell against its group's replay prediction.

    Returns:
        None: Print and save the maximum absolute difference per checkpoint.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--cell-predictions", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parse_inputs(parser, argv)
    perturbations = pd.read_parquet(arguments.prepared / "perturbations.parquet")
    groups = pd.read_parquet(arguments.prepared / "groups.parquet")
    test = groups[groups["split"] == "test"].reset_index(drop=True)
    test["gene"] = perturbations["gene"].to_numpy()[test["perturbation_index"]]
    grouped = np.load(arguments.replay / "test_group_expression.npy").astype(np.float64)
    position = {(g, b): i for i, (g, b) in enumerate(zip(test["gene"], test["batch"], strict=True))}
    cells = anndata.read_h5ad(arguments.cell_predictions)
    perturbed = cells.obs["pert_name"].astype(str).to_numpy() != "non-targeting"
    matrix = cells.X[np.flatnonzero(perturbed)]
    matrix = matrix.toarray() if sp.issparse(matrix) else np.asarray(matrix)
    keys = zip(
        cells.obs["pert_name"].astype(str).to_numpy()[perturbed],
        cells.obs["gem_group"].astype(str).to_numpy()[perturbed],
        strict=True,
    )
    rows = np.array([position[key] for key in keys])
    counts = np.bincount(rows, minlength=len(test))
    record = {
        "cells": int(perturbed.sum()),
        "controls_written": int((~perturbed).sum()),
        "group_counts_match": bool(np.array_equal(counts, test["n_cells"].to_numpy())),
        "max_abs_difference": float(np.max(np.abs(matrix - grouped[rows]))),
        "tolerance": arguments.tolerance,
    }
    record["passed"] = record["group_counts_match"] and record["max_abs_difference"] <= arguments.tolerance
    arguments.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))


def pseudobulk_anndata(names: list, rows: np.ndarray, control: np.ndarray, genes: list):
    """Build one AnnData row per perturbation plus one control row.

    Args:
        names (list): Perturbation gene names.
        rows (np.ndarray): Pseudobulk expression [P, G].
        control (np.ndarray): Mean control expression [G].
        genes (list): Output variable names.

    Returns:
        ad.AnnData: Rows labelled by ``target`` with control ``non-targeting``.
    """
    matrix = np.vstack([rows, control[None]]).astype(np.float64)
    obs = pd.DataFrame({"target": list(names) + ["non-targeting"]})
    obs.index = obs.index.astype(str)
    return ad.AnnData(X=matrix, obs=obs, var=pd.DataFrame(index=genes))


def version_check_main(argv: list[str]) -> None:
    """Score each saved predictor and write the per-version record.

    Returns:
        None: Write JSON to the output path.
    """
    from cell_eval import metrics as m
    from cell_eval._types import PerturbationAnndataPair

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parse_inputs(parser, argv)
    prepared = arguments.root / "prepared"
    perts = pd.read_parquet(prepared / "perturbations.parquet")
    genes = json.loads((prepared / "genes.json").read_text())
    controls = np.load(prepared / "perturbation_controls.npy")
    overall = np.load(prepared / "overall_control_mean.npy")
    test = np.load(prepared / "responses_test.npz")
    index = test["perturbation_index"]
    names = perts["gene"].to_numpy()[index]
    real = pseudobulk_anndata(names, controls[index] + test["perturbation_mean_change"], overall, genes)
    signature = inspect.signature(PerturbationAnndataPair)
    record = {"cell_eval_version": version("cell-eval"), "pair_signature": str(signature), "units": {}}
    for path in sorted((arguments.root / "pred").glob("*.npz")):
        saved = np.load(path)
        if not np.array_equal(saved["perturbation_index"], index):
            raise ValueError(f"{path.name} rows differ from test order.")
        pred = pseudobulk_anndata(names, controls[index] + saved["mean_change"], overall, genes)
        pair = PerturbationAnndataPair(real=real, pred=pred, pert_col="target", control_pert="non-targeting")
        values = {
            "pearson_delta": float(np.mean(list(m.pearson_delta(pair).values()))),
            "mae": float(np.mean(list(m.mae(pair).values()))),
            "mae_delta": float(np.mean(list(m.mae_delta(pair).values()))),
            "discrimination_score_l1": float(
                np.mean(list(m.discrimination_score(pair, metric="l1").values()))
            ),
        }
        record["units"][path.stem] = values
        print(path.stem, values, flush=True)
    seeds = [record["units"][f"adapert_seed{s}"] for s in (1, 2, 3)]
    record["units"]["adapert_mean"] = {k: float(np.mean([u[k] for u in seeds])) for k in seeds[0]}
    arguments.output.write_text(json.dumps(record, indent=2) + "\n")


def release_main(operation: str, argv: list[str], settings: dict) -> None:
    """Delegate to the unchanged, revision-pinned upstream inference or DE scorer."""
    parser = argparse.ArgumentParser(description="Run a pinned upstream script unchanged")
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh audit record, not upstream output")
    parser.add_argument("script_arguments", nargs=argparse.REMAINDER)
    arguments = parse_inputs(parser, argv)
    upstream = arguments.upstream.expanduser().resolve()
    revision = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if revision != settings["upstream_revision"]:
        raise ValueError("The upstream checkout differs from the recorded AdaPert release.")
    status = subprocess.run(
        ["git", "-C", str(upstream), "status", "--porcelain", "--untracked-files=no"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if status:
        raise ValueError("The upstream checkout has modified tracked files.")
    if operation == "release-score" and version("cell-eval") != settings["release_cell_eval_version"]:
        raise ValueError("Release DE scoring requires the recorded cell-eval version.")
    script = upstream / settings["upstream_scripts"][operation]
    if not script.is_file() or not script.resolve().is_relative_to(upstream):
        raise ValueError("The configured upstream script is unavailable.")
    forwarded = arguments.script_arguments
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    if not forwarded:
        parser.error("Supply the original upstream script's explicit arguments after --.")
    command = [sys.executable, str(script), *forwarded]
    subprocess.run(command, cwd=upstream, check=True)
    arguments.output.write_text(json.dumps({
        "operation": operation,
        "upstream_revision": revision,
        "upstream_script_sha256": file_digest(script),
        "interpreter": sys.executable,
        "arguments": forwarded,
        "differential_expression_evaluator": "unchanged upstream run_cell_eval.py",
    }, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    """Run one archived diagnostic in the explicitly selected external environment."""
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("operation", choices=(
        "pseudobulk", "conventions", "cell-check", "version-check", "release-inference", "release-score"
    ))
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config/adapert_evaluation_audit.yaml")
    selected, remaining = parser.parse_known_args(argv)
    config = selected.config.expanduser().resolve()
    settings = read_audit_settings(config)
    if selected.operation == "version-check" and version("cell-eval") not in settings["evaluator_versions"]:
        raise ValueError("This audit includes only the three recorded evaluator versions.")
    if selected.operation == "cell-check":
        tolerance_parser = argparse.ArgumentParser(add_help=False)
        tolerance_parser.add_argument("--tolerance", type=float)
        tolerance, _ = tolerance_parser.parse_known_args(remaining)
        if tolerance.tolerance is None:
            remaining.extend(["--tolerance", str(settings["inference_tolerance"])])
        elif tolerance.tolerance != settings["inference_tolerance"]:
            raise ValueError("The historical inference tolerance must remain unchanged.")
    if selected.operation.startswith("release-"):
        release_main(selected.operation, remaining, settings)
    else:
        {"pseudobulk": pseudobulk_main, "conventions": conventions_main,
         "cell-check": cell_check_main, "version-check": version_check_main}[selected.operation](remaining)
    output_parser = argparse.ArgumentParser(add_help=False)
    output_parser.add_argument("--output", type=Path, required=True)
    resolved, _ = output_parser.parse_known_args(remaining)
    output = resolved.output.expanduser().resolve()
    output.with_suffix(".provenance.json").write_text(json.dumps({
        "operation": selected.operation,
        "configuration_sha256": file_digest(config),
        "resolved_settings": settings,
        "implementation_sha256": file_digest(Path(__file__)),
        "result_sha256": file_digest(output),
        "interpreter": sys.executable,
        "arguments": remaining,
        "scope": settings["scope"],
        "table_1_equation_diagnostic_is_historical": selected.operation == "pseudobulk",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

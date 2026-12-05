"""Diagnose the fixed negative mechanism using only a longer fitting budget."""

from copy import deepcopy
import csv
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

from graphperturb.training.synthetic_fixed_network import fit_one, forward, make_graph, model_for, optimization_indices, row_rmse, tensors
from graphperturb.utils.paths import PROJECT_ROOT
from graphperturb.workflows.synthetic_fixed_network import NEGATIVE_CRITERION


def digest(path: Path) -> str:
    """Hash an input or result without decoding outcome values.

    Args:
        path (Path): Existing artifact.

    Returns:
        str: SHA256 content identity.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    """Atomically retain finite JSON evidence in the separate diagnostic directory.

    Args:
        path (Path): Destination artifact.
        value (dict): Serializable record.

    Returns:
        None: Writes the named artifact.
    """
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_arrays(path: Path) -> dict:
    """Load one explicitly authorized saved synthetic partition.

    Args:
        path (Path): Saved NPZ with aligned synthetic inputs and outcomes.

    Returns:
        dict: Original numerical arrays without refitting transformations.
    """
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name].copy() for name in saved.files}


def prepare(output: Path, source: Path) -> dict:
    """Freeze the single budget extension before any new optimizer update.

    Returns:
        dict: Complete original settings with only steps increased to 6000.
    """
    if output.exists():
        raise FileExistsError("Prepare the longer-budget diagnosis in a fresh directory.")
    original = json.loads((source / "contract.json").read_text())
    if original["steps"] != 1500 or original["validation_every"] != 50:
        raise ValueError("The budget extension requires a 1500-step source with 50-step validation checks.")
    selection = json.loads((source / "common_validation_freeze.json").read_text())
    if selection["selected_learning_rates"] != {"graph": 0.001, "dense": 0.001}:
        raise ValueError("Original selected learning rate differs from the authorized diagnosis")
    settings = deepcopy(original)
    settings["steps"] = 6000
    sources = json.loads((source / "source_identity.json").read_text())
    for name, expected in sources.items():
        if digest(Path(name)) != expected:
            raise ValueError("Original execution source changed")
    sources[str(Path(__file__).resolve())] = digest(Path(__file__))
    sources[str(PROJECT_ROOT / "src/graphperturb/graphs/expression_biology.py")] = digest(
        PROJECT_ROOT / "src/graphperturb/graphs/expression_biology.py"
    )
    sources[str(PROJECT_ROOT / "uv.lock")] = digest(PROJECT_ROOT / "uv.lock")
    input_files = [
        "contract.json",
        "common_validation_freeze.json",
        "graph.json",
        "negative_fitting.npz",
        "negative_validation.npz",
        "negative_held_inputs.npz",
        "held_input_scores.csv",
        "summary.json",
    ]
    originals = {}
    indices = optimization_indices(original)
    fit_count = len(indices) * (len(original["graph_arms"]) + 1)
    for index in indices:
        for arm in [*original["graph_arms"], "dense"]:
            directory = source / "fits/negative" / f"seed_{index}" / "lr_0.001" / arm
            for name in ("trajectory.csv", "summary.json"):
                originals[str((directory / name).relative_to(source))] = digest(directory / name)
    record = {
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "status": "prespecified development diagnosis; held-input outcomes previously inspected",
        "hypothesis": (
            "Longer fitting may resolve residual optimization error; distinguish it "
            "from a persistent fitting-to-validation gap"
        ),
        "only_recipe_change": {"steps": {"original": 1500, "diagnostic": 6000}},
        "mechanism": "negative",
        "learning_rate": 0.001,
        "fits": fit_count,
        "arms": [*original["graph_arms"], "dense"],
        "seed_indices": indices,
        "settings": settings,
        "sources": sources,
        "inputs": {name: digest(source / name) for name in input_files},
        "original_trajectories": originals,
        "prefix_reproduction": {
            "steps": 1500,
            "absolute_tolerance": 1e-8,
            "relative_tolerance": 1e-7,
            "failure_action": "Stop before fitting other candidates or scoring",
        },
        "selection": (
            "Original validation mean row RMSE; same 50-step cadence; "
            "no new hyperparameter selection"
        ),
        "evaluation": (
            f"Freeze all {fit_count} validation-selected checkpoints before loading "
            "the already-inspected negative held-input array"
        ),
        "criterion": NEGATIVE_CRITERION,
        "recent_trajectory_window": [4500, 6000],
        "resources": {
            "device": "cpu",
            "torch_threads": 1,
            "machine": platform.machine(),
            "python": sys.version,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
        "interpretation": (
            "Development convergence diagnosis, not fresh confirmation; "
            "failed absolute-accuracy criteria remain failures"
        ),
    }
    output.mkdir(parents=True)
    write_json(output / "contract.json", record)
    return record


def verify_contract(output: Path, source: Path) -> dict:
    """Reject changes to the frozen recipe, sources or original evidence.

    Returns:
        dict: Frozen contract after all byte identities pass.
    """
    record = json.loads((output / "contract.json").read_text())
    for name, expected in record["sources"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    for name, expected in {**record["inputs"], **record["original_trajectories"]}.items():
        if digest(source / name) != expected:
            raise ValueError(f"Frozen source artifact changed: {name}")
    return record


def read_trace(path: Path) -> list[dict]:
    """Read saved full-fitting and validation observations.

    Args:
        path (Path): CSV trajectory from the unchanged fitter.

    Returns:
        list[dict]: Numerical observations in step order.
    """
    with path.open() as stream:
        return [
            {
                "step": int(row["step"]),
                "fitting_rmse": float(row["fitting_rmse"]),
                "validation_rmse": float(row["validation_rmse"]),
            }
            for row in csv.DictReader(stream)
        ]


def check_prefix(directory: Path, original: Path, record: dict) -> dict:
    """Require the longer fit to replay the original first 1500 steps.

    Args:
        directory (Path): Longer-fit output.
        original (Path): Matching original arm/seed output.
        record (dict): Frozen numerical tolerance and source contract.

    Returns:
        dict: Maximum absolute trajectory discrepancy for each saved metric.
    """
    reference = read_trace(original / "trajectory.csv")
    compared = read_trace(directory / "trajectory.csv")[: len(reference)]
    if [row["step"] for row in compared] != [row["step"] for row in reference]:
        raise ValueError("The original observation cadence changed")
    tolerances = record["prefix_reproduction"]
    differences = {}
    for name in ("fitting_rmse", "validation_rmse"):
        left = np.asarray([row[name] for row in compared])
        right = np.asarray([row[name] for row in reference])
        np.testing.assert_allclose(
            left,
            right,
            atol=tolerances["absolute_tolerance"],
            rtol=tolerances["relative_tolerance"],
        )
        differences[name] = float(np.max(np.abs(left - right)))
    return differences


def fit(output: Path, source: Path) -> dict:
    """Complete the frozen candidate matrix and lock every selected checkpoint.

    Returns:
        dict: Complete validation freeze and original-prefix checks.
    """
    record = verify_contract(output, source)
    if (output / "validation_freeze.json").exists():
        raise FileExistsError("Longer-budget fitting already completed")
    settings = record["settings"]
    graph = make_graph(settings)
    fitting = load_arrays(source / "negative_fitting.npz")
    validation = load_arrays(source / "negative_validation.npz")
    rows = []
    for index in record["seed_indices"]:
        for arm in record["arms"]:
            directory = output / "fits" / f"seed_{index}" / arm
            if (directory / "summary.json").exists():
                result = json.loads((directory / "summary.json").read_text())
            else:
                result = fit_one(
                    arm,
                    graph,
                    settings,
                    settings["seeds"][f"optimization_{index}"],
                    record["learning_rate"],
                    fitting,
                    validation,
                    directory,
                )
            if digest(directory / "best.pt") != result["checkpoint_sha256"]:
                raise ValueError("Diagnostic checkpoint identity changed")
            original = source / "fits/negative" / f"seed_{index}" / "lr_0.001" / arm
            prefix = check_prefix(directory, original, record)
            row = {
                "seed_index": index,
                "directory": str(directory.relative_to(output)),
                **result,
                "prefix_max_absolute_difference": prefix,
                "trajectory_sha256": digest(directory / "trajectory.csv"),
                "summary_sha256": digest(directory / "summary.json"),
            }
            rows.append(row)
            write_json(output / "progress.json", {"completed": len(rows), "total": record["fits"], "fits": rows})
            print(
                json.dumps(
                    {
                        "completed": len(rows),
                        "arm": arm,
                        "seed_index": index,
                        "validation_rmse": result["validation_rmse"],
                        "prefix_max_absolute_difference": prefix,
                    }
                ),
                flush=True,
            )
    verify_contract(output, source)
    frozen = {
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "fits": rows,
        "contract_sha256": digest(output / "contract.json"),
        "held_input_arrays_read_in_this_diagnosis": False,
        "held_inputs_previously_inspected": True,
    }
    write_json(output / "validation_freeze.json", frozen)
    return frozen


def score(output: Path, source: Path) -> dict:
    """Evaluate all frozen checkpoints on the previously inspected development inputs.

    Returns:
        dict: Complete negative-criterion and convergence evidence without reselection.
    """
    record = verify_contract(output, source)
    if (output / "summary.json").exists():
        raise FileExistsError("Diagnostic scoring already completed")
    frozen = json.loads((output / "validation_freeze.json").read_text())
    if frozen["contract_sha256"] != digest(output / "contract.json") or len(frozen["fits"]) != record["fits"]:
        raise ValueError("Incomplete or changed diagnostic freeze")
    for row in frozen["fits"]:
        directory = output / row["directory"]
        for name, expected in (
            ("best.pt", row["checkpoint_sha256"]),
            ("trajectory.csv", row["trajectory_sha256"]),
            ("summary.json", row["summary_sha256"]),
        ):
            if digest(directory / name) != expected:
                raise ValueError("A frozen diagnostic result changed")
    test = load_arrays(source / "negative_held_inputs.npz")
    fitting = load_arrays(source / "negative_fitting.npz")
    test_tensors = tensors(test)
    graph = make_graph(record["settings"])
    baseline = row_rmse(
        np.broadcast_to(fitting["response"].mean(0), test["response"].shape), test["response"]
    )
    predictions, rows = {}, []
    for saved in frozen["fits"]:
        directory = output / saved["directory"]
        model = model_for(saved["arm"], graph, record["settings"], saved["seed"])
        model.load_state_dict(torch.load(directory / "best.pt", weights_only=True))
        model.eval()
        with torch.no_grad():
            predicted = forward(model, test_tensors).numpy()
        name = f"{saved['arm']}_seed_{saved['seed_index']}"
        predictions[name] = predicted
        trace = read_trace(directory / "trajectory.csv")
        recent = next(row for row in trace if row["step"] == 4500)
        final = trace[-1]
        rows.append(
            {
                **saved,
                "held_input_rmse": row_rmse(predicted, test["response"]),
                "final_fitting_rmse": final["fitting_rmse"],
                "final_validation_rmse": final["validation_rmse"],
                "recent_fitting_change": final["fitting_rmse"] - recent["fitting_rmse"],
                "recent_validation_change": final["validation_rmse"] - recent["validation_rmse"],
            }
        )
    np.savez(output / "held_input_predictions.npz", **predictions)
    summaries = {}
    original = next(
        row
        for row in json.loads((source / "summary.json").read_text())["results"]
        if row["mechanism"] == "negative"
    )
    for arm in record["arms"]:
        selected = [row for row in rows if row["arm"] == arm]
        result = {
            name: float(np.mean([row[name] for row in selected]))
            for name in (
                "fitting_rmse",
                "validation_rmse",
                "held_input_rmse",
                "final_fitting_rmse",
                "final_validation_rmse",
                "recent_fitting_change",
                "recent_validation_change",
            )
        }
        result.update(
            {
                "best_steps": [row["best_step"] for row in selected],
                "held_input_seed_values": [row["held_input_rmse"] for row in selected],
                "original_held_input_rmse": original["neural_arms"][arm]["mean"],
                "accuracy_target_passed": result["held_input_rmse"] <= 0.1 * baseline,
            }
        )
        summaries[arm] = result
    result = {
        "complete": True,
        "development_diagnosis": True,
        "fresh_confirmation": False,
        "contract_sha256": digest(output / "contract.json"),
        "freeze_sha256": digest(output / "validation_freeze.json"),
        "fits": rows,
        "mean_baseline_rmse": baseline,
        "accuracy_target_rmse": 0.1 * baseline,
        "arms": summaries,
        "all_accuracy_targets_passed": all(
            row["accuracy_target_passed"] for row in summaries.values()
        ),
        "interpretation": record["interpretation"],
    }
    write_json(output / "summary.json", result)
    return result

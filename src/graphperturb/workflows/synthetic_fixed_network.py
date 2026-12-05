"""Execute the frozen fitting matrix, release held inputs, and retain paired diagnostics."""

from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path

from graphperturb.training.synthetic_fixed_network import (
    dense_features,
    fit_one,
    forward,
    make_data,
    make_graph,
    model_for,
    optimization_indices,
    row_rmse,
    tensors,
    write_json,
)
import numpy as np
import polars as pl
from scipy.stats import t
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import torch

from graphperturb.training import synthetic_fixed_network as implementation
from graphperturb.utils.paths import PROJECT_ROOT

POSITIVE_CRITERION = (
    "Correct graph mean held-input RMSE <=0.8 times nodewise and mean rewired, "
    "and below the fitting-only global mean."
)
NEGATIVE_CRITERION = (
    "Report all edge contrasts and accuracy relative to the mean baseline; "
    "RMSE <=10% of baseline qualifies accurate computation, without an equivalence claim."
)
INTERPRETATION = (
    "Controlled computation and information-path qualification; neither biological "
    "edge utility nor unseen compound or cell-line generalisation."
)


def summarize(values: list[float]) -> dict:
    """Describe paired optimization-seed variation conditional on the one synthetic design.

    Args:
        values (list[float]): Matched optimizer repeats on the same held-input evaluation.

    Returns:
        dict: Raw values, mean, sample SD and descriptive small-sample t interval.
    """
    if not values or not np.isfinite(values).all():
        raise ValueError("Seed summaries require finite, nonempty values.")
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
    half = (
        float(t.ppf(0.975, len(values) - 1) * sd / np.sqrt(len(values)))
        if sd is not None else None
    )
    return {
        "values": values,
        "mean": mean,
        "sd": sd,
        "pointwise_seed_t_interval": [mean - half, mean + half] if half is not None else None,
    }


def fit_references(fitting: dict, validation: dict, settings: dict) -> tuple[dict, dict]:
    """Select regularized reference fits using the declared validation criterion.

    Args:
        fitting (dict): Fitting inputs and exact responses.
        validation (dict): Separate eligible validation draws.
        settings (dict): Frozen ridge penalty grid.

    Returns:
        tuple[dict, dict]: Frozen fitted transformations/models and all validation scores.
    """
    fitted, evidence = {}, {}
    mean = fitting["response"].mean(0)
    fitted["mean"] = mean
    evidence["mean"] = {
        "validation_rmse": row_rmse(
            np.broadcast_to(mean, validation["response"].shape), validation["response"]
        )
    }
    target_means = []
    for target in range(settings["nodes"]):
        keep = fitting["target"][:, target] == 1
        target_means.append(fitting["response"][keep].mean(0) if keep.any() else mean)
    fitted["target_mean"] = np.asarray(target_means)
    evidence["target_mean"] = {
        "validation_rmse": row_rmse(
            validation["target"] @ fitted["target_mean"], validation["response"]
        )
    }
    for name, interactions in (("ridge_raw", False), ("ridge_interactions", True)):
        scaler = StandardScaler().fit(dense_features(fitting, interactions))
        train = scaler.transform(dense_features(fitting, interactions))
        valid = scaler.transform(dense_features(validation, interactions))
        candidates = []
        for penalty in settings["ridge_penalties"]:
            model = Ridge(alpha=penalty).fit(train, fitting["response"])
            error = row_rmse(model.predict(valid), validation["response"])
            candidates.append({"penalty": penalty, "validation_rmse": error})
            if name not in fitted or error < evidence[name]["validation_rmse"]:
                fitted[name] = (scaler, model)
                evidence[name] = {"penalty": penalty, "validation_rmse": error}
        evidence[name]["candidates"] = candidates
    return fitted, evidence


def fit_fixed_network(output: Path, settings: dict) -> None:
    """Fit every frozen candidate before releasing any held-input response.

    Returns:
        None: Save held-input predictions, paired comparisons and complete failure evidence.
    """
    torch.set_num_threads(1)
    if json.loads((output / "contract.json").read_text()) != settings:
        raise ValueError("Prepared inputs do not match the declared fixed-network settings.")
    if (output / "summary.json").exists():
        raise FileExistsError("The fixed-network comparison is already complete.")
    graph = make_graph(settings)
    memorization = json.loads((output / "memorization_summary.json").read_text())
    if not all(row["passed"] for row in memorization["results"]):
        raise ValueError("Memorization qualification must pass before the held-input matrix.")
    record_path = output / "source_identity.json"
    sources = [
        Path(__file__),
        Path(implementation.__file__),
        PROJECT_ROOT / "src/graphperturb/models/mean_response.py",
        PROJECT_ROOT / "src/graphperturb/models/biological_expression_graph.py",
        PROJECT_ROOT / "src/graphperturb/graphs/expression_biology.py",
        PROJECT_ROOT / "uv.lock",
    ]
    source_hashes = {
        str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
    }
    if record_path.exists() and json.loads(record_path.read_text()) != source_hashes:
        raise ValueError("An execution source changed; do not mix fitted recipes.")
    write_json(record_path, source_hashes)
    records, references, reference_records = [], {}, {}
    for mechanism in ("positive", "negative"):
        fitting = make_data(settings, graph, "fitting", mechanism)
        validation = make_data(settings, graph, "validation", mechanism)
        references[mechanism], reference_records[mechanism] = fit_references(
            fitting, validation, settings
        )
        for seed_index in optimization_indices(settings):
            seed = settings["seeds"][f"optimization_{seed_index}"]
            for lr in settings["learning_rates"]:
                for arm in [*settings["graph_arms"], "dense"]:
                    directory = output / "fits" / mechanism / f"seed_{seed_index}" / f"lr_{lr}" / arm
                    if (directory / "summary.json").exists():
                        result = json.loads((directory / "summary.json").read_text())
                        if (
                            result["checkpoint_sha256"]
                            != hashlib.sha256((directory / "best.pt").read_bytes()).hexdigest()
                        ):
                            raise ValueError(
                                "Resumed checkpoint differs from its completed record."
                            )
                    else:
                        result = fit_one(
                            arm, graph, settings, seed, lr, fitting, validation, directory
                        )
                    records.append(
                        {
                            "mechanism": mechanism,
                            "seed_index": seed_index,
                            "directory": str(directory),
                            **result,
                        }
                    )
                    print(
                        json.dumps(
                            {
                                "mechanism": mechanism,
                                "seed_index": seed_index,
                                "arm": arm,
                                "lr": lr,
                                "validation_rmse": result["validation_rmse"],
                                "seconds": result["seconds"],
                            }
                        ),
                        flush=True,
                    )
    if any(
        hashlib.sha256(path.read_bytes()).hexdigest() != source_hashes[str(path.resolve())]
        for path in sources
    ):
        raise ValueError("A source changed during fitting.")
    table = pl.DataFrame(
        [{k: v for k, v in row.items() if k != "message_gates"} for row in records]
    )
    table.write_csv(output / "all_fitting_candidates.csv")
    selected = {}
    selection_scores = {}
    for family, arms in (("graph", settings["graph_arms"]), ("dense", ["dense"])):
        scores = {
            lr: float(
                np.mean(
                    [
                        row["validation_rmse"]
                        for row in records
                        if row["arm"] in arms and row["learning_rate"] == lr
                    ]
                )
            )
            for lr in settings["learning_rates"]
        }
        selected[family] = min(settings["learning_rates"], key=lambda value: scores[value])
        selection_scores[family] = scores
    freeze = {
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "test_stream_generated": False,
        "selected_learning_rates": selected,
        "selection_scores": selection_scores,
        "reference_selections": reference_records,
        "neural_fit_count": len(records),
        "contract_sha256": hashlib.sha256((output / "contract.json").read_bytes()).hexdigest(),
        "source_identity": source_hashes,
    }
    write_json(output / "common_validation_freeze.json", freeze)
    scored, per_draw, comparisons = [], [], []
    for mechanism in ("positive", "negative"):
        # This is the first generation/access of the independent held-input stream.
        test = make_data(settings, graph, "test", mechanism)
        np.savez(output / f"{mechanism}_held_inputs.npz", **test)
        test_tensors = tensors(test)
        predictions = {}
        for row in records:
            family = "dense" if row["arm"] == "dense" else "graph"
            if row["mechanism"] != mechanism or row["learning_rate"] != selected[family]:
                continue
            model = model_for(row["arm"], graph, settings, row["seed"])
            model.load_state_dict(torch.load(Path(row["directory"]) / "best.pt", weights_only=True))
            model.eval()
            with torch.no_grad():
                prediction = forward(model, test_tensors).numpy()
            name = f"{row['arm']}_seed_{row['seed_index']}"
            predictions[name] = prediction
            scored.append(
                {
                    "mechanism": mechanism,
                    "arm": row["arm"],
                    "seed_index": row["seed_index"],
                    "test_rmse": row_rmse(prediction, test["response"]),
                    "validation_rmse": row["validation_rmse"],
                    "fitting_rmse": row["fitting_rmse"],
                    "selected_step": row["best_step"],
                }
            )
        for name, fitted in references[mechanism].items():
            if name == "mean":
                prediction = np.broadcast_to(fitted, test["response"].shape)
            elif name == "target_mean":
                prediction = test["target"] @ fitted
            else:
                scaler, model = fitted
                prediction = model.predict(
                    scaler.transform(dense_features(test, name == "ridge_interactions"))
                )
                np.savez(
                    output / f"{mechanism}_{name}_fitted.npz",
                    feature_mean=scaler.mean_,
                    feature_scale=scaler.scale_,
                    coefficient=model.coef_,
                    intercept=model.intercept_,
                )
            predictions[name] = prediction
            scored.append(
                {
                    "mechanism": mechanism,
                    "arm": name,
                    "seed_index": None,
                    "test_rmse": row_rmse(prediction, test["response"]),
                    "validation_rmse": reference_records[mechanism][name]["validation_rmse"],
                    "fitting_rmse": None,
                    "selected_step": None,
                }
            )
        np.savez(output / f"{mechanism}_predictions.npz", **predictions)
        for name, prediction in predictions.items():
            errors = np.sqrt(
                np.mean((prediction.astype(np.float64) - test["response"]) ** 2, axis=1)
            )
            per_draw.extend(
                {
                    "mechanism": mechanism,
                    "method": name,
                    "draw": i,
                    "target": int(test["target"][i].argmax()),
                    "rmse": float(value),
                }
                for i, value in enumerate(errors)
            )
        for seed_index in optimization_indices(settings):
            get = lambda arm: next(
                row["test_rmse"]
                for row in scored
                if row["mechanism"] == mechanism
                and row["arm"] == arm
                and row["seed_index"] == seed_index
            )
            correct, nodewise = get("correct"), get("nodewise")
            rewired = float(np.mean([get(name) for name in ("rewire_1", "rewire_2", "rewire_3")]))
            comparisons.append(
                {
                    "mechanism": mechanism,
                    "seed_index": seed_index,
                    "correct_rmse": correct,
                    "nodewise_minus_correct": nodewise - correct,
                    "rewired_minus_correct": rewired - correct,
                    "relative_improvement_over_nodewise": 1 - correct / nodewise,
                    "relative_improvement_over_rewired": 1 - correct / rewired,
                }
            )
    pl.DataFrame(scored).write_csv(output / "held_input_scores.csv")
    pl.DataFrame(per_draw).write_parquet(output / "held_input_draw_scores.parquet")
    pl.DataFrame(comparisons).write_csv(output / "paired_seed_comparisons.csv")
    summaries = []
    for mechanism in ("positive", "negative"):
        paired = [row for row in comparisons if row["mechanism"] == mechanism]
        baseline = next(
            row["test_rmse"]
            for row in scored
            if row["mechanism"] == mechanism and row["arm"] == "mean"
        )
        by_arm = {}
        for arm in [*settings["graph_arms"], "dense"]:
            values = [
                row["test_rmse"]
                for row in scored
                if row["mechanism"] == mechanism and row["arm"] == arm
            ]
            by_arm[arm] = summarize(values)
        mean_correct = by_arm["correct"]["mean"]
        mean_nodewise = by_arm["nodewise"]["mean"]
        mean_rewired = float(
            np.mean([by_arm[name]["mean"] for name in ("rewire_1", "rewire_2", "rewire_3")])
        )
        summaries.append(
            {
                "mechanism": mechanism,
                "neural_arms": by_arm,
                "references": {
                    row["arm"]: row["test_rmse"]
                    for row in scored
                    if row["mechanism"] == mechanism and row["seed_index"] is None
                },
                "paired": {
                    metric: summarize([row[metric] for row in paired])
                    for metric in (
                        "nodewise_minus_correct",
                        "rewired_minus_correct",
                        "relative_improvement_over_nodewise",
                        "relative_improvement_over_rewired",
                    )
                },
                "positive_criterion_passed": bool(
                    mean_correct <= 0.8 * mean_nodewise
                    and mean_correct <= 0.8 * mean_rewired
                    and mean_correct < baseline
                )
                if mechanism == "positive"
                else None,
                "negative_accuracy_target_passed": {
                    arm: by_arm[arm]["mean"] <= 0.1 * baseline for arm in by_arm
                }
                if mechanism == "negative"
                else None,
            }
        )
    write_json(
        output / "summary.json",
        {
            "complete": True,
            "neural_fits": len(records),
            "selected_learning_rates": selected,
            "results": summaries,
            "sampling": (
                f"One fixed network; {settings['sizes']['test']} independent held-input "
                f"state/target/amplitude draws over {settings['nodes']} shared targets. "
                f"{len(optimization_indices(settings))} optimizer repeats paired across arms; "
                "three fixed rewires. Descriptive t intervals condition on this design "
                "and are unavailable for one optimizer repeat."
            ),
            "capability_criterion": POSITIVE_CRITERION,
            "interpretation": INTERPRETATION,
        },
    )

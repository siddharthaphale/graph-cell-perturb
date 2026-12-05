"""Fit, verify and summarize PRISM signaling models from one compact recipe."""

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from graphperturb.data_loaders.prism_graph import Benchmark
from graphperturb.features.prism_expression import drug_means
from graphperturb.metrics.prism_graph_metrics import metrics
from graphperturb.training.prism_graph_settings import ContextRunSettings, NeuralSelectionSettings
from graphperturb.utils.array_io import load_arrays, sha256, write_json
from graphperturb.utils.configuration_io import read_experiment_configuration


def parser() -> argparse.ArgumentParser:
    """Expose data and output locations separately from the scientific recipe."""
    root = argparse.ArgumentParser(description=__doc__)
    operations = root.add_subparsers(dest="operation", required=True)
    operations.add_parser("demo", help="Exercise a tiny PyG example without research data.")
    for name, description in (
        ("check", "Check the frozen prepared dataset."),
        ("calibrate", "Measure an inner-fold runtime before fitting."),
        ("fit", "Select in fitting folds, refit, and score development validation."),
        ("elastic-net", "Fit the converged per-drug expression reference."),
        ("mean-reference", "Save aligned fitting-drug mean predictions."),
        ("score", "Score aligned saved validation predictions."),
        ("verify", "Verify preprocessing, selection, source archives and checkpoint replay."),
        ("shrink", "Select residual scales from independently verified inner predictions."),
        ("summarize", "Compare an explicit manifest of saved predictions."),
    ):
        command = operations.add_parser(name, help=description)
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--config", default=(
            "prism_elastic_net.yaml" if name == "elastic-net" else "prism_signaling.yaml"
        ))
        command.add_argument("--seed", type=int, help="Initialization seed; default 42.")
        if name != "elastic-net":
            command.add_argument("--repeats", type=int, choices=(1, 2))
        if name not in ("check", "score"):
            command.add_argument("--output", type=Path, required=True)
        if name in ("calibrate", "fit"):
            command.add_argument("--control", choices=("original", "permuted", "rewired"), default="original")
        if name == "fit":
            command.add_argument("--calibration", type=Path, required=True)
        if name == "score":
            command.add_argument("--predictions", type=Path)
        if name == "check":
            command.add_argument("--pyg", action="store_true")
        if name == "verify":
            for field in ("run", "mean-reference", "elastic-reference"):
                command.add_argument(f"--{field}", type=Path, required=True)
        if name == "shrink":
            for field in ("source", "verification"):
                command.add_argument(f"--{field}", type=Path, required=True)
        if name == "summarize":
            command.add_argument("--inputs", type=Path, required=True)
    return root


def _runs(source: Path, output: Path, seeds: list[int], marker: str):
    """Accept one complete source run or the directory containing all repeat runs."""
    if (source / marker).is_file() or len(seeds) == 1:
        yield None, source, output
    else:
        for seed in seeds:
            yield seed, source / f"seed_{seed}", output / f"seed_{seed}"


def main() -> None:
    """Resolve a complete recipe before starting any PRISM operation."""
    args = parser().parse_args()
    if args.operation == "demo":
        from graphperturb.workflows.prism_demo import check_aggregation, toy_inputs

        result = check_aggregation(*toy_inputs())
        print(json.dumps({arm: value.tolist() for arm, value in result.items()}, indent=2))
        return
    overrides = {key: getattr(args, key) for key in ("seed", "repeats") if getattr(args, key, None) is not None}
    name = "prism_elastic_net" if args.operation == "elastic-net" else "prism_signaling"
    resolved = read_experiment_configuration(args.config, name, overrides=overrides)
    if args.operation == "elastic-net":
        from graphperturb.training.prism_elastic_net import run_reference
        from graphperturb.training.prism_graph_settings import ElasticExecutionSettings

        run_reference(args.dataset, args.output, resolved["reference"], resolved["common"], execution=(
            ElasticExecutionSettings.model_validate(resolved["execution"])
        ))
        return
    seeds = resolved["seeds"]
    if args.operation == "shrink":
        from graphperturb.training.prism_residual_shrinkage import ResidualShrinkageSettings, fit_residual_shrinkage

        settings = ResidualShrinkageSettings.model_validate(resolved["residual_shrinkage"])
        for seed, source, output in _runs(args.source, args.output, seeds, "protocol_lock.json"):
            verification = args.verification if seed is None else args.verification / f"seed_{seed}"
            fit_residual_shrinkage(args.dataset, source, verification, output, settings)
        return
    if args.operation == "summarize":
        from graphperturb.metrics.prism_paired_comparisons import PairedComparisonSettings, summarize_saved_comparisons

        settings = PairedComparisonSettings.model_validate(resolved["paired_comparisons"])
        print(json.dumps(summarize_saved_comparisons(args.dataset, args.inputs, args.output, settings), indent=2, allow_nan=False))
        return
    if args.operation == "verify":
        from graphperturb.metrics.prism_signaling_verification import EvaluationSettings, verify_comparison

        for _, source, output in _runs(args.run, args.output, seeds, "protocol_lock.json"):
            plan = json.loads((source / "protocol_lock.json").read_text())["plan"]
            available = {*plan["arms"], "drug_mean", "elastic_net"}
            evaluation = dict(resolved["evaluation"])
            evaluation["contrasts"] = [pair for pair in evaluation["contrasts"] if set(pair) <= available]
            settings = EvaluationSettings.model_validate(evaluation)
            verify_comparison(args.dataset, source, output, args.mean_reference, args.elastic_reference,
                              settings.repetitions, settings.seed, settings.contrasts)
        return
    common = resolved["common"]
    if sha256(args.dataset / "manifest.json") != resolved["selection"]["dataset_manifest_sha256"]:
        raise ValueError("Expected the full frozen PRISM v1.1 bundle manifest.")
    data = Benchmark(args.dataset, expected=common["expected_counts"])
    if args.operation == "check":
        data.target_pool()
        if args.pyg:
            data.cell_graph(int(data.fit[0])).validate(raise_on_error=True)
        print(json.dumps({**common["expected_counts"], "proteins": len(data.nodes),
                          "message_edges": data.edge_index.shape[1], "seeds": seeds}, indent=2))
    elif args.operation in ("score", "mean-reference"):
        y, mask = data.labels("validation")
        means = drug_means(*data.labels("fit"))
        ids = [data.drugs[j]["broad_id"] for j in data.drug_indices]
        prediction = np.broadcast_to(means, y.shape)
        if getattr(args, "predictions", None):
            saved = load_arrays(args.predictions)
            axes = {"cell_indices": data.validation, "drug_indices": data.drug_indices,
                    "depmap_ids": [data.cells[i]["depmap_id"] for i in data.validation],
                    "broad_ids": ids, "mask": mask}
            for key, expected in axes.items():
                if not np.array_equal(saved.get(key), expected):
                    raise ValueError(f"Prediction archive disagrees with frozen {key}.")
            prediction = saved["prediction"]
        summary, _, _ = metrics(y, prediction, mask, means, ids)
        if args.operation == "mean-reference":
            from graphperturb.metrics.prism_graph_artifacts import prediction_artifacts

            output, dataset = args.output.resolve(), args.dataset.resolve()
            if output.exists() or output.is_relative_to(dataset) or dataset.is_relative_to(output):
                raise ValueError("Use a fresh mean-reference directory separate from immutable data.")
            output.mkdir(parents=True)
            summary = prediction_artifacts(output, data, prediction, means)
            write_json(output / "metrics.json", summary)
            write_json(output / "source_identity.json", {
                "dataset_manifest_sha256": sha256(dataset / "manifest.json"),
                "method": "Observed fitting-cell mean per eligible drug, broadcast to validation cells.",
                "holdout_scored": False,
            })
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        from graphperturb.graphs.prism_controls import SignalingControlSettings
        from graphperturb.training.prism_signaling import run_study

        controls = None if args.control == "original" else SignalingControlSettings.model_validate(resolved["controls"][args.control])
        for seed in seeds:
            settings = ContextRunSettings.model_validate({**common, "seed": seed})
            plan_values = {**resolved["selection"], "seed": seed}
            if controls is not None:
                plan_values["arms"] = ["static"]
            plan = NeuralSelectionSettings.model_validate(plan_values)
            output = args.output if len(seeds) == 1 else args.output / f"seed_{seed}"
            calibration = getattr(args, "calibration", None)
            if calibration is not None and len(seeds) > 1:
                calibration = calibration / f"seed_{seed}"
            with threadpool_limits(limits=settings.threads):
                run_study(data, plan.model_dump(), settings.model_dump(), output, calibration,
                          calibration_mode=args.operation == "calibrate", controls=controls)
        write_json(args.output / "run_settings.json", {
            "operation": args.operation,
            "control": args.control, "settings": resolved,
        })


if __name__ == "__main__":
    main()

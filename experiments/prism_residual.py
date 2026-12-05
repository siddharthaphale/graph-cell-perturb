"""Cross-fit the PRISM elastic-net anchor, fit residual corrections, or rescore saved fits."""

import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from graphperturb.data_loaders.prism_graph import Benchmark
from graphperturb.training.prism_anchored_residual import (
    AnchoredResidualSettings,
    run_corrections,
    run_crossfit,
    score_corrections,
)
from graphperturb.training.prism_graph_settings import ElasticReferenceSettings
from graphperturb.utils.array_io import load_arrays, sha256
from graphperturb.utils.configuration_io import read_experiment_configuration


def main() -> None:
    """Run one stage of the frozen PRISM elastic-net residual comparison.

    Returns:
        None: Save new artifacts or print metrics for an existing validation archive.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    for name, description in (
        ("crossfit", "Generate nested out-of-fold fitting predictions."),
        ("fit", "Fit and score the three fixed residual correction arms."),
        ("score", "Recompute scores and paired intervals from saved predictions."),
    ):
        command = operations.add_parser(name, help=description)
        command.add_argument("--dataset", type=Path, required=True, help="Full PRISM v1.1 bundle")
        command.add_argument("--config", default="prism_residual.yaml")
        command.add_argument("--seed", type=int, help="Initialization seed; default 42.")
        command.add_argument("--repeats", type=int, choices=(1, 2))
        if name == "score":
            command.add_argument("--predictions", type=Path, required=True)
        else:
            command.add_argument("--reference", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
        if name == "fit":
            command.add_argument("--crossfit", type=Path, required=True)
        if name == "crossfit":
            command.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()
    overrides = {key: getattr(args, key) for key in ("seed", "repeats") if getattr(args, key) is not None}
    settings = AnchoredResidualSettings.model_validate(read_experiment_configuration(
        args.config, "prism_residual", overrides=overrides,
    ))
    anchor = ElasticReferenceSettings.model_validate(read_experiment_configuration(
        settings.anchor_config, "prism_elastic_net",
    )["reference"])
    if sha256(args.dataset / "manifest.json") != anchor.dataset_manifest_sha256:
        raise ValueError("Expected the frozen PRISM v1.1 bundle manifest.")
    data = Benchmark(args.dataset)
    with threadpool_limits(limits=1):
        if args.operation == "crossfit":
            run_crossfit(data, args.reference, args.output, settings, anchor, args.workers)
        elif args.operation == "fit":
            report = run_corrections(
                data, args.reference, args.crossfit, args.output, settings, anchor
            )
            print(json.dumps(report["scores"], indent=2, allow_nan=False))
        else:
            report = score_corrections(data, load_arrays(args.predictions), settings)
            print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

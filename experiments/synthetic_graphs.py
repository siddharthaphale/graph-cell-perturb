"""Synthetic graph mechanisms with independently generated evaluation systems."""

import argparse
import json
from pathlib import Path

from graphperturb.utils.experiment import load_experiment
from graphperturb.utils.paths import CONFIG_DIR


def fixed_network_main(argv: list[str]) -> None:
    """Run a fixed-network comparison or extend an existing fitting budget."""
    parser = argparse.ArgumentParser(description="Fixed-network synthetic comparison")
    parser.add_argument("stage", choices=(
        "run", "prepare", "memorize", "fit", "extend-prepare", "extend-fit", "extend-score"
    ))
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "synthetic_fixed_network.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Completed original run for the longer-budget diagnosis")
    parser.add_argument("--seed", type=int, help="Override the configured randomization seed.")
    parser.add_argument("--repeats", type=int, help="Number of paired optimizer repeats.")
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if args.stage.startswith("extend-"):
        if args.seed is not None or args.repeats is not None:
            parser.error("The extension inherits randomization from --source; omit seed and repeat overrides.")
        if args.source is None:
            parser.error("The longer-budget diagnosis requires --source.")
        from graphperturb.workflows import synthetic_fixed_network_extension as extension

        source = args.source.expanduser().resolve()
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("The longer-budget output must be separate from the original run.")
        import torch

        torch.set_num_threads(1)
        result = {"extend-prepare": extension.prepare, "extend-fit": extension.fit,
                  "extend-score": extension.score}[args.stage](output, source)
        print(json.dumps({key: value for key, value in result.items() if key in (
            "complete", "all_accuracy_targets_passed", "accuracy_target_rmse", "interpretation"
        )}, indent=2, allow_nan=False))
        return
    if args.source is not None:
        parser.error("--source is used only for the longer-budget diagnosis.")
    from graphperturb.training.synthetic_fixed_network import prepare_fixed_network
    from graphperturb.utils.configuration_io import read_experiment_configuration
    from graphperturb.workflows.synthetic_fixed_network import fit_fixed_network

    overrides = {key: value for key, value in {"seed": args.seed, "repeats": args.repeats}.items() if value is not None}
    settings = read_experiment_configuration(
        args.config.resolve(), "synthetic_fixed_network",
        overrides=overrides,
    )
    stages = ("prepare", "memorize", "fit") if args.stage == "run" else (args.stage,)
    for stage in stages:
        if stage == "fit":
            fit_fixed_network(output, settings)
        else:
            prepare_fixed_network(output, settings, memorize=stage == "memorize")


def main(argv: list[str] | None = None) -> None:
    """Run a configured experiment stage.

    Args:
        argv (list[str] | None): Explicit command arguments, or process arguments.

    Returns:
        None: Save requested artifacts and print the result.
    """
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--study", choices=("independent-systems", "fixed-network"), default="independent-systems")
    selected, remaining = selector.parse_known_args(argv)
    if selected.study == "fixed-network":
        fixed_network_main(remaining)
        return
    context = load_experiment(
        "synthetic_graphs", remaining, stages=("run", "check", "develop", "freeze", "evaluate", "score")
    )
    from graphperturb.workflows.synthetic_graphs import run

    run(context)


if __name__ == "__main__":
    main()

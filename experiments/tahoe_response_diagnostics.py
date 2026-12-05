"""Rescore existing Tahoe signed mean predictions without fitting or opening new panels."""

import argparse
from pathlib import Path

from graphperturb.metrics.tahoe_response_diagnostics import (
    MeanResponseDiagnosticSettings,
)
from graphperturb.utils.configuration_io import read_experiment_configuration
from graphperturb.utils.paths import CONFIG_DIR
from graphperturb.workflows.tahoe_response_diagnostics import (
    prepare_observed_responses,
    read_diagnostic_inputs,
    run_across_plate_discrimination,
    run_mean_response_diagnostics,
)


def main(argv: list[str] | None = None) -> None:
    """Validate explicit diagnostic settings and save fresh scores and identities.

    Args:
        argv (list[str] | None): Explicit command-line arguments or process arguments.

    Returns:
        None: Write complete diagnostic outputs without altering source artifacts.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="Rescore explicitly bound saved mean predictions.")
    score.add_argument("--inputs", type=Path, required=True)
    score.add_argument(
        "--config", type=Path, default=CONFIG_DIR / "tahoe_response_diagnostics.yaml"
    )
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--repeats", type=int)
    empirical = commands.add_parser("across-plate", help="Describe observed cross-plate identity.")
    empirical.add_argument("--inputs", type=Path, required=True)
    empirical.add_argument(
        "--config", type=Path, default=CONFIG_DIR / "tahoe_response_diagnostics.yaml"
    )
    empirical.add_argument("--output", type=Path, required=True)
    empirical.add_argument("--repeats", type=int)
    prepare = commands.add_parser(
        "prepare-observed", help="Prepare observed means from a released query artifact."
    )
    prepare.add_argument("--prepared", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare-observed":
        prepare_observed_responses(args.prepared.resolve(), args.output.resolve())
        return
    settings = MeanResponseDiagnosticSettings.model_validate(read_experiment_configuration(
        args.config.resolve(), "tahoe_response_diagnostics",
        overrides={} if args.repeats is None else {"repeats": args.repeats},
    ))
    if args.command == "across-plate":
        run_across_plate_discrimination(
            read_diagnostic_inputs(args.inputs), settings, args.output.resolve()
        )
        return
    run_mean_response_diagnostics(
        read_diagnostic_inputs(args.inputs), settings, args.output.resolve()
    )


if __name__ == "__main__":
    main()

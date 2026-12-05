"""Prepare and compare Norman mean responses without reading reserved test expression."""

import argparse
import json
from pathlib import Path

from graphperturb.utils.paths import CONFIG_DIR
from graphperturb.workflows.norman_response import (
    prepare_from_configuration,
    run_from_configuration,
)


def main(argv: list[str] | None = None) -> None:
    """Dispatch exact-source preparation or training-selected mean-response fitting.

    Args:
        argv (list[str] | None): Explicit command arguments or process arguments.

    Returns:
        None: Save numerical artifacts and print a short completion record.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("prepare", help="Prepare verified development-only arrays.")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument(
        "--config", type=Path, default=CONFIG_DIR / "norman_preparation.yaml"
    )
    prepare.add_argument("--output", type=Path, required=True)
    fit = commands.add_parser("fit", help="Select on training targets and score validation.")
    fit.add_argument("--inputs", type=Path, required=True)
    fit.add_argument("--config", type=Path, default=CONFIG_DIR / "norman_response.yaml")
    fit.add_argument("--output", type=Path, required=True)
    for command in (prepare, fit):
        command.add_argument("--seed", type=int, help="Override the configured randomization seed.")
    args = parser.parse_args(argv)
    if args.stage == "prepare":
        result = prepare_from_configuration(
            args.source.expanduser(), args.config.expanduser(), args.output.expanduser().resolve(),
            seed=args.seed,
        )
        print(json.dumps(result, indent=2))
    else:
        result = run_from_configuration(
            args.inputs, args.config.expanduser(), args.output,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "validation_targets": len(result["validation_targets"]),
                }
            )
        )


if __name__ == "__main__":
    main()

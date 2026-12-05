"""Replogle K562 unseen-gene comparison."""

import sys

from graphperturb.utils.experiment import load_experiment


def main(argv: list[str] | None = None) -> None:
    """Run a configured experiment stage.

    Args:
        argv (list[str] | None): Explicit command arguments, or process arguments.

    Returns:
        None: Save requested artifacts and print the result.
    """
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] == "diagnose-neighbours":
        from graphperturb.workflows.k562_neighbour_diagnostics import diagnostic_main

        diagnostic_main(arguments[1:])
        return
    context = load_experiment(
        "genetic_perturbation",
        arguments,
        stages=("run", "check", "fit", "replay", "freeze", "score"),
    )
    from graphperturb.workflows.genetic_perturbation import run

    run(context)


if __name__ == "__main__":
    main()

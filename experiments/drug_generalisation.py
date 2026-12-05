"""Unseen-drug and cell-line prediction, optimisation and information ablations."""

# The published comparisons use Tahoe-100M measurements.
from graphperturb.utils.experiment import load_comparison


def main(argv: list[str] | None = None) -> None:
    """Run one configured comparison or an independent execution stage.

    Args:
        argv (list[str] | None): Explicit arguments or the process command line.

    Returns:
        None: Save the requested comparison artifacts.
    """
    context = load_comparison(
        {
            "generalisation_benchmark": (
                "run",
                "check",
                "prepare",
                "fit",
                "freeze",
                "evaluate",
                "summarize",
            ),
            "optimisation": ("run", "check"),
            "information_ablation": ("run", "check", "fit", "freeze", "evaluate"),
        },
        argv,
        no_resume=("generalisation_benchmark",),
    )
    match context.name:
        case "generalisation_benchmark":
            from graphperturb.workflows.generalisation_benchmark import run
        case "optimisation":
            from graphperturb.workflows.optimisation import run
        case "information_ablation":
            from graphperturb.workflows.information_ablation import run
    run(context)


if __name__ == "__main__":
    main()

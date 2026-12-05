"""Additional-compound prediction and training-coverage comparisons."""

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
            "compound_generalisation": ("run", "check", "prepare", "fit", "release", "evaluate"),
            "training_coverage": ("run", "check", "prepare", "fit", "release", "evaluate"),
        },
        argv,
    )
    match context.name:
        case "compound_generalisation":
            from graphperturb.workflows.compound_generalisation import run
        case "training_coverage":
            from graphperturb.workflows.training_coverage import run
    run(context)


if __name__ == "__main__":
    main()

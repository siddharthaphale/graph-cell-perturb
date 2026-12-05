"""Control-reference comparisons and transfer across experimental plates."""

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
            "control_reference": ("run", "check", "prepare", "fit", "freeze", "evaluate"),
            "plate_transfer": ("run", "check", "prepare", "fit", "freeze", "evaluate"),
        },
        argv,
    )
    match context.name:
        case "control_reference":
            from graphperturb.workflows.control_reference import run
        case "plate_transfer":
            from graphperturb.workflows.plate_transfer import run
    run(context)


if __name__ == "__main__":
    main()

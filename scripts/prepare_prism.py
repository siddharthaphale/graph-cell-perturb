"""Build and verify the frozen PRISM 20Q2 v1.1 graph dataset from local source files."""

import argparse
import json
from pathlib import Path

from graphperturb.data_loaders.prism_preparation import PrismPreparationSettings, build_prism
from graphperturb.utils.configuration_io import read_experiment_configuration
from graphperturb.utils.paths import PROJECT_ROOT


def main() -> None:
    """Read verified source locations and create a fresh graph-ready dataset.

    Returns:
        None: Write the prepared dataset and print its validated dimensions.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="prism_preparation.yaml")
    parser.add_argument(
        "--screen-dir", type=Path, required=True, help="Pinned PRISM and DepMap CSVs"
    )
    parser.add_argument(
        "--annotations-dir", type=Path, required=True, help="Pinned OmniPath and HGNC"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New graph-ready dataset directory"
    )
    args = parser.parse_args()
    settings = PrismPreparationSettings.model_validate(read_experiment_configuration(
        args.config, "prism_preparation",
    ))
    result = build_prism(
        args.screen_dir,
        args.annotations_dir,
        PROJECT_ROOT / "data/prism",
        args.output,
        settings,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

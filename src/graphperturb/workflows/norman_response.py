"""Prepare verified Norman development data and run training-selected mean transfer."""

from pathlib import Path
from typing import Annotated

from pydantic import Field, FilePath

from graphperturb.data_loaders.norman import (
    NormanPreparationSettings,
    prepare_norman,
    save_norman,
)
from graphperturb.training.norman_response import (
    NormanResponseInputs,
    NormanResponseSettings,
    fit_norman_response,
)
from graphperturb.utils.artifacts import compute_file_sha256, write_json
from graphperturb.utils.configuration_io import read_configuration, read_experiment_configuration
from graphperturb.utils.validation import StrictModel


class NormanSourceInputs(StrictModel):
    """Require the exact processed expression source before any source rows are read."""

    source: FilePath
    sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


def prepare_from_configuration(
    source: Path, configuration: Path, output: Path, *, seed: int | None = None,
) -> dict:
    """Prepare a fresh development-only artifact from the pinned processed source.

    Args:
        source (Path): Previously extracted Norman H5AD with the recorded source checksum.
        configuration (Path): Preparation settings and source provenance YAML.
        output (Path): Fresh directory for development arrays and reserved memberships.

    Returns:
        dict: Source identity and training, validation and reserved target counts.
    """
    recipe = read_experiment_configuration(
        configuration.resolve(), "norman_preparation",
        overrides={} if seed is None else {"seed": seed},
    )
    settings = NormanPreparationSettings.model_validate(recipe["preparation"])
    inputs = NormanSourceInputs(source=source.resolve(), sha256=recipe["source"]["sha256"])
    if output.exists():
        raise FileExistsError(f"Choose a fresh Norman preparation directory: {output}.")
    if compute_file_sha256(inputs.source) != inputs.sha256:
        raise ValueError("Norman expression differs from the pinned processed release.")
    data = prepare_norman(inputs.source, settings)
    save_norman(data, output)
    report = {
        "source": recipe["source"],
        "source_sha256": inputs.sha256,
        "settings": settings.model_dump(mode="json"),
        "target_counts": {
            role: len(targets) for role, targets in data.metadata.target_splits.items()
        },
        "test_expression_accessed": False,
    }
    write_json(output / "source_provenance.json", report)
    return report


def read_response_inputs(path: Path) -> NormanResponseInputs:
    """Resolve existing development arrays, graphs and GenePT beside an inputs YAML.

    Args:
        path (Path): Explicit artifact bindings with source identities.

    Returns:
        NormanResponseInputs: Validated absolute source paths.
    """
    path = path.expanduser().resolve()
    values = read_configuration(path)
    for name in ("prepared", "graph_nodes", "graph_edges", "genept_pickle"):
        location = Path(values[name]).expanduser()
        values[name] = (location if location.is_absolute() else path.parent / location).resolve()
    values["rewired_edges"] = [
        (location if location.is_absolute() else path.parent / location).resolve()
        for location in (Path(value).expanduser() for value in values["rewired_edges"])
    ]
    return NormanResponseInputs.model_validate(values)


def run_from_configuration(
    inputs: Path, configuration: Path, output: Path, *, seed: int | None = None,
) -> dict:
    """Select all variants within training targets and score inspected validation targets.

    Args:
        inputs (Path): YAML binding the existing development-only data and fixed priors.
        configuration (Path): Finite training-only selection and scoring settings.
        output (Path): Fresh numerical result directory.

    Returns:
        dict: Saved validation comparison without reserved-test expression access.
    """
    settings = NormanResponseSettings.model_validate(read_experiment_configuration(
        configuration.resolve(), "norman_response",
        overrides={} if seed is None else {"seed": seed},
    ))
    return fit_norman_response(read_response_inputs(inputs), settings, output.resolve())

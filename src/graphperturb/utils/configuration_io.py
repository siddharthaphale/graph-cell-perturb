"""Read YAML experiment settings and apply explicit nested overrides."""

from copy import deepcopy
from pathlib import Path

import yaml
from pydantic import TypeAdapter

from graphperturb.utils.paths import CONFIG_DIR


def merge_configuration(settings: dict, overrides: dict) -> dict:
    """Merge nested overrides without modifying either input mapping.

    Args:
        settings (dict): Complete settings read from a configuration file.
        overrides (dict): Explicit replacements, recursively applied to nested mappings.

    Returns:
        dict: Independent mapping with the overrides applied.
    """
    resolved = deepcopy(settings)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(resolved.get(key), dict):
            resolved[key] = merge_configuration(resolved[key], value)
        else:
            resolved[key] = deepcopy(value)
    return resolved


def read_configuration(path: Path | str, *, overrides: dict | None = None) -> dict:
    """Read one YAML mapping from an absolute path or the configuration root.

    Args:
        path (Path | str): Absolute file path or path relative to the configuration root.
        overrides (dict | None): Explicit nested overrides applied after reading.

    Returns:
        dict: Resolved settings, ready for validation by their owning schema.
    """
    if "#" in str(path):
        raise ValueError("Use a compact experiment recipe without a named preset.")
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        config_path = CONFIG_DIR / config_path
    settings = TypeAdapter(dict[str, object]).validate_python(
        yaml.safe_load(config_path.read_text()), strict=True
    )
    return merge_configuration(settings, overrides or {})


def read_experiment_configuration(
    path: Path | str,
    name: str,
    *,
    overrides: dict | None = None,
) -> dict:
    """Resolve a small public YAML through its experiment's explicit defaults.

    Args:
        path (Path | str): Configuration file, with ordinary relative-path semantics.
        name (str): Experiment selected by the calling entry point.
        overrides (dict | None): Explicit compact-setting overrides applied before resolution.

    Returns:
        dict: Complete settings suitable for validation, provenance and resume comparisons.
    """
    values = read_configuration(path, overrides=overrides)
    if name in {
        "compound_generalisation", "training_coverage", "information_ablation",
        "control_reference", "plate_transfer",
    }:
        from graphperturb.configuration.tahoe_extensions import resolve_settings
    elif name in {
        "generalisation_benchmark", "optimisation", "data_preparation",
        "tahoe_response_diagnostics",
    }:
        from graphperturb.configuration.tahoe import resolve_settings
    elif name in {
        "prism_signaling", "prism_elastic_net", "prism_residual", "prism_preparation",
    }:
        from graphperturb.configuration.prism import resolve_settings
    elif name in {"synthetic_graphs", "synthetic_fixed_network"}:
        from graphperturb.configuration.synthetic import resolve_settings
    elif name in {
        "genetic_perturbation", "norman_preparation", "norman_response",
        "k562_neighbour_diagnostics", "adapert_evaluation_audit",
    }:
        from graphperturb.configuration.genetic import resolve_settings
    else:
        raise ValueError(f"No configuration resolver is registered for {name!r}.")
    return resolve_settings(name, values)

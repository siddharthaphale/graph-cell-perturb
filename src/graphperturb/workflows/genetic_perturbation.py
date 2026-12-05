"""Fit and evaluate the released unseen-gene perturbation comparison."""

import json
import subprocess
from copy import deepcopy
from pathlib import Path

from graphperturb.training.perturbation_transfer import (
    K562TransferFitSettings,
    run_k562_transfer_fit,
)
from graphperturb.utils.artifacts import compute_file_sha256, json_ready
from graphperturb.workflows.genetic_perturbation_scoring import (
    K562TransferScoreSettings,
    freeze_k562_selection,
    score_k562_transfer,
)


def _replay(context, prepared: Path, fits: Path) -> dict:
    """Run the prediction adapter inside the separate pinned upstream environment.

    Args:
        context (ExperimentContext): Experiment configuration and output locations.
        prepared (Path): Aligned response and graph metadata.
        fits (Path): Fit directory receiving released-checkpoint predictions.

    Returns:
        dict: Completed checkpoint replay summary.
    """
    settings = context.settings["adapert"]
    upstream = context.path(context.settings["paths"]["upstream"])
    interpreter = context.path(context.settings["paths"]["upstream_python"])
    revision = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if revision != settings["revision"]:
        raise ValueError("AdaPert checkout differs from the configured release revision.")
    modified = subprocess.run(
        ["git", "-C", str(upstream), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if modified:
        raise ValueError("The pinned AdaPert checkout contains modified tracked files.")
    manifest = json.loads(context.path(context.settings["paths"]["source_manifest"]).read_text())
    for name in settings["checkpoint_names"]:
        if (
            compute_file_sha256(upstream / "checkpoints" / name)
            != manifest["k562"]["checkpoint_sha256"][name]
        ):
            raise ValueError(f"Checkpoint {name} differs from the released checksum.")
    destination = fits / "predictions" / "adapert"
    payload = {
        "device": context.device,
        "checkpoints": [
            str(upstream / "checkpoints" / name) for name in settings["checkpoint_names"]
        ],
        "prepared": str(prepared),
        "output": str(destination),
        "tolerance": settings["tolerance"],
        "training_check_cells": settings["training_check_cells"],
        "seed": settings["check_seed"],
    }
    adapter = Path(__file__).resolve().parents[3] / "scripts" / "adapert_inference.py"
    config = context.output / "adapert_inference.json"
    config.write_text(json.dumps(payload, indent=2) + "\n")
    # The upstream checkout is the interpreter's working directory, so its own src package
    # resolves through normal Python startup; no package search paths are injected.
    launcher = (
        "import runpy,sys;sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')"
    )
    subprocess.run(
        [str(interpreter), "-c", launcher, str(adapter), "--settings", str(config)],
        cwd=upstream,
        check=True,
    )
    return json.loads((destination / "replay_summary.json").read_text())


def run(context) -> None:
    """Execute configured fitting and frozen-prediction evaluation.

    Args:
        context (ExperimentContext): Validated command, locations and runtime preferences.

    Returns:
        None: Write requested artifacts and print a compact result.
    """
    if context.resume and context.stage != "fit":
        raise ValueError(
            "--resume is supported for the fit stage; use independent stages elsewhere."
        )
    fit_payload = deepcopy(context.settings["fit"])
    if context.seed is not None:
        fit_payload["seeds"]["optimization_seed"] = context.seed
    fit_settings = K562TransferFitSettings.model_validate(fit_payload)
    score_settings = K562TransferScoreSettings.model_validate(context.settings["score"])
    prepared = context.path(context.settings["paths"]["prepared"])
    fits = context.output / "fits"
    include_adapert = context.settings["adapert"]["enabled"]
    if type(include_adapert) is not bool:
        raise ValueError("adapert.enabled must be a boolean.")
    if context.stage == "check":
        result = {
            "prepared": str(prepared),
            "methods": 6,
            "adapert": include_adapert,
            "fit_settings": fit_settings.model_dump(mode="json"),
            "score_settings": score_settings.model_dump(mode="json"),
        }
    else:
        context.begin()
        stages = (
            ("fit", "replay", "freeze", "score") if context.stage == "run" else (context.stage,)
        )
        result = {}
        for stage in stages:
            if stage == "fit":
                result = run_k562_transfer_fit(
                    prepared, fits, fit_settings, device=context.device, resume=context.resume
                )
            elif stage == "replay":
                if include_adapert:
                    result = _replay(context, prepared, fits)
            elif stage == "freeze":
                result = freeze_k562_selection(
                    prepared, fits, allow_missing_adapert=not include_adapert
                )
            else:
                result = score_k562_transfer(
                    prepared, fits, context.output / "scores", score_settings, test_access=True
                )
    print(json.dumps(json_ready(result), indent=2, allow_nan=False))

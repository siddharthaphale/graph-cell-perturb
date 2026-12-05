"""Load experiment settings and derive portable runtime locations."""

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

from graphperturb.utils.paths import CONFIG_DIR, require_repository_resources


@dataclass
class ExperimentContext:
    """Keep the resolved configuration and explicit command-line overrides together."""

    name: str
    config_path: Path
    settings: dict[str, Any]
    seed: int | None
    stage: str
    output: Path
    resume: bool = False

    def path(self, value: str | Path) -> Path:
        """Resolve an input location beside the experiment configuration.

        Args:
            value (str | Path): Absolute location or path relative to the YAML file.

        Returns:
            Path: Absolute filesystem location.
        """
        path = Path(value).expanduser()
        return path.resolve() if path.is_absolute() else (self.config_path.parent / path).resolve()

    @cached_property
    def device(self) -> str:
        """Resolve the configured backend without silently changing explicit requests.

        Returns:
            str: CUDA when automatically available, otherwise CPU.
        """
        import torch

        requested = self.settings.get("runtime", {}).get("device", "auto")
        if requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if requested == "cpu":
            return "cpu"
        if isinstance(requested, str) and (requested == "cuda" or requested.startswith("cuda:")):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "The configured CUDA backend is unavailable; set runtime.device."
                )
            return requested
        raise ValueError("runtime.device must be auto, cpu, cuda, or cuda:<index>.")

    def begin(self) -> None:
        """Claim the run directory and record resolved settings before computation.

        Returns:
            None: Save configuration and runtime identity, or reject an incompatible run.
        """
        from graphperturb.utils.artifacts import save_run_metadata

        device = self.device
        record = {
            "experiment": self.name,
            "settings": self.settings,
            "optimization_seed_override": self.seed,
        }
        config_file = self.output / "resolved_settings.json"
        if self.output.exists() and any(self.output.iterdir()):
            saved = json.loads(config_file.read_text()) if config_file.is_file() else None
            if saved != record:
                raise FileExistsError(f"Existing output has different settings: {self.output}")
            if self.stage == "run" and not self.resume:
                raise FileExistsError(
                    f"Output already exists: {self.output}. Use a fresh configuration name "
                    "or an explicitly supported --resume operation."
                )
        else:
            self.output.mkdir(parents=True, exist_ok=True)
            with config_file.open("x") as stream:
                json.dump(record, stream, indent=2, allow_nan=False)
                stream.write("\n")
            save_run_metadata(self.output)
        runtime_file = self.output / "runtime.json"
        runtime = {"device": device}
        if runtime_file.exists() and json.loads(runtime_file.read_text()) != runtime:
            raise ValueError("The recorded device differs; use a fresh run directory.")
        runtime_file.write_text(json.dumps(runtime, indent=2) + "\n")
        print(
            f"Experiment: {self.name}\nStage: {self.stage}\nDevice: {device}\nOutput: {self.output}"
        )
        with (self.output / "invocations.jsonl").open("a") as stream:
            stream.write(
                json.dumps({"stage": self.stage, "utc": datetime.now(UTC).isoformat()}) + "\n"
            )


def load_experiment(
    name: str,
    argv: list[str] | None = None,
    *,
    stages: tuple[str, ...] = ("run",),
    allow_resume: bool = True,
) -> ExperimentContext:
    """Parse a minimal CLI and read a complete experiment configuration.

    Args:
        name (str): Experiment identifier and default YAML basename.
        argv (list[str] | None): Arguments, or the process argument vector.
        stages (tuple[str, ...]): Supported independent stages, including run when available.
        allow_resume (bool): Whether the workflow implements compatible continuation.

    Returns:
        ExperimentContext: Configuration and runtime locations without creating outputs.
    """
    parser = argparse.ArgumentParser(
        description=name.replace("_", " ").capitalize(),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_arguments(parser, name, stages, allow_resume)
    return _load_context(parser, parser.parse_args(argv))


def load_comparison(
    comparisons: dict[str, tuple[str, ...]],
    argv: list[str] | None = None,
    *,
    no_resume: tuple[str, ...] = (),
) -> ExperimentContext:
    """Select a related comparison and parse its supported experiment stages.

    Args:
        comparisons (dict[str, tuple[str, ...]]): Experiment names and supported stages.
        argv (list[str] | None): Arguments, or the process argument vector.
        no_resume (tuple[str, ...]): Comparisons without compatible continuation.

    Returns:
        ExperimentContext: Selected experiment with its own configuration and runtime paths.
    """
    parser = argparse.ArgumentParser(description="Run a comparison in this experiment family.")
    commands = parser.add_subparsers(dest="comparison", required=True)
    for name, stages in comparisons.items():
        command = commands.add_parser(
            name,
            help=name.replace("_", " ").capitalize(),
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        _add_arguments(command, name, stages, name not in no_resume)
    return _load_context(parser, parser.parse_args(argv))


def _add_arguments(
    parser: argparse.ArgumentParser,
    name: str,
    stages: tuple[str, ...],
    allow_resume: bool,
) -> None:
    """Attach the shared command-line options to one experiment parser.

    Args:
        parser (argparse.ArgumentParser): Parser or comparison subparser to configure.
        name (str): Experiment identifier and default configuration basename.
        stages (tuple[str, ...]): Supported independent execution stages.
        allow_resume (bool): Whether matching saved work can be continued.

    Returns:
        None: Register explicit experiment arguments.
    """
    parser.set_defaults(experiment=name)
    parser.add_argument(
        "stage", nargs="?", choices=stages, default="run" if "run" in stages else stages[0]
    )
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / f"{name}.yaml")
    parser.add_argument("--seed", type=int, help="Override optimisation randomness only.")
    parser.add_argument("--repeats", type=int, help="Number of paired repetitions for a new run.")
    parser.add_argument("--device", help="Execution device: auto, cpu, or cuda[:index].")
    parser.add_argument("--output", type=Path, help="Explicit fresh run directory.")
    if allow_resume:
        parser.add_argument("--resume", action="store_true", help="Continue matching saved work.")


def _load_context(parser: argparse.ArgumentParser, args: argparse.Namespace) -> ExperimentContext:
    """Resolve one parsed command without loading research data or creating outputs.

    Args:
        parser (argparse.ArgumentParser): Parser reporting invalid argument values.
        args (argparse.Namespace): Parsed experiment name, stage and overrides.

    Returns:
        ExperimentContext: Validated configuration and resolved runtime locations.
    """
    require_repository_resources()
    name = args.experiment
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative.")

    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be positive.")

    from graphperturb.utils.configuration_io import read_experiment_configuration

    config_path = args.config.expanduser().resolve()
    overrides = {} if args.repeats is None else {"repeats": args.repeats}
    settings = read_experiment_configuration(
        config_path, name, overrides=overrides
    )
    declared = settings.get("experiment", name)
    if declared != name:
        raise ValueError(f"Configuration declares {declared!r}, expected {name!r}.")
    runtime = settings.get("runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError("runtime must be a mapping.")
    if args.device is not None:
        runtime = {**runtime, "device": args.device}
        settings["runtime"] = runtime
    output_root = Path(runtime.get("output_root", "../results/runs")).expanduser()
    if not output_root.is_absolute():
        output_root = config_path.parent / output_root
    seed_label = "configured"
    if args.seed is not None:
        seed_label = f"seed{args.seed}"
    output = (
        args.output.expanduser().resolve() if args.output is not None
        else output_root.resolve() / config_path.stem / seed_label
    )
    return ExperimentContext(
        name, config_path, settings, args.seed, args.stage, output,
        getattr(args, "resume", False),
    )

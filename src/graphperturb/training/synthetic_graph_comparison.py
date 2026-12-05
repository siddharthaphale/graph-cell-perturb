"""Qualify learned residual references before a fresh synthetic graph comparison."""

import hashlib
import json
import multiprocessing
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import torch
from pydantic import Field, PositiveInt, model_validator
from torch import nn

from graphperturb.metrics.synthetic_systems import (
    paired_t_interval,
    row_rmse,
    training_mean_rmse,
)
from graphperturb.training.synthetic_graph_systems import (
    GRAPH_ARMS,
    SyntheticSystemSettings,
    arm_inputs,
    build_synthetic_model,
    generate_synthetic_system,
    resolve_synthetic_seeds,
    settings_sha256,
    subset_split,
    synthetic_arrays,
    write_json,
)
from graphperturb.utils.validation import StrictModel

ARMS = (*GRAPH_ARMS, "target_local_mlp", "graph_summary_mlp", "target_conditioned_mlp")
Arm = Literal[
    "correct_graph",
    "rewired_graph",
    "nodewise_graph",
    "target_local_mlp",
    "graph_summary_mlp",
    "target_conditioned_mlp",
]


class SyntheticComparisonSettings(StrictModel):
    """Declare the generator, residual references and complete qualification matrix."""

    systems: SyntheticSystemSettings = Field(default_factory=SyntheticSystemSettings)
    evaluation_streams: Annotated[list[PositiveInt], Field(min_length=3, max_length=3)] = Field(default_factory=lambda: [14, 15, 16])
    dense_width: PositiveInt = 32
    development_rows: list[PositiveInt] = Field(default_factory=lambda: [512, 2048])
    evaluation_rows: PositiveInt = 512
    laws: list[Literal["neighbour", "interaction", "local"]] = Field(default_factory=lambda: ["neighbour", "interaction", "local"])
    qualification_threshold: Annotated[float, Field(gt=0, lt=1)] = 0.1
    confidence: Annotated[float, Field(gt=0, lt=1)] = 0.95

    @model_validator(mode="after")
    def validate_design(self) -> Self:
        """Require balanced sizes and disjoint development/evaluation seed streams.

        Returns:
            Self: Validated design with a complete local-law qualification.
        """
        seeds = self.systems.seeds
        existing = {seeds.system_stream, seeds.rewire_stream, seeds.optimizer_stream}
        if len(set(self.evaluation_streams)) != 3 or existing.intersection(self.evaluation_streams):
            raise ValueError("Evaluation streams must be distinct and fresh.")
        if self.development_rows != sorted(set(self.development_rows)):
            raise ValueError("Development sizes must increase strictly.")
        if len(self.laws) != 3 or set(self.laws) != {"neighbour", "interaction", "local"}:
            raise ValueError("Evaluation must retain all three declared response laws.")
        generator = self.systems.generator
        for size in [*self.development_rows, self.evaluation_rows]:
            if size > generator.training_rows or size % generator.nodes:
                raise ValueError("Training sizes must be available and balanced over targets.")
        if self.evaluation_rows not in self.development_rows:
            raise ValueError("Qualification must include the evaluation training size.")
        if seeds.development_systems < 2 or seeds.evaluation_systems < 2:
            raise ValueError("Qualification and system intervals require at least two systems.")
        return self


class SyntheticComparisonJob(StrictModel):
    """Bind one fit to a phase, model, optimizer seed and immutable settings."""

    settings: SyntheticComparisonSettings
    phase: Literal["development", "evaluation"]
    system_index: Annotated[int, Field(strict=True, ge=0)]
    law: Literal["local", "neighbour", "interaction"]
    training_rows: PositiveInt
    arm: Arm
    learning_rate: Annotated[float, Field(gt=0)]
    seed_index: Annotated[int, Field(strict=True, ge=0)]
    caps: list[PositiveInt]
    output: Path

    @model_validator(mode="after")
    def validate_identity(self) -> Self:
        """Reject undeclared worlds, optimizer seeds, sample sizes and fitting caps.

        Returns:
            Self: A job belonging to the declared development or evaluation matrix.
        """
        seeds = self.settings.systems.seeds
        if self.phase == "development":
            eligible = range(seeds.development_systems)
            rows = self.settings.development_rows
            if self.law != "local":
                raise ValueError("Development qualification uses the local law only.")
        else:
            eligible = range(
                seeds.development_systems, seeds.development_systems + seeds.evaluation_systems
            )
            rows = [self.settings.evaluation_rows]
        if self.system_index not in eligible or self.seed_index >= seeds.optimizer_seeds_per_system:
            raise ValueError("World or optimizer seed lies outside the declared phase.")
        fitting = self.settings.systems.fitting
        if self.training_rows not in rows or self.learning_rate not in fitting.learning_rates:
            raise ValueError("Fit size or learning rate was not declared.")
        if (
            not self.caps
            or self.caps != sorted(set(self.caps))
            or not set(self.caps).issubset(fitting.update_caps)
        ):
            raise ValueError("Fit caps must be increasing declared values.")
        return self


class ResidualResponseMLP(nn.Module):
    """Learn a linear full-state response and a nonlinear residual from named inputs."""

    def __init__(self, nodes: int, features: int, outputs: int, width: int) -> None:
        """Initialize both learned paths without any response-generator parameters.

        Args:
            nodes (int): Full-state dimension.
            features (int): Residual-head input dimension.
            outputs (int): Number of response outputs.
            width (int): Shared hidden width of both nonlinear layers.

        Returns:
            None: Initialize ordinary trainable linear layers and SiLU activations.
        """
        super().__init__()
        self.linear = nn.Linear(nodes, outputs, bias=False)
        self.head = nn.Sequential(
            nn.Linear(features, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, outputs),
        )

    def forward(self, state: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Add learned linear and nonlinear response predictions.

        Args:
            state (torch.Tensor): Full cellular state [rows, nodes].
            features (torch.Tensor): Declared residual inputs [rows, features].

        Returns:
            torch.Tensor: Predicted responses [rows, outputs].
        """
        return self.linear(state) + self.head(features)


def comparison_inputs(arrays: dict, arm: str) -> tuple[torch.Tensor, ...]:
    """Construct explicit inputs, giving graph summaries only to the named arm.

    Args:
        arrays (dict): Arrays from the retained synthetic generator.
        arm (str): One declared graph or residual arm.

    Returns:
        tuple[torch.Tensor, ...]: Graph inputs or full-state and residual-feature tensors.
    """
    if arm in GRAPH_ARMS:
        return arm_inputs(arrays, arm)
    state = arrays["mean"]
    target = arrays["target"]
    amplitude = arrays["fingerprint"][:, -1:]
    local = state[np.arange(len(state)), arrays["target_index"]][:, None]
    if arm == "target_local_mlp":
        features = np.concatenate([local, amplitude], axis=1)
    elif arm == "graph_summary_mlp":
        features = np.concatenate([local, amplitude, arrays["summary"][:, -1:]], axis=1)
    elif arm == "target_conditioned_mlp":
        features = np.concatenate([state, target, amplitude, local], axis=1)
    else:
        raise ValueError(f"Unknown synthetic comparison arm: {arm}")
    return tuple(
        torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32) for a in (state, features)
    )


def phase_systems(settings: SyntheticComparisonSettings, phase: str) -> SyntheticSystemSettings:
    """Select original development streams or fresh evaluation streams.

    Args:
        settings (SyntheticComparisonSettings): Complete declared design.
        phase (str): Development or evaluation.

    Returns:
        SyntheticSystemSettings: Validated generator/model settings for this phase.
    """
    payload = settings.systems.model_dump(mode="json")
    if phase == "evaluation":
        for name, stream in zip(
            ("system_stream", "rewire_stream", "optimizer_stream"),
            settings.evaluation_streams,
            strict=True,
        ):
            payload["seeds"][name] = stream
    elif phase != "development":
        raise ValueError("Unknown phase.")
    return SyntheticSystemSettings.model_validate(payload)


def source_identity() -> dict[str, str]:
    """Hash the implementation used by the synthetic comparison.

    Returns:
        dict[str, str]: Package-relative source files and SHA-256 values.
    """
    package = Path(__file__).resolve().parents[1]
    names = (
        "training/synthetic_graph_comparison.py",
        "training/synthetic_graph_systems.py",
        "metrics/synthetic_systems.py",
        "models/mean_response.py",
        "models/biological_expression_graph.py",
        "graphs/expression_biology.py",
        "graphs/gene_networks.py",
        "utils/validation.py",
    )
    return {name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in names}


def preserve_source(output: Path) -> dict:
    """Record and verify implementation and runtime identities beside a run.

    Args:
        output (Path): Run directory.

    Returns:
        dict: Source hashes and runtime versions, checked on repeated access.
    """
    identity = {
        "files": source_identity(),
        "packages": {name: version(name) for name in ("torch", "numpy", "scipy", "pydantic")},
    }
    path = output / "source_identity.json"
    if path.exists():
        record = json.loads(path.read_text())
        if record != identity:
            raise ValueError("Implementation or runtime changed; use a new output directory.")
        return record
    output.mkdir(parents=True, exist_ok=True)
    write_json(path, identity)
    return identity


def _predict(model: nn.Module, inputs: tuple[torch.Tensor, ...]) -> np.ndarray:
    """Predict a fixed array without gradients.

    Args:
        model (nn.Module): Fitted model.
        inputs (tuple[torch.Tensor, ...]): Aligned model inputs.

    Returns:
        np.ndarray: Finite CPU predictions.
    """
    model.eval()
    with torch.no_grad():
        result = model(*inputs).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite model prediction.")
    return result


def fit_resumable(
    model: nn.Module,
    inputs: dict,
    responses: dict,
    job: SyntheticComparisonJob,
    seed: int,
    stop_after: int | None = None,
) -> dict | None:
    """Fit one model while retaining optimizer and all relevant random states.

    Args:
        model (nn.Module): Fresh model with deterministic initialization.
        inputs (dict): Training/validation and optional held input tuples.
        responses (dict): Training and validation responses only.
        job (SyntheticComparisonJob): Optimizer and output settings.
        seed (int): Paired minibatch seed.
        stop_after (int | None): Fixture-only interruption update.

    Returns:
        dict | None: Per-cap records or None for a deliberate fixture interruption.
    """
    output = job.output
    output.mkdir(parents=True, exist_ok=True)
    fitting = job.settings.systems.fitting
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=job.learning_rate, weight_decay=fitting.weight_decay
    )
    generator = torch.Generator().manual_seed(seed)
    target = torch.as_tensor(responses["training"], dtype=torch.float32)
    step, trajectory, best = 0, [], {cap: None for cap in job.caps}
    resume = output / "resume.pt"
    elapsed = 0.0
    if resume.exists():
        saved = torch.load(resume, weights_only=False)
        if saved["job_sha256"] != settings_sha256(job):
            raise ValueError("Resumption settings do not match saved fit.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["batch_rng"])
        torch.set_rng_state(saved["torch_rng"])
        random.setstate(saved["python_rng"])
        step, trajectory, best, elapsed = (
            saved[k] for k in ("step", "trajectory", "best", "elapsed")
        )
    started = time.perf_counter() - elapsed

    def validate() -> None:
        """Record finite validation and fitting errors and eligible best states.

        Returns:
            None: Update the trajectory and cap-specific best states.
        """
        error = row_rmse(_predict(model, inputs["validation"]), responses["validation"])
        fit_error = row_rmse(_predict(model, inputs["training"]), responses["training"])
        trajectory.append({"step": step, "validation_rmse": error, "fitting_rmse": fit_error})
        for cap in job.caps:
            if step <= cap and (best[cap] is None or error < best[cap]["rmse"]):
                best[cap] = {"step": step, "rmse": error, "state": deepcopy(model.state_dict())}

    def save_resume() -> None:
        """Atomically preserve the complete final or interrupted optimization state.

        Returns:
            None: Write resumable optimizer, model and random states.
        """
        temporary = output / "resume.pt.tmp"
        torch.save(
            {
                "job_sha256": settings_sha256(job),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "batch_rng": generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "step": step,
                "trajectory": trajectory,
                "best": best,
                "elapsed": time.perf_counter() - started,
            },
            temporary,
        )
        temporary.replace(resume)

    if not trajectory:
        validate()
    while step < max(job.caps):
        if stop_after is not None and step >= stop_after:
            save_resume()
            return None
        model.train()
        ids = torch.randint(len(target), (fitting.batch_size,), generator=generator)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(*(x[ids] for x in inputs["training"]))
        loss = (prediction - target[ids]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite fitting loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), fitting.gradient_clip, error_if_nonfinite=True
        )
        optimizer.step()
        step += 1
        if step % fitting.validation_every == 0 or step == max(job.caps):
            validate()
        if step % fitting.resume_every == 0 or step == max(job.caps):
            save_resume()
    records = {}
    for cap in job.caps:
        record = best[cap]
        torch.save(record["state"], output / f"best_{cap}.pt")
        model.load_state_dict(torch.load(output / f"best_{cap}.pt", weights_only=True))
        predictions = {name: _predict(model, values) for name, values in inputs.items()}
        restored = row_rmse(predictions["validation"], responses["validation"])
        if abs(restored - record["rmse"]) > 1e-6:
            raise ValueError("Restored validation predictions differ.")
        np.savez(output / f"predictions_{cap}.npz", **predictions)
        records[str(cap)] = {"best_step": record["step"], "validation_rmse": restored}
    write_json(output / "trajectory.json", trajectory)
    return {
        "caps": records,
        "seconds": time.perf_counter() - started,
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def run_synthetic_job(job: SyntheticComparisonJob) -> dict:
    """Generate one declared world and fit its named prediction arm.

    Args:
        job (SyntheticComparisonJob): Complete fit specification.

    Returns:
        dict: Saved validation, reference and fitting summaries.
    """
    torch.set_num_threads(1)
    job.output.mkdir(parents=True, exist_ok=True)
    identity = settings_sha256(job)
    summary_path = job.output / "summary.json"
    if summary_path.exists():
        result = json.loads(summary_path.read_text())
        if result["job_sha256"] != identity:
            raise ValueError("Existing fit has different settings.")
        return result
    systems = phase_systems(job.settings, job.phase)
    seeds = resolve_synthetic_seeds(systems.seeds)
    system = generate_synthetic_system(systems, seeds, job.system_index)
    seed = seeds[job.system_index]["optimizer"][job.seed_index]
    random.seed(seed)
    torch.manual_seed(seed)
    arrays = {
        "training": synthetic_arrays(
            system,
            subset_split(system.splits["training"], job.training_rows),
            job.law,
            systems.generator,
        ),
        "validation": synthetic_arrays(
            system, system.splits["validation"], job.law, systems.generator
        ),
    }
    inputs = {name: comparison_inputs(value, job.arm) for name, value in arrays.items()}
    if job.phase == "evaluation":
        held = synthetic_arrays(system, system.splits["held"], job.law, systems.generator)
        inputs["held"] = comparison_inputs(held, job.arm)
    if job.arm in GRAPH_ARMS:
        model = build_synthetic_model(job.arm, system, systems, seed)
    else:
        model = ResidualResponseMLP(
            systems.generator.nodes,
            inputs["training"][1].shape[1],
            systems.generator.output_genes,
            job.settings.dense_width,
        )
    result = fit_resumable(model, inputs, {k: v["response"] for k, v in arrays.items()}, job, seed)
    summary = {
        "job_sha256": identity,
        "job": job.model_dump(mode="json"),
        "seeds": seeds[job.system_index],
        "reference": training_mean_rmse(
            arrays["training"]["response"], arrays["validation"]["response"]
        ),
        **result,
    }
    write_json(job.output / "settings.json", job.model_dump(mode="json"))
    write_json(summary_path, summary)
    return summary


def run_jobs(jobs: list[SyntheticComparisonJob], workers: int) -> list[dict]:
    """Run a bounded single-thread process pool and preserve deterministic ordering.

    Args:
        jobs (list[SyntheticComparisonJob]): Independent fits.
        workers (int): Explicit measured worker limit.

    Returns:
        list[dict]: Fit results in declared order.
    """
    if not jobs or not 1 <= workers <= jobs[0].settings.systems.max_workers:
        raise ValueError("Worker count is outside the declared limit.")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    if workers == 1:
        return [run_synthetic_job(job) for job in jobs]
    results = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {pool.submit(run_synthetic_job, job): index for index, job in enumerate(jobs)}
        for done, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()
            print(f"Completed {done}/{len(jobs)} fits", flush=True)
    return [results[index] for index in range(len(jobs))]


def make_jobs(
    settings: SyntheticComparisonSettings, phase: str, output: Path, procedure: dict | None = None
) -> list[SyntheticComparisonJob]:
    """Construct the exact development or frozen evaluation matrix without generating data.

    Args:
        settings (SyntheticComparisonSettings): Scientific settings.
        phase (str): Development or evaluation.
        output (Path): Fresh matrix directory.
        procedure (dict | None): Required frozen evaluation selection.

    Returns:
        list[SyntheticComparisonJob]: Explicit deterministic fit specifications.
    """
    seed_settings = settings.systems.seeds
    development = phase == "development"
    if not development and (procedure is None or not procedure["qualified"]):
        raise ValueError("Evaluation requires complete development qualification.")
    indices = (
        range(seed_settings.development_systems)
        if development
        else range(
            seed_settings.development_systems,
            seed_settings.development_systems + seed_settings.evaluation_systems,
        )
    )
    sizes = settings.development_rows if development else [settings.evaluation_rows]
    laws = ["local"] if development else settings.laws
    jobs = []
    for index in indices:
        for size in sizes:
            for law in laws:
                for arm in ARMS:
                    family = "graph" if arm in GRAPH_ARMS else arm
                    rates = (
                        settings.systems.fitting.learning_rates
                        if development
                        else [procedure["learning_rates"][family]]
                    )
                    caps = (
                        settings.systems.fitting.update_caps if development else [procedure["cap"]]
                    )
                    for rate in rates:
                        for seed in range(seed_settings.optimizer_seeds_per_system):
                            path = (
                                output
                                / "fits"
                                / f"system_{index}"
                                / f"{law}_n{size}"
                                / arm
                                / f"lr{rate}_seed{seed}"
                            )
                            jobs.append(
                                SyntheticComparisonJob(
                                    settings=settings,
                                    phase=phase,
                                    system_index=index,
                                    law=law,
                                    training_rows=size,
                                    arm=arm,
                                    learning_rate=rate,
                                    seed_index=seed,
                                    caps=caps,
                                    output=path,
                                )
                            )
    return jobs


def qualify(settings: SyntheticComparisonSettings, records: list[dict]) -> dict:
    """Select learning rates and require every arm/world/size to pass the same gate.

    Args:
        settings (SyntheticComparisonSettings): Fixed development design.
        records (list[dict]): Complete development fit records.

    Returns:
        dict: Smallest passing cap, selected rates and explicit qualification rows.
    """
    expected = make_jobs(settings, "development", Path("unused"))

    def keys(job: dict) -> tuple:
        """Identify one declared validation fit independently of its output path.

        Args:
            job (dict): Serialized fit identity.

        Returns:
            tuple: World, training size, arm, learning rate and optimizer index.
        """
        return (
            job["system_index"],
            job["training_rows"],
            job["arm"],
            job["learning_rate"],
            job["seed_index"],
        )

    if sorted(keys(record["job"]) for record in records) != sorted(
        keys(j.model_dump()) for j in expected
    ):
        raise ValueError("Development fit matrix is incomplete or duplicated.")
    attempts = []
    for cap in settings.systems.fitting.update_caps:
        chosen = {}
        for family in ("graph", *ARMS[3:]):
            arms = GRAPH_ARMS if family == "graph" else [family]
            means = {
                rate: float(
                    np.mean(
                        [
                            r["caps"][str(cap)]["validation_rmse"]
                            for r in records
                            if r["job"]["arm"] in arms and r["job"]["learning_rate"] == rate
                        ]
                    )
                )
                for rate in settings.systems.fitting.learning_rates
            }
            chosen[family] = min(means, key=means.get)
        rows = []
        for index in range(settings.systems.seeds.development_systems):
            for size in settings.development_rows:
                for arm in ARMS:
                    rate = chosen["graph" if arm in GRAPH_ARMS else arm]
                    selected = [
                        r
                        for r in records
                        if r["job"]["system_index"] == index
                        and r["job"]["training_rows"] == size
                        and r["job"]["arm"] == arm
                        and r["job"]["learning_rate"] == rate
                    ]
                    ratio = float(
                        np.mean(
                            [
                                r["caps"][str(cap)]["validation_rmse"] / r["reference"]
                                for r in selected
                            ]
                        )
                    )
                    rows.append(
                        {
                            "system": index,
                            "rows": size,
                            "arm": arm,
                            "relative_rmse": ratio,
                            "passed": ratio <= settings.qualification_threshold,
                        }
                    )
        attempt = {
            "cap": cap,
            "learning_rates": chosen,
            "rows": rows,
            "qualified": all(row["passed"] for row in rows),
        }
        attempts.append(attempt)
        if attempt["qualified"]:
            return attempt | {"attempts": attempts}
    return {"qualified": False, "attempts": attempts}


def develop(settings: SyntheticComparisonSettings, output: Path, workers: int) -> dict:
    """Run only original development systems and record qualification and timing.

    Args:
        settings (SyntheticComparisonSettings): Scientific design.
        output (Path): Isolated development directory.
        workers (int): Bounded workers measured on the execution host.

    Returns:
        dict: Qualification result and measured matrix timing.
    """
    preserve_source(output)
    write_json(output / "settings.json", settings.model_dump(mode="json"))
    started = time.perf_counter()
    records = run_jobs(make_jobs(settings, "development", output), workers)
    result = {
        "settings_sha256": settings_sha256(settings),
        "selection": qualify(settings, records),
        "records": records,
        "workers": workers,
        "seconds": time.perf_counter() - started,
    }
    write_json(output / "development.json", result)
    return result


def freeze(settings: SyntheticComparisonSettings, development: Path, output: Path) -> dict:
    """Freeze a completely qualified procedure before any fresh evaluation generation.

    Args:
        settings (SyntheticComparisonSettings): Unchanged scientific settings.
        development (Path): Completed development directory.
        output (Path): New frozen procedure JSON.

    Returns:
        dict: Qualified settings, source identity and resolved fresh seed records.
    """
    result = json.loads((development / "development.json").read_text())
    if result["settings_sha256"] != settings_sha256(settings):
        raise ValueError("Development settings differ from requested procedure.")
    selection = qualify(settings, result["records"])
    if not selection["qualified"]:
        raise ValueError("Every-arm development qualification failed; evaluation remains blocked.")
    source = preserve_source(development)["files"]
    procedure = selection | {
        "settings_sha256": settings_sha256(settings),
        "source": source,
        "development_sha256": hashlib.sha256(
            (development / "development.json").read_bytes()
        ).hexdigest(),
        "frozen_utc": datetime.now(UTC).isoformat(),
        "evaluation_seeds": resolve_synthetic_seeds(phase_systems(settings, "evaluation").seeds),
    }
    if output.exists():
        raise FileExistsError("A frozen procedure cannot be overwritten.")
    write_json(output, procedure)
    return procedure


def evaluate(
    settings: SyntheticComparisonSettings, procedure: dict, output: Path, workers: int
) -> dict:
    """Fit the frozen fresh-world matrix without inspecting held outcomes.

    Args:
        settings (SyntheticComparisonSettings): Frozen design.
        procedure (dict): Qualified frozen procedure.
        output (Path): Isolated evaluation directory.
        workers (int): Bounded workers on the execution host.

    Returns:
        dict: Completion count and timing, with no held scores.
    """
    if (
        procedure["settings_sha256"] != settings_sha256(settings)
        or procedure["source"] != source_identity()
    ):
        raise ValueError("Frozen settings or source no longer match.")
    preserve_source(output)
    write_json(output / "settings.json", settings.model_dump(mode="json"))
    write_json(output / "procedure.json", procedure)
    jobs = make_jobs(settings, "evaluation", output, procedure)
    started = time.perf_counter()
    results = run_jobs(jobs, workers)
    record = {"fits": len(results), "workers": workers, "seconds": time.perf_counter() - started}
    write_json(output / "completion.json", record)
    return record


def score(settings: SyntheticComparisonSettings, output: Path) -> dict:
    """Score every saved fresh prediction and form seed-averaged paired world intervals.

    Args:
        settings (SyntheticComparisonSettings): Exact frozen design.
        output (Path): Completed evaluation directory.

    Returns:
        dict: Per-fit scores and all correct-graph paired contrasts by mechanism.
    """
    procedure = json.loads((output / "procedure.json").read_text())
    if (
        procedure["settings_sha256"] != settings_sha256(settings)
        or procedure["source"] != source_identity()
    ):
        raise ValueError("Scoring source or settings differ from the freeze.")
    jobs = make_jobs(settings, "evaluation", output, procedure)
    if not (output / "completion.json").exists():
        raise ValueError("Evaluation matrix is incomplete.")
    rows = []
    systems = phase_systems(settings, "evaluation")
    seeds = resolve_synthetic_seeds(systems.seeds)
    cache = {}
    for job in jobs:
        if job.system_index not in cache:
            cache[job.system_index] = generate_synthetic_system(systems, seeds, job.system_index)
        system = cache[job.system_index]
        truth = synthetic_arrays(system, system.splits["held"], job.law, systems.generator)[
            "response"
        ]
        training = synthetic_arrays(
            system,
            subset_split(system.splits["training"], job.training_rows),
            job.law,
            systems.generator,
        )["response"]
        with np.load(job.output / f"predictions_{procedure['cap']}.npz") as data:
            error = row_rmse(data["held"], truth)
        rows.append(
            {
                "system": job.system_index,
                "law": job.law,
                "arm": job.arm,
                "seed": job.seed_index,
                "rmse": error,
                "reference": training_mean_rmse(training, truth),
            }
        )
    contrasts, absolute = {}, {}
    for law in settings.laws:
        means = {
            arm: [
                float(
                    np.mean(
                        [
                            r["rmse"]
                            for r in rows
                            if r["law"] == law and r["arm"] == arm and r["system"] == index
                        ]
                    )
                )
                for index in cache
            ]
            for arm in ARMS
        }
        absolute[law] = {
            arm: paired_t_interval(values, settings.confidence) for arm, values in means.items()
        }
        pairs = [("correct_graph", arm) for arm in ARMS if arm != "correct_graph"]
        pairs += [("graph_summary_mlp", "target_local_mlp")]
        contrasts[law] = {
            f"{first}_vs_{second}": paired_t_interval(
                np.asarray(means[second]) - means[first], settings.confidence
            )
            for first, second in pairs
        }
    primary = contrasts["neighbour"]
    passed = all(
        primary[f"correct_graph_vs_{arm}"]["lower"] > 0
        for arm in ("nodewise_graph", "rewired_graph")
    )
    result = {
        "rows": rows,
        "absolute": absolute,
        "contrasts": contrasts,
        "neighbour_criterion_met": passed,
        "uncertainty_unit": "independent generated world",
    }
    write_json(output / "scores.json", result)
    return result

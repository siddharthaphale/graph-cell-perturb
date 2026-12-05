"""Qualify retained graph models on independent nonlinear regulatory fixtures."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from typing import Self

import numpy as np
import polars as pl
import torch
from pydantic import Field, NonNegativeFloat, PositiveFloat, PositiveInt, model_validator

from graphperturb.models.biological_expression_graph import BiologicalExpressionGraphSettings
from graphperturb.models.mean_response import (
    GraphMeanResponse,
    GraphMeanResponseSettings,
    MeanResponseMLP,
    MeanResponseMLPSettings,
)
from graphperturb.graphs.expression_biology import (
    ExpressionBiologyGraph,
    rewire_expression_biology_graph,
)
from graphperturb.utils.validation import StrictModel


class FixedNetworkSettings(StrictModel):
    """Declare computational controls for the two fixed nonlinear response laws."""

    nodes: PositiveInt = 16
    in_out_degree: PositiveInt = 3
    output_genes: PositiveInt = 6
    sizes: dict[str, PositiveInt] = Field(default_factory=lambda: {
        "fitting": 256, "validation": 256, "test": 1024,
    })
    graph_settings: dict[str, PositiveInt] = Field(default_factory=lambda: {
        "hidden": 16, "layers": 2, "context_dim": 16, "response_hidden_dim": 24,
    })
    mlp_hidden: PositiveInt = 64
    learning_rates: list[PositiveFloat] = Field(default_factory=lambda: [0.001, 0.0001])
    weight_decay: NonNegativeFloat = 0.0001
    steps: PositiveInt = 1500
    validation_every: PositiveInt = 50
    batch_size: PositiveInt = 64
    gradient_clip: PositiveFloat = 5.0
    ridge_penalties: list[PositiveFloat] = Field(default_factory=lambda: [0.01, 0.1, 1.0, 10.0, 100.0])
    memorization: dict = Field(default_factory=lambda: {
        "states": 2, "targets": 2, "steps": 2000, "learning_rate": 0.001,
        "threshold_relative_rmse": 0.01,
    })

    @model_validator(mode="after")
    def validate_design(self) -> Self:
        """Reject invalid graph dimensions or incomplete fitting checkpoints."""
        if self.in_out_degree >= self.nodes or self.output_genes > self.nodes:
            raise ValueError("Fixed-network graph dimensions are inconsistent.")
        if set(self.sizes) != {"fitting", "validation", "test"}:
            raise ValueError("Fixed-network preparation requires three independent partitions.")
        if not self.learning_rates or len(set(self.learning_rates)) != len(self.learning_rates):
            raise ValueError("Learning rates must be nonempty and unique.")
        if not self.ridge_penalties or self.steps % self.validation_every:
            raise ValueError("Ridge candidates and aligned validation checkpoints are required.")
        return self


def optimization_indices(settings: dict) -> list[int]:
    """Read optimizer identities from a generated or archived fixed-network contract."""
    indices = sorted(
        int(name.removeprefix("optimization_"))
        for name in settings["seeds"] if name.startswith("optimization_")
    )
    if not indices or indices != list(range(1, len(indices) + 1)):
        raise ValueError("Optimization seeds must have consecutive one-based identities.")
    return indices


def write_json(path: Path, value: object) -> None:
    """Save finite machine-readable experiment evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare_fixed_network(output: Path, settings: dict, *, memorize: bool = False) -> None:
    """Prepare fitting fixtures or the original four-row memorization qualification."""
    torch.set_num_threads(1)
    contract = output / "contract.json"
    if not contract.exists():
        if memorize or (output.exists() and any(output.iterdir())):
            raise FileExistsError("Prepare the fixed-network design in a fresh output directory first.")
        write_json(contract, settings)
    elif json.loads(contract.read_text()) != settings:
        raise ValueError("Fixed-network settings changed; use a fresh output.")
    graph = make_graph(settings)
    if not memorize:
        if (output / "graph.json").exists():
            raise FileExistsError("Synthetic inputs are already prepared.")
        write_json(output / "graph.json", {
            "edges": graph.edge_index.tolist(),
            "symbols": graph.symbols,
            "rewires": {
                name: rewire_expression_biology_graph(
                    graph, seed=settings["seeds"][name], attempts_per_edge=50
                ).audit["rewiring"]
                for name in ("rewire_1", "rewire_2", "rewire_3")
            },
        })
        for mechanism in ("positive", "negative"):
            for split in ("fitting", "validation"):
                np.savez(output / f"{mechanism}_{split}.npz", **make_data(settings, graph, split, mechanism))
        return
    if (output / "memorization_summary.json").exists():
        raise FileExistsError("Memorization qualification is already complete.")
    data = make_data(settings, graph, "memorization", "positive")
    baseline = row_rmse(np.broadcast_to(data["response"].mean(0), data["response"].shape), data["response"])
    results = []
    for arm in ("correct", "nodewise", "dense"):
        result = fit_one(
            arm, graph, settings, settings["seeds"]["optimization_1"],
            settings["memorization"]["learning_rate"], data, data,
            output / "memorization" / arm, memorization=True,
        )
        result["relative_to_mean_rmse"] = result["fitting_rmse"] / baseline
        result["passed"] = result["relative_to_mean_rmse"] <= settings["memorization"]["threshold_relative_rmse"]
        results.append(result)
    write_json(output / "memorization_summary.json", {"baseline_rmse": baseline, "results": results})


def make_graph(settings: dict) -> ExpressionBiologyGraph:
    """Generate a regular directed graph without self-edges or duplicated edges.

    Args:
        settings (dict): Frozen dimensions and topology stream.

    Returns:
        ExpressionBiologyGraph: Fixed gene, target and directed-edge identities.
    """
    rng = np.random.default_rng(settings["seeds"]["topology"])
    n = settings["nodes"]
    # Relabel a regular circulant skeleton, then randomize by degree-preserving swaps.
    labels = rng.permutation(n)
    pairs = [
        (int(labels[i]), int(labels[(i + j + 1) % n]))
        for i in range(n)
        for j in range(settings["in_out_degree"])
    ]
    graph = ExpressionBiologyGraph(
        schema_version=2,
        expression_gene_ids=[f"gene_{i:02d}" for i in range(n)],
        response_gene_ids=[f"gene_{i:02d}" for i in range(settings["output_genes"])],
        symbols=[f"gene_{i:02d}" for i in range(n)],
        expression_index=torch.arange(n),
        edge_index=torch.tensor(pairs, dtype=torch.long).T.contiguous(),
        edge_type=torch.zeros(len(pairs), dtype=torch.long),
        drug_ids=[f"target_{i:02d}" for i in range(n)],
        drug_targets=torch.eye(n),
        audit={"source": "synthetic fixed-degree network", "seed": settings["seeds"]["topology"]},
    )
    return rewire_expression_biology_graph(
        graph, seed=settings["seeds"]["topology"], attempts_per_edge=50
    )


def response(
    state: np.ndarray,
    targets: np.ndarray,
    amplitude: np.ndarray,
    graph: ExpressionBiologyGraph,
    settings: dict,
    mechanism: str,
) -> np.ndarray:
    """Evaluate the independent nonlinear regulatory law on supplied states and targets.

    Args:
        state (np.ndarray): State coordinates [draws, nodes].
        targets (np.ndarray): Target node indices [draws].
        amplitude (np.ndarray): Independent perturbation strengths [draws].
        graph (ExpressionBiologyGraph): True directed regulatory network.
        settings (dict): Fixed response-loading stream and dimensions.
        mechanism (str): Neighbor-dependent positive or local negative control.

    Returns:
        np.ndarray: Noiseless six-gene response vectors [draws, outputs].
    """
    rng = np.random.default_rng(settings["seeds"]["response_loadings"])
    loading = rng.normal(size=settings["output_genes"])
    loading /= np.sqrt(np.mean(loading**2))
    direct = rng.normal(size=(settings["nodes"], settings["output_genes"])) / np.sqrt(
        settings["nodes"]
    )
    local = state[np.arange(len(state)), targets]
    if mechanism == "positive":
        adjacency = np.zeros((settings["nodes"], settings["nodes"]))
        source, target = graph.edge_index.numpy()
        adjacency[source, target] = 1 / settings["in_out_degree"]
        neighbor = (state @ adjacency)[np.arange(len(state)), targets]
        drive = np.tanh(neighbor + 0.25 * local)
    elif mechanism == "negative":
        drive = np.tanh(local)
    else:
        raise ValueError("Unknown mechanism.")
    return (0.8 * (amplitude * drive)[:, None] * loading[None] + 0.2 * state @ direct).astype(
        np.float32
    )


def make_data(
    settings: dict, graph: ExpressionBiologyGraph, split: str, mechanism: str
) -> dict[str, np.ndarray]:
    """Draw one independently seeded partition of complete state/perturbation inputs.

    Args:
        settings (dict): Frozen sample sizes and random streams.
        graph (ExpressionBiologyGraph): Mechanism's true network.
        split (str): Fitting, validation, test, or fitting-only memorization inputs.
        mechanism (str): Positive network or negative local regulatory mechanism.

    Returns:
        dict[str, np.ndarray]: Aligned input summaries, annotations and exact outcomes.
    """
    rng = np.random.default_rng(settings["seeds"][split])
    n = settings["nodes"]
    if split == "memorization":
        states = rng.normal(size=(2, n)).astype(np.float32)
        state = np.repeat(states, 2, axis=0)
        target_indices = np.tile(rng.choice(n, 2, replace=False), 2)
        amplitude = np.ones(4, dtype=np.float32)
    else:
        size = settings["sizes"][split]
        state = rng.normal(size=(size, n)).astype(np.float32)
        target_indices = rng.integers(n, size=size)
        amplitude = rng.uniform(0.5, 1.5, size=size).astype(np.float32)
    target = np.eye(n, dtype=np.float32)[target_indices]
    return {
        "mean": state,
        "spread": np.ones_like(state) * 0.2,
        "fingerprint": np.column_stack([target, amplitude]),
        "target": target,
        "response": response(state, target_indices, amplitude, graph, settings, mechanism),
    }


def dense_features(data: dict[str, np.ndarray], interactions: bool = False) -> np.ndarray:
    """Expose identical states, target identities and perturbation strengths to references.

    Args:
        data (dict[str, np.ndarray]): Input partition.
        interactions (bool): Include all state-by-target-by-amplitude products for ridge.

    Returns:
        np.ndarray: Raw inputs or transparent complete bilinear interaction expansion.
    """
    base = np.concatenate(
        [data["mean"], data["spread"], data["fingerprint"], data["target"]], axis=1
    )
    if interactions:
        products = (
            data["mean"][:, :, None]
            * data["target"][:, None, :]
            * data["fingerprint"][:, -1, None, None]
        )
        base = np.concatenate([base, products.reshape(len(base), -1)], axis=1)
    return base


def model_for(
    arm: str, graph: ExpressionBiologyGraph, settings: dict, seed: int
) -> torch.nn.Module:
    """Instantiate the unchanged graph or dense architecture with matched initialization.

    Args:
        arm (str): Correct, nodewise, rewired, or dense model identifier.
        graph (ExpressionBiologyGraph): Supplied matched biological graph.
        settings (dict): Frozen architecture widths and rewire seeds.
        seed (int): Common optimization initialization seed.

    Returns:
        torch.nn.Module: Existing predictor with native zero graph/message gates.
    """
    torch.manual_seed(seed)
    n = settings["nodes"]
    if arm == "dense":
        return MeanResponseMLP(
            4 * n + 1,
            settings["output_genes"],
            MeanResponseMLPSettings(hidden_dim=settings["mlp_hidden"]),
        )
    supplied = graph
    if arm.startswith("rewire_"):
        supplied = rewire_expression_biology_graph(
            graph, seed=settings["seeds"][arm], attempts_per_edge=50
        )
    architecture = settings["graph_settings"]
    return GraphMeanResponse(
        n,
        n + 1,
        settings["output_genes"],
        supplied,
        GraphMeanResponseSettings(
            response_hidden_dim=architecture["response_hidden_dim"],
            graph=BiologicalExpressionGraphSettings(
                hidden=architecture["hidden"],
                layers=architecture["layers"],
                context_dim=architecture["context_dim"],
                propagation="nodewise" if arm == "nodewise" else "biological",
            ),
        ),
    )


def row_rmse(prediction: np.ndarray, truth: np.ndarray) -> float:
    """Calculate the mean per-input root mean squared response error.

    Args:
        prediction (np.ndarray): Predicted response vectors.
        truth (np.ndarray): Exact noiseless response vectors.

    Returns:
        float: Equal-input mean of across-gene RMSE.
    """
    return float(np.sqrt(np.mean((prediction.astype(np.float64) - truth) ** 2, axis=1)).mean())


def forward(model: torch.nn.Module, data: dict[str, torch.Tensor], indices=None) -> torch.Tensor:
    """Call the unchanged predictor using either all rows or an optimization minibatch.

    Args:
        model (torch.nn.Module): Existing graph or dense response predictor.
        data (dict[str, torch.Tensor]): Prepared tensor input axes.
        indices (torch.Tensor | None): Optional sample positions.

    Returns:
        torch.Tensor: Predicted response vectors.
    """
    if indices is None:
        indices = slice(None)
    if isinstance(model, MeanResponseMLP):
        return model(data["dense"][indices])
    return model(*(data[name][indices] for name in ("mean", "spread", "fingerprint", "target")))


def tensors(data: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    """Convert validated finite fixture arrays without fitting outcome-dependent transforms.

    Args:
        data (dict[str, np.ndarray]): Generated finite, dimension-aligned arrays.

    Returns:
        dict[str, torch.Tensor]: CPU float32 input and target tensors.
    """
    return {
        name: torch.tensor(value, dtype=torch.float32)
        for name, value in {**data, "dense": dense_features(data)}.items()
    }


def fit_one(
    arm: str,
    graph: ExpressionBiologyGraph,
    settings: dict,
    seed: int,
    lr: float,
    fitting: dict,
    validation: dict,
    output: Path,
    memorization: bool = False,
) -> dict:
    """Fit one declared predictor with fitting MSE and validation-only checkpoint selection.

    Args:
        arm (str): Existing predictor/control identifier.
        graph (ExpressionBiologyGraph): Fixed mechanism graph.
        settings (dict): Frozen model and fitting settings.
        seed (int): Optimization stream shared across matched arms.
        lr (float): Declared candidate learning rate.
        fitting (dict): Generated fitting arrays.
        validation (dict): Independent validation arrays, or same four memorization rows.
        output (Path): Fresh artifact directory for this fit.
        memorization (bool): Use declared full-batch fitting-only qualification schedule.

    Returns:
        dict: Fitting/validation results, gate values and saved checkpoint identity.
    """
    output.mkdir(parents=True, exist_ok=True)
    model = model_for(arm, graph, settings, seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0 if memorization else settings["weight_decay"]
    )
    train, valid = tensors(fitting), tensors(validation)
    generator = torch.Generator().manual_seed(seed)
    steps = settings["memorization"]["steps"] if memorization else settings["steps"]
    traces, best_state, best, best_step = [], None, float("inf"), -1
    started = time.perf_counter()
    for step in range(steps + 1):
        if step:
            model.train()
            indices = (
                torch.arange(len(fitting["mean"]))
                if memorization
                else torch.randint(
                    len(fitting["mean"]), (settings["batch_size"],), generator=generator
                )
            )
            optimizer.zero_grad(set_to_none=True)
            loss = (forward(model, train, indices) - train["response"][indices]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite fitting objective.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), settings["gradient_clip"], error_if_nonfinite=True
            )
            optimizer.step()
        if step % settings["validation_every"] == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                train_error = row_rmse(forward(model, train).numpy(), fitting["response"])
                validation_error = row_rmse(forward(model, valid).numpy(), validation["response"])
            if validation_error < best:
                best, best_step, best_state = validation_error, step, deepcopy(model.state_dict())
            traces.append(
                {"step": step, "fitting_rmse": train_error, "validation_rmse": validation_error}
            )
    if best_state is None:
        raise ValueError("No finite checkpoint was selected.")
    model.load_state_dict(best_state)
    torch.save(best_state, output / "best.pt")
    with torch.no_grad():
        fit_error = row_rmse(forward(model, train).numpy(), fitting["response"])
    result = {
        "arm": arm,
        "seed": seed,
        "learning_rate": lr,
        "best_step": best_step,
        "fitting_rmse": fit_error,
        "validation_rmse": best,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": time.perf_counter() - started,
        "checkpoint_sha256": hashlib.sha256((output / "best.pt").read_bytes()).hexdigest(),
    }
    if isinstance(model, GraphMeanResponse):
        result["graph_gate"] = float(torch.tanh(model.context.graph_scale).detach())
        result["message_gates"] = [
            float(torch.tanh(layer.message_scale).detach()) for layer in model.context.layers
        ]
    pl.DataFrame(traces).write_csv(output / "trajectory.csv")
    write_json(output / "summary.json", result)
    return result

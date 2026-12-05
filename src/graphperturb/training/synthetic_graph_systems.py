"""Generate independent directed graph systems with known response mechanisms."""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Self

import numpy as np
import torch
from pydantic import (
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from torch import nn

from graphperturb.graphs.expression_biology import (
    ExpressionBiologyGraph,
    rewire_expression_biology_graph,
)
from graphperturb.models.biological_expression_graph import BiologicalExpressionGraphSettings
from graphperturb.models.mean_response import GraphMeanResponse, GraphMeanResponseSettings
from graphperturb.utils.validation import StrictModel

GRAPH_ARMS = ("correct_graph", "rewired_graph", "nodewise_graph")
SYSTEM_SUBSTREAMS = ("topology", "loadings", "training", "validation", "held", "memorization")


class SyntheticSeedSettings(StrictModel):
    """Declare the master seed, its stream identifiers and the number of systems."""

    master_seed: NonNegativeInt = 42
    optimization_seed: NonNegativeInt | None = None
    system_stream: NonNegativeInt = 4
    rewire_stream: NonNegativeInt = 5
    optimizer_stream: NonNegativeInt = 6
    development_systems: PositiveInt = 2
    evaluation_systems: PositiveInt = 8
    optimizer_seeds_per_system: PositiveInt = 1

    @model_validator(mode="after")
    def validate_streams(self) -> Self:
        """Require distinct stream identifiers.

        Returns:
            Self: Seed settings with independent streams.
        """
        streams = (self.system_stream, self.rewire_stream, self.optimizer_stream)
        if len(set(streams)) != len(streams):
            raise ValueError("System, rewire and optimizer streams must differ.")
        return self


class SyntheticGeneratorSettings(StrictModel):
    """Declare graph dimensions, response-law coefficients and balanced split sizes."""

    nodes: PositiveInt = 16
    in_out_degree: PositiveInt = 3
    output_genes: PositiveInt = 6
    topology_attempts_per_edge: PositiveInt = 50
    rewire_attempts_per_edge: PositiveInt = 50
    amplitude_low: PositiveFloat = 0.5
    amplitude_high: PositiveFloat = 1.5
    neighbour_local_weight: float = 0.25
    mechanism_scale: float = 0.8
    linear_scale: float = 0.2
    constant_spread: PositiveFloat = 0.2
    training_rows: PositiveInt = 2048
    nested_training_rows: Annotated[list[PositiveInt], Field(min_length=1)] = Field(default_factory=lambda: [128, 512])
    validation_rows: PositiveInt = 512
    held_rows: PositiveInt = 2048

    @model_validator(mode="after")
    def validate_design(self) -> Self:
        """Require a simple regular graph, a valid amplitude range and balanced splits.

        Returns:
            Self: Generator settings whose splits divide evenly among targets.
        """
        if self.in_out_degree >= self.nodes:
            raise ValueError("The in/out degree must be smaller than the number of nodes.")
        if self.output_genes > self.nodes:
            raise ValueError("Response genes must be a subset of the graph's input genes.")
        if self.amplitude_low >= self.amplitude_high:
            raise ValueError("The amplitude range must be increasing.")
        boundaries = [*self.nested_training_rows, self.training_rows]
        if any(right <= left for left, right in zip(boundaries, boundaries[1:], strict=False)):
            raise ValueError("Nested training subsets must increase strictly to the full size.")
        for rows in (*boundaries, self.validation_rows, self.held_rows):
            if rows % self.nodes:
                raise ValueError("Every split and nested subset must balance target identities.")
        return self

    def training_blocks(self) -> list[int]:
        """List the sizes of consecutive balanced training blocks forming nested prefixes.

        Returns:
            list[int]: Block sizes whose cumulative sums are the nested subset sizes.
        """
        boundaries = [0, *self.nested_training_rows, self.training_rows]
        return [right - left for left, right in zip(boundaries, boundaries[1:], strict=False)]


class SyntheticGraphArchitecture(StrictModel):
    """Set the retained graph encoder widths shared by the three graph-family arms."""

    hidden: PositiveInt = 16
    layers: PositiveInt = 2
    context_dim: PositiveInt = 16


class SyntheticArchitectureSettings(StrictModel):
    """Set the graph architecture and the permitted dense parameter-count mismatch."""

    graph: SyntheticGraphArchitecture = Field(default_factory=SyntheticGraphArchitecture)
    response_hidden_dim: PositiveInt = 24
    max_parameter_gap: Annotated[float, Field(gt=0, lt=1)] = 0.05


class SyntheticFittingSettings(StrictModel):
    """Declare candidate learning rates and the shared stochastic optimization procedure."""

    learning_rates: Annotated[list[PositiveFloat], Field(min_length=1)] = Field(default_factory=lambda: [0.001, 0.0001])
    weight_decay: NonNegativeFloat = 0.0001
    batch_size: PositiveInt = 64
    gradient_clip: PositiveFloat = 5.0
    validation_every: PositiveInt = 100
    update_caps: Annotated[list[PositiveInt], Field(min_length=1)] = Field(default_factory=lambda: [6000, 12000])
    resume_every: PositiveInt = 1000

    @model_validator(mode="after")
    def validate_caps(self) -> Self:
        """Require increasing caps reached exactly by validation checkpoints.

        Returns:
            Self: Fitting settings with distinct rates and aligned caps.
        """
        if len(set(self.learning_rates)) != len(self.learning_rates):
            raise ValueError("Candidate learning rates must be distinct.")
        if self.update_caps != sorted(set(self.update_caps)):
            raise ValueError("Update caps must increase strictly.")
        if any(cap % self.validation_every for cap in self.update_caps):
            raise ValueError("Every update cap must be a validation checkpoint.")
        return self


class SyntheticSystemSettings(StrictModel):
    """Collect the settings shared by development qualification and evaluation."""

    seeds: SyntheticSeedSettings = Field(default_factory=SyntheticSeedSettings)
    generator: SyntheticGeneratorSettings = Field(default_factory=SyntheticGeneratorSettings)
    architecture: SyntheticArchitectureSettings = Field(default_factory=SyntheticArchitectureSettings)
    fitting: SyntheticFittingSettings = Field(default_factory=SyntheticFittingSettings)
    max_workers: PositiveInt = 10


@dataclass(frozen=True)
class SyntheticSplit:
    """Hold balanced generated inputs of one split."""

    state: np.ndarray
    target: np.ndarray
    amplitude: np.ndarray


@dataclass(frozen=True)
class SyntheticSystem:
    """Hold one independent system's graph, readout and generated splits."""

    index: int
    role: str
    seeds: dict
    graph: ExpressionBiologyGraph
    rewired_graph: ExpressionBiologyGraph
    loading: np.ndarray
    linear: np.ndarray
    splits: dict[str, SyntheticSplit]


def settings_sha256(settings: StrictModel) -> str:
    """Hash a validated settings object through its canonical JSON form.

    Args:
        settings (StrictModel): Validated settings.

    Returns:
        str: Hex SHA-256 digest of sorted JSON.
    """
    text = json.dumps(settings.model_dump(mode="json"), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path: Path, value: object) -> None:
    """Write finite JSON atomically with a trailing newline.

    Args:
        path (Path): Destination file.
        value (object): JSON-serializable record.

    Returns:
        None: Replace the destination after a complete temporary write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def resolve_synthetic_seeds(seeds: SyntheticSeedSettings) -> list[dict]:
    """Resolve every integer seed of every system before any data are drawn.

    System ``i`` uses child ``i`` of ``SeedSequence([master, system_stream])``, whose own
    children give its topology, loading, training, validation, held-input and memorization
    seeds. Rewire and optimizer seeds use child ``i`` of their own streams; optimizer seed
    index ``k`` is that child's ``k``-th spawned sequence.

    Args:
        seeds (SyntheticSeedSettings): Master seed, streams and system counts.

    Returns:
        list[dict]: One record per system with its role and resolved integer seeds.
    """
    total = seeds.development_systems + seeds.evaluation_systems
    systems = np.random.SeedSequence([seeds.master_seed, seeds.system_stream]).spawn(total)
    rewires = np.random.SeedSequence([seeds.master_seed, seeds.rewire_stream]).spawn(total)
    optimization_seed = (
        seeds.master_seed if seeds.optimization_seed is None else seeds.optimization_seed
    )
    optimizers = np.random.SeedSequence([optimization_seed, seeds.optimizer_stream]).spawn(total)
    records = []
    for index in range(total):
        children = systems[index].spawn(len(SYSTEM_SUBSTREAMS))
        records.append(
            {
                "index": index,
                "role": "development" if index < seeds.development_systems else "evaluation",
                **{
                    name: int(child.generate_state(1)[0])
                    for name, child in zip(SYSTEM_SUBSTREAMS, children, strict=True)
                },
                "rewire": int(rewires[index].generate_state(1)[0]),
                "optimizer": [
                    int(child.generate_state(1)[0])
                    for child in optimizers[index].spawn(seeds.optimizer_seeds_per_system)
                ],
            }
        )
    return records


def _circulant_graph(
    labels: np.ndarray, degree: int, output_genes: int, audit: dict
) -> ExpressionBiologyGraph:
    """Build a relabelled circulant graph with equal in- and out-degree.

    Args:
        labels (np.ndarray): Node relabelling permutation.
        degree (int): Number of successive circulant offsets.
        output_genes (int): Number of response genes, taken as the first input genes.
        audit (dict): Construction record stored with the graph.

    Returns:
        ExpressionBiologyGraph: Simple directed graph without self-edges or duplicates.
    """
    nodes = len(labels)
    pairs = sorted(
        (int(labels[i]), int(labels[(i + j + 1) % nodes]))
        for i in range(nodes)
        for j in range(degree)
    )
    genes = [f"gene_{i:02d}" for i in range(nodes)]
    return ExpressionBiologyGraph(
        schema_version=2,
        expression_gene_ids=genes,
        response_gene_ids=genes[:output_genes],
        symbols=genes,
        expression_index=torch.arange(nodes),
        edge_index=torch.tensor(pairs, dtype=torch.long).T.contiguous(),
        edge_type=torch.zeros(len(pairs), dtype=torch.long),
        drug_ids=[f"target_{i:02d}" for i in range(nodes)],
        drug_targets=torch.eye(nodes),
        audit=audit,
    )


def build_regular_graph(generator: SyntheticGeneratorSettings, seed: int) -> ExpressionBiologyGraph:
    """Draw a random directed regular graph by relabelling and degree-preserving swaps.

    Args:
        generator (SyntheticGeneratorSettings): Node count, degree and swap attempts.
        seed (int): Topology seed.

    Returns:
        ExpressionBiologyGraph: Directed graph with in- and out-degree equal to the setting.
    """
    rng = np.random.default_rng(seed)
    labels = rng.permutation(generator.nodes)
    swap_seed = int(rng.integers(0, 2**32))
    skeleton = _circulant_graph(
        labels,
        generator.in_out_degree,
        generator.output_genes,
        {"source": "synthetic relabelled circulant", "topology_seed": seed, "swap_seed": swap_seed},
    )
    return rewire_expression_biology_graph(
        skeleton, seed=swap_seed, attempts_per_edge=generator.topology_attempts_per_edge
    )


def incoming_neighbour_mean(
    state: np.ndarray, targets: np.ndarray, graph: ExpressionBiologyGraph
) -> np.ndarray:
    """Average each target's incoming-neighbour states, the sources of edges into it.

    Args:
        state (np.ndarray): Node states [inputs, nodes].
        targets (np.ndarray): Target node indices [inputs].
        graph (ExpressionBiologyGraph): Directed graph whose edges point source to target.

    Returns:
        np.ndarray: Float64 incoming-neighbour means [inputs].
    """
    nodes = state.shape[1]
    source, target = graph.edge_index.numpy()
    adjacency = np.zeros((nodes, nodes))
    np.add.at(adjacency, (source, target), 1.0)
    in_degree = adjacency.sum(axis=0)
    if (in_degree[targets] == 0).any():
        raise ValueError("Every target must have an incoming neighbour.")
    adjacency /= np.maximum(in_degree, 1.0)[None, :]
    return (state.astype(np.float64) @ adjacency)[np.arange(len(state)), targets]


def synthetic_response(
    split: SyntheticSplit,
    system: SyntheticSystem,
    law: str,
    generator: SyntheticGeneratorSettings,
) -> np.ndarray:
    """Evaluate one noiseless response law on generated inputs.

    Args:
        split (SyntheticSplit): States, targets and amplitudes.
        system (SyntheticSystem): True graph, response loading and linear readout.
        law (str): ``neighbour``, ``interaction`` or ``local``.
        generator (SyntheticGeneratorSettings): Response-law coefficients.

    Returns:
        np.ndarray: Float64 responses [inputs, outputs].
    """
    state = split.state.astype(np.float64)
    local = state[np.arange(len(state)), split.target]
    if law == "local":
        drive = local
    else:
        neighbour = incoming_neighbour_mean(split.state, split.target, system.graph)
        if law == "neighbour":
            drive = neighbour + generator.neighbour_local_weight * local
        elif law == "interaction":
            drive = local * neighbour
        else:
            raise ValueError(f"Unknown response law: {law}")
    mechanism = split.amplitude.astype(np.float64) * np.tanh(drive)
    return (
        generator.mechanism_scale * mechanism[:, None] * system.loading[None, :]
        + generator.linear_scale * state @ system.linear
    )


def _balanced_split(
    rng: np.random.Generator, blocks: Sequence[int], generator: SyntheticGeneratorSettings
) -> SyntheticSplit:
    """Draw balanced target blocks, standard-normal states and uniform amplitudes.

    Args:
        rng (np.random.Generator): Split-specific random generator.
        blocks (Sequence[int]): Consecutive block sizes, each balanced across targets.
        generator (SyntheticGeneratorSettings): Node count and amplitude range.

    Returns:
        SyntheticSplit: Inputs whose every block prefix is target-balanced.
    """
    nodes = generator.nodes
    target = np.concatenate(
        [rng.permutation(np.repeat(np.arange(nodes), size // nodes)) for size in blocks]
    )
    rows = len(target)
    state = rng.standard_normal((rows, nodes)).astype(np.float32)
    amplitude = rng.uniform(generator.amplitude_low, generator.amplitude_high, rows)
    return SyntheticSplit(state, target.astype(np.int64), amplitude.astype(np.float32))


def generate_synthetic_system(
    settings: SyntheticSystemSettings, seeds: Sequence[dict], index: int
) -> SyntheticSystem:
    """Generate one independent system's graph, rewired control, readout and splits.

    Args:
        settings (SyntheticSystemSettings): Validated shared settings.
        seeds (Sequence[dict]): Resolved seeds of every system.
        index (int): System position in the resolved seed list.

    Returns:
        SyntheticSystem: Graph, rewired graph, loading, linear readout and balanced splits.
    """
    generator = settings.generator
    record = seeds[index]
    graph = build_regular_graph(generator, record["topology"])
    rewired = rewire_expression_biology_graph(
        graph, seed=record["rewire"], attempts_per_edge=generator.rewire_attempts_per_edge
    )
    rng = np.random.default_rng(record["loadings"])
    loading = rng.standard_normal(generator.output_genes)
    loading /= np.sqrt(np.mean(loading**2))
    linear = rng.standard_normal((generator.nodes, generator.output_genes)) / np.sqrt(
        generator.nodes
    )
    splits = {
        "training": _balanced_split(
            np.random.default_rng(record["training"]), generator.training_blocks(), generator
        ),
        "validation": _balanced_split(
            np.random.default_rng(record["validation"]), [generator.validation_rows], generator
        ),
        "held": _balanced_split(
            np.random.default_rng(record["held"]), [generator.held_rows], generator
        ),
    }
    return SyntheticSystem(
        index, record["role"], dict(record), graph, rewired, loading, linear, splits
    )


def subset_split(split: SyntheticSplit, rows: int) -> SyntheticSplit:
    """Select a nested training subset as the first rows of a split.

    Args:
        split (SyntheticSplit): Complete split.
        rows (int): Declared nested subset size.

    Returns:
        SyntheticSplit: Leading rows of the split.
    """
    if rows > len(split.target):
        raise ValueError("A subset cannot exceed its split.")
    return SyntheticSplit(split.state[:rows], split.target[:rows], split.amplitude[:rows])


def synthetic_arrays(
    system: SyntheticSystem,
    split: SyntheticSplit,
    law: str,
    generator: SyntheticGeneratorSettings,
) -> dict[str, np.ndarray]:
    """Build every arm's inputs and the exact responses for one split and law.

    Args:
        system (SyntheticSystem): True graph and readout.
        split (SyntheticSplit): Generated inputs.
        law (str): Response law.
        generator (SyntheticGeneratorSettings): Constant spread and law coefficients.

    Returns:
        dict[str, np.ndarray]: Graph-model inputs, raw and graph-summary dense features,
            target indices and float64 responses.
    """
    nodes = generator.nodes
    target = np.eye(nodes, dtype=np.float32)[split.target]
    spread = np.full_like(split.state, generator.constant_spread)
    fingerprint = np.column_stack([target, split.amplitude]).astype(np.float32)
    raw = np.concatenate([split.state, spread, fingerprint, target], axis=1)
    local = split.state[np.arange(len(split.state)), split.target]
    neighbour = incoming_neighbour_mean(split.state, split.target, system.graph)
    summary = np.column_stack([raw, local, neighbour]).astype(np.float32)
    return {
        "mean": split.state,
        "spread": spread,
        "fingerprint": fingerprint,
        "target": target,
        "raw": raw,
        "summary": summary,
        "target_index": split.target,
        "response": synthetic_response(split, system, law, generator),
    }


def arm_inputs(arrays: dict[str, np.ndarray], arm: str) -> tuple[torch.Tensor, ...]:
    """Select the tensor inputs consumed by one arm.

    Args:
        arrays (dict[str, np.ndarray]): Output of ``synthetic_arrays``.
        arm (str): Neural arm identifier.

    Returns:
        tuple[torch.Tensor, ...]: Control summaries, fingerprints and target indicators.
    """
    if arm in GRAPH_ARMS:
        names = ("mean", "spread", "fingerprint", "target")
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return tuple(torch.as_tensor(np.ascontiguousarray(arrays[name])) for name in names)


def _graph_settings(
    architecture: SyntheticArchitectureSettings, propagation: str
) -> GraphMeanResponseSettings:
    """Build the retained graph-model settings with one propagation rule.

    Args:
        architecture (SyntheticArchitectureSettings): Graph widths.
        propagation (str): ``biological`` or ``nodewise``.

    Returns:
        GraphMeanResponseSettings: Validated model settings.
    """
    return GraphMeanResponseSettings(
        response_hidden_dim=architecture.response_hidden_dim,
        graph=BiologicalExpressionGraphSettings(
            hidden=architecture.graph.hidden,
            layers=architecture.graph.layers,
            context_dim=architecture.graph.context_dim,
            propagation=propagation,
        ),
    )


def build_synthetic_model(
    arm: str,
    system: SyntheticSystem,
    settings: SyntheticSystemSettings,
    seed: int,
) -> nn.Module:
    """Instantiate one arm after seeding its initialization.

    Graph-family arms share architecture, so a shared seed gives identical initial weights;
    only their graph operators differ.

    Args:
        arm (str): Neural arm identifier.
        system (SyntheticSystem): True and rewired graphs.
        settings (SyntheticSystemSettings): Architecture and dimensions.
        seed (int): Optimizer seed, also used for initialization.

    Returns:
        nn.Module: Freshly initialized predictor.
    """
    torch.manual_seed(seed)
    generator = settings.generator
    if arm not in GRAPH_ARMS:
        raise ValueError(f"Unknown graph arm: {arm}")
    graph = system.rewired_graph if arm == "rewired_graph" else system.graph
    propagation = "nodewise" if arm == "nodewise_graph" else "biological"
    return GraphMeanResponse(
        generator.nodes,
        generator.nodes + 1,
        generator.output_genes,
        graph,
        _graph_settings(settings.architecture, propagation),
    )

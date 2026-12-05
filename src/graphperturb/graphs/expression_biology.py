"""Map a complete human interaction graph and drug annotations to response features."""

import json
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import polars as pl
import torch
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from graphperturb.graphs.gene_networks import EDGE_SCHEMA, RELATIONS, GeneNetworkSettings
from graphperturb.utils.validation import StrictModel, validate_arguments


class ExpressionBiologyGraph(StrictModel):
    """Store biological edges before adding reverse computational relations."""

    schema_version: Literal[1, 2] = 1
    expression_gene_ids: list[str] | None = None
    response_gene_ids: list[str] | None = None
    symbols: Annotated[list[str], Field(min_length=1)]
    expression_index: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    drug_ids: Annotated[list[str], Field(min_length=1)]
    drug_targets: torch.Tensor
    audit: dict

    @model_validator(mode="after")
    def validate_alignment(self) -> Self:
        """Check node, relation, target, and response-index alignment.

        Returns:
            Self: Graph with unique nodes and valid tensor indices.
        """
        nodes = len(self.symbols)
        if len(set(self.symbols)) != nodes or len(set(self.drug_ids)) != len(self.drug_ids):
            raise ValueError("Graph symbols and drug identifiers must be unique.")
        for value in (self.expression_index, self.edge_index, self.edge_type):
            if value.dtype != torch.long or value.device.type != "cpu":
                raise ValueError("Graph indices must be CPU torch.long tensors.")
        if self.expression_index.shape != (nodes,) or (self.expression_index < -1).any():
            raise ValueError("Expression indices must align with nodes and be -1 or nonnegative.")
        observed = self.expression_index[self.expression_index >= 0]
        if len(observed.unique()) != len(observed):
            raise ValueError("A response column may map to only one graph node.")
        if self.schema_version == 1:
            if self.expression_gene_ids is not None or self.response_gene_ids is not None:
                raise ValueError("Separate graph input axes require schema version 2.")
        else:
            expression, response = self.expression_gene_ids, self.response_gene_ids
            if not expression or not response:
                raise ValueError("Schema 2 requires explicit expression and response gene axes.")
            if len(set(expression)) != len(expression) or len(set(response)) != len(response):
                raise ValueError("Graph gene axes must be unique.")
            if not set(response).issubset(expression):
                raise ValueError("The graph input panel must retain all fixed response genes.")
            if set(observed.tolist()) != set(range(len(expression))):
                raise ValueError("Schema 2 must map every input gene to exactly one graph node.")
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("Edges must have shape [2, edges].")
        if self.edge_type.shape != (self.edge_index.shape[1],):
            raise ValueError("Relations must align with edges.")
        if self.edge_index.numel() and (
            (self.edge_index < 0).any()
            or (self.edge_index >= nodes).any()
            or (self.edge_index[0] == self.edge_index[1]).any()
        ):
            raise ValueError("Edge endpoints must be distinct valid nodes.")
        if ((self.edge_type < 0) | (self.edge_type >= len(RELATIONS))).any():
            raise ValueError("Unknown biological relation.")
        triples = torch.cat([self.edge_index.T, self.edge_type[:, None]], dim=1)
        if len(triples.unique(dim=0)) != len(triples):
            raise ValueError("Duplicate biological edges are not permitted.")
        undirected = self.edge_index[:, self.edge_type == 3]
        if (undirected[0] > undirected[1]).any():
            raise ValueError("Store each undirected edge once in sorted endpoint order.")
        if self.drug_targets.shape != (len(self.drug_ids), nodes):
            raise ValueError("Targets must align with catalog drugs and graph nodes.")
        if self.drug_targets.device.type != "cpu" or self.drug_targets.requires_grad:
            raise ValueError("Saved target annotations must be constant CPU tensors.")
        if (
            not torch.isfinite(self.drug_targets).all()
            or ((self.drug_targets != 0) & (self.drug_targets != 1)).any()
        ):
            raise ValueError("Drug targets must be binary finite annotations.")
        return self


class ExpressionBiologyPreparationSettings(StrictModel):
    """Declare source filters and a finite set of independently rewired controls."""

    network: GeneNetworkSettings
    rewiring_seeds: Annotated[list[NonNegativeInt], Field(min_length=3)]
    attempts_per_edge: PositiveInt

    @model_validator(mode="after")
    def validate_seeds(self) -> Self:
        """Require independent seed labels for each retained rewired control.

        Returns:
            Self: Preparation settings without duplicated rewiring seeds.
        """
        if len(set(self.rewiring_seeds)) != len(self.rewiring_seeds):
            raise ValueError("Rewiring seeds must be unique.")
        return self


class ExpressionTargetPermutationSettings(StrictModel):
    """Declare one reproducible annotation-control randomization before scoring."""

    seed: NonNegativeInt


@validate_arguments
def build_expression_biology_graph(
    records: pl.DataFrame,
    response_symbols: Annotated[list[str], Field(min_length=1)],
    human_symbols: Annotated[list[str], Field(min_length=1)],
    drug_ids: Annotated[list[str], Field(min_length=1)],
    annotations: pl.DataFrame,
    settings: GeneNetworkSettings,
) -> ExpressionBiologyGraph:
    """Retain all human graph nodes and mark expression unavailable outside the panel.

    Args:
        records (pl.DataFrame): Human protein interactions returned by OmniPathLoader.
        response_symbols (list[str]): Unique symbols in response-feature order.
        human_symbols (list[str]): Allowed exact human symbols from gene metadata.
        drug_ids (list[str]): Drug catalog order, optionally including dmso.
        annotations (pl.DataFrame): Drug and comma-separated targets columns.
        settings (GeneNetworkSettings): Existing relation and evidence-filter policy.

    Returns:
        ExpressionBiologyGraph: Complete curated graph with coverage audit and target inputs.
    """
    if len(set(response_symbols)) != len(response_symbols):
        raise ValueError("Response symbols must be unique.")
    if not set(response_symbols).issubset(human_symbols):
        raise ValueError("Every response symbol must occur in human metadata.")
    if settings.keep_self_loops:
        raise ValueError("Expression biology uses explicit residual paths, without self edges.")
    if any(records.schema.get(k) != v for k, v in EDGE_SCHEMA.items()):
        raise ValueError("Interaction records do not have the OmniPath typed schema.")
    if not {"drug", "targets"}.issubset(annotations.columns):
        raise ValueError("Annotations require drug and targets columns.")
    if annotations["drug"].n_unique() != annotations.height:
        raise ValueError("Drug annotations must be unique.")
    humans = set(human_symbols)
    selected = records.filter(pl.col("curation_effort") >= settings.min_curation_effort)
    selected = selected.filter(
        pl.col("source_genesymbol").is_in(humans),
        pl.col("target_genesymbol").is_in(humans),
    )
    lookup = dict(annotations.select("drug", "targets").iter_rows())
    targets, rejected = {}, {}
    for drug in drug_ids:
        raw = {s.strip() for s in (lookup.get(drug) or "").split(",") if s.strip()}
        targets[drug] = raw & humans
        rejected[drug] = sorted(raw - humans)
    symbols = sorted(
        set(response_symbols)
        | set(selected["source_genesymbol"])
        | set(selected["target_genesymbol"])
        | set().union(*targets.values())
    )
    indices = {symbol: i for i, symbol in enumerate(symbols)}
    expression = {symbol: i for i, symbol in enumerate(response_symbols)}
    edges = set()
    conflicts = 0
    for row in selected.select(list(EDGE_SCHEMA)).iter_rows(named=True):
        source, target = indices[row["source_genesymbol"]], indices[row["target_genesymbol"]]
        if source == target:
            continue
        activation, inhibition = row["is_stimulation"], row["is_inhibition"]
        if not row["is_directed"]:
            source, target = sorted((source, target))
            relation = 3
        else:
            if activation and inhibition:
                conflicts += 1
                if settings.conflict_rule == "consensus":
                    activation, inhibition = (
                        row["consensus_stimulation"],
                        row["consensus_inhibition"],
                    )
            relation = (
                0 if activation and not inhibition else 1 if inhibition and not activation else 2
            )
        edges.add((source, target, relation))
    array = np.array(sorted(edges), dtype=np.int64).reshape(-1, 3)
    target_matrix = torch.zeros(len(drug_ids), len(symbols))
    for i, drug in enumerate(drug_ids):
        for symbol in targets[drug]:
            target_matrix[i, indices[symbol]] = 1
    panel = set(response_symbols)
    connected_symbols = set(selected["source_genesymbol"]) | set(selected["target_genesymbol"])
    neighbors = [set() for _ in symbols]
    for source, target, _ in edges:
        neighbors[source].add(target)
        neighbors[target].add(source)
    reachable_panel = {}
    panel_nodes = {indices[symbol] for symbol in panel}
    for drug in drug_ids:
        reached = {indices[symbol] for symbol in targets[drug]}
        for _ in range(2):
            reached = reached | set().union(*(neighbors[node] for node in reached))
        reachable_panel[drug] = len(reached & panel_nodes)
    audit = {
        "settings": settings.model_dump(mode="json"),
        "nodes": len(symbols),
        "stored_edges": len(edges),
        "observed_nodes": len(response_symbols),
        "conflicting_records": conflicts,
        "rejected_target_annotations": rejected,
        "source_graph_response_genes_within_two_steps": reachable_panel,
        "target_coverage": {
            drug: {
                "human_targets": len(targets[drug]),
                "response_panel_targets": len(targets[drug] & panel),
                "interaction_network_targets": len(targets[drug] & connected_symbols),
            }
            for drug in drug_ids
        },
        "edges_by_relation": {
            name: int((array[:, 2] == i).sum()) for i, name in enumerate(RELATIONS)
        },
    }
    return ExpressionBiologyGraph(
        symbols=symbols,
        expression_index=torch.tensor([expression.get(s, -1) for s in symbols]),
        edge_index=torch.from_numpy(array[:, :2].T.copy()),
        edge_type=torch.from_numpy(array[:, 2].copy()),
        drug_ids=drug_ids,
        drug_targets=target_matrix,
        audit=audit,
    )


@validate_arguments
def rewire_expression_biology_graph(
    graph: ExpressionBiologyGraph, *, seed: NonNegativeInt, attempts_per_edge: PositiveInt
) -> ExpressionBiologyGraph:
    """Swap biological endpoints within relation before rebuilding any reverse edges.

    Args:
        graph (ExpressionBiologyGraph): Original graph with stored biological relations.
        seed (int): Independent randomization seed.
        attempts_per_edge (int): Finite number of proposed swaps per stored edge.

    Returns:
        ExpressionBiologyGraph: Graph preserving directed in/out degrees and undirected degrees.
    """
    rng = np.random.default_rng(seed)
    rewired, accepted = [], {}
    for relation in range(len(RELATIONS)):
        pairs = graph.edge_index[:, graph.edge_type == relation].T.numpy().copy()
        present = {tuple(pair) for pair in pairs}
        swaps = 0
        for _ in range(attempts_per_edge * len(pairs)):
            if len(pairs) < 2:
                break
            i, j = rng.choice(len(pairs), size=2, replace=False)
            a, b = pairs[i]
            c, d = pairs[j]
            if relation == 3 and rng.integers(2):
                c, d = d, c
            first, second = (a, d), (c, b)
            if relation == 3:
                first, second = tuple(sorted(first)), tuple(sorted(second))
            if a == d or c == b or first == second or first in present or second in present:
                continue
            present.remove(tuple(pairs[i]))
            present.remove(tuple(pairs[j]))
            present.update((first, second))
            pairs[i], pairs[j] = first, second
            swaps += 1
        rewired.extend((int(a), int(b), relation) for a, b in pairs)
        accepted[RELATIONS[relation]] = swaps
    array = np.array(sorted(rewired), dtype=np.int64).reshape(-1, 3)
    original = set(
        zip(
            graph.edge_index[0].tolist(),
            graph.edge_index[1].tolist(),
            graph.edge_type.tolist(),
            strict=True,
        )
    )
    overlap = len(original & set(rewired)) / max(len(original), 1)
    audit = dict(
        graph.audit,
        rewiring={
            "seed": seed,
            "attempts_per_edge": attempts_per_edge,
            "accepted_swaps": accepted,
            "original_edge_overlap_fraction": overlap,
        },
    )
    return ExpressionBiologyGraph(
        schema_version=graph.schema_version,
        expression_gene_ids=graph.expression_gene_ids,
        response_gene_ids=graph.response_gene_ids,
        symbols=graph.symbols,
        expression_index=graph.expression_index.clone(),
        edge_index=torch.from_numpy(array[:, :2].T.copy()),
        edge_type=torch.from_numpy(array[:, 2].copy()),
        drug_ids=graph.drug_ids,
        drug_targets=graph.drug_targets.clone(),
        audit=audit,
    )


@validate_arguments
def remap_expression_biology_inputs(
    graph: ExpressionBiologyGraph,
    input_gene_ids: Annotated[list[str], Field(min_length=1)],
    input_symbols: Annotated[list[str], Field(min_length=1)],
    response_gene_ids: Annotated[list[str], Field(min_length=1)],
) -> ExpressionBiologyGraph:
    """Create a schema-2 input mapping while retaining biological nodes, edges, and targets.

    Args:
        graph (ExpressionBiologyGraph): Graph prepared for the original response gene panel.
        input_gene_ids (list[str]): Expanded conditioning gene identities in feature order.
        input_symbols (list[str]): Unambiguous symbols aligned with conditioning genes.
        response_gene_ids (list[str]): Unchanged response genes in their original order.

    Returns:
        ExpressionBiologyGraph: New graph with an explicit separate measured-input axis.
    """
    if len(input_gene_ids) != len(input_symbols) or len(set(input_symbols)) != len(input_symbols):
        raise ValueError("Expanded input symbols must uniquely align with input genes.")
    if not set(input_symbols).issubset(graph.symbols):
        raise ValueError("Input expansion may measure existing nodes but cannot change topology.")
    if graph.audit["response_gene_ids"] != response_gene_ids:
        raise ValueError("Input expansion cannot change the original response panel.")
    previous_response = (
        graph.audit["response_gene_ids"] if graph.schema_version == 1 else graph.response_gene_ids
    )
    previous_axis = previous_response if graph.schema_version == 1 else graph.expression_gene_ids
    old_symbols = {
        previous_axis[index]: symbol
        for symbol, index in zip(graph.symbols, graph.expression_index.tolist(), strict=True)
        if index >= 0
    }
    new_symbols = dict(zip(input_gene_ids, input_symbols, strict=True))
    if any(new_symbols.get(gene) != old_symbols[gene] for gene in response_gene_ids):
        raise ValueError("Expanded source symbols disagree with the original response mapping.")
    mapping = {symbol: index for index, symbol in enumerate(input_symbols)}
    audit = {
        **graph.audit,
        "expression_gene_ids": input_gene_ids,
        "response_gene_ids": response_gene_ids,
        "observed_nodes": len(input_gene_ids),
        "input_mapping": "separate expanded untreated-expression axis; response target unchanged",
        "input_target_coverage": {
            drug: int(
                sum(
                    symbol in mapping
                    for symbol, present in zip(
                        graph.symbols, graph.drug_targets[index], strict=True
                    )
                    if present
                )
            )
            for index, drug in enumerate(graph.drug_ids)
        },
    }
    return ExpressionBiologyGraph(
        schema_version=2,
        expression_gene_ids=input_gene_ids,
        response_gene_ids=response_gene_ids,
        symbols=graph.symbols,
        expression_index=torch.tensor([mapping.get(symbol, -1) for symbol in graph.symbols]),
        edge_index=graph.edge_index.clone(),
        edge_type=graph.edge_type.clone(),
        drug_ids=graph.drug_ids,
        drug_targets=graph.drug_targets.clone(),
        audit=audit,
    )


@validate_arguments
def rewire_expression_biology_targets(
    graph: ExpressionBiologyGraph, *, seed: NonNegativeInt, attempts_per_edge: PositiveInt
) -> ExpressionBiologyGraph:
    """Randomize drug-target correspondence while retaining both bipartite degrees.

    Args:
        graph (ExpressionBiologyGraph): Binary annotations with fixed drug and gene identities.
        seed (int): Randomization seed fixed before scoring.
        attempts_per_edge (int): Number of attempted double-edge swaps per assignment.

    Returns:
        ExpressionBiologyGraph: Same graph with degree-preserving target assignments and audit.
    """
    original = graph.drug_targets.numpy()
    targets = original.copy()
    edges = np.argwhere(targets != 0)
    generator = np.random.default_rng(seed)
    accepted = 0
    attempts = attempts_per_edge * len(edges)
    if len(edges) >= 2:
        for _ in range(attempts):
            first, second = generator.choice(len(edges), 2, replace=False)
            drug_a, gene_a = edges[first]
            drug_b, gene_b = edges[second]
            if drug_a == drug_b or gene_a == gene_b:
                continue
            if targets[drug_a, gene_b] or targets[drug_b, gene_a]:
                continue
            targets[drug_a, gene_a] = targets[drug_b, gene_b] = 0
            targets[drug_a, gene_b] = targets[drug_b, gene_a] = 1
            edges[first, 1], edges[second, 1] = gene_b, gene_a
            accepted += 1
    if not np.array_equal(targets.sum(0), original.sum(0)) or not np.array_equal(
        targets.sum(1), original.sum(1)
    ):
        raise RuntimeError("Target randomization failed to preserve annotation degrees.")
    return ExpressionBiologyGraph.model_validate(
        {
            **graph.model_dump(),
            "drug_targets": torch.as_tensor(targets, dtype=graph.drug_targets.dtype),
            "audit": {
                **graph.audit,
                "target_degree_preserving_rewire": {
                    "seed": seed,
                    "attempts_per_edge": attempts_per_edge,
                    "attempted_swaps": attempts if len(edges) >= 2 else 0,
                    "accepted_swaps": accepted,
                    "retained_assignments": int(np.sum((targets != 0) & (original != 0))),
                    "assignments": int(len(edges)),
                    "changed_drugs": [
                        drug
                        for drug, changed in zip(
                            graph.drug_ids, np.any(targets != original, axis=1), strict=True
                        )
                        if changed
                    ],
                    "pairwise_annotation_overlap_changed": not np.array_equal(
                        targets @ targets.T, original @ original.T
                    ),
                    "equivalent_to_target_column_permutation": sorted(
                        map(tuple, targets.T.tolist())
                    )
                    == sorted(map(tuple, original.T.tolist())),
                    "interpretation": "drug and target degrees and missingness retained",
                },
            },
        }
    )


@validate_arguments
def permute_expression_biology_targets(
    graph: ExpressionBiologyGraph, *, seed: NonNegativeInt
) -> ExpressionBiologyGraph:
    """Shuffle whole annotation vectors across drugs while preserving the vehicle vector.

    Args:
        graph (ExpressionBiologyGraph): Biological graph with an explicitly ordered drug catalog.
        seed (int): Randomization seed declared before response scoring.

    Returns:
        ExpressionBiologyGraph: Same nodes and edges, with permuted targets and assignment audit.
    """
    positions = np.array([i for i, drug in enumerate(graph.drug_ids) if drug != "dmso"])
    permutation = np.arange(len(graph.drug_ids))
    permutation[positions] = np.random.default_rng(seed).permutation(positions)
    targets = graph.drug_targets[permutation].clone()
    changed = (targets != graph.drug_targets).any(dim=1).tolist()
    observed = graph.expression_index >= 0
    audit = {
        **graph.audit,
        "target_permutation": {
            "seed": seed,
            "source_indices": permutation.tolist(),
            "source_drugs": [graph.drug_ids[i] for i in permutation],
            "changed_drugs": [
                drug for drug, value in zip(graph.drug_ids, changed, strict=True) if value
            ],
            "unchanged_drugs": [
                drug for drug, value in zip(graph.drug_ids, changed, strict=True) if not value
            ],
            "scope": "whole drug-annotation reassignment across all non-vehicle catalog drugs",
            "interpretation": "target counts and measured coverage can change per drug",
            "coverage_audits_describe": "original annotations before permutation",
            "per_drug": {
                drug: {
                    "source_drug": graph.drug_ids[permutation[index]],
                    "vector_changed": changed[index],
                    "original_target_count": int(graph.drug_targets[index].sum()),
                    "permuted_target_count": int(targets[index].sum()),
                    "original_observed_target_count": int(
                        graph.drug_targets[index, observed].sum()
                    ),
                    "permuted_observed_target_count": int(targets[index, observed].sum()),
                }
                for index, drug in enumerate(graph.drug_ids)
            },
        },
    }
    return ExpressionBiologyGraph.model_validate(
        {
            **graph.model_dump(),
            "drug_targets": targets,
            "audit": audit,
        }
    )


@validate_arguments
def save_expression_biology_graph(graph: ExpressionBiologyGraph, output: Path) -> None:
    """Save validated graph arrays and their identities in a fresh directory.

    Args:
        graph (ExpressionBiologyGraph): Static graph and coverage audit.
        output (Path): New or empty artifact directory.

    Returns:
        None: Write arrays and JSON metadata without executable pickle content.
    """
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Graph destination must be new or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "graph.npz",
        expression_index=graph.expression_index.numpy(),
        edge_index=graph.edge_index.numpy(),
        edge_type=graph.edge_type.numpy(),
        drug_targets=graph.drug_targets.numpy(),
    )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": graph.schema_version,
                **(
                    {
                        "expression_gene_ids": graph.expression_gene_ids,
                        "response_gene_ids": graph.response_gene_ids,
                    }
                    if graph.schema_version == 2
                    else {}
                ),
                "symbols": graph.symbols,
                "drug_ids": graph.drug_ids,
                "audit": graph.audit,
            },
            indent=2,
        )
        + "\n"
    )


@validate_arguments
def load_expression_biology_graph(directory: Path) -> ExpressionBiologyGraph:
    """Read a saved biological graph and verify all node and relation indices.

    Args:
        directory (Path): Directory written by save_expression_biology_graph.

    Returns:
        ExpressionBiologyGraph: Validated CPU tensors, identities, and preparation audit.
    """
    metadata = json.loads((directory / "manifest.json").read_text())
    if metadata["schema_version"] not in (1, 2):
        raise ValueError("Unsupported expression biology graph schema.")
    axes = {}
    if metadata["schema_version"] == 2:
        axes = {
            "schema_version": 2,
            "expression_gene_ids": metadata["expression_gene_ids"],
            "response_gene_ids": metadata["response_gene_ids"],
        }
    with np.load(directory / "graph.npz", allow_pickle=False) as arrays:
        tensors = {
            name: torch.from_numpy(arrays[name].copy())
            for name in ("expression_index", "edge_index", "edge_type", "drug_targets")
        }
    return ExpressionBiologyGraph(
        symbols=metadata["symbols"],
        drug_ids=metadata["drug_ids"],
        audit=metadata["audit"],
        **axes,
        **tensors,
    )

"""Construct the frozen human target-centered signaling graph from pinned annotations."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import PositiveInt

from graphperturb.data_loaders.prism_identifiers import GeneMapper
from graphperturb.utils.validation import StrictModel

RELATIONS = ("activation", "inhibition", "conflicting_effect", "unknown_effect")


class SignalingGraphSettings(StrictModel):
    """Set the curated resource filters and node cap for the one-hop graph."""

    max_nodes: PositiveInt
    allowed_source_licenses: list[str]
    required_curated_source_any: list[str]


def expression_columns(headers: list[str], mapper: GeneMapper) -> dict[str, int]:
    """Align expression columns to unique HGNC IDs, using Entrez before symbols.

    Args:
        headers (list[str]): Expression column labels in their source order.
        mapper (GeneMapper): Frozen HGNC identifier mappings.

    Returns:
        dict[str, int]: One unambiguous expression column per mapped protein gene.
    """
    import re

    by_id = defaultdict(list)
    symbols = []
    for column, name in enumerate(headers):
        match = re.fullmatch(r"(.*) \((\d+)\)", name)
        symbol, entrez = match.groups() if match else (name, "")
        symbols.append(symbol)
        ids = mapper.index["entrez_id"].get(entrez, set())
        if len(ids) > 1:
            continue
        hgnc_id = next(iter(ids)) if ids else mapper.resolve(symbol)[0]
        if hgnc_id:
            by_id[hgnc_id].append(column)

    columns = {}
    for hgnc_id, candidates in by_id.items():
        if len(candidates) == 1:
            columns[hgnc_id] = candidates[0]
            continue
        exact = [i for i in candidates if symbols[i] == mapper.rows[hgnc_id]["symbol"]]
        if len(exact) == 1:
            columns[hgnc_id] = exact[0]
    return columns


def _licensed_edges(
    interactions: Path,
    resources: dict[str, Any],
    mapper: GeneMapper,
    columns: dict[str, int],
    settings: SignalingGraphSettings,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Aggregate licensed and referenced directed interactions by ordered HGNC pair.

    Args:
        interactions (Path): Pinned OmniPath interaction TSV.
        resources (dict[str, Any]): Pinned licensing metadata by source.
        mapper (GeneMapper): HGNC and UniProt identifier mappings.
        columns (dict[str, int]): Genes with uniquely aligned expression.
        settings (SignalingGraphSettings): Permitted licenses and curated source filters.

    Returns:
        dict: Effect and evidence records keyed by directed gene pair.
    """
    pairs = {}
    protein_mapping = {}
    with interactions.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            sources = row["sources"].split(";")
            licenses = [resources.get(s, {}).get("license", {}).get("name", "") for s in sources]
            if (
                any(
                    license_name not in settings.allowed_source_licenses
                    for license_name in licenses
                )
                or not set(sources).intersection(settings.required_curated_source_any)
                or row["is_directed"] != "True"
                or row["consensus_direction"] != "True"
                or not row["references"]
            ):
                continue
            ids = []
            for side in ("source", "target"):
                key = (row[side], row[f"{side}_genesymbol"])
                if key not in protein_mapping:
                    protein_mapping[key] = mapper.protein(*key)[0]
                ids.append(protein_mapping[key])
            source, target = ids
            if source == target or source not in columns or target not in columns:
                continue
            edge = pairs.setdefault(
                (source, target),
                {"activation": False, "inhibition": False, "sources": set(), "references": set()},
            )
            edge["activation"] |= row["is_stimulation"] == "True"
            edge["inhibition"] |= row["is_inhibition"] == "True"
            edge["sources"].update(sources)
            edge["references"].update(row["references"].split(";"))
    return pairs


def biological_graph(
    mapper: GeneMapper,
    columns: dict[str, int],
    target_sets: list[set[str]],
    interactions: Path,
    resource_metadata: Path,
    settings: SignalingGraphSettings,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Keep annotated targets and their pinned one-hop neighborhood.

    Args:
        mapper (GeneMapper): Frozen HGNC and UniProt identifier mappings.
        columns (dict[str, int]): Expression column indexed by HGNC ID.
        target_sets (list[set[str]]): Independently annotated target IDs for the frozen panel.
        interactions (Path): OmniPath interaction snapshot.
        resource_metadata (Path): Source licensing metadata.
        settings (SignalingGraphSettings): Source filters and node cap.

    Returns:
        tuple: Ordered node records, biological edge provenance, and typed graph arrays
            containing forward edges followed immediately by their corresponding inverses.
    """
    resources = json.loads(resource_metadata.read_text())
    pairs = _licensed_edges(interactions, resources, mapper, columns, settings)
    network = {gene for pair in pairs for gene in pair}
    seeds = set().union(*target_sets) & network
    if not seeds or len(seeds) > settings.max_nodes:
        raise ValueError("The licensed expression-aligned targets do not fit the graph node cap.")

    neighbors, seed_refs, seed_neighbors = defaultdict(set), defaultdict(set), defaultdict(set)
    for (source, target), edge in pairs.items():
        neighbors[source].add(target)
        neighbors[target].add(source)
        for seed, neighbor in ((source, target), (target, source)):
            if seed in seeds:
                seed_neighbors[neighbor].add(seed)
                seed_refs[neighbor].update(edge["references"])

    def rank(node: str) -> tuple[int, int, str]:
        """Rank candidates by seed contacts, distinct references, and HGNC ID.

        Args:
            node (str): Candidate HGNC ID.

        Returns:
            tuple: Deterministic ordering key.
        """
        return -len(seed_neighbors[node]), -len(seed_refs[node]), node

    selected = seeds | {min(neighbors[seed], key=rank) for seed in seeds}
    if len(selected) > settings.max_nodes:
        raise ValueError("Preserving one incident edge per target exceeds the graph node cap.")
    candidates = set().union(*(neighbors[seed] for seed in seeds)) - selected
    selected.update(sorted(candidates, key=rank)[: settings.max_nodes - len(selected)])
    node_ids = sorted(selected, key=lambda node: int(node.split(":")[1]))
    index = {node: i for i, node in enumerate(node_ids)}

    edges, endpoints, types = [], [], []
    degree = Counter()
    for (source, target), info in sorted(pairs.items()):
        if source not in index or target not in index:
            continue
        activation, inhibition = info["activation"], info["inhibition"]
        relation = (2 if inhibition else 0) if activation else (1 if inhibition else 3)
        u, v = index[source], index[target]
        endpoints.extend(((u, v), (v, u)))
        types.extend((relation, relation + len(RELATIONS)))
        degree.update((source, target))
        edges.append(
            {
                "source_index": u,
                "target_index": v,
                "source_hgnc_id": source,
                "target_hgnc_id": target,
                "source_symbol": mapper.rows[source]["symbol"],
                "target_symbol": mapper.rows[target]["symbol"],
                "relation_id": relation,
                "relation": RELATIONS[relation],
                "sources": ";".join(sorted(info["sources"])),
                "source_licenses": ";".join(
                    sorted({resources[name]["license"]["name"] for name in info["sources"]})
                ),
                "references_by_resource": ";".join(sorted(info["references"])),
            }
        )

    nodes = [
        {
            "node_index": index[node],
            "hgnc_id": node,
            "symbol": mapper.rows[node]["symbol"],
            "expression_index": columns[node],
            "is_panel_target": node in seeds,
            "biological_incident_degree": degree[node],
        }
        for node in node_ids
    ]
    arrays = {
        "edge_index": np.asarray(endpoints, dtype=np.int64).T,
        "edge_type": np.asarray(types, dtype=np.int64),
        "biological_edge_id": np.repeat(np.arange(len(edges), dtype=np.int64), 2),
        "is_inverse": np.tile(np.array([False, True]), len(edges)),
    }
    return nodes, edges, arrays

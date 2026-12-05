"""Audit public target networks and build separate expression input/output graph axes."""

from typing import Annotated, Self

import polars as pl
import torch
from pydantic import Field, PositiveInt, model_validator

from graphperturb.graphs.expression_biology import ExpressionBiologyGraph
from graphperturb.graphs.gene_networks import (
    RELATIONS,
    GeneNetwork,
    GeneNetworkSettings,
    build_gene_network,
)
from graphperturb.utils.validation import StrictModel, validate_arguments

RESOLUTION_COLUMNS = (
    "kind",
    "owner",
    "raw_symbol",
    "status",
    "match_kind",
    "approved_symbol",
    "hgnc_id",
    "ensembl_id",
    "token_id",
)


class ExpressionInputUniverseAuditSettings(StrictModel):
    """Declare public network filtering and the source target delimiter."""

    network: GeneNetworkSettings
    target_delimiter: Annotated[str, Field(min_length=1)]


class ExpressionInputUniverseBuildSettings(StrictModel):
    """Declare the reviewed total node budget after inspecting source-only candidates."""

    node_budget: PositiveInt
    connector_hops: Annotated[int, Field(ge=1, le=1)]


class ExpressionInputCandidates(StrictModel):
    """Hold source-only target resolution, canonical network, and measured-gene mapping."""

    drug_ids: Annotated[list[str], Field(min_length=1)]
    network: GeneNetwork
    target_resolution: pl.DataFrame
    measured_resolution: pl.DataFrame
    audit: dict

    @model_validator(mode="after")
    def validate_tables(self) -> Self:
        """Check frozen drug closure and resolution table contracts.

        Returns:
            Self: Aligned source-only candidates.
        """
        if len(set(self.drug_ids)) != len(self.drug_ids):
            raise ValueError("Frozen drug identifiers must be unique.")
        if any(not drug or drug == "dmso" for drug in self.drug_ids):
            raise ValueError("Candidate drug identifiers must name active treatments.")
        for table in (self.target_resolution, self.measured_resolution):
            if tuple(table.columns) != RESOLUTION_COLUMNS:
                raise ValueError("Resolution tables do not follow the graph-input contract.")
            if table.select("kind", "owner", "status").null_count().sum_horizontal().sum():
                raise ValueError("Resolution kinds, identities, and statuses must be complete.")
            if (
                not table["status"]
                .is_in(
                    ["resolved", "absent_measured", "ambiguous_measured", "ambiguous", "unresolved"]
                )
                .all()
            ):
                raise ValueError("Unknown gene-resolution status.")
            resolved = table.filter(pl.col("status") == "resolved")
            if (
                resolved.select("approved_symbol", "hgnc_id", "ensembl_id", "token_id")
                .null_count()
                .sum_horizontal()
                .sum()
            ):
                raise ValueError("Resolved genes require canonical and measured identities.")
            unresolved = table.filter(pl.col("status") != "resolved")
            if (
                unresolved["ensembl_id"].is_not_null().any()
                or unresolved["token_id"].is_not_null().any()
            ):
                raise ValueError("Ambiguous or unmeasured genes cannot borrow a measured axis.")
        if not self.target_resolution["kind"].eq("drug_target").all():
            raise ValueError("Target resolutions must describe drug annotations.")
        if not self.measured_resolution["kind"].eq("measured_gene").all():
            raise ValueError("Measured resolutions must describe Tahoe gene identities.")
        measured = self.measured_resolution
        if not measured.height or measured["owner"].n_unique() != measured.height:
            raise ValueError("Each measured gene identity must appear exactly once.")
        resolved = measured.filter(pl.col("status") == "resolved")
        if (
            not resolved["owner"].eq(resolved["ensembl_id"]).all()
            or resolved["approved_symbol"].n_unique() != resolved.height
            or resolved["token_id"].n_unique() != resolved.height
        ):
            raise ValueError("Resolved measured genes must have unique matching axes.")
        if set(self.target_resolution["owner"]) - set(self.drug_ids):
            raise ValueError("Target resolution contains a drug outside the frozen catalog.")
        measured_ids = set(measured["owner"])
        if set(self.target_resolution["ensembl_id"].drop_nulls()) - measured_ids:
            raise ValueError("Resolved targets must occur in the measured gene vocabulary.")
        return self


class ExpressionInputUniverse(StrictModel):
    """Store a schema-2 graph together with node, edge, and resolution provenance."""

    graph: ExpressionBiologyGraph
    nodes: pl.DataFrame
    edges: pl.DataFrame
    target_resolution: pl.DataFrame
    audit: dict


def _alias_lookup(hgnc_aliases: pl.DataFrame) -> dict[str, dict]:
    """Reduce HGNC candidates to unique approved identities per query symbol.

    Args:
        hgnc_aliases (pl.DataFrame): Exploded approved, previous, and alias candidates.

    Returns:
        dict[str, dict]: Resolution status and evidence per distinct query symbol.
    """
    required = {"query_symbol", "match_kind", "approved_symbol", "hgnc_id"}
    if missing := required - set(hgnc_aliases.columns):
        raise ValueError(f"HGNC aliases lack columns {sorted(missing)}.")
    if hgnc_aliases.select(sorted(required)).null_count().sum_horizontal().sum():
        raise ValueError("HGNC alias identities must be nonmissing.")
    if any((hgnc_aliases[column] == "").any() for column in required):
        raise ValueError("HGNC alias identities must be nonempty.")
    if not hgnc_aliases["match_kind"].is_in(["approved", "previous", "alias"]).all():
        raise ValueError("HGNC match kind must be approved, previous, or alias.")
    lookup = {}
    priority = {"approved": 0, "previous": 1, "alias": 2}
    for key, group in hgnc_aliases.group_by("query_symbol", maintain_order=True):
        symbol = key[0]
        identities = group.select("hgnc_id", "approved_symbol").unique()
        if identities.height != 1:
            lookup[symbol] = {
                "status": "ambiguous",
                "match_kind": None,
                "approved_symbol": None,
                "hgnc_id": None,
            }
            continue
        kinds = group["match_kind"].unique().to_list()
        lookup[symbol] = {
            "status": "resolved",
            "match_kind": min(kinds, key=priority.__getitem__),
            "approved_symbol": identities["approved_symbol"][0],
            "hgnc_id": identities["hgnc_id"][0],
        }
    return lookup


def _resolve_symbols(
    rows: list[tuple[str, str, str]],
    aliases: dict[str, dict],
    measured: dict[str, list[tuple[str, int]]],
) -> pl.DataFrame:
    """Resolve named raw symbols and attach unique measured Tahoe identities when available.

    Args:
        rows (list[tuple[str, str, str]]): Kind, owner, and raw symbol records.
        aliases (dict[str, dict]): Unique HGNC resolution evidence by query symbol.
        measured (dict[str, list[tuple[str, int]]]): Tahoe Ensembl/token identities by symbol.

    Returns:
        pl.DataFrame: Explicit resolved, ambiguous, unresolved, and measurement evidence.
    """
    records = []
    for kind, owner, raw in rows:
        evidence = aliases.get(raw)
        status = "unresolved" if evidence is None else evidence["status"]
        approved = None if evidence is None else evidence["approved_symbol"]
        matches = [] if approved is None else measured.get(approved, [])
        if status == "resolved":
            status = (
                "absent_measured"
                if not matches
                else "ambiguous_measured"
                if len(matches) > 1
                else "resolved"
            )
        ensembl_id, token_id = (
            matches[0] if status == "resolved" and len(matches) == 1 else (None, None)
        )
        records.append(
            {
                "kind": kind,
                "owner": owner,
                "raw_symbol": raw,
                "status": status,
                "match_kind": None if evidence is None else evidence["match_kind"],
                "approved_symbol": approved,
                "hgnc_id": None if evidence is None else evidence["hgnc_id"],
                "ensembl_id": ensembl_id,
                "token_id": token_id,
            }
        )
    schema = {
        "kind": pl.String,
        "owner": pl.String,
        "raw_symbol": pl.String,
        "status": pl.String,
        "match_kind": pl.String,
        "approved_symbol": pl.String,
        "hgnc_id": pl.String,
        "ensembl_id": pl.String,
        "token_id": pl.Int64,
    }
    return pl.DataFrame(records, schema=schema).select(RESOLUTION_COLUMNS)


@validate_arguments
def audit_expression_input_candidates(
    interactions: pl.DataFrame,
    tahoe_genes: pl.DataFrame,
    drugs: pl.DataFrame,
    hgnc_aliases: pl.DataFrame,
    settings: ExpressionInputUniverseAuditSettings,
) -> ExpressionInputCandidates:
    """Resolve public annotations and summarize graph candidates before choosing a budget.

    Args:
        interactions (pl.DataFrame): Human protein records from ``OmniPathLoader``.
        tahoe_genes (pl.DataFrame): Tahoe symbols, Ensembl IDs, and token IDs.
        drugs (pl.DataFrame): Frozen ordered drugs with raw ``targets`` annotations.
        hgnc_aliases (pl.DataFrame): Exploded HGNC approved, previous, and alias symbols.
        settings (ExpressionInputUniverseAuditSettings): Source parsing and network policy.

    Returns:
        ExpressionInputCandidates: Source-only graph, resolutions, and candidate counts.
    """
    if settings.network.keep_self_loops:
        raise ValueError("Expression graphs use residual paths instead of stored self edges.")
    if not {"gene_symbol", "ensembl_id", "token_id"}.issubset(tahoe_genes.columns):
        raise ValueError("Tahoe genes require gene_symbol, ensembl_id, and token_id.")
    if tahoe_genes.select("ensembl_id", "token_id").null_count().sum_horizontal().sum():
        raise ValueError("Tahoe stable gene identities must be complete.")
    if (
        tahoe_genes["ensembl_id"].n_unique() != tahoe_genes.height
        or tahoe_genes["token_id"].n_unique() != tahoe_genes.height
    ):
        raise ValueError("Tahoe Ensembl and token identities must be unique.")
    if (tahoe_genes["ensembl_id"] == "").any():
        raise ValueError("Tahoe Ensembl identities must be nonempty.")
    if not {"drug", "targets"}.issubset(drugs.columns):
        raise ValueError("Frozen drugs require drug and targets columns.")
    if drugs["drug"].null_count() or drugs["drug"].n_unique() != drugs.height:
        raise ValueError("Frozen drug identities must be unique and complete.")
    if not drugs.height or drugs["drug"].is_in(["", "dmso"]).any():
        raise ValueError("The frozen drug catalog must contain active treatments only.")
    aliases = _alias_lookup(hgnc_aliases)
    measured: dict[str, list[tuple[str, int]]] = {}
    for symbol, ensembl, token in tahoe_genes.select(
        "gene_symbol", "ensembl_id", "token_id"
    ).iter_rows():
        evidence = aliases.get(symbol)
        if evidence is not None and evidence["status"] == "resolved":
            measured.setdefault(evidence["approved_symbol"], []).append((ensembl, token))
    target_rows = []
    for drug, raw_targets in drugs.select("drug", "targets").iter_rows():
        raw = [] if raw_targets is None else str(raw_targets).split(settings.target_delimiter)
        target_rows.extend(("drug_target", drug, value.strip()) for value in raw if value.strip())
    target_resolution = _resolve_symbols(target_rows, aliases, measured).unique(maintain_order=True)
    measured_resolution = _resolve_symbols(
        [
            ("measured_gene", ensembl, symbol)
            for symbol, ensembl in tahoe_genes.select("gene_symbol", "ensembl_id").iter_rows()
        ],
        aliases,
        measured,
    )
    endpoint_symbols = pl.concat(
        [interactions["source_genesymbol"], interactions["target_genesymbol"]]
    ).unique()
    endpoint_resolution = _resolve_symbols(
        [("network_endpoint", symbol, symbol) for symbol in endpoint_symbols], aliases, measured
    )
    endpoint_map = endpoint_resolution.filter(
        pl.col("status").is_in(["resolved", "absent_measured", "ambiguous_measured"])
    )
    canonical = dict(endpoint_map.select("raw_symbol", "approved_symbol").iter_rows())
    resolved_interactions = interactions.with_columns(
        pl.col("source_genesymbol").replace_strict(canonical, default=None),
        pl.col("target_genesymbol").replace_strict(canonical, default=None),
    ).filter(pl.col("source_genesymbol").is_not_null(), pl.col("target_genesymbol").is_not_null())
    target_symbols = (
        target_resolution.filter(
            pl.col("status").is_in(["resolved", "absent_measured", "ambiguous_measured"])
        )["approved_symbol"]
        .drop_nulls()
        .unique()
        .to_list()
    )
    network_symbols = sorted(
        set(resolved_interactions["source_genesymbol"])
        | set(resolved_interactions["target_genesymbol"])
        | set(target_symbols)
    )
    dummy_genes = [f"{symbol} ({index + 1})" for index, symbol in enumerate(network_symbols)]
    canonical_targets = (
        target_resolution.filter(pl.col("approved_symbol").is_not_null())
        .group_by("owner", maintain_order=True)
        .agg(pl.col("approved_symbol").unique(maintain_order=True).str.join(","))
        .rename({"owner": "broad_id", "approved_symbol": "target"})
    )
    canonical_targets = drugs.select(pl.col("drug").alias("broad_id")).join(
        canonical_targets, on="broad_id", how="left", maintain_order="left", validate="1:1"
    )
    network = build_gene_network(
        resolved_interactions, dummy_genes, canonical_targets, settings.network
    )
    network_node_symbols = set(network.nodes["symbol"])
    directed = network.edges.filter(pl.col("relation") != "undirected")
    target_link_audit = {}
    for drug in drugs["drug"]:
        symbols = set(
            target_resolution.filter(
                (pl.col("owner") == drug) & pl.col("approved_symbol").is_not_null()
            )["approved_symbol"]
        )
        indices = set(network.nodes.filter(pl.col("symbol").is_in(symbols))["node_index"].to_list())
        outgoing = directed.filter(pl.col("source_index").is_in(indices))
        incoming = directed.filter(pl.col("target_index").is_in(indices))
        one_step = set(outgoing["target_index"]) | set(incoming["source_index"])
        two_step = set(one_step)
        if one_step:
            two_step |= set(directed.filter(pl.col("source_index").is_in(one_step))["target_index"])
            two_step |= set(directed.filter(pl.col("target_index").is_in(one_step))["source_index"])
        measured_symbols = set(
            measured_resolution.filter(pl.col("status") == "resolved")["approved_symbol"]
        )
        target_link_audit[drug] = {
            "canonical_targets": len(symbols),
            "network_targets": len(symbols & network_node_symbols),
            "directed_outgoing_edges": outgoing.height,
            "directed_incoming_edges": incoming.height,
            "measured_genes_within_one_directed_step": len(
                set(network.nodes.filter(pl.col("node_index").is_in(one_step))["symbol"])
                & measured_symbols
            ),
            "measured_genes_within_two_directed_steps": len(
                set(network.nodes.filter(pl.col("node_index").is_in(two_step))["symbol"])
                & measured_symbols
            ),
        }
    status_counts = {
        status: int(target_resolution.filter(pl.col("status") == status).height)
        for status in sorted(target_resolution["status"].unique())
    }
    audit = {
        "settings": settings.model_dump(mode="json"),
        "drugs": drugs.height,
        "raw_target_annotations": target_resolution.height,
        "target_resolution_status": status_counts,
        "drugs_without_target_annotation": int(
            drugs.height - target_resolution["owner"].n_unique()
        ),
        "canonical_target_symbols": len(set(target_symbols)),
        "measured_canonical_target_symbols": int(
            target_resolution.filter(pl.col("status") == "resolved")["approved_symbol"].n_unique()
        ),
        "network_endpoint_resolution_status": {
            status: int(endpoint_resolution.filter(pl.col("status") == status).height)
            for status in sorted(endpoint_resolution["status"].unique())
        },
        "network": network.summary,
        "measured_genes": tahoe_genes.height,
        "measured_resolution_status": {
            status: int(measured_resolution.filter(pl.col("status") == status).height)
            for status in sorted(measured_resolution["status"].unique())
        },
        "measured_canonical_genes_absent_network": int(
            len(
                set(measured_resolution.filter(pl.col("status") == "resolved")["approved_symbol"])
                - network_node_symbols
            )
        ),
        "directed_potential_paths": target_link_audit,
        "budget_selected": False,
    }
    return ExpressionInputCandidates(
        drug_ids=drugs["drug"].to_list(),
        network=network,
        target_resolution=target_resolution,
        measured_resolution=measured_resolution,
        audit=audit,
    )


@validate_arguments
def build_expression_input_universe(
    candidates: ExpressionInputCandidates,
    output_gene_ids: Annotated[list[str], Field(min_length=1)],
    settings: ExpressionInputUniverseBuildSettings,
) -> ExpressionInputUniverse:
    """Bind training-selected outputs and a reviewed one-hop candidate budget.

    Args:
        candidates (ExpressionInputCandidates): Reviewed source-only candidate audit.
        output_gene_ids (list[str]): Training-selected Tahoe Ensembl IDs in output order.
        settings (ExpressionInputUniverseBuildSettings): Reviewed total node budget.

    Returns:
        ExpressionInputUniverse: Schema-2 graph and complete selection provenance.
    """
    if len(set(output_gene_ids)) != len(output_gene_ids):
        raise ValueError("Output Ensembl identities must be unique.")
    measured = candidates.measured_resolution
    by_ensembl = {row["owner"]: row for row in measured.iter_rows(named=True)}
    if missing := sorted(set(output_gene_ids) - set(by_ensembl)):
        raise ValueError(f"Output genes are absent from Tahoe metadata: {missing}.")
    output_rows = [by_ensembl[value] for value in output_gene_ids]
    attached_symbols = [
        row["approved_symbol"] if row["status"] == "resolved" else None for row in output_rows
    ]
    duplicated_attachment = {
        symbol for symbol in attached_symbols if symbol and attached_symbols.count(symbol) > 1
    }
    output_nodes = {
        gene: (
            f"ensembl:{gene}"
            if symbol is None or symbol in duplicated_attachment
            else f"symbol:{symbol}"
        )
        for gene, symbol in zip(output_gene_ids, attached_symbols, strict=True)
    }
    target_symbols = sorted(
        set(candidates.target_resolution["approved_symbol"].drop_nulls().to_list())
    )
    required = set(output_nodes.values()) | {f"symbol:{symbol}" for symbol in target_symbols}
    if len(required) > settings.node_budget:
        raise ValueError(
            f"Required outputs and external targets need {len(required)} nodes, beyond the "
            f"reviewed budget {settings.node_budget}."
        )
    network_nodes = candidates.network.nodes.select("node_index", "symbol")
    index_symbol = dict(network_nodes.iter_rows())
    required_symbols = {
        value.removeprefix("symbol:") for value in required if value.startswith("symbol:")
    }
    edge_rows = candidates.network.edges.with_columns(
        pl.col("source_index").replace_strict(index_symbol).alias("source_symbol"),
        pl.col("target_index").replace_strict(index_symbol).alias("target_symbol"),
    )
    incident = edge_rows.filter(
        pl.col("source_symbol").is_in(required_symbols)
        | pl.col("target_symbol").is_in(required_symbols)
    )
    candidate_symbols = (
        set(incident["source_symbol"]) | set(incident["target_symbol"])
    ) - required_symbols
    output_symbols = {
        symbol
        for symbol in attached_symbols
        if symbol is not None and symbol not in duplicated_attachment
    }
    upstream = set(
        edge_rows.filter(
            (pl.col("relation") != "undirected") & pl.col("target_symbol").is_in(output_symbols)
        )["source_symbol"]
    )
    support = {
        symbol: {"touched": set(), "effort": 0, "records": 0} for symbol in candidate_symbols
    }
    for source, target, effort, records in incident.select(
        "source_symbol", "target_symbol", "curation_effort", "n_records"
    ).iter_rows():
        for symbol, neighbour in ((source, target), (target, source)):
            if symbol in support:
                support[symbol]["touched"].add(neighbour)
                support[symbol]["effort"] = max(support[symbol]["effort"], effort)
                support[symbol]["records"] += records
    ranked = [
        (
            symbol,
            symbol in upstream,
            len(values["touched"] & required_symbols),
            values["effort"],
            values["records"],
        )
        for symbol, values in support.items()
    ]
    ranked.sort(key=lambda row: (-row[1], -row[2], -row[3], -row[4], row[0]))
    selected_candidates = ranked[: settings.node_budget - len(required)]
    selected_symbols = required_symbols | {row[0] for row in selected_candidates}
    selected_node_ids = sorted(required | {f"symbol:{row[0]}" for row in selected_candidates})
    node_index = {node: index for index, node in enumerate(selected_node_ids)}
    gene_by_symbol = {
        row["approved_symbol"]: row["owner"]
        for row in measured.filter(pl.col("status") == "resolved").iter_rows(named=True)
        if row["approved_symbol"] not in duplicated_attachment
    }
    input_gene_ids = list(output_gene_ids)
    for node in selected_node_ids:
        gene = (
            gene_by_symbol.get(node.removeprefix("symbol:")) if node.startswith("symbol:") else None
        )
        if gene is not None and gene not in input_gene_ids:
            input_gene_ids.append(gene)
    input_index = {gene: index for index, gene in enumerate(input_gene_ids)}
    node_records = []
    for node in selected_node_ids:
        symbol = node.removeprefix("symbol:") if node.startswith("symbol:") else None
        genes = [gene for gene, identity in output_nodes.items() if identity == node]
        measured_gene = genes[0] if genes else gene_by_symbol.get(symbol)
        roles = []
        if genes:
            roles.append("output")
        if symbol in target_symbols:
            roles.append("drug_target")
        if symbol in upstream and symbol not in required_symbols:
            roles.append("regulator_candidate")
        if symbol in {row[0] for row in selected_candidates}:
            roles.append("connector")
        node_records.append(
            {
                "node_index": node_index[node],
                "node_id": node,
                "approved_symbol": symbol,
                "ensembl_id": measured_gene,
                "expression_index": input_index.get(measured_gene),
                "roles": roles,
                "biological_mapping_available": symbol is not None,
            }
        )
    nodes = pl.DataFrame(node_records)
    retained_edges = edge_rows.filter(
        pl.col("source_symbol").is_in(selected_symbols),
        pl.col("target_symbol").is_in(selected_symbols),
    ).with_columns(
        pl.concat_str(pl.lit("symbol:"), pl.col("source_symbol"))
        .replace_strict(node_index)
        .alias("selected_source_index"),
        pl.concat_str(pl.lit("symbol:"), pl.col("target_symbol"))
        .replace_strict(node_index)
        .alias("selected_target_index"),
    )
    relation_index = {name: index for index, name in enumerate(RELATIONS)}
    edge_triples = retained_edges.select(
        "selected_source_index", "selected_target_index", "relation"
    ).with_columns(pl.col("relation").replace_strict(relation_index).alias("relation_index"))
    edge_index = torch.tensor(
        edge_triples.select("selected_source_index", "selected_target_index").to_numpy().T,
        dtype=torch.long,
    )
    edge_type = torch.tensor(edge_triples["relation_index"].to_numpy(), dtype=torch.long)
    active_drug_ids = candidates.drug_ids
    drug_ids = ["dmso", *active_drug_ids]
    target_matrix = torch.zeros((len(drug_ids), len(nodes)))
    for drug_index, drug in enumerate(active_drug_ids, start=1):
        for symbol in candidates.target_resolution.filter(
            (pl.col("owner") == drug) & pl.col("approved_symbol").is_not_null()
        )["approved_symbol"]:
            identity = f"symbol:{symbol}"
            if identity in node_index:
                target_matrix[drug_index, node_index[identity]] = 1
    expression_indices = torch.tensor(
        [(-1 if value is None else value) for value in nodes["expression_index"]], dtype=torch.long
    )
    graph_audit = {
        **candidates.audit,
        "response_gene_ids": output_gene_ids,
        "expression_gene_ids": input_gene_ids,
        "budget_selected": True,
        "build_settings": settings.model_dump(mode="json"),
        "node_budget": settings.node_budget,
        "required_nodes": len(required),
        "candidate_nodes": len(ranked),
        "selected_candidate_nodes": len(selected_candidates),
        "duplicated_output_symbol_attachments": sorted(duplicated_attachment),
        "isolated_output_nodes": [
            gene for gene, node in output_nodes.items() if node.startswith("ensembl:")
        ],
        "acceptance_counts": {
            "output_genes": len(output_gene_ids),
            "input_genes": len(input_gene_ids),
            "graph_nodes": len(nodes),
            "graph_edges": retained_edges.height,
            "active_drugs": len(active_drug_ids),
            "vehicle_rows": 1,
            "mapped_target_assignments": int(target_matrix.sum().item()),
        },
    }
    graph = ExpressionBiologyGraph(
        schema_version=2,
        expression_gene_ids=input_gene_ids,
        response_gene_ids=output_gene_ids,
        symbols=selected_node_ids,
        expression_index=expression_indices,
        edge_index=edge_index,
        edge_type=edge_type,
        drug_ids=drug_ids,
        drug_targets=target_matrix,
        audit=graph_audit,
    )
    return ExpressionInputUniverse(
        graph=graph,
        nodes=nodes,
        edges=retained_edges,
        target_resolution=candidates.target_resolution,
        audit=graph_audit,
    )

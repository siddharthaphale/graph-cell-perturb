"""Build a typed interaction graph aligned to measured expression genes."""

import json
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
import polars as pl
from pydantic import Field, NonNegativeInt, PositiveInt, model_validator
from scipy import sparse

from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.utils.validation import StrictModel, validate_arguments

# Stored relation types; inverse relations are derived when a model is constructed.
RELATIONS = ("activation", "inhibition", "directed_unsigned", "undirected")


EDGE_SCHEMA = {
    "source_genesymbol": pl.String,
    "target_genesymbol": pl.String,
    "is_directed": pl.Boolean,
    "is_stimulation": pl.Boolean,
    "is_inhibition": pl.Boolean,
    "consensus_stimulation": pl.Boolean,
    "consensus_inhibition": pl.Boolean,
    "sources": pl.String,
    "curation_effort": pl.Int64,
}


NODE_SCHEMA = {
    "node_index": pl.Int64,
    "symbol": pl.String,
    "expression_column": pl.String,
    "expression_index": pl.Int64,
}


NODE_COLUMNS = tuple(NODE_SCHEMA)


EDGE_COLUMNS = (
    "source_index",
    "target_index",
    "relation",
    "n_records",
    "curation_effort",
    "sources",
)


TARGET_COLUMNS = ("broad_id", "symbol", "node_index", "mapped")


NETWORK_FILES = ("nodes.parquet", "edges.parquet", "targets.parquet")


# Expression columns are named "SYMBOL (ENTREZ)"; interactions are matched by the symbol.
GENE_COLUMN_PATTERN = r"^(.+) \((\d+)\)$"


class GeneNetworkSettings(StrictModel):
    """Select interaction collections and the rules that turn records into typed edges."""

    datasets: Annotated[tuple[str, ...], Field(min_length=1, strict=False)]
    organism: PositiveInt
    min_curation_effort: NonNegativeInt
    conflict_rule: Literal["unsigned", "consensus"]
    keep_self_loops: bool


class DrugTargetInput(StrictModel):
    """Check expression genes and drug identifiers before mapping targets onto genes."""

    genes: list[str]
    targets: pl.DataFrame

    @model_validator(mode="after")
    def validate_genes_and_drugs(self) -> Self:
        """Require unique gene symbols and unique drug identifiers with target annotations.

        Returns:
            Self: Inputs whose genes map to symbols one-to-one.
        """
        symbols = extract_gene_symbols(self.genes)
        if symbols.null_count():
            raise ValueError("Expression columns must be formatted 'SYMBOL (ENTREZ)'.")
        duplicated = sorted(set(symbols.filter(symbols.is_duplicated())))
        if duplicated:
            raise ValueError(f"Gene symbols appear in several expression columns: {duplicated}.")
        if not {"broad_id", "target"}.issubset(self.targets.columns):
            raise ValueError("Drug targets need broad_id and target columns.")
        identifiers = self.targets["broad_id"]
        if identifiers.null_count() or identifiers.n_unique() != self.targets.height:
            raise ValueError("Drug identifiers must be unique and nonmissing.")
        return self


class GeneNetworkInput(DrugTargetInput):
    """Check interaction records in addition to expression genes and drug targets."""

    edges: pl.DataFrame
    config: GeneNetworkSettings

    @model_validator(mode="after")
    def validate_inputs(self) -> Self:
        """Require typed interaction columns.

        Returns:
            Self: Inputs with the interaction schema used for graph construction.
        """
        schema = self.edges.schema
        wrong = [name for name, dtype in EDGE_SCHEMA.items() if schema.get(name) != dtype]
        if wrong:
            raise ValueError(f"Interaction columns missing or mistyped: {wrong}.")
        return self


class GeneNetwork(StrictModel):
    """Hold expression-aligned nodes, typed edges, drug-target assignments, and a summary."""

    nodes: pl.DataFrame
    edges: pl.DataFrame
    targets: pl.DataFrame
    summary: dict

    @model_validator(mode="after")
    def validate_tables(self) -> Self:
        """Check table columns, index ranges, edge uniqueness, and target-node agreement.

        Returns:
            Self: Tables whose indices address the node table consistently.
        """
        for frame, columns in (
            (self.nodes, NODE_COLUMNS),
            (self.edges, EDGE_COLUMNS),
            (self.targets, TARGET_COLUMNS),
        ):
            if tuple(frame.columns) != columns:
                raise ValueError(f"Expected columns {columns}, found {tuple(frame.columns)}.")
        count = self.nodes.height
        if not self.nodes["node_index"].equals(pl.Series("node_index", np.arange(count))):
            raise ValueError("Node indices must run from zero in table order.")
        for column in ("symbol", "expression_column", "expression_index"):
            values = self.nodes[column]
            if values.null_count() or values.n_unique() != count:
                raise ValueError(f"Node column {column!r} must be unique and nonmissing.")
        if (self.nodes["expression_index"] < 0).any():
            raise ValueError("Expression indices must be nonnegative.")
        for column in ("source_index", "target_index"):
            values = self.edges[column]
            if values.null_count() or (values < 0).any() or (values >= count).any():
                raise ValueError(f"Edge column {column!r} must index existing nodes.")
        if not self.edges["relation"].is_in(RELATIONS).all():
            raise ValueError(f"Edge relations must be among {RELATIONS}.")
        if self.edges.select("source_index", "target_index", "relation").is_duplicated().any():
            raise ValueError("Each source, target, and relation may appear once.")
        undirected = self.edges.filter(pl.col("relation") == "undirected")
        if (undirected["source_index"] > undirected["target_index"]).any():
            raise ValueError("Undirected edges must be stored once with source <= target.")
        if (self.edges["n_records"] < 1).any():
            raise ValueError("Every edge needs at least one supporting record.")
        if self.targets.select("broad_id", "symbol").is_duplicated().any():
            raise ValueError("Each drug and target symbol may appear once.")
        if not self.targets["mapped"].equals(
            self.targets["node_index"].is_not_null().alias("mapped")
        ):
            raise ValueError("Targets are mapped exactly when they carry a node index.")
        mapped = self.targets.filter(pl.col("mapped"))
        if mapped.height and (
            (mapped["node_index"] < 0).any()
            or (mapped["node_index"] >= count).any()
            or not self.nodes["symbol"].gather(mapped["node_index"]).equals(mapped["symbol"])
        ):
            raise ValueError("Mapped targets must index the node with the same symbol.")
        return self


def extract_gene_symbols(genes: list[str]) -> pl.Series:
    """Extract gene symbols from expression column names.

    Args:
        genes (list[str]): Expression column names formatted "SYMBOL (ENTREZ)".

    Returns:
        pl.Series: Symbol per column, null where the name does not follow the format.
    """
    return pl.Series("symbol", genes, dtype=pl.String).str.extract(GENE_COLUMN_PATTERN, 1)


def _assign_relations(records: pl.DataFrame, conflict_rule: str) -> pl.DataFrame:
    """Assign one stored relation type to each interaction record.

    Args:
        records (pl.DataFrame): Records with boolean direction, sign, and consensus flags.
        conflict_rule (str): "consensus" resolves records flagged with both signs when exactly
            one consensus sign is set; "unsigned" keeps every such record directed_unsigned.

    Returns:
        pl.DataFrame: Records with a ``relation`` column.
    """
    stimulation, inhibition = pl.col("is_stimulation"), pl.col("is_inhibition")
    consensus_stimulation = pl.col("consensus_stimulation")
    consensus_inhibition = pl.col("consensus_inhibition")
    if conflict_rule == "consensus":
        resolved = (
            pl.when(consensus_stimulation & ~consensus_inhibition)
            .then(pl.lit("activation"))
            .when(consensus_inhibition & ~consensus_stimulation)
            .then(pl.lit("inhibition"))
            .otherwise(pl.lit("directed_unsigned"))
        )
    else:
        resolved = pl.lit("directed_unsigned")
    relation = (
        pl.when(~pl.col("is_directed"))
        .then(pl.lit("undirected"))
        .when(stimulation & ~inhibition)
        .then(pl.lit("activation"))
        .when(inhibition & ~stimulation)
        .then(pl.lit("inhibition"))
        .when(stimulation & inhibition)
        .then(resolved)
        .otherwise(pl.lit("directed_unsigned"))
    )
    return records.with_columns(
        relation.alias("relation"),
        (pl.col("is_directed") & stimulation & inhibition).alias("conflicting_signs"),
    )


def _summarize_degrees(edges: pl.DataFrame, count: int) -> tuple[dict, int]:
    """Summarize in- and out-degrees per relation over all nodes and count isolated nodes.

    Args:
        edges (pl.DataFrame): Stored edges with node indices and relation types.
        count (int): Number of nodes.

    Returns:
        tuple[dict, int]: Degree mean, median, and maximum by relation and direction; number
            of nodes without any stored edge. Undirected edges count at both endpoints, so
            their in- and out-degrees are equal.
    """

    def describe(degree: np.ndarray) -> dict:
        """Reduce a per-node degree vector to summary statistics.

        Args:
            degree (np.ndarray): Degree of every node.

        Returns:
            dict: Mean, median, and maximum degree.
        """
        return {
            "mean": float(degree.mean()) if count else 0.0,
            "median": float(np.median(degree)) if count else 0.0,
            "max": int(degree.max()) if count else 0,
        }

    degrees = {}
    for relation in RELATIONS:
        subset = edges.filter(pl.col("relation") == relation)
        out_degree = np.bincount(subset["source_index"].to_numpy(), minlength=count)
        in_degree = np.bincount(subset["target_index"].to_numpy(), minlength=count)
        if relation == "undirected":
            out_degree = in_degree = out_degree + in_degree
        degrees[relation] = {"in": describe(in_degree), "out": describe(out_degree)}
    endpoints = np.concatenate([edges["source_index"].to_numpy(), edges["target_index"].to_numpy()])
    isolated = int((np.bincount(endpoints, minlength=count) == 0).sum())
    return degrees, isolated


def _map_targets(targets: pl.DataFrame, lookup: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Split comma-separated drug targets and map each symbol to a node.

    Args:
        targets (pl.DataFrame): Drugs with ``broad_id`` and comma-separated ``target`` symbols.
        lookup (pl.DataFrame): Node ``symbol`` and ``node_index`` pairs.

    Returns:
        tuple[pl.DataFrame, dict]: One row per annotated drug and target symbol, and per-drug
            coverage counts. Drugs without annotations have no rows and count as unmapped.
    """
    table = (
        targets.select("broad_id", pl.col("target").cast(pl.String).str.split(",").alias("symbol"))
        .explode("symbol")
        .with_columns(pl.col("symbol").str.strip_chars())
        .filter(pl.col("symbol").is_not_null() & (pl.col("symbol") != ""))
        .unique(["broad_id", "symbol"], maintain_order=True)
        .join(lookup, on="symbol", how="left", validate="m:1", maintain_order="left")
        .with_columns(pl.col("node_index").is_not_null().alias("mapped"))
        .select(TARGET_COLUMNS)
    )
    per_drug = table.group_by("broad_id").agg(
        pl.col("mapped").all().alias("all_mapped"), pl.col("mapped").any().alias("any_mapped")
    )
    any_mapped = int(per_drug["any_mapped"].sum())
    coverage = {
        "n_drugs": targets.height,
        "drugs_without_target_annotation": targets.height - per_drug.height,
        "drugs_all_targets_mapped": int(per_drug["all_mapped"].sum()),
        "drugs_any_target_mapped": any_mapped,
        "drugs_no_target_mapped": targets.height - any_mapped,
        "target_symbols": table["symbol"].n_unique(),
        "mapped_target_symbols": table.filter(pl.col("mapped"))["symbol"].n_unique(),
    }
    return table, coverage


def map_drug_targets(drugs: pl.DataFrame, genes: list[str]) -> tuple[pl.DataFrame, dict]:
    """Map each drug's comma-separated target symbols onto expression gene columns.

    Args:
        drugs (pl.DataFrame): Drugs with ``broad_id`` and comma-separated ``target`` symbols.
        genes (list[str]): Expression column names formatted "SYMBOL (ENTREZ)", in bundle order.

    Returns:
        tuple[pl.DataFrame, dict]: One row per annotated drug and target symbol whose
            ``node_index`` is the expression column index (null when unmapped), and per-drug
            coverage counts.
    """
    inputs = DrugTargetInput(genes=genes, targets=drugs)
    lookup = pl.DataFrame(
        {"symbol": extract_gene_symbols(inputs.genes), "node_index": np.arange(len(genes))},
        schema={"symbol": pl.String, "node_index": pl.Int64},
    )
    return _map_targets(inputs.targets, lookup)


@validate_arguments
def expand_gene_neighborhoods(
    gene_sets: np.ndarray, edges: pl.DataFrame, hops: NonNegativeInt
) -> np.ndarray:
    """Add every gene within a number of interaction steps of each gene set.

    Every stored relation counts as one undirected step, so directed and inverse edges reach
    the same neighbors.

    Args:
        gene_sets (np.ndarray): Boolean set-by-node membership matrix.
        edges (pl.DataFrame): Stored edges with ``source_index`` and ``target_index`` columns.
        hops (int): Maximum number of undirected steps from a member gene.

    Returns:
        np.ndarray: Boolean set-by-node membership including each set's neighborhood.
    """
    if gene_sets.ndim != 2 or gene_sets.dtype != np.bool_:
        raise ValueError("Gene sets must be a boolean set-by-node matrix.")
    count = gene_sets.shape[1]
    source = edges["source_index"].to_numpy()
    target = edges["target_index"].to_numpy()
    for values in (source, target):
        if len(values) and (values.min() < 0 or values.max() >= count):
            raise ValueError("Edge endpoints must index the gene-set columns.")
    adjacency = sparse.csr_matrix(
        (
            np.ones(2 * len(source), dtype=np.float32),
            (np.concatenate([source, target]), np.concatenate([target, source])),
        ),
        shape=(count, count),
    )
    reached = gene_sets.copy()
    for _ in range(hops):
        reached |= (sparse.csr_matrix(reached, dtype=np.float32) @ adjacency).toarray() > 0
    return reached


def build_gene_network(
    edges: pl.DataFrame, genes: list[str], targets: pl.DataFrame, config: GeneNetworkSettings
) -> GeneNetwork:
    """Map interaction records onto expression genes and collapse them into typed edges.

    Args:
        edges (pl.DataFrame): Interaction records from ``OmniPathLoader.load``.
        genes (list[str]): Expression column names formatted "SYMBOL (ENTREZ)", in bundle order.
        targets (pl.DataFrame): Drugs with ``broad_id`` and comma-separated ``target`` symbols.
        config (GeneNetworkSettings): Curation threshold, sign-conflict rule, and self-loop policy.

    Returns:
        GeneNetwork: One node per expression gene, stored edges without inverse relations,
            drug-target assignments, and a construction summary.
    """
    inputs = GeneNetworkInput(edges=edges, genes=genes, targets=targets, config=config)
    config = inputs.config
    nodes = pl.DataFrame(
        {
            "node_index": np.arange(len(genes)),
            "symbol": extract_gene_symbols(inputs.genes),
            "expression_column": inputs.genes,
            "expression_index": np.arange(len(genes)),
        },
        schema=NODE_SCHEMA,
    )
    lookup = nodes.select("symbol", "node_index")
    records = inputs.edges.select(list(EDGE_SCHEMA))
    dropped = {}
    keep = pl.col("curation_effort") >= config.min_curation_effort
    dropped["below_min_curation_effort"] = records.filter(~keep).height
    records = records.filter(keep)
    for end in ("source", "target"):
        records = records.join(
            lookup.rename({"symbol": f"{end}_genesymbol", "node_index": f"{end}_index"}),
            on=f"{end}_genesymbol",
            how="left",
            validate="m:1",
        )
    source_missing = pl.col("source_index").is_null()
    target_missing = pl.col("target_index").is_null()
    dropped["missing_source_gene"] = records.filter(source_missing & ~target_missing).height
    dropped["missing_target_gene"] = records.filter(~source_missing & target_missing).height
    dropped["missing_both_genes"] = records.filter(source_missing & target_missing).height
    records = records.filter(~source_missing & ~target_missing)
    self_loop = pl.col("source_index") == pl.col("target_index")
    dropped["self_loop"] = 0
    if not config.keep_self_loops:
        dropped["self_loop"] = records.filter(self_loop).height
        records = records.filter(~self_loop)
    records = _assign_relations(records, config.conflict_rule)
    undirected = pl.col("relation") == "undirected"
    records = records.with_columns(
        pl.when(undirected)
        .then(pl.min_horizontal("source_index", "target_index"))
        .otherwise(pl.col("source_index"))
        .alias("source_index"),
        pl.when(undirected)
        .then(pl.max_horizontal("source_index", "target_index"))
        .otherwise(pl.col("target_index"))
        .alias("target_index"),
    )
    network_edges = (
        records.group_by("source_index", "target_index", "relation")
        .agg(
            pl.len().cast(pl.Int64).alias("n_records"),
            pl.col("curation_effort").max(),
            pl.col("sources").str.split(";").explode().drop_nulls().unique().sort().str.join(";"),
        )
        .sort("source_index", "target_index", "relation")
        .select(EDGE_COLUMNS)
    )
    conflicts = records.filter(pl.col("conflicting_signs"))
    opposite_pairs = (
        network_edges.filter(pl.col("relation").is_in(["activation", "inhibition"]))
        .group_by("source_index", "target_index")
        .len()
        .filter(pl.col("len") > 1)
        .height
    )
    degrees, isolated = _summarize_degrees(network_edges, nodes.height)
    target_table, coverage = _map_targets(inputs.targets, lookup)
    counts = network_edges["relation"].value_counts()
    summary = {
        "n_nodes": nodes.height,
        "n_edges": network_edges.height,
        "edges_by_relation": {
            relation: int(counts.filter(pl.col("relation") == relation)["count"].sum())
            for relation in RELATIONS
        },
        "degree_by_relation": degrees,
        "n_isolated_nodes": isolated,
        "records": {
            "input": inputs.edges.height,
            "retained": records.height,
            "merged_into_existing_edges": records.height - network_edges.height,
        },
        "dropped_records": dropped,
        "conflicting_signs": {
            "records_with_both_signs": conflicts.height,
            "resolved_activation": conflicts.filter(pl.col("relation") == "activation").height,
            "resolved_inhibition": conflicts.filter(pl.col("relation") == "inhibition").height,
            "directed_unsigned": conflicts.filter(pl.col("relation") == "directed_unsigned").height,
            "pairs_with_activation_and_inhibition": opposite_pairs,
        },
        "target_coverage": coverage,
        "config": config.model_dump(mode="json"),
    }
    return GeneNetwork(nodes=nodes, edges=network_edges, targets=target_table, summary=summary)


@validate_arguments
def write_gene_network(
    network: GeneNetwork, output_dir: str | Path, *, provenance: dict | None = None
) -> dict:
    """Write the network tables and a manifest with their digests to a new directory.

    Args:
        network (GeneNetwork): Validated network to persist.
        output_dir (str | Path): Destination; it must be absent or empty.
        provenance (dict | None): Optional source identities recorded in the manifest.

    Returns:
        dict: Manifest with the summary, provenance, and SHA-256 digest of each table.
    """
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to write into nonempty directory {output_dir}.")
    output_dir.mkdir(parents=True, exist_ok=True)
    network.nodes.write_parquet(output_dir / "nodes.parquet")
    network.edges.write_parquet(output_dir / "edges.parquet")
    network.targets.write_parquet(output_dir / "targets.parquet")
    manifest = {
        "schema_version": 1,
        "summary": network.summary,
        "provenance": provenance,
        "files": {name: compute_file_sha256(output_dir / name) for name in NETWORK_FILES},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


class GeneNetworkLoader:
    """Own a network directory and verify its recorded table digests before use."""

    @validate_arguments
    def __init__(self, directory: str | Path):
        """Set the network location.

        Args:
            directory (str | Path): Directory written by ``write_gene_network``.

        Returns:
            None: Store the directory.
        """
        self.directory = Path(directory)
        self.files_sha256: dict[str, str] | None = None

    def load(self) -> GeneNetwork:
        """Verify the table digests recorded in the manifest and read the tables.

        Returns:
            GeneNetwork: Validated nodes, edges, drug targets, and construction summary.
        """
        manifest = json.loads((self.directory / "manifest.json").read_text())
        recorded = manifest.get("files", {})
        if set(recorded) != set(NETWORK_FILES):
            raise ValueError(f"The network manifest must record digests of {NETWORK_FILES}.")
        for name in NETWORK_FILES:
            if compute_file_sha256(self.directory / name) != recorded[name]:
                raise ValueError(f"Network file changed since it was written: {name}")
        network = GeneNetwork(
            nodes=pl.read_parquet(self.directory / "nodes.parquet"),
            edges=pl.read_parquet(self.directory / "edges.parquet"),
            targets=pl.read_parquet(self.directory / "targets.parquet"),
            summary=manifest["summary"],
        )
        self.files_sha256 = dict(recorded)
        return network

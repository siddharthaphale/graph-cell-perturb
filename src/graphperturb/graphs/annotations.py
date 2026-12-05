"""Read verified human gene aliases and typed protein-interaction annotations."""

import lzma
from pathlib import Path
from typing import Annotated

import polars as pl
from pydantic import Field, PositiveInt

from graphperturb.data_loaders.source_files import load_dataset_files
from graphperturb.utils.paths import DATA_DIR
from graphperturb.utils.validation import validate_arguments

DATASET_ID = "omnipath_interactions"


DATASET_COLUMNS = (
    "omnipath",
    "kinaseextra",
    "ligrecextra",
    "pathwayextra",
    "mirnatarget",
    "dorothea",
    "collectri",
    "tf_target",
    "lncrna_mrna",
    "tf_mirna",
    "small_molecule",
)


SIGN_COLUMNS = (
    "is_directed",
    "is_stimulation",
    "is_inhibition",
    "consensus_direction",
    "consensus_stimulation",
    "consensus_inhibition",
)


IDENTITY_COLUMNS = ("source_genesymbol", "target_genesymbol", "source", "target")


ENTITY_COLUMNS = (
    "ncbi_tax_id_source",
    "entity_type_source",
    "ncbi_tax_id_target",
    "entity_type_target",
)


OUTPUT_COLUMNS = (*IDENTITY_COLUMNS, *SIGN_COLUMNS, "sources", "curation_effort", "type")


REQUIRED_COLUMNS = (*OUTPUT_COLUMNS, *DATASET_COLUMNS, *ENTITY_COLUMNS)


class OmniPathLoader:
    """Own the verified OmniPath archive and filter it to one organism's protein interactions."""

    @validate_arguments
    def __init__(self, data_dir: str | Path = DATA_DIR, *, manifest_path: str | Path | None = None):
        """Set the source paths and initialize the filtering audit.

        Args:
            data_dir (str | Path): Root containing registered datasets.
            manifest_path (str | Path | None): Dataset manifest, or the repository default.

        Returns:
            None: Store source paths.
        """
        self.data_dir = Path(data_dir).resolve()
        self.manifest_path = manifest_path
        self.audit: dict = {}

    @validate_arguments
    def load(
        self,
        *,
        download: bool = False,
        datasets: Annotated[tuple[str, ...], Field(min_length=1)],
        organism: PositiveInt,
    ) -> pl.DataFrame:
        """Read protein-protein records of one organism that belong to the requested collections.

        Args:
            download (bool): Fetch the registered archive when it is missing.
            datasets (tuple[str, ...]): Collection flags; a record is kept when any flag is set.
            organism (PositiveInt): NCBI taxonomy identifier required at both endpoints.

        Returns:
            pl.DataFrame: Gene symbols, UniProt identifiers, boolean direction and sign evidence,
                contributing resources, curation effort, and interaction type per record.
        """
        unknown = sorted(set(datasets) - set(DATASET_COLUMNS))
        if unknown:
            raise ValueError(f"Unknown OmniPath datasets {unknown}; expected {DATASET_COLUMNS}.")
        path = load_dataset_files(
            DATASET_ID, data_dir=self.data_dir, manifest_path=self.manifest_path, download=download
        )["interactions"]
        frame = self._read_columns(path)
        self.audit = {"dataset_id": DATASET_ID, "rows_total": frame.height}
        for column in SIGN_COLUMNS:
            if not frame[column].is_in(["0", "1"]).all():
                raise ValueError(f"OmniPath column {column!r} must hold only 0 or 1.")
        for column in datasets:
            if not frame[column].is_in(["True", "False"]).all():
                raise ValueError(f"OmniPath dataset flag {column!r} must hold True or False.")
        frame = frame.filter(
            pl.col("entity_type_source") == "protein", pl.col("entity_type_target") == "protein"
        )
        self.audit["rows_protein_endpoints"] = frame.height
        frame = frame.filter(
            pl.col("ncbi_tax_id_source") == str(organism),
            pl.col("ncbi_tax_id_target") == str(organism),
        )
        self.audit["rows_organism"] = frame.height
        frame = frame.filter(pl.any_horizontal([pl.col(name) == "True" for name in datasets]))
        self.audit["rows_datasets"] = frame.height
        if frame.is_empty():
            raise ValueError("No OmniPath records match the requested organism and datasets.")
        frame = frame.select(
            *IDENTITY_COLUMNS,
            *(pl.col(name) == "1" for name in SIGN_COLUMNS),
            "sources",
            pl.col("curation_effort").cast(pl.Int64, strict=True),
            "type",
        )
        self.audit.update(
            datasets=list(datasets),
            organism=organism,
            types_retained=sorted(frame["type"].unique().to_list()),
        )
        return frame

    @staticmethod
    def _read_columns(path: Path) -> pl.DataFrame:
        """Check the archive header, then decompress and parse the required columns as text.

        Args:
            path (Path): Verified xz-compressed tab-separated archive.

        Returns:
            pl.DataFrame: Required columns of every record as strings.
        """
        with lzma.open(path, "rb") as stream:
            header = stream.readline().decode("utf-8").rstrip("\r\n").split("\t")
            missing = sorted(set(REQUIRED_COLUMNS) - set(header))
            if missing:
                raise ValueError(f"OmniPath archive is missing columns {missing}.")
            stream.seek(0)
            return pl.read_csv(
                stream, separator="\t", infer_schema=False, columns=list(REQUIRED_COLUMNS)
            )


@validate_arguments
def load_hgnc_aliases(
    data_dir: str | Path = DATA_DIR,
    *,
    manifest_path: str | Path | None = None,
    download: bool = False,
) -> pl.DataFrame:
    """Read approved HGNC symbols and explode previous and alias symbols.

    Args:
        data_dir (str | Path): Root containing registered datasets.
        manifest_path (str | Path | None): Dataset manifest, or the repository default.
        download (bool): Fetch the registered file when it is missing.

    Returns:
        pl.DataFrame: One symbol candidate per row with HGNC and Entrez identities.
    """
    paths = load_dataset_files(
        "hgnc_gene_aliases",
        data_dir=Path(data_dir),
        manifest_path=manifest_path,
        download=download,
    )
    source = pl.read_csv(
        paths["hgnc_complete_set.tsv"],
        separator="\t",
        columns=["hgnc_id", "symbol", "status", "alias_symbol", "prev_symbol", "entrez_id"],
        null_values=["", "NA"],
        infer_schema_length=None,
        schema_overrides={"entrez_id": pl.Int64},
    ).filter(pl.col("status") == "Approved")
    if source.select(pl.any_horizontal(pl.col("hgnc_id", "symbol").is_null()).any()).item():
        raise ValueError("Approved HGNC records require nonmissing HGNC IDs and symbols.")
    if (
        source["hgnc_id"].n_unique() != source.height
        or source["symbol"].n_unique() != source.height
    ):
        raise ValueError("Approved HGNC IDs and symbols must each be unique.")
    frames = [
        source.select(
            pl.col("symbol").alias("query_symbol"),
            pl.lit("approved").alias("match_kind"),
            pl.col("symbol").alias("approved_symbol"),
            "hgnc_id",
            "entrez_id",
        )
    ]
    for column, kind in (("prev_symbol", "previous"), ("alias_symbol", "alias")):
        frames.append(
            source.select(
                pl.col(column).str.split("|").alias("query_symbol"),
                pl.lit(kind).alias("match_kind"),
                pl.col("symbol").alias("approved_symbol"),
                "hgnc_id",
                "entrez_id",
            )
            .explode("query_symbol")
            .filter(pl.col("query_symbol").is_not_null() & (pl.col("query_symbol") != ""))
        )
    aliases = (
        pl.concat(frames)
        .unique()
        .sort("query_symbol", "approved_symbol", "match_kind", nulls_last=True)
    )
    if aliases.select(
        pl.any_horizontal(pl.col("query_symbol", "approved_symbol").is_null()).any()
    ).item():
        raise ValueError("HGNC symbol candidates must be nonmissing.")
    return aliases

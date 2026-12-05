"""Represent well-level mean profiles and derive independent random streams."""

import hashlib
from typing import Self

import numpy as np
import polars as pl
from pydantic import model_validator

from graphperturb.utils.validation import StrictModel

TREATMENT_COLUMNS = ["drug", "dose_um", "exposure_hours"]


WELL_COLUMNS = ["well_id", "cell_line", "lineage", "split", "plate", *TREATMENT_COLUMNS]


def well_random_generator(seed: int, well: str, purpose: str) -> np.random.Generator:
    """Derive stable independent sampling streams for each well and purpose.

    Args:
        seed (int): Evaluation seed.
        well (str): Stable well identifier.
        purpose (str): Stream name separating observed, source, and context draws.

    Returns:
        np.random.Generator: Deterministic generator independent of evaluation order.
    """
    digest = hashlib.sha256(f"{seed}|{well}|{purpose}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


class WellMeanProfiles(StrictModel):
    """Pair predicted mean profiles with the observed mean profile of every scored well."""

    predicted: pl.DataFrame
    observed: pl.DataFrame

    @model_validator(mode="after")
    def validate_alignment(self) -> Self:
        """Require shared gene columns, unique wells, finite values, and observed identities.

        Returns:
            Self: Profiles whose predicted wells all have matching observed profiles.
        """
        missing = [c for c in WELL_COLUMNS if c not in self.observed.columns]
        if missing or [*WELL_COLUMNS, "method"] != self.predicted.columns[: len(WELL_COLUMNS) + 1]:
            raise ValueError("Profiles need well identity columns before the gene columns.")
        genes = self.gene_ids
        if not genes or self.predicted.columns[len(WELL_COLUMNS) + 1 :] != genes:
            raise ValueError("Predicted and observed profiles need the same ordered genes.")
        if self.observed["well_id"].n_unique() != self.observed.height:
            raise ValueError("Each observed well needs exactly one mean profile.")
        if self.predicted.select("method", "well_id").n_unique() != self.predicted.height:
            raise ValueError("Each method needs at most one predicted profile per well.")
        unmatched = self.predicted.select(WELL_COLUMNS).join(
            self.observed.select(WELL_COLUMNS), on=WELL_COLUMNS, how="anti"
        )
        if unmatched.height:
            raise ValueError("Every predicted well needs an observed profile with equal metadata.")
        for frame in (self.predicted, self.observed):
            if not np.isfinite(frame.select(genes).to_numpy()).all():
                raise ValueError("Mean profiles must be finite.")
        return self

    @property
    def gene_ids(self) -> list[str]:
        """List the gene columns in their stored order.

        Returns:
            list[str]: Observed profile columns after the well identity columns.
        """
        return [c for c in self.observed.columns if c not in WELL_COLUMNS]


def build_well_mean_frame(
    identities: list[dict], profiles: np.ndarray, gene_ids: list[str]
) -> pl.DataFrame:
    """Tabulate one mean expression profile per row beside its identity columns.

    Args:
        identities (list[dict]): Well metadata, and the method for predictions, per row.
        profiles (np.ndarray): Mean profiles [rows, genes] in restored log-normalized units.
        gene_ids (list[str]): Gene identifiers naming the profile columns.

    Returns:
        pl.DataFrame: Identity columns followed by one float column per gene.
    """
    if profiles.shape != (len(identities), len(gene_ids)):
        raise ValueError("Mean profiles need one row per identity and one column per gene.")
    values = pl.DataFrame(np.asarray(profiles, dtype=np.float64), schema=gene_ids, orient="row")
    return pl.concat([pl.DataFrame(identities), values], how="horizontal")

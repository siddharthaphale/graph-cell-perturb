"""Resolve HGNC, Entrez, gene-symbol, and UniProt identifiers without response-based choices."""

from __future__ import annotations

import collections
from pathlib import Path

from graphperturb.utils.array_io import read_csv as csv_rows


def split_tokens(value: str | None) -> list[str]:
    """Split source identifier lists while retaining deterministic token order.

    Args:
        value (str | None): Pipe-separated identifiers from a source column.

    Returns:
        list[str]: Sorted distinct identifiers.
    """
    return sorted({x.strip() for x in (value or "").split("|") if x.strip()})


class GeneMapper:
    """Index approved HGNC identifiers and their documented aliases."""

    def __init__(self, path: Path | str) -> None:
        """Build reverse lookups from a frozen HGNC table.

        Args:
            path (Path | str): Tab-separated HGNC complete set.

        Returns:
            None: Store approved gene records and reverse lookups.
        """
        self.rows = {r["hgnc_id"]: r for r in csv_rows(path, "\t") if r["status"] == "Approved"}
        self.index = {
            kind: collections.defaultdict(set)
            for kind in ["symbol", "prev_symbol", "alias_symbol", "entrez_id", "uniprot_ids"]
        }
        for hid, r in self.rows.items():
            for kind, mapping in self.index.items():
                for token in split_tokens(r[kind]):
                    mapping[token].add(hid)

    def resolve(self, token: str) -> tuple[str | None, str, list[str]]:
        """Resolve an approved symbol or unambiguous historical gene identifier.

        Args:
            token (str): Source gene symbol or symbol alias.

        Returns:
            tuple[str | None, str, list[str]]: Matched HGNC ID, match type, and candidates.
        """
        for kind in ["symbol", "prev_symbol", "alias_symbol"]:
            found = self.index[kind].get(token, set())
            if found:
                return (next(iter(found)) if len(found) == 1 else None), kind, sorted(found)
        return None, "unmapped", []

    def protein(self, uniprot: str, symbol: str) -> tuple[str | None, str]:
        """Map a UniProt accession and check its resolvable source symbol.

        Args:
            uniprot (str): Source UniProt accession.
            symbol (str): Gene symbol attached to the protein in the source.

        Returns:
            tuple[str | None, str]: Resolved HGNC ID and the status of the mapping.
        """
        found = self.index["uniprot_ids"].get(uniprot, set())
        if len(found) != 1:
            return None, "unmapped_uniprot" if not found else "ambiguous_uniprot"
        hid = next(iter(found))
        shid, _, candidates = self.resolve(symbol)
        if shid and shid != hid:
            return None, "uniprot_symbol_disagreement"
        if candidates and shid is None:
            return None, "ambiguous_source_symbol"
        return (
            hid,
            "unique_uniprot_with_symbol_agreement" if shid else "unique_uniprot_symbol_unresolved",
        )

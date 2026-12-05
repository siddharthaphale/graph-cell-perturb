"""Describe frozen drug-response populations and expression similarities."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy import sparse

from graphperturb.data_loaders.drug_response import _normalised_batch
from graphperturb.plot_style import WIDTH
from graphperturb.utils.artifacts import compute_file_sha256


def summarize_cell_line_composition(cell_lines: list[str], metadata: Path) -> dict:
    """Read one tissue annotation per distinct cell line in the illustrated subset.

    Args:
        cell_lines (list[str]): Cellosaurus identifiers represented in the response summary.
        metadata (Path): Directory containing the Tahoe cell-line metadata.

    Returns:
        dict: Source annotation field and distinct cell-line identities with tissue labels.
    """
    identities = sorted(set(cell_lines))
    if not identities:
        raise ValueError("Cell-line composition requires at least one cellular context.")
    annotations = (
        pl.read_parquet(metadata / "cell_line_metadata.parquet")
        .filter(pl.col("Cell_ID_Cellosaur").is_in(identities))
        .select(
            pl.col("Cell_ID_Cellosaur").alias("cell_line"),
            "cell_name",
            pl.col("Organ").alias("organ"),
        )
        .unique()
        .sort("cell_line")
    )
    if annotations.height != len(identities) or annotations["cell_line"].to_list() != identities:
        raise ValueError("Each cell line needs one unambiguous name and tissue annotation.")
    records = annotations.to_dicts()
    if any(not row["cell_name"] or not row["organ"] for row in records):
        raise ValueError("Cell-line names and tissue annotations cannot be missing or empty.")
    return {"annotation_field": "Organ", "cell_lines": records}


def _stream_means(
    extraction: Path,
    rows: pl.DataFrame,
    controls: pl.DataFrame,
    genes: list[str],
    output_genes: list[str],
    total: float,
    batch_size: int,
) -> tuple[dict, dict]:
    """Accumulate log-normalised means using exactly the two frozen cell lists.

    Args:
        extraction (Path): Full-vocabulary sparse count lists and library totals.
        rows (DataFrame): Frozen treated-cell identities and population metadata.
        controls (DataFrame): Frozen eligible non-query control-cell identities.
        genes (list[str]): Full token-ordered measured gene vocabulary.
        output_genes (list[str]): Frozen descriptive gene panel in output order.
        total (float): Full-library normalization target before log1p.
        batch_size (int): Maximum source rows per streaming batch.

    Returns:
        tuple[dict, dict]: Treated and control population means with actual cell counts.
    """
    import pyarrow.parquet as pq

    groups = []
    lookup = {}
    counts = []
    for frame, columns in (
        (rows, ["cell_line", "plate", "drug", "sample"]),
        (controls, ["cell_line", "plate", "sample"]),
    ):
        keys = sorted(set(frame.select(columns).iter_rows()))
        offset = len(counts)
        indices = {key: offset + number for number, key in enumerate(keys)}
        groups.append(keys)
        counts.extend([0] * len(keys))
        for identity, *key in frame.select("BARCODE_SUB_LIB_ID", *columns).iter_rows():
            if not identity or identity in lookup:
                raise ValueError("Frozen descriptive cell identities must be unique and disjoint.")
            group = indices[tuple(key)]
            lookup[identity] = group
            counts[group] += 1
    gene_index = {gene: number for number, gene in enumerate(genes)}
    output_indices = [gene_index[gene] for gene in output_genes]
    sums = np.zeros((len(counts), len(output_genes)), dtype=np.float64)
    seen = set()
    for batch in pq.ParquetFile(extraction).iter_batches(
        batch_size=batch_size,
        columns=["BARCODE_SUB_LIB_ID", "gene_columns", "counts", "library_size"],
    ):
        frame = pl.from_arrow(batch)
        keep = [identity in lookup for identity in frame["BARCODE_SUB_LIB_ID"]]
        if not any(keep):
            continue
        frame = frame.filter(pl.Series(keep))
        identities = frame["BARCODE_SUB_LIB_ID"].to_list()
        if len(set(identities)) != len(identities) or seen.intersection(identities):
            raise ValueError("The expression extraction duplicates frozen descriptive cells.")
        seen.update(identities)
        normalized = _normalised_batch(frame, len(genes), total)[:, output_indices]
        indices = np.asarray([lookup[identity] for identity in identities])
        unique, inverse = np.unique(indices, return_inverse=True)
        assignment = sparse.csr_matrix(
            (np.ones(len(indices)), (inverse, np.arange(len(indices)))),
            shape=(len(unique), len(indices)),
        )
        sums[unique] += (assignment @ normalized).toarray()
    if len(seen) != len(lookup):
        raise ValueError("The expression extraction omits frozen descriptive cells.")
    means = sums / np.asarray(counts)[:, None]
    treated = {key: (means[i], counts[i]) for i, key in enumerate(groups[0])}
    offset = len(groups[0])
    control = {key: (means[offset + i], counts[offset + i]) for i, key in enumerate(groups[1])}
    return treated, control


def summarize_data(
    extraction: Path, descriptive: Path, metadata: Path, *, batch_size: int = 4096
) -> dict:
    """Rebuild the original descriptive cohort without a legacy prepared-data artifact.

    Args:
        extraction (Path): Acquired cells.parquet beside its extraction_manifest.json receipt.
        descriptive (Path): Frozen cell lists, gene panel, eligibility masks and manifest.
        metadata (Path): Tahoe gene, drug and cell-line metadata directory.
        batch_size (int): Source row limit per batch; changes memory use, not eligibility.

    Returns:
        dict: Plot-compatible expression summary with original cohort and source identities.
    """
    from graphperturb.data_loaders.source_files import TAHOE_REVISION

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("The streaming batch size must be a positive integer.")
    manifest_path = descriptive / "cohort.json"
    manifest = json.loads(manifest_path.read_text())
    receipt_path = extraction.parent / "extraction_manifest.json"
    receipt = json.loads(receipt_path.read_text())
    if (
        manifest["schema_version"] != "descriptive_expression_cohort_1"
        or receipt["schema_version"] != "frozen_development_extraction_1"
        or manifest["source_revision"] != TAHOE_REVISION
        or receipt["source_provenance"]["revision"] != TAHOE_REVISION
    ):
        raise ValueError(
            "Descriptive cells and extracted expression need the frozen source release."
        )
    if set(manifest["artifact_sha256"]) != {"treated_cells.parquet", "control_cells.parquet"}:
        raise ValueError("The descriptive manifest must bind both exact cell-eligibility tables.")
    for name, digest in manifest["artifact_sha256"].items():
        if compute_file_sha256(descriptive / name) != digest:
            raise ValueError(f"Frozen descriptive metadata changed: {name}.")
    if compute_file_sha256(extraction) != receipt["cells_sha256"]:
        raise ValueError("The expression extraction changed after its completed receipt.")
    gene_path = metadata / "gene_metadata.parquet"
    if compute_file_sha256(gene_path) != receipt["gene_metadata_sha256"]:
        raise ValueError("Gene metadata differ from the expression extraction vocabulary.")
    genes = pl.read_parquet(gene_path).sort("token_id")["ensembl_id"].to_list()
    output_genes = manifest["output_gene_ids"]
    if (
        not output_genes
        or len(set(output_genes)) != len(output_genes)
        or len(set(genes)) != len(genes)
        or not set(output_genes).issubset(genes)
    ):
        raise ValueError(
            "The frozen gene panel must be unique and present in the source vocabulary."
        )
    total = manifest["normalization_total"]
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Full-library normalization requires a finite positive target.")
    rows = pl.read_parquet(descriptive / "treated_cells.parquet")
    controls = pl.read_parquet(descriptive / "control_cells.parquet")
    for frame in (rows, controls):
        if not frame.height or frame.null_count().to_numpy().any():
            raise ValueError("Frozen descriptive cell metadata must be nonempty and complete.")
        if set(frame["line_role"]) != {"train"}:
            raise ValueError("Only historically eligible training contexts may enter the figures.")
    if rows["dose_um"].n_unique() != 1 or rows["exposure_hours"].n_unique() != 1:
        raise ValueError("These figures require one fixed dose and exposure time.")
    treated_means, control_means = _stream_means(
        extraction, rows, controls, genes, output_genes, total, batch_size
    )
    source_hashes = {
        "descriptive_manifest": compute_file_sha256(manifest_path),
        "extraction_receipt": compute_file_sha256(receipt_path),
        "extraction": receipt["cells_sha256"],
        **{
            name: compute_file_sha256(metadata / name)
            for name in (
                "gene_metadata.parquet",
                "drug_metadata.parquet",
                "cell_line_metadata.parquet",
            )
        },
    }
    matched_controls = defaultdict(list)
    for (line, plate, _), (mean, _) in control_means.items():
        matched_controls[line, plate].append(mean)
    if any(len(means) != 2 for means in matched_controls.values()):
        raise ValueError("Each illustrated context needs its two recorded control wells.")
    references = {key: np.mean(value, axis=0) for key, value in matched_controls.items()}
    effects = []
    changes = {}
    for (line, plate, drug, sample), (mean, n) in treated_means.items():
        delta = mean - references[line, plate]
        effects.append(
            {
                "cell_line": line,
                "plate": plate,
                "drug": drug,
                "sample": sample,
                "cells": n,
                "rms_change": float(np.sqrt(np.mean(delta**2))),
            }
        )
        if (line, plate, drug) in changes:
            raise ValueError("The illustration expects one treated well per line, plate and drug.")
        changes[line, plate, drug] = delta

    drug_metadata = pl.read_parquet(metadata / "drug_metadata.parquet")
    mechanisms = dict(drug_metadata.select(["drug", "moa-fine"]).iter_rows())
    # Selection depends only on identity and annotations, never response magnitude.
    line = sorted(rows["cell_line"].unique())[0]
    plate = min(rows["plate"].unique(), key=lambda value: int(re.search(r"\d+", value)[0]))
    mechanism_groups = defaultdict(list)
    for candidate_line, candidate_plate, drug in changes:
        if (candidate_line, candidate_plate) == (line, plate):
            mechanism = mechanisms[drug]
            if mechanism and mechanism.lower() != "unclear":
                mechanism_groups[mechanism].append(drug)
    selected = [
        (mechanism, drug)
        for mechanism, drugs in sorted(mechanism_groups.items())
        if len(drugs) >= 2
        for drug in sorted(drugs)[:2]
    ]
    if not 2 <= len(selected) <= 14:
        raise ValueError("The annotated illustration needs 2–14 compounds for legibility.")
    vectors = np.stack([changes[line, plate, drug] for _, drug in selected])
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise ValueError("Cosine similarity is undefined for a zero response vector.")
    unit = vectors / norms[:, None]
    similarity = np.clip(unit @ unit.T, -1, 1)
    cell_names = pl.read_parquet(metadata / "cell_line_metadata.parquet")
    names = cell_names.filter(pl.col("Cell_ID_Cellosaur") == line)["cell_name"].unique()
    if len(names) != 1:
        raise ValueError("The selected context needs one unambiguous cell-line name.")
    expression = {
        "source": {
            "schema_version": "descriptive_expression_summary_1",
            "extraction": str(extraction.resolve()),
            "descriptive": str(descriptive.resolve()),
            "cohort_definition": manifest["definition"],
            "source_revision": manifest["source_revision"],
            "metadata": str(metadata.resolve()),
            "source_hashes": source_hashes,
            "original_source_hashes": manifest["source_sha256"],
            "original_mask_hashes": manifest["mask_sha256"],
            "output_genes": output_genes,
        },
        "cohort": {
            "cell_lines": rows["cell_line"].n_unique(),
            "drugs": rows["drug"].n_unique(),
            "plates": sorted(rows["plate"].unique().to_list()),
            "doses_um": sorted(rows["dose_um"].unique().to_list()),
            "exposure_hours": sorted(rows["exposure_hours"].unique().to_list()),
            "treated_cells": rows.height,
            "control_cells": controls.height,
            "treated_populations": len(treated_means),
            "control_populations": len(control_means),
            "physical_treated_wells": rows["sample"].n_unique(),
            "physical_control_wells": controls["sample"].n_unique(),
            "output_genes": len(output_genes),
            "normalization_total": total,
        },
        "cell_line_composition": summarize_cell_line_composition(
            rows["cell_line"].unique().to_list(), metadata
        ),
        "treated_cell_counts": [n for _, n in treated_means.values()],
        "control_cell_counts": [n for _, n in control_means.values()],
        "effects": effects,
        "similarity": {
            "cell_line": line,
            "cell_name": names[0],
            "plate": plate,
            "drugs": [drug for _, drug in selected],
            "mechanisms": [mechanism for mechanism, _ in selected],
            "cosine": similarity.tolist(),
        },
    }

    return {"expression": expression}


def short_name(name: str) -> str:
    """Shorten salt-qualified compound names for plot labels.

    Args:
        name (str): Full compound name retained in the data summary.

    Returns:
        str: Compound label without its parenthesised salt suffix.
    """
    return re.sub(r" \([^)]*\)$", "", name)


def draw_overview(summary: dict, colors: dict[str, str]):
    """Plot Tahoe cell-line composition and mean-expression response magnitudes.

    Args:
        summary (dict): Saved descriptive summary of the Tahoe subset.
        colors (dict[str, str]): Shared semantic palette for the active theme.

    Returns:
        Figure: Tissue counts and expression changes in two vertically arranged panels.
    """
    fig, (composition_ax, effect_ax) = plt.subplots(2, 1, figsize=(WIDTH, 8.0))
    expression = summary["expression"]
    cell_lines = expression["cell_line_composition"]["cell_lines"]
    identities = [row["cell_line"] for row in cell_lines]
    if (
        len(identities) != len(set(identities))
        or len(identities) != expression["cohort"]["cell_lines"]
    ):
        raise ValueError("Composition must count each illustrated cell line exactly once.")
    if set(identities) != {row["cell_line"] for row in expression["effects"]}:
        raise ValueError("Composition and expression responses must describe the same cell lines.")
    counts = Counter(row["organ"] for row in cell_lines)
    organs = sorted(counts, key=lambda organ: (-counts[organ], organ))
    bars = composition_ax.barh(
        np.arange(len(organs)), [counts[organ] for organ in organs], color=colors["accent"]
    )
    composition_ax.bar_label(bars, padding=4, fontsize=7, color=colors["ink"])
    composition_ax.set(
        yticks=np.arange(len(organs)),
        yticklabels=organs,
        xlabel="Number of cell lines",
        ylabel="Tissue of origin",
        xlim=(0, max(counts.values()) + 1),
    )
    composition_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    composition_ax.invert_yaxis()
    by_drug = defaultdict(list)
    for row in expression["effects"]:
        by_drug[row["drug"]].append(row["rms_change"])
    drugs = sorted(by_drug)
    for position, drug in enumerate(drugs):
        values = np.asarray(by_drug[drug])
        low, median, high = np.quantile(values, [0.25, 0.5, 0.75])
        effect_ax.scatter(
            values,
            np.full(len(values), position),
            color=colors["accent"],
            alpha=0.4,
            s=9,
            linewidths=0,
        )
        effect_ax.plot([low, high], [position, position], color=colors["ink"], linewidth=1.3)
        effect_ax.scatter(median, position, color=colors["ink"], s=13, zorder=3)
    effect_ax.set(
        yticks=np.arange(len(drugs)),
        yticklabels=[short_name(d) for d in drugs],
        xlabel="Root-mean-square change in mean expression (log-normalised units)",
    )
    effect_ax.invert_yaxis()
    effect_ax.set_xlim(left=0)
    for label, ax in zip("AB", [composition_ax, effect_ax], strict=True):
        ax.set_title(label, loc="left")
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    return fig


def draw_similarity(summary: dict, colors: dict[str, str]):
    """Display expression-change similarity with independent mechanism annotations.

    Args:
        summary (dict): Descriptive dataset summaries including a cosine matrix.
        colors (dict[str, str]): Shared semantic palette for the active theme.

    Returns:
        Figure: Annotated heatmap at a fixed context, dose and plate.
    """
    data = summary["expression"]["similarity"]
    matrix = np.asarray(data["cosine"])
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T):
        raise ValueError("Response similarities must be finite and symmetric.")
    mechanisms = list(dict.fromkeys(data["mechanisms"]))
    palette = [
        colors[key]
        for key in [
            "population_a",
            "population_b",
            "population_c",
            "uncertainty",
            "reference",
            "ink",
        ]
    ]
    if len(mechanisms) > len(palette):
        raise ValueError("Too many mechanism groups for the shared palette.")
    color_index = {name: i for i, name in enumerate(mechanisms)}
    fig = plt.figure(figsize=(WIDTH, 5.0))
    grid = fig.add_gridspec(2, 3, height_ratios=[0.045, 1], width_ratios=[1, 0.04, 0.05])
    strip = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[1, 0])
    cax = fig.add_subplot(grid[1, 2])
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "response_change", [colors["population_c"], colors["neutral"], colors["population_a"]]
    )
    masked = np.ma.array(matrix, mask=np.eye(len(matrix), dtype=bool))
    cmap.set_bad(colors["rule"])
    mesh = ax.imshow(masked, vmin=-1, vmax=1, cmap=cmap, aspect="auto", interpolation="none")
    labels = [short_name(d) for d in data["drugs"]]
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.tick_params(length=0)
    # Highlight the two illustrative pairs without selecting additional observations.
    for first, second in [
        ("Clonidine (hydrochloride)", "Vilanterol"),
        ("Rapamycin", "Temsirolimus"),
    ]:
        row = data["drugs"].index(first)
        column = data["drugs"].index(second)
        ax.text(
            column,
            row,
            f"{matrix[row, column]:.2f}".replace("-", "−"),
            ha="center",
            va="center",
            fontsize=7,
            fontweight="bold",
            color=colors["annotation_ink"],
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": colors["neutral"],
                "edgecolor": colors["annotation_ink"],
                "linewidth": 0.6,
            },
        )
    fig.colorbar(mesh, cax=cax, label="Cosine similarity", ticks=[-1, 0, 1])
    strip.imshow(
        [[color_index[m] for m in data["mechanisms"]]],
        aspect="auto",
        cmap=mcolors.ListedColormap(palette[: len(mechanisms)]),
        vmin=-0.5,
        vmax=len(mechanisms) - 0.5,
    )
    strip.set_axis_off()
    for boundary in np.flatnonzero(np.diff([color_index[m] for m in data["mechanisms"]])) + 0.5:
        ax.axvline(boundary, color=colors["rule"], linewidth=0.8)
        ax.axhline(boundary, color=colors["rule"], linewidth=0.8)
    fig.legend(
        handles=[Patch(facecolor=palette[i], label=name) for i, name in enumerate(mechanisms)],
        loc="outside lower center",
        ncols=2,
        frameon=False,
        fontsize=6.5,
    )
    return fig

"""Freeze independent grouped partitions while retaining an audited expression cohort."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from pydantic import NonNegativeInt, PositiveInt

from graphperturb.utils.artifacts import compute_file_sha256
from graphperturb.utils.validation import StrictModel, validate_arguments

_FILES = (
    "split_assignments.json",
    "compound_groups.csv",
    "cell_line_groups.csv",
    "treatment_conditions.csv",
    "query_control_cells.csv",
)
_TASKS = ("unseen_compound", "unseen_line")
_ROLES = ("fitting", "validation", "outer")


class MeanResponseGroupCounts(StrictModel):
    """Declare whole-group allocation counts without implicit research defaults."""

    fitting: PositiveInt
    validation: PositiveInt
    outer: PositiveInt


class MeanResponseRepetitionSettings(StrictModel):
    """Declare repeated partitions, independent seed streams and fixed query budgets."""

    repetitions: PositiveInt
    master_seed: NonNegativeInt
    optimization_seed: NonNegativeInt | None = None
    compound_groups: MeanResponseGroupCounts
    origin_groups: MeanResponseGroupCounts
    query_cells_per_well: PositiveInt
    control_wells_per_context: PositiveInt
    prediction_permutations: PositiveInt


def _write_json(path: Path, value: dict) -> None:
    """Write deterministic metadata without timestamps or machine-specific defaults.

    Args:
        path (Path): New artifact location.
        value (dict): JSON-compatible metadata.

    Returns:
        None: Write the artifact.
    """
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _seed_record(sequence: np.random.SeedSequence) -> dict:
    """Represent a SeedSequence child as a reproducible integer seed and lineage.

    Args:
        sequence (np.random.SeedSequence): Independent child sequence.

    Returns:
        dict: Seed and spawn key; generators consume the recorded integer seed.
    """
    return {
        "seed": int(sequence.generate_state(1, dtype=np.uint32)[0]),
        "spawn_key": list(sequence.spawn_key),
    }


@validate_arguments
def mean_response_repetition_seeds(settings: MeanResponseRepetitionSettings) -> list[dict]:
    """Separate partition, optimization and task-specific permutation randomness.

    Args:
        settings (MeanResponseRepetitionSettings): Master seed and repetition count.

    Returns:
        list[dict]: Ordered repetition seeds with complete SeedSequence spawn keys.
    """
    records = []
    optimization_streams = (
        np.random.SeedSequence(settings.optimization_seed).spawn(settings.repetitions)
        if settings.optimization_seed is not None
        else None
    )
    for index, child in enumerate(
        np.random.SeedSequence(settings.master_seed).spawn(settings.repetitions), start=1
    ):
        compound, origin, optimization, permutations = child.spawn(4)
        if optimization_streams is not None:
            optimization = optimization_streams[index - 1]
        records.append(
            {
                "repetition": index,
                "spawn_key": list(child.spawn_key),
                "compound_partition": _seed_record(compound),
                "origin_partition": _seed_record(origin),
                "optimization": _seed_record(optimization),
                "prediction_permutations": {
                    task: _seed_record(stream)
                    for task, stream in zip(_TASKS, permutations.spawn(2), strict=True)
                },
            }
        )
    return records


def _require_columns(frame: pl.DataFrame, names: tuple[str, ...], label: str) -> None:
    """Require nonempty string identities before any partition assignment.

    Args:
        frame (pl.DataFrame): Source metadata.
        names (tuple[str, ...]): Required identity columns.
        label (str): Input name for errors.

    Returns:
        None: Raise for missing, null or blank identifiers.
    """
    if not frame.height or not set(names).issubset(frame.columns):
        raise ValueError(f"{label} lacks required nonempty metadata: {names}.")
    for name in names:
        if frame[name].dtype != pl.String or any(
            value is None or not value.strip() for value in frame[name]
        ):
            raise ValueError(f"{label}.{name} must contain nonblank string identities.")


def _validate_cohort(
    compounds: pl.DataFrame,
    origins: pl.DataFrame,
    populations: pl.DataFrame,
    query: pl.DataFrame,
    settings: MeanResponseRepetitionSettings,
    original_memberships: dict,
) -> None:
    """Check whole-group identities and exact control budgets in the audited cohort.

    Args:
        compounds (pl.DataFrame): Frozen chemical-parent and annotation metadata.
        origins (pl.DataFrame): Frozen eligible origin and historical-role metadata.
        populations (pl.DataFrame): All eligible treated population identities.
        query (pl.DataFrame): Previously selected query-control cell identities.
        settings (MeanResponseRepetitionSettings): Required counts and control budget.
        original_memberships (dict): Preserved historical exclusions.

    Returns:
        None: Reject incompatible, ambiguous or excluded source identities.
    """
    _require_columns(
        compounds, ("drug", "chemical_parent_id", "canonical_parent_smiles", "split"), "compounds"
    )
    _require_columns(
        origins, ("cell_line", "related_group", "lineage", "historical_role", "split"), "origins"
    )
    _require_columns(
        populations,
        (
            "cell_line",
            "drug",
            "plate",
            "sample",
            "chemical_parent_id",
            "related_group",
            "unseen_compound_split",
            "unseen_line_split",
        ),
        "populations",
    )
    _require_columns(query, ("BARCODE_SUB_LIB_ID", "cell_line", "plate", "sample"), "query")
    if "targets" not in compounds.columns:
        raise ValueError(
            "Compound metadata must preserve public targets, including missing targets."
        )
    if (
        compounds["drug"].n_unique() != compounds.height
        or origins["cell_line"].n_unique() != origins.height
    ):
        raise ValueError("Compound and cell-line identities must be unique.")
    if set(origins["historical_role"]) != {"train"}:
        raise ValueError("Only historically eligible training origins may be repartitioned.")
    excluded = original_memberships["excluded_historical_assignments"]
    if set(origins["related_group"]) & {row["related_group"] for row in excluded}:
        raise ValueError("Eligible origins overlap excluded historical related groups.")
    for frame, group, counts in (
        (compounds, "chemical_parent_id", settings.compound_groups),
        (origins, "related_group", settings.origin_groups),
    ):
        if frame[group].n_unique() != sum(counts.model_dump().values()):
            raise ValueError(f"The {group} count does not match the declared allocation.")
        if (
            set(frame["split"]) != set(_ROLES)
            or frame.group_by(group).agg(pl.col("split").n_unique())["split"].max() != 1
        ):
            raise ValueError(
                "Original memberships must assign every whole group to one valid split."
            )
    if set(populations["drug"]) != set(compounds["drug"]) or set(populations["cell_line"]) != set(
        origins["cell_line"]
    ):
        raise ValueError("Population identities must exactly cover the frozen cohort.")
    if populations.unique(subset=["cell_line", "plate", "sample"]).height != populations.height:
        raise ValueError("Treated populations must have unique line/plate/well identities.")
    compound_lookup = {row["drug"]: row for row in compounds.iter_rows(named=True)}
    origin_lookup = {row["cell_line"]: row for row in origins.iter_rows(named=True)}
    for row in compound_lookup.values():
        parent = (
            "parent_sha256:" + hashlib.sha256(row["canonical_parent_smiles"].encode()).hexdigest()
        )
        if row["chemical_parent_id"] != parent:
            raise ValueError("Chemical-parent identity differs from its canonical structure.")
    for row in populations.iter_rows(named=True):
        compound, origin = compound_lookup[row["drug"]], origin_lookup[row["cell_line"]]
        if (
            row["chemical_parent_id"],
            row["unseen_compound_split"],
            row["related_group"],
            row["unseen_line_split"],
        ) != (
            compound["chemical_parent_id"],
            compound["split"],
            origin["related_group"],
            origin["split"],
        ):
            raise ValueError("Population groups or original splits disagree with memberships.")
    if query["BARCODE_SUB_LIB_ID"].n_unique() != query.height:
        raise ValueError("Query-control cell identities must be unique.")
    contexts = ["cell_line", "plate"]
    if set(query.select(contexts).iter_rows()) != set(populations.select(contexts).iter_rows()):
        raise ValueError("Query controls must cover exactly the eligible line/plate contexts.")
    well_counts = query.group_by(*contexts, "sample").len()
    if set(well_counts["len"]) != {settings.query_cells_per_well}:
        raise ValueError("Query-control wells do not match the frozen cell budget.")
    if set(well_counts.group_by(contexts).len()["len"]) != {settings.control_wells_per_context}:
        raise ValueError("Query contexts do not match the frozen control-well budget.")
    treated = set(populations.select(*contexts, "sample").iter_rows())
    if treated & set(query.select(*contexts, "sample").iter_rows()):
        raise ValueError("Query-control wells overlap treated wells.")


def _partition(
    groups: list[str], counts: MeanResponseGroupCounts, seed: int
) -> tuple[list[str], dict[str, str]]:
    """Assign one independent whole-group permutation without stratification or redraw.

    Args:
        groups (list[str]): Sorted unique group identifiers.
        counts (MeanResponseGroupCounts): Fitting, validation and outer sizes.
        seed (int): Recorded seed consumed by PCG64.

    Returns:
        tuple[list[str], dict[str, str]]: Permutation and group-to-role assignment.
    """
    ordered = np.random.Generator(np.random.PCG64(seed)).permutation(groups).tolist()
    roles = (
        ["outer"] * counts.outer + ["validation"] * counts.validation + ["fitting"] * counts.fitting
    )
    return ordered, dict(zip(ordered, roles, strict=True))


def _randomness_definition(settings: MeanResponseRepetitionSettings) -> dict:
    """Describe the implemented seed derivation and allocation procedure.

    Args:
        settings (MeanResponseRepetitionSettings): Independent seed roots and streams.

    Returns:
        dict: Versioned generator and stream contract.
    """
    definition = {
        "numpy_version": np.__version__,
        "seed_sequence": "numpy.random.SeedSequence",
        "bit_generator": "PCG64",
        "derivation": (
            "master.spawn(repetitions); each child.spawn(4) in compound, origin, optimization, "
            "permutation order; permutation child.spawn(2) in unseen_compound, unseen_line "
            "order; generate_state(1, uint32) supplies each recorded generator seed"
        ),
        "allocation": (
            "sorted unique groups; first outer_count, next validation_count, remainder "
            "fitting; no redraws or stratification"
        ),
        "optimization_seed_scope": (
            "one independently drawn seed per repetition, shared across both tasks and all "
            "neural arms"
        ),
    }
    if settings.optimization_seed is not None:
        definition["derivation"] += (
            "; replace only optimization with optimization_seed.spawn(repetitions), "
            "one child per repetition"
        )
        definition["optimization_seed_scope"] = (
            "one independently drawn seed per repetition from the separate optimization_seed "
            "root, shared across both tasks and all neural arms; partition and permutation "
            "streams retain master_seed"
        )
    return definition


@validate_arguments
def freeze_mean_response_repetitions(
    original_design: Path,
    settings: MeanResponseRepetitionSettings,
    output: Path,
) -> dict:
    """Save fresh preparation-compatible memberships and their complete seed provenance.

    Args:
        original_design (Path): Audited original membership and query-control directory.
        settings (MeanResponseRepetitionSettings): Explicit replication allocation and seed policy.
        output (Path): Fresh destination; original design and prepared datasets stay unchanged.

    Returns:
        dict: Master manifest with repetition artifacts and actual group coverage.
    """
    if output.exists():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(original_design.resolve()):
        raise ValueError("New repetition artifacts must be outside the original design.")
    audit_path = original_design / "cohort.json"
    audit = json.loads(audit_path.read_text())
    sources = {}
    for name in (*_FILES, "cohort.json"):
        path = original_design / name
        digest = compute_file_sha256(path)
        if name in _FILES and digest != audit["artifact_sha256"][name]:
            raise ValueError(f"Original design checksum mismatch: {name}.")
        sources[name] = {
            "path": path.name,
            "sha256": digest,
            "size_bytes": path.stat().st_size,
        }
    original_memberships = json.loads((original_design / "split_assignments.json").read_text())
    compounds = pl.read_csv(original_design / "compound_groups.csv")
    origins = pl.read_csv(original_design / "cell_line_groups.csv")
    populations = pl.read_csv(original_design / "treatment_conditions.csv")
    query = pl.read_csv(original_design / "query_control_cells.csv")
    _validate_cohort(compounds, origins, populations, query, settings, original_memberships)
    groups = {
        "unseen_compound": sorted(compounds["chemical_parent_id"].unique()),
        "unseen_line": sorted(origins["related_group"].unique()),
    }
    coverage = {
        task: {group: Counter({role: 0 for role in _ROLES}) for group in axis}
        for task, axis in groups.items()
    }
    records = []
    output.mkdir(parents=True, exist_ok=False)
    for seeds in mean_response_repetition_seeds(settings):
        name = f"repetition_{seeds['repetition']:03d}"
        destination = output / name
        destination.mkdir()
        chemical_order, chemical_split = _partition(
            groups["unseen_compound"], settings.compound_groups, seeds["compound_partition"]["seed"]
        )
        origin_order, origin_split = _partition(
            groups["unseen_line"], settings.origin_groups, seeds["origin_partition"]["seed"]
        )
        new_compounds = compounds.with_columns(
            pl.col("chemical_parent_id").replace_strict(chemical_split).alias("split")
        )
        new_origins = origins.with_columns(
            pl.col("related_group").replace_strict(origin_split).alias("split")
        )
        new_populations = populations.with_columns(
            pl.col("chemical_parent_id")
            .replace_strict(chemical_split)
            .alias("unseen_compound_split"),
            pl.col("related_group").replace_strict(origin_split).alias("unseen_line_split"),
        )
        for filename, frame in (
            ("compound_groups.csv", new_compounds),
            ("cell_line_groups.csv", new_origins),
            ("treatment_conditions.csv", new_populations),
        ):
            frame.write_csv(destination / filename)
        shutil.copyfile(
            original_design / "query_control_cells.csv", destination / "query_control_cells.csv"
        )
        if (
            compute_file_sha256(destination / "query_control_cells.csv")
            != sources["query_control_cells.csv"]["sha256"]
        ):
            raise ValueError("Copied query-control identities differ from the original artifact.")
        memberships = {
            "schema_version": "mean_response_repetition_memberships_1",
            "status": "frozen_before_preparation",
            "seeds": seeds,
            "chemical_groups_sorted": groups["unseen_compound"],
            "chemical_groups_permuted": chemical_order,
            "origin_groups_sorted": groups["unseen_line"],
            "origin_groups_permuted": origin_order,
            "compound_memberships": new_compounds.to_dicts(),
            "origin_memberships": new_origins.to_dicts(),
            "excluded_historical_assignments": original_memberships[
                "excluded_historical_assignments"
            ],
            "original_design_sha256": sources["split_assignments.json"]["sha256"],
        }
        _write_json(destination / "split_assignments.json", memberships)
        records.append(
            {
                "directory": name,
                "seeds": seeds,
                "artifact_sha256": {
                    filename: compute_file_sha256(destination / filename) for filename in _FILES
                },
                "population_counts": {
                    task: dict(Counter(new_populations[f"{task}_split"])) for task in _TASKS
                },
            }
        )
        for task, assignments in zip(_TASKS, (chemical_split, origin_split), strict=True):
            for group, role in assignments.items():
                coverage[task][group][role] += 1
    coverage_rows = [
        {"task": task, "group": group, **counts}
        for task, axis in coverage.items()
        for group, counts in axis.items()
    ]
    pl.DataFrame(coverage_rows).write_csv(output / "group_coverage.csv")
    manifest = {
        "schema_version": "mean_response_repetitions_1",
        "settings": settings.model_dump(mode="json", exclude_none=True),
        "randomness": _randomness_definition(settings),
        "sources": sources,
        "repetitions": records,
        "coverage": coverage_rows,
        "coverage_sha256": compute_file_sha256(output / "group_coverage.csv"),
        "query_controls_byte_identical": True,
        "response_values_read": False,
        "prepared_data_reuse": (
            "None across task partitions: refit gene selection and transforms and rebuild "
            "graph inputs separately for every task/repetition; retain original extraction, "
            "selected cells, public sources and query-control identities."
        ),
    }
    _write_json(output / "manifest.json", manifest)
    return manifest


@validate_arguments
def verify_mean_response_repetitions(manifest: Path) -> dict:
    """Verify a relocated frozen design without accessing its historical source paths.

    Args:
        manifest (Path): Master manifest beside the active repetition directories.

    Returns:
        dict: Verified master metadata, seeds, population counts and group coverage.
    """
    data = json.loads(manifest.read_text())
    required = {
        "schema_version",
        "settings",
        "randomness",
        "sources",
        "repetitions",
        "coverage",
        "coverage_sha256",
        "query_controls_byte_identical",
        "response_values_read",
        "prepared_data_reuse",
    }
    if set(data) != required or data["schema_version"] != "mean_response_repetitions_1":
        raise ValueError("Unsupported repetition manifest schema.")
    settings = MeanResponseRepetitionSettings.model_validate(data["settings"])
    if data["randomness"] != _randomness_definition(settings):
        raise ValueError("Repetition generator/version definition differs from the implementation.")
    if (
        data["query_controls_byte_identical"] is not True
        or data["response_values_read"] is not False
    ):
        raise ValueError("Repetition manifest has an incompatible preparation contract.")
    if set(data["sources"]) != {*_FILES, "cohort.json"}:
        raise ValueError("Repetition manifest lacks its complete original source bindings.")
    for source in data["sources"].values():
        if (
            set(source) != {"path", "sha256", "size_bytes"}
            or not isinstance(source["path"], str)
            or not isinstance(source["sha256"], str)
            or len(source["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in source["sha256"])
            or type(source["size_bytes"]) is not int
            or source["size_bytes"] <= 0
        ):
            raise ValueError("Invalid original source identity in repetition manifest.")
    expected_seeds = mean_response_repetition_seeds(settings)
    if len(data["repetitions"]) != len(expected_seeds):
        raise ValueError("Repetition manifest does not contain every declared draw.")
    coverage = {}
    original_frames = None
    original_exclusions = None
    for record, seeds in zip(data["repetitions"], expected_seeds, strict=True):
        name = f"repetition_{seeds['repetition']:03d}"
        if (
            set(record) != {"directory", "seeds", "artifact_sha256", "population_counts"}
            or record["directory"] != name
            or record["seeds"] != seeds
            or set(record["artifact_sha256"]) != set(_FILES)
        ):
            raise ValueError("Repetition identities or seeds differ from the declared draws.")
        directory = manifest.parent / name
        for filename, digest in record["artifact_sha256"].items():
            if compute_file_sha256(directory / filename) != digest:
                raise ValueError(f"Repetition artifact checksum mismatch: {name}/{filename}.")
        if (
            record["artifact_sha256"]["query_control_cells.csv"]
            != data["sources"]["query_control_cells.csv"]["sha256"]
        ):
            raise ValueError("Repetition query identities differ from the original source.")
        members = json.loads((directory / "split_assignments.json").read_text())
        member_keys = {
            "schema_version",
            "status",
            "seeds",
            "chemical_groups_sorted",
            "chemical_groups_permuted",
            "origin_groups_sorted",
            "origin_groups_permuted",
            "compound_memberships",
            "origin_memberships",
            "excluded_historical_assignments",
            "original_design_sha256",
        }
        if (
            set(members) != member_keys
            or members["schema_version"] != "mean_response_repetition_memberships_1"
            or members["status"] != "frozen_before_preparation"
            or members["seeds"] != seeds
            or members["original_design_sha256"]
            != data["sources"]["split_assignments.json"]["sha256"]
        ):
            raise ValueError("Repetition membership metadata differs from its master binding.")
        compounds = pl.read_csv(directory / "compound_groups.csv")
        origins = pl.read_csv(directory / "cell_line_groups.csv")
        populations = pl.read_csv(directory / "treatment_conditions.csv")
        query = pl.read_csv(directory / "query_control_cells.csv")
        _validate_cohort(compounds, origins, populations, query, settings, members)
        if (
            members["compound_memberships"] != compounds.to_dicts()
            or members["origin_memberships"] != origins.to_dicts()
        ):
            raise ValueError("Embedded membership records differ from the preparation CSVs.")
        frames = (
            compounds.drop("split"),
            origins.drop("split"),
            populations.drop("unseen_compound_split", "unseen_line_split"),
        )
        if original_frames is None:
            original_frames = frames
            original_exclusions = members["excluded_historical_assignments"]
        elif (
            any(
                not before.equals(after)
                for before, after in zip(original_frames, frames, strict=True)
            )
            or original_exclusions != members["excluded_historical_assignments"]
        ):
            raise ValueError("Repetitions changed cohort metadata or historical exclusions.")
        counts = {task: dict(Counter(populations[f"{task}_split"])) for task in _TASKS}
        if counts != record["population_counts"]:
            raise ValueError("Saved repetition population counts differ from memberships.")
        specifications = (
            (
                "unseen_compound",
                compounds,
                "chemical_parent_id",
                "chemical",
                settings.compound_groups,
                "compound_partition",
            ),
            (
                "unseen_line",
                origins,
                "related_group",
                "origin",
                settings.origin_groups,
                "origin_partition",
            ),
        )
        for task, frame, group_column, prefix, allocation, stream in specifications:
            groups = sorted(frame[group_column].unique())
            order, assignments = _partition(groups, allocation, seeds[stream]["seed"])
            if (
                members[f"{prefix}_groups_sorted"] != groups
                or members[f"{prefix}_groups_permuted"] != order
                or any(
                    assignments[row[group_column]] != row["split"]
                    for row in frame.iter_rows(named=True)
                )
            ):
                raise ValueError(
                    "Saved memberships do not reproduce the declared group permutation."
                )
            if task not in coverage:
                coverage[task] = {group: Counter({role: 0 for role in _ROLES}) for group in groups}
            for group, role in assignments.items():
                coverage[task][group][role] += 1
    coverage_rows = [
        {"task": task, "group": group, **counts}
        for task, axis in coverage.items()
        for group, counts in axis.items()
    ]
    coverage_path = manifest.parent / "group_coverage.csv"
    if (
        compute_file_sha256(coverage_path) != data["coverage_sha256"]
        or data["coverage"] != coverage_rows
        or pl.read_csv(coverage_path).to_dicts() != coverage_rows
    ):
        raise ValueError("Saved coverage does not equal all frozen group assignments.")
    return data


@validate_arguments
def materialize_frozen_mean_response_repetitions(
    original_design: Path, frozen_manifest: Path, output: Path | None = None
) -> dict:
    """Recreate exact frozen split files from their original cohort and declared seeds.

    Args:
        original_design (Path): Original cohort metadata and its source checksums.
        frozen_manifest (Path): Committed settings and checksums for every repeated holdout.
        output (Path | None): Cache directory, or None to verify using temporary files.

    Returns:
        dict: Verified repeated design matching every committed source and output identity.
    """
    if output is None:
        with TemporaryDirectory(prefix="graphperturb-splits-") as temporary:
            return materialize_frozen_mean_response_repetitions(
                original_design, frozen_manifest, Path(temporary) / "splits"
            )
    expected = json.loads(frozen_manifest.read_text())
    settings = MeanResponseRepetitionSettings.model_validate(expected["settings"])
    for filename in (*_FILES, "cohort.json"):
        if (
            compute_file_sha256(original_design / filename)
            != expected["sources"][filename]["sha256"]
        ):
            raise ValueError(f"Original cohort differs from frozen holdout source: {filename}.")
    if not output.exists():
        freeze_mean_response_repetitions(original_design, settings, output)
    recorded = verify_mean_response_repetitions(output / "manifest.json")
    if recorded != expected:
        raise ValueError("Regenerated holdouts differ from the committed frozen design.")
    return recorded

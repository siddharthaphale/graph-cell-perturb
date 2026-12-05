"""Validation-only reference selection with paired optimisation seeds."""

from typing import Literal

import numpy as np
from pydantic import PositiveInt, model_validator

from graphperturb.data_loaders.compound_generalisation import ExtensionReleasePlan
from graphperturb.utils.validation import StrictModel


class SimpleCandidate(StrictModel):
    """Identify one eligible family/arm with all its declared optimization draws."""

    id: str
    family: Literal["ridge", "mlp", "reference"]
    arm: str
    job_suffix: str | None
    seed_indices: list[PositiveInt]

    @model_validator(mode="after")
    def validate_candidate(self):
        """Require deterministic references or explicit unique fitted seed identities.

        Returns:
            SimpleCandidate: Consistent immutable candidate specification.
        """
        if self.family == "reference":
            if self.arm not in {"no_change", "pooled_training_mean"} or self.job_suffix is not None:
                raise ValueError("Only the two declared unfitted references are eligible.")
            if self.seed_indices:
                raise ValueError("Unfitted references have no optimization draws.")
        elif (
            not self.job_suffix
            or not self.seed_indices
            or len(set(self.seed_indices)) != len(self.seed_indices)
        ):
            raise ValueError("Fitted candidates require an explicit suffix and unique seeds.")
        if self.family == "ridge" and self.seed_indices != [1]:
            raise ValueError("Ridge is a single deterministic fitted reference.")
        return self


class ReferenceSelectionSettings(StrictModel):
    """Specify exact eligibility, validation aggregation and fixed exact-tie order."""

    schema_version: Literal["fresh_simple_reference_selection_1"]
    metric: Literal["restored_validation_rmse"]
    aggregation: Literal["arithmetic_mean_across_declared_optimization_seeds"]
    tie_rule: Literal["first_in_declared_order_for_exact_float_tie"]
    eligible_primary: list[SimpleCandidate]
    eligible_curves: list[SimpleCandidate]
    interpretation: str = ""

    @model_validator(mode="after")
    def unique_order(self):
        """Keep eligibility lists nonempty and prevent repeated candidate identities.

        Returns:
            ReferenceSelectionSettings: Well-defined ordered candidate collections.
        """
        for collection in (self.eligible_primary, self.eligible_curves):
            if not collection or len({item.id for item in collection}) != len(collection):
                raise ValueError("Each fixed eligibility/tie-order list must contain unique IDs.")
        return self


def candidate_records(
    plan: ExtensionReleasePlan,
    prepared: str,
    settings: ReferenceSelectionSettings,
    restored_scores: dict[str, float],
    reference_scores: dict[str, float],
) -> list[dict]:
    """Resolve all eligible models and calculate their fixed validation selection values.

    Args:
        plan (ExtensionReleasePlan): Complete fixed fitting matrix.
        prepared (str): One declared preparation and control assignment.
        settings (ReferenceSelectionSettings): Ordered pre-fit candidate definitions.
        restored_scores (dict[str, float]): Actual frozen restored-validation scores.
        reference_scores (dict[str, float]): Validation-only scores of the two unfitted references.

    Returns:
        list[dict]: Ordered candidate identities, all component values and arithmetic means.
    """
    choices = (
        settings.eligible_primary
        if prepared.split("/")[-1] == "primary"
        else settings.eligible_curves
    )
    jobs = {job.id: job for job in plan.jobs}
    records = []
    for candidate in choices:
        job_ids, values, actual_seeds = [], [], []
        if candidate.family == "reference":
            values = [reference_scores[candidate.arm]]
        else:
            for index in candidate.seed_indices:
                identity = f"{prepared}/{candidate.job_suffix.format(seed=index)}"
                if identity not in jobs or identity not in restored_scores:
                    raise ValueError(f"Every eligible simple-reference fit is required: {identity}")
                job = jobs[identity]
                allowed = (
                    {"ridge", "ridge_annotations"}
                    if candidate.family == "ridge"
                    else {"mlp", "mlp_annotations"}
                )
                if job.prepared != prepared or job.method not in allowed:
                    raise ValueError(
                        "A selected candidate belongs to another preparation or family."
                    )
                if job.information is not None and (
                    job.information["state"] not in {"observed", "absent"}
                    or job.information["targets"] != "observed"
                    or job.information["graph_seed"] is not None
                ):
                    raise ValueError(
                        "Shuffled/null information arms are ineligible simple references."
                    )
                job_ids.append(identity)
                values.append(restored_scores[identity])
                actual_seeds.append(job.settings["seed"])
        if not np.isfinite(values).all() or len(set(job_ids)) != len(job_ids):
            raise ValueError("Selection requires finite scores and unique fitted members.")
        if candidate.family == "mlp" and len(set(actual_seeds)) != len(actual_seeds):
            raise ValueError("MLP selection must average distinct declared optimization draws.")
        records.append(
            {
                **candidate.model_dump(mode="json"),
                "job_ids": job_ids,
                "optimization_seeds": actual_seeds,
                "validation_rmse": [float(v) for v in values],
                "mean_validation_rmse": float(np.mean(values)),
                "deterministic_reference": candidate.family != "mlp",
            }
        )
    return records

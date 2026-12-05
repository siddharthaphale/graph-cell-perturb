"""Validate common inputs and bounded fitting-domain graph comparison settings."""

from typing import Annotated, Literal, Self

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from graphperturb.utils.validation import StrictModel

GraphArm = Literal[
    "fingerprint_mlp",
    "no_propagation",
    "static",
    "local",
    "local_global",
    "fingerprint_mlp_sum",
    "fingerprint_mlp_product",
    "static_sum",
    "static_product",
]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class GraphCounts(StrictModel):
    """Require the explicitly declared frozen cohort counts to form a partition."""

    cells: PositiveInt
    fit: PositiveInt
    validation: PositiveInt
    holdout: PositiveInt
    drugs: PositiveInt
    eligible_drugs: PositiveInt

    @model_validator(mode="after")
    def check_partition(self) -> Self:
        """Check that all cells and eligible entries belong to the declared cohort.

        Returns:
            Self: Consistent frozen counts.
        """
        if self.fit + self.validation + self.holdout != self.cells:
            raise ValueError("Fitting, validation, and holdout counts must partition all cells.")
        if self.eligible_drugs > self.drugs:
            raise ValueError("Eligible drugs cannot exceed the frozen panel.")
        return self


class ContextRunSettings(StrictModel):
    """Validate shared features, architecture, and reference-fit settings."""

    protocol_id: str = "prism_signaling"
    seed: Annotated[int, Field(ge=0)] = 42
    split: str = "frozen_tissue_group_fit_validation"
    expected_counts: GraphCounts
    context_genes: PositiveInt = 256
    context_components: PositiveInt = 32
    inner_folds: Annotated[int, Field(ge=2)] = 3
    ridge_alphas: list[PositiveFloat] = [1.0, 10.0, 100.0]
    knn_neighbors: list[PositiveInt] = [5, 10, 20]
    elastic_alphas: list[PositiveFloat] = [0.1, 1.0]
    elastic_l1_ratios: list[Annotated[float, Field(gt=0, le=1)]] = [0.2, 0.8]
    elastic_max_iter: PositiveInt = 500
    elastic_time_limit_seconds: PositiveFloat = 120
    hidden: PositiveInt = 16
    gene_embedding: PositiveInt = 8
    context_width: PositiveInt = 16
    drug_width: PositiveInt = 16
    gate_hidden: PositiveInt = 8
    gate_initial_bias: float = 4.0
    gate_penalty: Annotated[float, Field(ge=0)] = 0.0
    layers: PositiveInt = 2
    learning_rate: PositiveFloat = 0.001
    weight_decay: Annotated[float, Field(ge=0)] = 0.0001
    batch_cells: PositiveInt = 4
    epochs: Annotated[int, Field(ge=0)] = 3
    model_time_limit_seconds: PositiveFloat = 90
    threads: PositiveInt = 2
    arms: list[GraphArm] = ["no_propagation", "static"]
    baseline_models: list[
        Literal["drug_mean", "additive_expression", "expression_knn", "elastic_net"]
    ] = ["drug_mean", "additive_expression", "expression_knn", "elastic_net"]
    scope: str = "Fixed PRISM fitting and development-validation comparison."
    fit_wall_limit_seconds: PositiveFloat | None = None

    @model_validator(mode="after")
    def check_search(self) -> Self:
        """Reject empty or repeated baseline and model search candidates.

        Returns:
            Self: Explicit common settings with nonempty search grids.
        """
        for name in (
            "ridge_alphas",
            "knn_neighbors",
            "elastic_alphas",
            "elastic_l1_ratios",
            "arms",
            "baseline_models",
        ):
            values = getattr(self, name)
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{name} must contain nonempty, distinct candidates.")
        return self


class NeuralSelectionSettings(StrictModel):
    """Require a complete, bounded neural search before any validation refit."""

    protocol_id: str = "prism_signaling_selection"
    dataset_manifest_sha256: Digest
    arms: list[GraphArm] = ["fingerprint_mlp", "no_propagation", "static", "local", "local_global"]
    seed: Annotated[int, Field(ge=0)] = 42
    inner_folds: Annotated[int, Field(ge=2)] = 3
    learning_rates: list[PositiveFloat] = [0.0003, 0.001]
    epochs: PositiveInt = 20
    evaluation_epochs: list[Annotated[int, Field(ge=0)]] = [0, 1, 3, 5, 10, 15, 20]
    calibration_epochs: PositiveInt = 2
    selection: str = "Mean inner-fold equal-drug MSE; ties prefer fewer epochs, then lower rate."
    estimated_study_ceiling_seconds: PositiveFloat | None = None
    study_wall_limit_seconds: PositiveFloat | None = None
    fit_wall_limit_seconds: PositiveFloat | None = None
    calibration_margin: Annotated[float, Field(ge=1)] = 1.25
    scope: str = "All selection uses fitting-domain tissue folds; no glioma scoring."

    @model_validator(mode="after")
    def check_complete_grid(self) -> Self:
        """Require unique candidates, retained endpoints, and feasible calibration epochs.

        Returns:
            Self: A complete search plan with deterministic candidate order.
        """
        for name in ("arms", "learning_rates", "evaluation_epochs"):
            values = getattr(self, name)
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{name} must contain distinct candidates.")
        if self.evaluation_epochs != sorted(self.evaluation_epochs):
            raise ValueError("Evaluation epochs must be ordered.")
        if self.evaluation_epochs[0] != 0 or self.evaluation_epochs[-1] != self.epochs:
            raise ValueError("The search must retain epoch zero and the final epoch.")
        if self.calibration_epochs > self.epochs:
            raise ValueError("Calibration cannot exceed the full fitting budget.")
        return self


class ElasticPolicy(StrictModel):
    """Validate deterministic convergence, calibration, and fitting-domain search settings."""

    preferred_genes: PositiveInt = 2000
    fallback_genes: PositiveInt = 2000
    alphas: list[PositiveFloat] = [0.03, 0.1, 0.3, 1.0]
    l1_ratios: list[Annotated[float, Field(gt=0, le=1)]] = [0.2, 0.8]
    include_inner_drug_mean_candidate: bool = True
    iteration_caps: list[PositiveInt] = [500, 2000, 8000, 32000, 128000]
    tol: PositiveFloat = 0.0001
    calibration_drugs: PositiveInt = 8
    estimated_full_run_ceiling_seconds: PositiveFloat | None = None
    full_run_soft_limit_seconds: PositiveFloat | None = None
    calibration_policy: str = "Eight hash-selected drugs; informative runtime estimate with no rejection."
    nonconvergence_policy: str = "Require every candidate and selected final fit to converge."

    @model_validator(mode="after")
    def check_candidates(self) -> Self:
        """Require distinct candidates and increasing iteration caps.

        Returns:
            Self: A deterministic convergence policy.
        """
        for name in ("alphas", "l1_ratios", "iteration_caps"):
            values = getattr(self, name)
            if not values or len(values) != len(set(values)):
                raise ValueError(f"{name} must contain distinct candidates.")
        if self.iteration_caps != sorted(self.iteration_caps):
            raise ValueError("Iteration caps must increase.")
        return self


class ElasticReferenceSettings(StrictModel):
    """Bind a converged reference to its fixed dataset and selection policy."""

    protocol_id: str = "prism_elastic_net"
    dataset_manifest_sha256: Digest
    revision_reason: str = "Fixed expression width and converged per-drug penalty search."
    selection_policy: str = "Select in three tissue-group fitting folds; refit before validation."
    elastic_net: ElasticPolicy = Field(default_factory=ElasticPolicy)


class ElasticExecutionSettings(StrictModel):
    """Specify independent CPU drug workers without changing the fitted model grid."""

    workers: PositiveInt = 4
    threads_per_worker: PositiveInt = 1


class BudgetExceededError(RuntimeError):
    """Report an exhausted declared execution budget."""

    pass

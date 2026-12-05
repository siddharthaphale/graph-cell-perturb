"""Strict validation for configuration and public function arguments."""

from pydantic import BaseModel, ConfigDict, validate_call


class StrictModel(BaseModel):
    """Validate declared inputs without coercion or undeclared fields."""

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        arbitrary_types_allowed=True,
        allow_inf_nan=False,
        validate_default=True,
    )


validate_arguments = validate_call(config=StrictModel.model_config)

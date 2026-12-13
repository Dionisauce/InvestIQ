"""ExperimentSpec v1: the one JSON document that describes a run, shared by the CLI, the engine and the web app.

The spec is frozen and refuses unknown fields. Costs can never be switched off: `slippage_bps` has a floor of 2.
`symbols` and `params` are stored normalised (sorted, deduplicated, defaults filled) so two specs that mean the
same thing hash the same. The field order matters: `start` and `end` come before `symbols`, which is checked
against the index membership on `end`.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from investiq.data.universe import members_on

MIN_START = date(2017, 1, 1)
MIN_SYMBOLS = 5


class ExperimentSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    spec_version: Literal[1] = Field(1, title="Spec version", description="Version of this document format.")
    template: Literal["trend", "momentum_gbm", "ppo"] = Field(
        title="Strategy template", description="Which kind of strategy to test."
    )
    start: date = Field(MIN_START, title="Start date", description="First day of the data used, 2017-01-01 or later.")
    end: date | None = Field(
        None, title="End date", description="Last day of the data used; empty means the latest available day."
    )
    symbols: list[str] | None = Field(
        None,
        title="Stocks",
        description="At least 5 Dow Jones stocks to trade; empty means every member of the index on each day.",
    )
    train_years: int = Field(
        2, ge=1, le=5, title="Training years", description="How many years of history the strategy learns from."
    )
    test_months: int = Field(
        6, ge=3, le=12, title="Test months", description="How many months each unseen test window lasts."
    )
    rebalance: Literal["weekly", "monthly"] = Field(
        "monthly", title="Rebalance", description="How often the portfolio is adjusted."
    )
    max_weight: float = Field(
        0.25, ge=0.05, le=1.0, title="Max weight", description="The largest share of the portfolio one stock may hold."
    )
    slippage_bps: float = Field(
        5.0,
        ge=2,
        le=50,
        title="Slippage (bps)",
        description="Price lost on every trade, in hundredths of a percent; it can never be switched off.",
    )
    commission_bps: float = Field(
        0.0, ge=0, le=50, title="Commission (bps)", description="Fee on every trade, in hundredths of a percent."
    )
    params: dict[str, Any] = Field(
        default_factory=dict,
        validate_default=True,  # so an omitted `params` is filled with the template defaults too
        title="Template settings",
        description="Settings specific to the chosen template; missing ones take their default.",
    )
    seed: int = Field(0, ge=0, title="Seed", description="Number that makes a run repeatable.")

    @field_validator("template")
    @classmethod
    def _registered(cls, value: str) -> str:
        from investiq.experiments.templates import TEMPLATES

        if value not in TEMPLATES:
            raise ValueError(f"template {value!r} is not available yet; available: {', '.join(sorted(TEMPLATES))}")
        return value

    @field_validator("start")
    @classmethod
    def _start_floor(cls, value: date) -> date:
        if value < MIN_START:
            raise ValueError(f"start must be {MIN_START} or later (the index membership table begins then)")
        return value

    @field_validator("end")
    @classmethod
    def _end_after_start(cls, value: date | None, info: ValidationInfo) -> date | None:
        start = info.data.get("start")
        if value is not None and start is not None and value <= start:
            raise ValueError("end must be after start")
        return value

    @field_validator("symbols")
    @classmethod
    def _members(cls, value: list[str] | None, info: ValidationInfo) -> list[str] | None:
        if value is None:
            return None
        symbols = sorted(set(value))
        if len(symbols) < MIN_SYMBOLS:
            raise ValueError(f"need at least {MIN_SYMBOLS} different symbols, got {len(symbols)}")
        if "end" in info.data:  # a failed `end` already reported its own error
            members = set(members_on(info.data["end"] or date.today()))
            outside = [s for s in symbols if s not in members]
            if outside:
                raise ValueError(f"not Dow Jones members on the end date: {', '.join(outside)}")
        return symbols

    @field_validator("params")
    @classmethod
    def _template_params(cls, value: dict[str, Any], info: ValidationInfo) -> dict[str, Any]:
        from investiq.experiments.templates import TEMPLATES

        template = TEMPLATES.get(info.data.get("template", ""))
        if template is None:  # unknown template: already reported
            return value
        return template.params_model.model_validate(value).model_dump(mode="json")


def canonical_json(spec: ExperimentSpec) -> str:
    return json.dumps(spec.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))


def engine_version() -> str:
    return version("investiq")


def spec_hash(spec: ExperimentSpec, engine_version: str, data_snapshot: str) -> str:
    """sha256 hex of the canonical spec, the engine version and the data snapshot id."""
    text = f"{canonical_json(spec)}|{engine_version}|{data_snapshot}"
    return hashlib.sha256(text.encode()).hexdigest()


def write_contract(out: Path) -> list[Path]:
    """Write `experiment.schema.json` and `templates.json` into `out`; they are the web app's view of this module."""
    from investiq.experiments.templates import TEMPLATES

    templates = {
        name: {
            "name": t.name,
            "label": t.label,
            "description": t.description,
            "cost_units": t.cost_units,
            "params": t.params_model.model_json_schema(),
        }
        for name, t in TEMPLATES.items()
    }
    files = {"experiment.schema.json": ExperimentSpec.model_json_schema(), "templates.json": templates}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, document in files.items():
        paths.append(out / name)
        paths[-1].write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return paths

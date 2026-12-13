import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from investiq.cli import app
from investiq.experiments.spec import ExperimentSpec, canonical_json, spec_hash, write_contract

CONTRACT = Path(__file__).resolve().parents[1] / "web" / "src" / "contract"
FIVE = ["AAPL", "MSFT", "JPM", "KO", "WMT"]


def errors(**fields) -> list[dict]:
    with pytest.raises(ValidationError) as info:
        ExperimentSpec(**fields)
    return info.value.errors()


def test_defaults_fill_params():
    spec = ExperimentSpec(template="trend")
    assert spec.params == {"lookback": 200}
    assert spec.slippage_bps == 5 and spec.rebalance == "monthly" and spec.spec_version == 1


def test_contract_files_are_up_to_date(tmp_path):
    """Regenerate the contract and compare byte for byte; fix a failure with `investiq spec schema`."""
    paths = write_contract(tmp_path)
    assert {p.name for p in paths} == {"experiment.schema.json", "templates.json"}
    for path in paths:
        assert path.read_bytes() == (CONTRACT / path.name).read_bytes(), f"run `investiq spec schema` ({path.name})"


def test_every_field_has_title_and_description():
    for name, prop in ExperimentSpec.model_json_schema()["properties"].items():
        assert prop.get("title") and prop.get("description"), name


@pytest.mark.parametrize("value", [1, 1.99, -3, 51])
def test_slippage_floor_and_ceiling(value):
    (error,) = errors(template="trend", slippage_bps=value)
    assert error["loc"] == ("slippage_bps",)


def test_slippage_floor_is_two():
    assert ExperimentSpec(template="trend", slippage_bps=2).slippage_bps == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("train_years", 0), ("train_years", 6), ("test_months", 2), ("test_months", 13), ("max_weight", 0.04),
        ("max_weight", 1.01), ("commission_bps", -1), ("commission_bps", 51), ("seed", -1), ("rebalance", "daily"),
        ("start", "2016-12-31"), ("spec_version", 2),
    ],
)  # fmt: skip
def test_ranges_are_enforced(field, value):
    (error,) = errors(template="trend", **{field: value})
    assert error["loc"] == (field,)


def test_end_must_be_after_start():
    (error,) = errors(template="trend", start="2020-01-01", end="2020-01-01")
    assert error["loc"] == ("end",)


def test_unknown_field_and_template_refused():
    (error,) = errors(template="trend", leverage=3)
    assert error["type"] == "extra_forbidden" and error["loc"] == ("leverage",)
    (error,) = errors(template="magic")
    assert error["loc"] == ("template",)


def test_momentum_gbm_is_a_valid_template():
    spec = ExperimentSpec(template="momentum_gbm", params={"k": 7})
    assert spec.params == {"k": 7, "max_iter": 150, "learning_rate": 0.05, "max_depth": 3}


def test_template_names_match_the_registry():
    from typing import get_args

    from investiq.experiments.templates import TEMPLATES

    assert set(get_args(ExperimentSpec.model_fields["template"].annotation)) == set(TEMPLATES)


def test_params_are_validated_by_the_template():
    (error,) = errors(template="trend", params={"lookback": 5})
    assert error["loc"] == ("params", "lookback") and "greater than or equal to 50" in error["msg"]
    (error,) = errors(template="ppo", params={"timesteps": 100})
    assert error["loc"] == ("params", "timesteps")
    (error,) = errors(template="trend", params={"nope": 1})
    assert error["loc"] == ("params", "nope")


def test_symbols_need_five_members():
    (error,) = errors(template="trend", symbols=FIVE[:4])
    assert error["loc"] == ("symbols",) and "at least 5" in error["msg"]
    (error,) = errors(template="trend", symbols=[*FIVE[:4], "AAPL"])  # duplicates do not count
    assert error["loc"] == ("symbols",)
    (error,) = errors(template="trend", symbols=[*FIVE, "TSLA"])
    assert "TSLA" in error["msg"]


def test_symbols_are_checked_against_the_index_on_end():
    # NVDA joined the index on 2024-11-08, INTC left that day.
    names = ["AAPL", "MSFT", "JPM", "KO", "NVDA"]
    assert ExperimentSpec(template="trend", symbols=names, end="2025-01-02").symbols == sorted(names)
    (error,) = errors(template="trend", symbols=names, end="2023-01-02")
    assert "NVDA" in error["msg"]
    assert ExperimentSpec(template="trend", symbols=["AAPL", "MSFT", "JPM", "KO", "INTC"], end="2023-01-02")


def test_symbols_are_sorted_deduplicated_and_do_not_change_the_hash():
    a = ExperimentSpec(template="trend", symbols=FIVE)
    b = ExperimentSpec(template="trend", symbols=[*reversed(FIVE), "AAPL"])
    assert a.symbols == sorted(FIVE) and a == b
    assert spec_hash(a, "1", "snap") == spec_hash(b, "1", "snap")


def test_spec_hash_is_stable_and_sensitive():
    spec = ExperimentSpec(template="trend", symbols=FIVE)
    same = ExperimentSpec.model_validate(json.loads(json.dumps(spec.model_dump(mode="json"), sort_keys=True)))
    reordered = ExperimentSpec.model_validate(dict(reversed(list(spec.model_dump(mode="json").items()))))
    base = spec_hash(spec, "0.1.0", "snap-1")
    assert len(base) == 64
    assert spec_hash(same, "0.1.0", "snap-1") == base == spec_hash(reordered, "0.1.0", "snap-1")
    assert spec_hash(spec, "0.1.0", "snap-2") != base
    assert spec_hash(spec, "0.2.0", "snap-1") != base
    assert spec_hash(ExperimentSpec(template="trend", symbols=FIVE, seed=1), "0.1.0", "snap-1") != base
    # an omitted field and the same value written out hash the same
    assert (
        spec_hash(ExperimentSpec(template="trend", symbols=FIVE, params={"lookback": 200}), "0.1.0", "snap-1") == base
    )


def test_canonical_json_is_compact_and_sorted():
    text = canonical_json(ExperimentSpec(template="trend"))
    assert " " not in text and text.index('"commission_bps"') < text.index('"end"') < text.index('"template"')


def test_spec_is_frozen():
    spec = ExperimentSpec(template="trend")
    with pytest.raises(ValidationError):
        spec.seed = 3


def test_spec_schema_command_writes_both_files(tmp_path):
    from typer.testing import CliRunner

    result = CliRunner().invoke(app, ["spec", "schema", "--out", str(tmp_path / "c")])
    assert result.exit_code == 0, result.output
    for name in ("experiment.schema.json", "templates.json"):
        assert (tmp_path / "c" / name).read_bytes() == (CONTRACT / name).read_bytes()

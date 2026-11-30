"""Write backtest results to disk: metrics.json, metrics.md, equity.png, drawdown.png (task 2.2)."""

from __future__ import annotations

import json
import math
from pathlib import Path

from investiq.backtest.metrics import drawdown_series
from investiq.backtest.sim import SimResult

# (key, header, format); the benchmark columns appear only when some strategy has a benchmark.
_COLUMNS = [
    ("total_return", "Total return", "{:.2%}"),
    ("cagr", "CAGR", "{:.2%}"),
    ("volatility", "Vol", "{:.2%}"),
    ("sharpe", "Sharpe", "{:.2f}"),
    ("sortino", "Sortino", "{:.2f}"),
    ("max_drawdown", "Max DD", "{:.2%}"),
    ("calmar", "Calmar", "{:.2f}"),
    ("turnover", "Turnover/yr", "{:.2f}"),
    ("exposure", "Exposure", "{:.1%}"),
    ("trades", "Trades", "{:d}"),
    ("total_costs", "Costs", "{:.2f}"),
]
_BENCHMARK_COLUMNS = [
    ("excess_cagr", "Excess CAGR", "{:.2%}"),
    ("tracking_error", "Tracking err", "{:.2%}"),
    ("information_ratio", "Info ratio", "{:.2f}"),
]


def _clean(value):
    """NaN/inf are not valid JSON: store them as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _cell(value, fmt: str) -> str:
    return "n/a" if value is None else fmt.format(value)


def write_report(results: dict[str, SimResult], metrics: dict[str, dict], out_dir: Path) -> None:
    """Write metrics.json, metrics.md (one row per strategy), equity.png and drawdown.png into `out_dir`."""
    import matplotlib

    matplotlib.use("Agg")  # set here, not at import, so importing this module never changes the backend
    import matplotlib.pyplot as plt

    if set(results) != set(metrics):
        raise ValueError("results and metrics must have the same strategy names")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean = {name: {k: _clean(v) for k, v in m.items()} for name, m in metrics.items()}
    (out_dir / "metrics.json").write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n")

    columns = _COLUMNS + (_BENCHMARK_COLUMNS if any("excess_cagr" in m for m in clean.values()) else [])
    lines = [
        "| Strategy | " + " | ".join(header for _, header, _ in columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for name, m in clean.items():
        cells = [_cell(m.get(key), fmt) for key, _, fmt in columns]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    (out_dir / "metrics.md").write_text("\n".join(lines) + "\n")

    for filename, title, series_of in (
        ("equity.png", "Equity", lambda r: r.equity),
        ("drawdown.png", "Drawdown", lambda r: drawdown_series(r.equity)),
    ):
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, result in results.items():
            series = series_of(result)
            ax.plot(series.index, series.to_numpy(), label=name)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=100)
        plt.close(fig)

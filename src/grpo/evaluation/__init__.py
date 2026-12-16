"""Evaluation: held-out accuracy with per-question records, the base-vs-trained
probe, paired before/after statistics, plots and the run report."""
from .heldout import evaluate, summarize_records
from .probes import ask_both, render_ab, run_probes, summarize_probes
from .report import (
    compare,
    curve_table,
    format_comparison,
    plot_before_after,
    plot_curve,
    plot_training,
    render_report,
)

__all__ = ["ask_both", "compare", "curve_table", "evaluate", "format_comparison",
           "plot_before_after", "plot_curve", "plot_training", "render_ab", "render_report",
           "run_probes", "summarize_probes", "summarize_records"]

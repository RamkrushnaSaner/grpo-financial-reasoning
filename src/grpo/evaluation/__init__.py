"""Evaluation: held-out accuracy with per-question records, the base-vs-trained
probe, paired before/after statistics, plots and the run report."""
from .errors import analyse as analyse_errors
from .errors import classify as classify_error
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
from .rounding import coarse_rounding, rounded_to

__all__ = ["analyse_errors", "ask_both", "classify_error", "coarse_rounding", "compare",
           "curve_table", "evaluate", "format_comparison", "plot_before_after", "plot_curve",
           "plot_training", "render_ab", "render_report", "rounded_to", "run_probes",
           "summarize_probes", "summarize_records"]

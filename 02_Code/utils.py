"""
utils.py
--------
Small helpers shared by all pipeline steps: logging, plotting style, saving
tables, statistics helpers (Wilson CI, Cronbach alpha, McDonald omega, effect
sizes).
"""
from __future__ import annotations

import datetime as _dt
import json
import sys
import warnings

import matplotlib
matplotlib.use("Agg")  # no GUI needed; works on Windows without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config as C

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
class StepLogger:
    """Print to console and append to 03_Experiments/run_log.txt."""

    def __init__(self, step_name: str):
        self.step = step_name
        self.path = C.EXP_DIR / "run_log.txt"
        self.log(f"===== {step_name} | started {_dt.datetime.now():%Y-%m-%d %H:%M:%S} =====")

    def log(self, msg: str) -> None:
        text = str(msg)
        try:
            print(text)
        except UnicodeEncodeError:  # Windows consoles with legacy code pages
            print(text.encode("ascii", "replace").decode())
        sys.stdout.flush()
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(text + "\n")


def save_table(df: pd.DataFrame, name: str, index: bool = False, folder=None) -> None:
    folder = folder or C.TAB_DIR
    df.to_csv(folder / f"{name}.csv", index=index, encoding="utf-8-sig")


def save_json(obj, path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=float)


# ----------------------------------------------------------------------------
# Plot style
# ----------------------------------------------------------------------------
def set_plot_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelcolor": C.TEXT,
        "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": C.GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": C.TEXT2,
        "ytick.color": C.TEXT2,
        "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=C.PALETTE),
    })


def save_fig(fig, name: str) -> None:
    fig.savefig(C.FIG_DIR / f"{name}.png")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Statistics helpers
# ----------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return centre - half, centre + half


def cronbach_alpha(items: pd.DataFrame) -> float:
    x = items.dropna()
    k = x.shape[1]
    if k < 2 or len(x) < 3:
        return np.nan
    var_items = x.var(axis=0, ddof=1).sum()
    var_total = x.sum(axis=1).var(ddof=1)
    return k / (k - 1) * (1 - var_items / var_total)


def mcdonald_omega(items: pd.DataFrame) -> float:
    """Omega total from a one-factor model fitted on the correlation matrix
    (principal-axis style, via scikit-learn FactorAnalysis on z-scores)."""
    from sklearn.decomposition import FactorAnalysis
    x = items.dropna()
    if x.shape[1] < 3 or len(x) < 10:
        return np.nan
    z = (x - x.mean()) / x.std(ddof=1)
    fa = FactorAnalysis(n_components=1, random_state=C.SEED).fit(z.values)
    lam = fa.components_[0]
    psi = fa.noise_variance_
    return float(lam.sum() ** 2 / (lam.sum() ** 2 + psi.sum()))


def score_scale(df: pd.DataFrame, items: list[str],
                max_missing: float = C.MAX_MISSING_ITEM_SHARE) -> pd.Series:
    """Sum score with person-mean prorating when <= max_missing items missing."""
    x = df[items]
    n_items = len(items)
    n_miss = x.isna().sum(axis=1)
    total = x.mean(axis=1) * n_items
    total[n_miss / n_items > max_missing] = np.nan
    return total


def epsilon_squared_kw(h: float, n: int) -> float:
    return h / ((n ** 2 - 1) / (n + 1))


def cramers_v(table: pd.DataFrame) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.values.sum()
    r, k = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1)))) if min(r, k) > 1 else np.nan


def fdr_bh(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out

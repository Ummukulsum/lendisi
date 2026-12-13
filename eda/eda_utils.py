# ============================================================
# eda/eda_utils.py
#
# Shared helpers for the three EDA notebooks: where the data is,
# one chart style for every figure in the report, and small table
# helpers. Figures are saved to eda/figures/ at print resolution.
# ============================================================
import io
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
FIGURES = os.path.join(HERE, "figures")
os.makedirs(FIGURES, exist_ok=True)

# Colours: a validated categorical pair (blue / orange) for the two
# outcome classes, recessive greys for text, grid and axes.
GOOD = "#257de0"      # repaid / approved / still operating
BAD = "#f47230"       # default / refused / bankrupt
NEUTRAL = "#9c9c9c"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"


def find_data(name: str) -> str:
    """Path to a data file in data/, accepting a .zip copy (pandas reads it directly)."""
    for candidate in (name, name + ".zip"):
        path = os.path.join(DATA, candidate)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"{name} (or {name}.zip) not found in {DATA}")


def load_arff(path: str) -> pd.DataFrame:
    """Read a Polish bankruptcy .arff file ('?' = missing), as model/train_msme_model.py does."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        lines = fh.read().splitlines()
    start = [k for k, l in enumerate(lines) if l.strip().lower() == "@data"][0]
    cols = [l.split()[1] for l in lines if l.lower().startswith("@attribute")]
    df = pd.read_csv(io.StringIO("\n".join(lines[start + 1:])), header=None, names=cols, na_values="?")
    df["class"] = df["class"].astype(int)
    return df


def style():
    """One quiet style for every figure."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 9.5,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK_2, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.frameon": False, "legend.fontsize": 8.5,
    })


def save(fig, name: str):
    """Save a figure to eda/figures/<name>.png and show it."""
    fig.savefig(os.path.join(FIGURES, f"{name}.png"), facecolor="white")
    plt.show()


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Missing count and share per column, highest first (columns with no gaps left out)."""
    m = df.isna().sum()
    out = pd.DataFrame({"missing": m, "share": (m / len(df)).round(4)})
    return out[out["missing"] > 0].sort_values("share", ascending=False)


def rate_by(df: pd.DataFrame, col: str, target: str, min_n: int = 0) -> pd.DataFrame:
    """Count and outcome rate per category (missing shown as 'Missing')."""
    g = df[col].astype("object").where(df[col].notna(), "Missing")
    out = df.groupby(g, dropna=False)[target].agg(n="size", rate="mean")
    out = out[out["n"] >= min_n].sort_values("n", ascending=False)
    out["share_of_rows"] = (out["n"] / len(df)).round(4)
    out["rate"] = out["rate"].round(4)
    return out


def rate_by_bins(df: pd.DataFrame, col: str, target: str, q: int = 10) -> pd.DataFrame:
    """Outcome rate per quantile bin of a numeric column (rows with a missing value dropped)."""
    s = df[[col, target]].dropna()
    bins = pd.qcut(s[col], q=q, duplicates="drop")
    out = s.groupby(bins, observed=True)[target].agg(n="size", rate="mean")
    out["rate"] = out["rate"].round(4)
    return out


def bar_rate(ax, labels, rates, base_rate, colour=BAD, fmt="{:.1%}", horizontal=True):
    """Outcome-rate bars with the overall rate as a dashed reference line."""
    labels = [str(x) for x in labels]
    if horizontal:
        ax.barh(labels, rates, color=colour, height=0.6)
        ax.axvline(base_rate, color=INK_2, ls="--", lw=1)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        for y, v in enumerate(rates):
            ax.text(v, y, " " + fmt.format(v), va="center", fontsize=8, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
        ax.set_xlim(0, max(rates) * 1.25)
    else:
        ax.bar(labels, rates, color=colour, width=0.6)
        ax.axhline(base_rate, color=INK_2, ls="--", lw=1)
        ax.grid(axis="x", visible=False)
    return ax


def mann_whitney_auc(x: pd.Series, y: pd.Series) -> float:
    """Single-feature ROC-AUC (how well this one column alone separates the classes).
    0.5 = no signal; values below 0.5 mean higher values go with the negative class."""
    from scipy.stats import rankdata
    s = pd.DataFrame({"x": x, "y": y}).dropna()
    if s["y"].nunique() < 2:
        return np.nan
    r = rankdata(s["x"])
    n1 = (s["y"] == 1).sum()
    n0 = len(s) - n1
    return float((r[s["y"].to_numpy() == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

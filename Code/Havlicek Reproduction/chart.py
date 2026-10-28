#!/usr/bin/env python3
"""Chart the dataset and the latest voting/table results, one high-resolution PNG per chart.

Reads Data/ plus the newest Code/Output/voting_*.csv and Code/Output/table_*.csv and writes
(all sharing one timestamp, 600 dpi):
  chart_<timestamp>_1-dataset.png             label regions and training points
  chart_<timestamp>_2-voting-predictions.png  voting classifier on the test points
  chart_<timestamp>_3-voting-confidence.png   histogram of the measured vote probabilities
  chart_<timestamp>_4-similarity-table.png    ideal kernel of the training points
  chart_<timestamp>_5-svm-predictions.png     similarity table + SVM on the test points
  chart_<timestamp>_6-svm-output.png          SVM output for every test point
Charts whose results are missing are skipped. The new PNGs are opened when done.
Safe to double-click: all paths are relative to this file, not the working directory.
"""

import csv
import datetime
import os
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import ListedColormap

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent / "Data"
OUTPUT_DIR = CODE_DIR / "Output"
TWO_PI = 2 * np.pi

DPI = 600
MAP_SIZE = (3.2, 3.1)            # inches; sized to sit three-across in the report, ~1900 px at 600 dpi
PLOT_SIZE = (3.2, 3.1)
SHOW_TITLES = False              # the report captions the charts; set True for titled standalone PNGs
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 6.5, "legend.title_fontsize": 6.5})
INK, GRAY = "black", "#7A7A7A"
MAP_COLORS = ListedColormap(["#E6E6E6", "#FFFFFF", "#ABABAB"])     # -1, gap, +1
PLUS = dict(c="black", edgecolors="white")        # +1 points: filled black
MINUS = dict(c="white", edgecolors="black")       # -1 points: open (white with black edge)
EXTENT = [0, TWO_PI, 0, TWO_PI]

# Pauli-Z eigenvalues on each basis state |b1 b2> (index 2*b1 + b2), and the parity Z1 Z2.
Z1 = np.array([1, 1, -1, -1])
Z2 = np.array([1, -1, 1, -1])
PARITY = Z1 * Z2
HH = np.kron([[1, 1], [1, -1]], [[1, 1], [1, -1]]) / 2


def kernel_matrix(XA, XB):
    """Ideal quantum kernel K_ij = |<Phi(a_i)|Phi(b_j)>|^2 for the paper's feature map
    |Phi(x)> = U(x) H^2 U(x) H^2 |00>,  U(x) = exp(i [x1 Z1 + x2 Z2 + (pi-x1)(pi-x2) Z1 Z2])."""
    def states(X):
        x1, x2 = X[:, 0:1], X[:, 1:2]
        d = np.exp(1j * (x1 * Z1 + x2 * Z2 + (np.pi - x1) * (np.pi - x2) * PARITY))
        return d * ((d * HH[:, 0]) @ HH.T)
    return np.abs(states(XA).conj() @ states(XB).T) ** 2


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def read_csv(path):
    """Return {column name: numpy array}; numeric columns become floats."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    columns = {}
    for name in rows[0].keys() if rows else []:
        values = [r[name] for r in rows]
        try:
            columns[name] = np.array(values, dtype=float)
        except ValueError:
            columns[name] = np.array(values)
    return columns


def latest_output(prefix):
    files = sorted(OUTPUT_DIR.glob(f"{prefix}_*.csv"))
    return files[-1] if files else None


def chart_stamp():
    """One timestamp shared by every chart of this run, never reusing an earlier one."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    stamp, n = base, 2
    while any(OUTPUT_DIR.glob(f"chart_{stamp}_*.png")):
        stamp, n = f"{base}-{n}", n + 1
    return stamp


def save(fig, stamp, name):
    path = OUTPUT_DIR / f"chart_{stamp}_{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path.name}")
    return path


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def label_map_image():
    cols = read_csv(DATA_DIR / "label_map.csv")
    xs, ys = np.unique(cols["x1"]), np.unique(cols["x2"])
    image = np.zeros((len(ys), len(xs)))
    image[np.searchsorted(ys, cols["x2"]), np.searchsorted(xs, cols["x1"])] = cols["label"]
    return image


def set_title(ax, title):
    if SHOW_TITLES:
        ax.set_title(title, fontsize=8, loc="left")


def map_axes(image, title):
    fig, ax = plt.subplots(figsize=MAP_SIZE)
    ax.imshow(image, origin="lower", extent=EXTENT, cmap=MAP_COLORS, vmin=-1.5, vmax=1.5,
              interpolation="nearest")
    ticks = [0, np.pi, 2 * np.pi]
    ax.set_xticks(ticks, ["0", r"$\pi$", r"$2\pi$"])
    ax.set_yticks(ticks, ["0", r"$\pi$", r"$2\pi$"])
    ax.set_xlabel(r"feature $x_1$")
    ax.set_ylabel(r"feature $x_2$")
    set_title(ax, title)
    return fig, ax


def draw_points(ax, x1, x2, labels, marker="o", size=11):
    for label, style, name in ((1, PLUS, "+1"), (-1, MINUS, "-1")):
        m = labels == label
        ax.scatter(x1[m], x2[m], s=size, marker=marker, linewidths=0.5, zorder=3, label=name, **style)


def mark_mistakes(ax, x1, x2, correct):
    wrong = correct == 0
    if np.any(wrong):
        ax.scatter(x1[wrong], x2[wrong], s=45, marker="x", c="black", linewidths=1.2, zorder=4,
                   label="misclassified",
                   path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")])


def test_rows(cols):
    m = cols["split"] == "test"
    return {k: v[m] for k, v in cols.items()}


# ---------------------------------------------------------------------------
# The six charts
# ---------------------------------------------------------------------------
def chart_dataset(stamp, image, X_train, y_train):
    fig, ax = map_axes(image, "Dataset: label regions and training points\n"
                              "dark gray = +1, light gray = -1, white = gap (discarded)")
    draw_points(ax, X_train[:, 0], X_train[:, 1], y_train)
    ax.legend(loc="upper right", framealpha=0.95, title="label")
    return save(fig, stamp, "1-dataset")


def chart_voting_predictions(stamp, image, v):
    fig, ax = map_axes(image, f"Voting classifier (Method 1): test predictions\n"
                              f"accuracy {np.mean(v['correct']):.1%}")
    draw_points(ax, v["x1"], v["x2"], v["predicted_label"])
    mark_mistakes(ax, v["x1"], v["x2"], v["correct"])
    ax.legend(loc="upper right", framealpha=0.95, title="predicted")
    return save(fig, stamp, "2-voting-predictions")


def chart_voting_confidence(stamp, v):
    fig, ax = plt.subplots(figsize=PLOT_SIZE)
    bins = np.linspace(0, 1, 26)
    ax.hist(v["p_plus"][v["true_label"] == 1], bins=bins, color=GRAY, edgecolor="black",
            linewidth=0.6, label="true label +1")
    ax.hist(v["p_plus"][v["true_label"] == -1], bins=bins, facecolor="none", edgecolor="black",
            hatch="////", linewidth=0.6, label="true label -1")
    ax.axvline(0.5, color=INK, linestyle="--", linewidth=1.2, label="decision threshold")
    ax.set_xlabel("measured even-parity probability $p(+1)$")
    ax.set_ylabel("number of test points")
    set_title(ax, "Voting classifier: how confident each vote was")
    ax.legend()
    return save(fig, stamp, "3-voting-confidence")


def chart_similarity_table(stamp, X_train, y_train):
    fig, ax = plt.subplots(figsize=MAP_SIZE)
    order = np.argsort(-y_train, kind="stable")
    K = kernel_matrix(X_train[order], X_train[order])
    im = ax.imshow(K, cmap="Greys", vmin=0, vmax=1)
    n_plus, n = int(np.sum(y_train == 1)), len(y_train)
    ax.axhline(n_plus - 0.5, color=INK, linewidth=1, linestyle="--")
    ax.axvline(n_plus - 0.5, color=INK, linewidth=1, linestyle="--")
    centers = [n_plus / 2 - 0.5, n_plus + (n - n_plus) / 2 - 0.5]
    ax.set_xticks(centers, ["+1", "-1"])
    ax.set_yticks(centers, ["+1", "-1"])
    ax.set_xlabel(r"training point $x_j$ (grouped by label)")
    ax.set_ylabel(r"training point $x_i$ (grouped by label)")
    set_title(ax, "Similarity table of the training points\n"
                   r"ideal $K(x_i, x_j) = |\langle\Phi(x_i)|\Phi(x_j)\rangle|^2$")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"similarity $K(x_i, x_j)$")
    return save(fig, stamp, "4-similarity-table")


def chart_svm_predictions(stamp, image, t_all):
    t = test_rows(t_all)
    fig, ax = map_axes(image, f"Similarity table + SVM (Method 2): test predictions\n"
                              f"accuracy {np.mean(t['correct']):.1%}")
    draw_points(ax, t["x1"], t["x2"], t["predicted_label"], marker="s", size=9)
    sv = (t_all["split"] == "train") & (t_all["support_vector"] == 1)
    ax.scatter(t_all["x1"][sv], t_all["x2"][sv], s=70, facecolors="none", edgecolors="black",
               linewidths=1.0, zorder=5, label="support vector")
    mark_mistakes(ax, t["x1"], t["x2"], t["correct"])
    ax.legend(loc="upper right", framealpha=0.95, title="predicted")
    return save(fig, stamp, "5-svm-predictions")


def chart_svm_output(stamp, t_all):
    t = test_rows(t_all)
    fig, ax = plt.subplots(figsize=PLOT_SIZE)
    idx = np.argsort(t["decision_value"])
    plus = t["true_label"][idx] == 1
    positions = np.arange(len(idx))
    ax.bar(positions[plus], t["decision_value"][idx][plus], color="black", width=0.85, label="true label +1")
    ax.bar(positions[~plus], t["decision_value"][idx][~plus], color="white", edgecolor="black",
           linewidth=0.5, width=0.85, label="true label -1")
    ax.axhline(0, color=INK, linewidth=1.2)
    ax.legend(loc="upper left")
    ax.set_xlabel("test point (sorted by SVM output)")
    ax.set_ylabel("SVM output (above 0 predicts +1)")
    set_title(ax, "SVM output per test point: above 0 predicts +1")
    return save(fig, stamp, "6-svm-output")


def main():
    if not (DATA_DIR / "label_map.csv").exists():
        print(f"No dataset in {DATA_DIR}. Run generate_dataset.py first.")
        return 1

    image = label_map_image()
    train = read_csv(DATA_DIR / "train.csv")
    X_train, y_train = np.column_stack([train["x1"], train["x2"]]), train["label"].astype(int)
    voting_file, table_file = latest_output("voting"), latest_output("table")

    stamp = chart_stamp()
    print(f"Writing charts to {OUTPUT_DIR}")
    paths = [chart_dataset(stamp, image, X_train, y_train)]
    if voting_file:
        print(f"  (voting results: {voting_file.name})")
        v = test_rows(read_csv(voting_file))
        paths += [chart_voting_predictions(stamp, image, v), chart_voting_confidence(stamp, v)]
    else:
        print("  skipped the voting charts: run voting.py first")
    paths.append(chart_similarity_table(stamp, X_train, y_train))
    if table_file:
        print(f"  (table results: {table_file.name})")
        t_all = read_csv(table_file)
        paths += [chart_svm_predictions(stamp, image, t_all), chart_svm_output(stamp, t_all)]
    else:
        print("  skipped the SVM charts: run table.py first")

    open_files(paths)
    return 0


def open_files(paths):
    """Show the charts in the system's image viewer; harmless if that isn't possible."""
    try:
        if sys.platform == "darwin":
            subprocess.run(["open", *map(str, paths)], check=False)
        elif sys.platform.startswith("win"):
            for p in paths:
                os.startfile(p)
        else:
            for p in paths:
                subprocess.run(["xdg-open", str(p)], check=False)
    except Exception:
        pass


if __name__ == "__main__":
    sys.exit(main())

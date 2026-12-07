#!/usr/bin/env python3
"""Figures and tables for the final report and presentation.

Reads the saved experiment in Data/gap_experiment (written by Project.ipynb), runs the
classical RBF-SVM baseline with Leila's notebook code (cells "fit-classical-svm" and
"select-gap", copied unchanged), and writes figures/ and results/ next to this file.
Run from anywhere:  python3 "Report Source/final/make_figures.py"
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATA = REPO / "Data" / "gap_experiment"
FIG, RES = HERE / "figures", HERE / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)

GAPS, SEEDS, HW_GAPS = [0.0, 0.15, 0.3, 0.45, 0.6], [7, 19, 42], [0.0, 0.3, 0.6]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5, "savefig.dpi": 300})
COLORS = {"exact": "#1f77b4", "finite-shot": "#ff7f0e", "noisy": "#d62728", "hardware": "#9467bd", "classical": "#2ca02c"}
LABELS = {"exact": "quantum kernel, exact", "finite-shot": "quantum kernel, 1,024 shots", "noisy": "quantum kernel, noisy sim.",
          "hardware": "quantum kernel, IBM hardware", "classical": "classical RBF SVM"}

# ---------------------------------------------------------------- data (as saved by the notebook)
d = np.load(DATA / "datasets.npz")
X_val, y_val, X_test, y_test, U = d["X_val"], d["y_val"], d["X_test"], d["y_test"], d["label_unitary"]
train_sets = {(g, s): (d[f"X_train_{g}_{s}"], d[f"y_train_{g}_{s}"]) for g in GAPS for s in SEEDS}

def balanced_subset(X, y, per_label):                      # notebook cell "hardware-budget"
    idx = np.concatenate([np.flatnonzero(y == label)[:per_label] for label in (1, -1)])
    return X[idx], y[idx]

hw_val, hw_y_val = balanced_subset(X_val, y_val, 4)
hw_test, hw_y_test = balanced_subset(X_test, y_test, 8)
hw_sets = {(g, s): balanced_subset(*train_sets[(g, s)], 4) for g in HW_GAPS for s in SEEDS}

# ---------------------------------------------------------------- Leila's classical baseline (unchanged)
C_GRID = [0.01, 0.1, 1, 10, 100, 1000]
GAMMA_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]

def fit_rbf_svm(X_train, y_train, X_validation, y_validation):
    scores = {}
    for C in C_GRID:
        for gamma in GAMMA_GRID:
            model = SVC(kernel="rbf", C=C, gamma=gamma).fit(X_train, y_train)
            scores[(C, gamma)] = np.mean(model.predict(X_validation) == y_validation)
    best_C, best_gamma = min(scores, key=lambda cg: (-scores[cg], *cg))
    model = SVC(kernel="rbf", C=best_C, gamma=best_gamma).fit(X_train, y_train)
    return model, best_C, best_gamma, scores[(best_C, best_gamma)]

def run_classical(training_sets, X_validation, y_validation, X_testing, y_testing):
    rows = []
    for (gap, seed), (X_tr, y_tr) in training_sets.items():
        model, C, gamma, val_acc = fit_rbf_svm(X_tr, y_tr, X_validation, y_validation)
        rows.append({"gap": gap, "seed": seed, "C": C, "gamma": gamma,
                     "train_acc": np.mean(model.predict(X_tr) == y_tr), "val_acc": val_acc,
                     "test_acc": np.mean(model.predict(X_testing) == y_testing)})
    return pd.DataFrame(rows)

classical = run_classical(train_sets, X_val, y_val, X_test, y_test)
hw_classical = run_classical(hw_sets, hw_val, hw_y_val, hw_test, hw_y_test).assign(method="classical")
classical.to_csv(RES / "classical_results.csv", index=False)
hw_classical.to_csv(RES / "hardware_classical_results.csv", index=False)

# ---------------------------------------------------------------- combine with the saved quantum results
exact = pd.read_csv(DATA / "exact_results.csv").assign(method="exact")
sim = pd.read_csv(DATA / "simulation_results.csv")
main = pd.concat([exact, sim, classical.assign(method="classical")], ignore_index=True)
hw = pd.concat([pd.read_csv(DATA / "hardware_matched_results.csv"), hw_classical], ignore_index=True)

def summary(frame):
    s = frame.groupby(["method", "gap"]).test_acc.agg(["mean", "std"]).reset_index()
    return s

main_sum, hw_sum = summary(main), summary(hw)
main_sum.to_csv(RES / "main_summary.csv", index=False)
hw_sum.to_csv(RES / "hardware_summary.csv", index=False)
sel = (main.groupby(["method", "gap"], as_index=False).val_acc.mean()
           .sort_values(["method", "val_acc", "gap"], ascending=[True, False, True]).groupby("method").head(1))
sel = sel.merge(main_sum, on=["method", "gap"])
sel.to_csv(RES / "selected_gaps.csv", index=False)

# paired quantum - classical differences (same gap, seed, data)
paired = main.pivot_table(index=["gap", "seed"], columns="method", values="test_acc")
for m in ("exact", "finite-shot", "noisy"):
    paired[f"{m}_minus_classical"] = paired[m] - paired["classical"]
paired.to_csv(RES / "main_paired.csv")
hw_paired = hw.pivot_table(index=["gap", "seed"], columns="method", values="test_acc")
hw_paired.to_csv(RES / "hardware_paired.csv")

# ---------------------------------------------------------------- figures
def plot_gap(frame, ax, methods, title):
    s = summary(frame)
    offsets = np.linspace(-0.012, 0.012, len(methods))
    for off, m in zip(offsets, methods):
        r = s[s.method == m]
        ax.errorbar(r.gap + off, r["mean"], yerr=r["std"], marker="o", ms=3.5, capsize=2.5,
                    lw=1.2, color=COLORS[m], label=LABELS[m])
    ax.set(xlabel="training separation gap $\\Delta$", ylabel="test accuracy", title=title)
    ax.grid(alpha=0.25)

fig, ax = plt.subplots(figsize=(4.6, 3.5))
plot_gap(main, ax, ["exact", "finite-shot", "noisy", "classical"], "Main study: 40 train / 100 test, 3 seeds")
ax.set_ylim(0.45, 1.0); ax.set_xticks(GAPS)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "main_accuracy.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

fig, ax = plt.subplots(figsize=(4.6, 3.5))
plot_gap(hw, ax, ["exact", "finite-shot", "noisy", "hardware", "classical"], "Hardware pilot: 8 train / 16 test, 3 seeds")
ax.set_ylim(0.15, 1.05); ax.set_xticks(HW_GAPS)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "hardware_accuracy.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

# measured versus exact kernel entries in the hardware pilot (training kernels, all 9 sets)
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7), sharex=True, sharey=True)
rmse = {}
for ax, m in zip(axes, ["finite-shot", "noisy", "hardware"]):
    xs, ys = [], []
    for g in HW_GAPS:
        for s in SEEDS:
            ex = np.load(DATA / f"pilot_exact_{g}_{s}.npz")["train"]
            me = np.load(DATA / (f"hardware_{g}_{s}.npz" if m == "hardware" else f"pilot_{m}_{g}_{s}.npz"))["train"]
            xs.append(ex.ravel()); ys.append(me.ravel())
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    rmse[m] = float(np.sqrt(np.mean((xs - ys) ** 2)))
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.8)
    ax.scatter(xs, ys, s=4, alpha=0.5, color=COLORS[m], edgecolors="none")
    ax.set(title=f"{m.replace('-', ' ')}\nRMSE {rmse[m]:.3f}", xlabel="exact $K$")
    ax.set_aspect("equal")
axes[0].set_ylabel("measured $K$")
fig.tight_layout(); fig.savefig(FIG / "kernel_errors.png"); plt.close(fig)
pd.Series(rmse).to_csv(RES / "hardware_kernel_rmse.csv")

# training sets at three gaps
def data_states(X):
    X = np.atleast_2d(X); z0 = np.array([1, -1, 1, -1]); z1 = np.array([1, 1, -1, -1])
    H2 = np.kron([[1, 1], [1, -1]], [[1, 1], [1, -1]]) / 2
    phase = np.exp(1j * (X[:, :1]*z0 + X[:, 1:]*z1 + (np.pi-X[:, :1])*(np.pi-X[:, 1:])*z0*z1))
    return phase * ((phase / 2) @ H2.T)

def label_scores(X):
    return np.abs(data_states(X) @ U.T) ** 2 @ np.array([1, -1, -1, 1])

axis = np.linspace(0, 2*np.pi, 301)
g1, g2 = np.meshgrid(axis, axis)
score = label_scores(np.column_stack([g1.ravel(), g2.ravel()])).reshape(g1.shape)
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4), sharey=True)
for ax, gap in zip(axes, [0.0, 0.3, 0.6]):
    if gap:
        ax.contourf(g1, g2, score, levels=[-1.01, -gap, gap, 1.01], colors=["#c6d4f0", "white", "#f3c7bf"])
    else:
        ax.contourf(g1, g2, score, levels=[-1.01, 0, 1.01], colors=["#c6d4f0", "#f3c7bf"])
    ax.contour(g1, g2, score, levels=[0], colors="k", linewidths=0.6)
    X, y = train_sets[(gap, 7)]
    ax.scatter(*X[y == 1].T, s=10, c="#b40426", edgecolors="white", linewidths=0.3, zorder=3)
    ax.scatter(*X[y == -1].T, s=10, c="#3b4cc0", edgecolors="white", linewidths=0.3, zorder=3)
    ax.set(title=f"$\\Delta$ = {gap}", xlabel="$x_1$", xlim=(0, 2*np.pi), ylim=(0, 2*np.pi), aspect="equal",
           xticks=[0, np.pi, 2*np.pi], xticklabels=["0", "$\\pi$", "$2\\pi$"],
           yticks=[0, np.pi, 2*np.pi], yticklabels=["0", "$\\pi$", "$2\\pi$"])
axes[0].set_ylabel("$x_2$")
fig.tight_layout(); fig.savefig(FIG / "training_sets.png"); plt.close(fig)

# ---------------------------------------------------------------- printout for the write-up
pd.set_option("display.width", 160)
print("MAIN SUMMARY (test acc mean/std)"); print(main_sum.pivot(index="gap", columns="method", values=["mean", "std"]).round(3))
print("\nSELECTED GAPS (validation)"); print(sel.round(3))
print("\nCLASSICAL main"); print(classical.round(3))
print("\nPAIRED exact-classical:", paired["exact_minus_classical"].describe().round(3).to_dict())
print("paired wins/ties/losses exact vs classical:", int((paired.exact_minus_classical > 0).sum()), int((paired.exact_minus_classical == 0).sum()), int((paired.exact_minus_classical < 0).sum()))
print("\nHW SUMMARY"); print(hw_sum.pivot(index="gap", columns="method", values=["mean", "std"]).round(3))
print("\nHW classical"); print(hw_classical.round(3))
print("\nkernel RMSE pilot:", {k: round(v, 4) for k, v in rmse.items()})
print("overall means:", main.groupby("method").test_acc.mean().round(3).to_dict())

# ---------------------------------------------------------------- decision regions: truth, quantum kernel, classical RBF
def exact_kernel(A, B):
    return np.abs(data_states(A).conj() @ data_states(B).T) ** 2

DEMO_GAP, DEMO_SEED = 0.3, 7
Xd, yd = train_sets[(DEMO_GAP, DEMO_SEED)]
qrow = exact[(exact.gap == DEMO_GAP) & (exact.seed == DEMO_SEED)].iloc[0]
crow = classical[(classical.gap == DEMO_GAP) & (classical.seed == DEMO_SEED)].iloc[0]
qsvm = SVC(kernel="precomputed", C=qrow.C).fit(exact_kernel(Xd, Xd), yd)
csvm = SVC(kernel="rbf", C=crow.C, gamma=crow.gamma).fit(Xd, yd)
ax_ = np.linspace(0, 2*np.pi, 160)
h1, h2 = np.meshgrid(ax_, ax_)
H = np.column_stack([h1.ravel(), h2.ravel()])
panels = [("true labels", np.sign(label_scores(H))),
          (f"quantum-kernel SVM (test {qrow.test_acc:.0%})", qsvm.predict(exact_kernel(H, Xd))),
          (f"classical RBF SVM (test {crow.test_acc:.0%})", csvm.predict(H))]
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.45), sharey=True)
for ax, (title, z) in zip(axes, panels):
    ax.contourf(h1, h2, z.reshape(h1.shape), levels=[-2, 0, 2], colors=["#c6d4f0", "#f3c7bf"])
    ax.scatter(*Xd[yd == 1].T, s=9, c="#b40426", edgecolors="white", linewidths=0.3, zorder=3)
    ax.scatter(*Xd[yd == -1].T, s=9, c="#3b4cc0", edgecolors="white", linewidths=0.3, zorder=3)
    ax.set(title=title, xlabel="$x_1$", aspect="equal", xlim=(0, 2*np.pi), ylim=(0, 2*np.pi),
           xticks=[0, np.pi, 2*np.pi], xticklabels=["0", "$\\pi$", "$2\\pi$"],
           yticks=[0, np.pi, 2*np.pi], yticklabels=["0", "$\\pi$", "$2\\pi$"])
axes[0].set_ylabel("$x_2$")
fig.tight_layout(); fig.savefig(FIG / "decision_regions.png"); plt.close(fig)
print(f"\ndecision-region demo: gap {DEMO_GAP}, seed {DEMO_SEED}; quantum C={qrow.C}, classical C={crow.C}, gamma={crow.gamma}")

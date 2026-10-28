#!/usr/bin/env python3
"""Method 2 of Havlicek et al. (2019): quantum kernel estimation + a classical SVM.

  1. For every pair of training points, estimate the similarity
     K(xi, xj) = |<Phi(xi)|Phi(xj)>|^2 as the share of 00 outcomes when running
     U(xi)^dag U(xj) on |00> for KERNEL_SHOTS shots (paper: 50,000).
  2. Train an ordinary SVM on that similarity table (scikit-learn, precomputed kernel).
  3. For each test point, estimate its similarity to the training points the
     same way, and let the SVM decide: sign(sum_i y_i alpha_i K(x_i, s) + b).

The circuits are simulated exactly with 2-qubit statevectors (numpy); measurement
shots are sampled from the exact probabilities so results carry hardware-like noise.
Qubit ordering: basis index k = 2*b1 + b2 for the state |b1 b2>.

Writes Code/Output/table_<timestamp>.csv with one row per train and test point.
"""

import csv
import datetime
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

SEED = 11
KERNEL_SHOTS = 50000        # shots per similarity-table entry (paper: 50,000)
SVM_C = 1000.0              # large C ~ the paper's hard-margin SVM

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent / "Data"
OUTPUT_DIR = CODE_DIR / "Output"

# Pauli-Z eigenvalues on each basis state, and the parity Z1 Z2.
Z1 = np.array([1, 1, -1, -1])
Z2 = np.array([1, -1, 1, -1])
PARITY = Z1 * Z2
HH = np.kron([[1, 1], [1, -1]], [[1, 1], [1, -1]]) / 2


# ---------------------------------------------------------------------------
# Feature map:  |Phi(x)> = U(x) H^2 U(x) H^2 |00>
#   U(x) = exp(i [ x1 Z1 + x2 Z2 + (pi - x1)(pi - x2) Z1 Z2 ])
# ---------------------------------------------------------------------------
def feature_states(X):
    """Statevectors |Phi(x)> for every row of X, shape (n, 4)."""
    X = np.atleast_2d(X)
    x1, x2 = X[:, 0:1], X[:, 1:2]
    d = np.exp(1j * (x1 * Z1 + x2 * Z2 + (np.pi - x1) * (np.pi - x2) * PARITY))
    psi = d * HH[:, 0]          # H^2 |00>, then the diagonal U(x)
    psi = psi @ HH.T            # second H^2
    return d * psi              # second U(x)


def kernel_matrix(XA, XB):
    """Ideal quantum kernel K_ij = |<Phi(a_i)|Phi(b_j)>|^2."""
    return np.abs(feature_states(XA).conj() @ feature_states(XB).T) ** 2


def estimate_kernel(XA, XB, shots, rng, symmetric=False):
    """Kernel as measured on hardware: the share of all-zero outcomes in `shots` runs
    of U(a)^dag U(b) |00>, whose exact probability is K_ij."""
    K = np.clip(kernel_matrix(XA, XB), 0.0, 1.0)
    if not shots:
        return K
    K_hat = rng.binomial(shots, K) / shots
    if symmetric:
        K_hat = np.triu(K_hat) + np.triu(K_hat, 1).T
    return K_hat


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def load_split(name):
    """Load Data/<name>.csv as (X, y). Generates the dataset first if it is missing."""
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        print(f"No dataset found in {DATA_DIR}; running generate_dataset.py first.\n")
        import generate_dataset
        generate_dataset.main()
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r["x1"]), float(r["x2"])] for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    return X, y


def output_path(prefix, suffix):
    """Code/Output/<prefix>_<timestamp><suffix>, never overwriting an earlier file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = OUTPUT_DIR / f"{prefix}_{stamp}{suffix}"
    n = 2
    while path.exists():
        path = OUTPUT_DIR / f"{prefix}_{stamp}-{n}{suffix}"
        n += 1
    return path


def main():
    rng = np.random.default_rng(SEED)
    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")

    print(f"Estimating the {len(y_train)} x {len(y_train)} similarity table "
          f"({KERNEL_SHOTS:,} shots per entry)")
    K_train = estimate_kernel(X_train, X_train, KERNEL_SHOTS, rng, symmetric=True)
    K_test = estimate_kernel(X_test, X_train, KERNEL_SHOTS, rng)
    max_error = np.max(np.abs(K_train - kernel_matrix(X_train, X_train)))
    print(f"  largest deviation from the ideal table: {max_error:.4f}")

    svm = SVC(kernel="precomputed", C=SVM_C)
    svm.fit(K_train, y_train)
    alpha_y = np.zeros(len(y_train))
    alpha_y[svm.support_] = svm.dual_coef_[0]           # y_i * alpha_i for support vectors
    print(f"  {len(svm.support_)} support vectors")

    rows = []
    accuracy = {}
    for split, X, K, y in (("train", X_train, K_train, y_train), ("test", X_test, K_test, y_test)):
        decision = svm.decision_function(K)
        predicted = np.where(decision > 0, 1, -1)
        accuracy[split] = float(np.mean(predicted == y))
        for i, ((x1, x2), label, d, pred) in enumerate(zip(X, y, decision, predicted)):
            is_sv = split == "train" and alpha_y[i] != 0
            rows.append([split, f"{x1:.6f}", f"{x2:.6f}", int(label), f"{d:.5f}", int(pred),
                         int(pred == label), int(is_sv), f"{alpha_y[i]:.5f}" if split == "train" else ""])

    path = output_path("table", ".csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "x1", "x2", "true_label", "decision_value", "predicted_label",
                         "correct", "support_vector", "alpha_times_label"])
        writer.writerows(rows)
    print(f"\nTrain accuracy: {accuracy['train']:.1%}   Test accuracy: {accuracy['test']:.1%}")
    print(f"Results written to {path}")


if __name__ == "__main__":
    main()

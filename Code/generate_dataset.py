#!/usr/bin/env python3
"""Generate the Havlicek et al. (2019) artificial dataset into <repo>/Data.

Recipe (paper, "The data"): pick a random 2-qubit unitary V, score every point
x in (0, 2pi]^2 by g(x) = <Phi(x)| V^dag Z1Z2 V |Phi(x)>, label it +1 if
g >= GAP, -1 if g <= -GAP, and discard it if it falls in the gap.

Writes:
  Data/train.csv          x1, x2, label, score
  Data/test.csv           x1, x2, label, score
  Data/label_map.csv      a grid over the square: x1, x2, score, label (0 = gap)
  Data/dataset_info.json  seed, gap, sizes and the hidden unitary V
"""

import csv
import datetime
import json
from pathlib import Path

import numpy as np

SEED = 2019
GAP = 0.3
N_TRAIN_PER_LABEL = 20          # as in the paper
N_TEST_PER_LABEL = 50           # the paper drew many 20-per-label test sets; one larger set is steadier
MAP_RESOLUTION = 200            # label_map.csv is MAP_RESOLUTION x MAP_RESOLUTION points
MIN_CLASS_FRACTION = 0.2        # redraw V until both labels cover at least this share of the square

DATA_DIR = Path(__file__).resolve().parent.parent / "Data"
TWO_PI = 2 * np.pi

# Pauli-Z eigenvalues on each basis state |b1 b2> (index 2*b1 + b2), and the parity Z1 Z2.
Z1 = np.array([1, 1, -1, -1])
Z2 = np.array([1, -1, 1, -1])
PARITY = Z1 * Z2
HH = np.kron([[1, 1], [1, -1]], [[1, 1], [1, -1]]) / 2


def feature_states(X):
    """|Phi(x)> = U(x) H^2 U(x) H^2 |00>,  U(x) = exp(i [x1 Z1 + x2 Z2 + (pi-x1)(pi-x2) Z1 Z2])."""
    X = np.atleast_2d(X)
    x1, x2 = X[:, 0:1], X[:, 1:2]
    d = np.exp(1j * (x1 * Z1 + x2 * Z2 + (np.pi - x1) * (np.pi - x2) * PARITY))
    return d * ((d * HH[:, 0]) @ HH.T)


def random_unitary(rng, dim=4):
    """Haar-random unitary via QR of a complex Gaussian matrix."""
    Z = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


def label_scores(X, V):
    """g(x) = <Phi(x)| V^dag Z1Z2 V |Phi(x)>, a number in [-1, 1]."""
    psi = feature_states(X) @ V.T
    return (np.abs(psi) ** 2) @ PARITY


def pick_unitary(rng):
    grid = (np.arange(60) + 0.5) / 60 * TWO_PI
    G = np.array(np.meshgrid(grid, grid)).reshape(2, -1).T
    while True:
        V = random_unitary(rng)
        g = label_scores(G, V)
        if min(np.mean(g >= GAP), np.mean(g <= -GAP)) >= MIN_CLASS_FRACTION:
            return V


def sample_points(V, n_per_label, rng):
    pos, neg = [], []
    while len(pos) < n_per_label or len(neg) < n_per_label:
        X = rng.uniform(0, TWO_PI, size=(256, 2))
        for x, g in zip(X, label_scores(X, V)):
            if g >= GAP and len(pos) < n_per_label:
                pos.append((*x, 1, g))
            elif g <= -GAP and len(neg) < n_per_label:
                neg.append((*x, -1, g))
    return pos + neg


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    rng = np.random.default_rng(SEED)
    V = pick_unitary(rng)
    train = sample_points(V, N_TRAIN_PER_LABEL, rng)
    test = sample_points(V, N_TEST_PER_LABEL, rng)

    axis = (np.arange(MAP_RESOLUTION) + 0.5) / MAP_RESOLUTION * TWO_PI
    G = np.array(np.meshgrid(axis, axis)).reshape(2, -1).T
    g = label_scores(G, V)
    labels = np.where(g >= GAP, 1, np.where(g <= -GAP, -1, 0))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    header = ["x1", "x2", "label", "score"]
    fmt = lambda rows: [[f"{a:.6f}", f"{b:.6f}", int(c), f"{d:.6f}"] for a, b, c, d in rows]
    write_csv(DATA_DIR / "train.csv", header, fmt(train))
    write_csv(DATA_DIR / "test.csv", header, fmt(test))
    write_csv(DATA_DIR / "label_map.csv", ["x1", "x2", "score", "label"],
              [[f"{a:.6f}", f"{b:.6f}", f"{s:.6f}", int(l)] for (a, b), s, l in zip(G, g, labels)])
    info = {
        "paper": "Havlicek et al., Supervised learning with quantum-enhanced feature spaces, Nature 567 (2019)",
        "seed": SEED,
        "gap": GAP,
        "n_train_per_label": N_TRAIN_PER_LABEL,
        "n_test_per_label": N_TEST_PER_LABEL,
        "map_resolution": MAP_RESOLUTION,
        "fraction_plus": float(np.mean(labels == 1)),
        "fraction_minus": float(np.mean(labels == -1)),
        "fraction_gap": float(np.mean(labels == 0)),
        "hidden_unitary_real": V.real.round(12).tolist(),
        "hidden_unitary_imag": V.imag.round(12).tolist(),
        "created": datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
    }
    with open(DATA_DIR / "dataset_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"Dataset written to {DATA_DIR}")
    print(f"  train: {2 * N_TRAIN_PER_LABEL} points, test: {2 * N_TEST_PER_LABEL} points")
    print(f"  square coverage: +1 {info['fraction_plus']:.0%}, -1 {info['fraction_minus']:.0%}, "
          f"gap {info['fraction_gap']:.0%}")


if __name__ == "__main__":
    main()

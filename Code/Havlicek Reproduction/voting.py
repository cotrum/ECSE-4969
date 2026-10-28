#!/usr/bin/env python3
"""Method 1 of Havlicek et al. (2019): the quantum variational ("voting") classifier.

For each data point x:
  1. prepare the feature state |Phi(x)>,
  2. apply a trainable circuit W(theta) of DEPTH entangling layers,
  3. measure both qubits SHOTS times; even parity (00, 11) votes +1, odd votes -1,
  4. predict +1 if  p(+1) - p(-1) > BIAS, else -1.

theta is trained with SPSA to minimise the paper's empirical risk, the
sigmoid approximation of the chance that R shots give the wrong majority.

The circuits are simulated exactly with 2-qubit statevectors (numpy); measurement
shots are sampled from the exact probabilities so results carry hardware-like noise.
Qubit ordering: basis index k = 2*b1 + b2 for the state |b1 b2>.

Writes Code/Output/voting_<timestamp>.csv with one row per train and test point.
"""

import csv
import datetime
from pathlib import Path

import numpy as np

SEED = 7
DEPTH = 4                    # paper ran depths 0..4
SPSA_ITERATIONS = 250        # paper: 250 trials
TRAIN_SHOTS = 2000           # shots per circuit while training (paper: 2,000)
TEST_SHOTS = 10000           # shots per circuit when classifying (paper: 10,000)
COST_R = 200                 # R in the sigmoid cost (paper fixed R = 200)
BIAS = 0.0                   # paper fixed b = 0
SPSA_A, SPSA_C, SPSA_STABILITY = 1.0, 0.1, 25   # gain constants a, c, A
SPSA_ALPHA, SPSA_GAMMA = 0.602, 0.101           # Spall's standard exponents

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR.parent / "Data"
OUTPUT_DIR = CODE_DIR / "Output"

# Pauli-Z eigenvalues on each basis state, and the parity Z1 Z2.
Z1 = np.array([1, 1, -1, -1])
Z2 = np.array([1, -1, 1, -1])
PARITY = Z1 * Z2                      # +1 for 00 and 11, -1 for 01 and 10
HH = np.kron([[1, 1], [1, -1]], [[1, 1], [1, -1]]) / 2
CZ = np.diag([1, 1, 1, -1]).astype(complex)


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


# ---------------------------------------------------------------------------
# Variational circuit W(theta): local rotations, then (CZ, local rotations) x depth
# ---------------------------------------------------------------------------
def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(t):
    return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])


def local_layer(angles):
    """angles shape (2 qubits, 2): an RY then RZ rotation on each qubit."""
    return np.kron(rz(angles[0, 1]) @ ry(angles[0, 0]), rz(angles[1, 1]) @ ry(angles[1, 0]))


def n_parameters():
    return 4 * (DEPTH + 1)            # 2 qubits x 2 angles x (DEPTH + 1) layers


def variational_unitary(theta):
    theta = np.asarray(theta).reshape(DEPTH + 1, 2, 2)
    W = local_layer(theta[0])
    for layer in theta[1:]:
        W = local_layer(layer) @ CZ @ W
    return W


def sample_p_plus(theta, states, shots, rng):
    """Probability of an even-parity outcome (00 or 11) after W(theta), estimated from shots."""
    out = states @ variational_unitary(theta).T
    p = np.clip((np.abs(out) ** 2) @ (PARITY > 0), 0.0, 1.0)
    return rng.binomial(shots, p) / shots if shots else p


# ---------------------------------------------------------------------------
# Training and classification
# ---------------------------------------------------------------------------
def empirical_risk(p_plus, labels):
    """Mean over points of sig( sqrt(R) (1/2 - (p_k - k b / 2)) / sqrt(2 p_k (1 - p_k)) ),
    where p_k is the estimated probability of the point's true label k."""
    p_k = np.where(labels == 1, p_plus, 1 - p_plus)
    p_k = np.clip(p_k, 1e-3, 1 - 1e-3)
    z = np.sqrt(COST_R) * (0.5 - (p_k - labels * BIAS / 2)) / np.sqrt(2 * p_k * (1 - p_k))
    return float(np.mean(1 / (1 + np.exp(-z))))


def train(states, labels, rng):
    theta = rng.uniform(0, 2 * np.pi, n_parameters())
    history = []
    for k in range(SPSA_ITERATIONS):
        a_k = SPSA_A / (k + 1 + SPSA_STABILITY) ** SPSA_ALPHA
        c_k = SPSA_C / (k + 1) ** SPSA_GAMMA
        delta = rng.choice([-1.0, 1.0], size=theta.size)
        cost_plus = empirical_risk(sample_p_plus(theta + c_k * delta, states, TRAIN_SHOTS, rng), labels)
        cost_minus = empirical_risk(sample_p_plus(theta - c_k * delta, states, TRAIN_SHOTS, rng), labels)
        theta = theta - a_k * (cost_plus - cost_minus) / (2 * c_k) * delta
        history.append((cost_plus + cost_minus) / 2)
        if (k + 1) % 25 == 0 or k == 0:
            print(f"  SPSA step {k + 1:4d}/{SPSA_ITERATIONS}: empirical risk {history[-1]:.4f}")
    return theta, history


def classify(theta, states, rng):
    p_plus = sample_p_plus(theta, states, TEST_SHOTS, rng)
    predicted = np.where(p_plus - (1 - p_plus) > BIAS, 1, -1)
    return p_plus, predicted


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
    S_train, S_test = feature_states(X_train), feature_states(X_test)

    print(f"Training the voting classifier: depth {DEPTH}, {n_parameters()} parameters, "
          f"{len(y_train)} training points")
    theta, _ = train(S_train, y_train, rng)

    rows = []
    accuracy = {}
    for split, X, S, y in (("train", X_train, S_train, y_train), ("test", X_test, S_test, y_test)):
        p_plus, predicted = classify(theta, S, rng)
        accuracy[split] = float(np.mean(predicted == y))
        for (x1, x2), label, p, pred in zip(X, y, p_plus, predicted):
            rows.append([split, f"{x1:.6f}", f"{x2:.6f}", int(label), f"{p:.5f}", f"{1 - p:.5f}",
                         int(pred), int(pred == label)])

    path = output_path("voting", ".csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "x1", "x2", "true_label", "p_plus", "p_minus", "predicted_label", "correct"])
        writer.writerows(rows)
    print(f"\nTrain accuracy: {accuracy['train']:.1%}   Test accuracy: {accuracy['test']:.1%}")
    print(f"Results written to {path}")


if __name__ == "__main__":
    main()

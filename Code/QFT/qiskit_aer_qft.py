#!/usr/bin/env python3
"""
qft_noise_sim.py

Simulate the Quantum Fourier Transform (QFT) on randomly generated data with
Qiskit Aer, once on an ideal (noiseless) simulator and once with a noise model,
then chart both results side by side against the exact (classical DFT) answer.

Requirements:
    pip install "qiskit>=2.1" "qiskit-aer>=0.17" numpy matplotlib

Usage:
    python qft_noise_sim.py                    # 4 qubits, random seed
    python qft_noise_sim.py --qubits 5 --seed 7 --p2 0.03
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

# Gate set we compile to; the noise model attaches errors to these gates.
BASIS_GATES = ["rz", "sx", "x", "cx"]


# ---------------------------------------------------------------------------
# 1. Random data
# ---------------------------------------------------------------------------
def generate_random_signal(n_qubits, rng, n_tones=2, noise_level=0.3):
    """
    Build a random complex signal of length N = 2**n_qubits: a few complex
    tones at random frequencies/amplitudes/phases plus Gaussian noise.
    Returns the normalized signal (a valid quantum state) and the frequencies.
    """
    N = 2 ** n_qubits
    t = np.arange(N)
    freqs = np.sort(rng.choice(np.arange(1, N), size=n_tones, replace=False))
    amps = rng.uniform(0.5, 1.0, size=n_tones)
    phases = rng.uniform(0, 2 * np.pi, size=n_tones)

    # Negative exponent so that each tone lands on basis state |f> after the QFT,
    # since Qiskit's QFT maps |j> -> (1/sqrt(N)) sum_k exp(+2*pi*i*j*k/N) |k>.
    signal = np.zeros(N, dtype=complex)
    for a, f, p in zip(amps, freqs, phases):
        signal += a * np.exp(-2j * np.pi * f * t / N + 1j * p)

    signal += noise_level * (rng.normal(size=N) + 1j * rng.normal(size=N))
    return signal / np.linalg.norm(signal), freqs


def exact_qft_probabilities(state):
    """Exact output distribution of the QFT, computed classically."""
    N = len(state)
    amplitudes = np.fft.ifft(state) * np.sqrt(N)  # matches Qiskit's QFT convention
    return np.abs(amplitudes) ** 2


# ---------------------------------------------------------------------------
# 2. Circuit and noise model
# ---------------------------------------------------------------------------
def build_qft_circuit(state):
    """Amplitude-encode the data, apply the QFT, and measure every qubit."""
    n = int(np.log2(len(state)))
    qc = QuantumCircuit(n, n, name="QFT_on_random_data")
    qc.prepare_state(state, range(n))
    qc.append(QFTGate(n), range(n))
    qc.measure(range(n), range(n))
    return qc


def build_noise_model(p1=0.002, p2=0.02, p_readout=0.02):
    """Depolarizing gate errors plus symmetric readout error."""
    noise_model = NoiseModel(basis_gates=BASIS_GATES)
    noise_model.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["sx", "x"])
    noise_model.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    readout = ReadoutError([[1 - p_readout, p_readout],
                            [p_readout, 1 - p_readout]])
    noise_model.add_all_qubit_readout_error(readout)
    return noise_model


# ---------------------------------------------------------------------------
# 3. Simulation helpers and metrics
# ---------------------------------------------------------------------------
def run_counts(simulator, circuit, shots, seed):
    result = simulator.run(circuit, shots=shots, seed_simulator=seed).result()
    return result.get_counts()


def counts_to_probs(counts, n_qubits):
    """Convert a Qiskit counts dict to a probability array indexed by integer."""
    probs = np.zeros(2 ** n_qubits)
    total = sum(counts.values())
    for bitstring, c in counts.items():
        probs[int(bitstring.replace(" ", ""), 2)] = c / total
    return probs


def hellinger_fidelity(p, q):
    return float(np.sum(np.sqrt(p * q)) ** 2)


def total_variation_distance(p, q):
    return float(0.5 * np.sum(np.abs(p - q)))


# ---------------------------------------------------------------------------
# 4. Plotting
# ---------------------------------------------------------------------------
def plot_side_by_side(ideal, noisy, theory, n_qubits, freqs, out_path):
    N = 2 ** n_qubits
    x = np.arange(N)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)

    panels = [
        (axes[0], ideal, "Ideal (noiseless) Aer simulation", "tab:blue"),
        (axes[1], noisy, "Noisy Aer simulation", "tab:red"),
    ]

    for ax, probs, title, color in panels:
        ax.bar(x, probs, color=color, alpha=0.75, label="Measured (sampled)")
        ax.plot(x, theory, linestyle="none", marker="_", markersize=16,
                markeredgewidth=2.5, color="black", label="Exact |QFT|²")
        for f in freqs:
            ax.axvline(f, color="gray", linestyle=":", linewidth=1)

        fid = hellinger_fidelity(probs, theory)
        tvd = total_variation_distance(probs, theory)
        ax.set_title(f"{title}\nHellinger fidelity = {fid:.4f}   TVD = {tvd:.4f}")
        ax.set_xlabel("Output basis state |k⟩ (frequency bin)")
        ax.grid(axis="y", alpha=0.3)

        if N <= 32:
            ax.set_xticks(x)
            ax.set_xticklabels([format(i, f"0{n_qubits}b") for i in x],
                               rotation=90, fontsize=8)

    axes[0].set_ylabel("Probability")
    axes[0].legend(loc="upper right")
    fig.suptitle(f"{n_qubits}-qubit QFT on random data "
                 f"(dotted lines = injected frequencies {list(freqs)})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved chart to {out_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="QFT simulation with and without noise.")
    ap.add_argument("--qubits", type=int, default=4, help="number of qubits")
    ap.add_argument("--shots", type=int, default=8192, help="shots per simulation")
    ap.add_argument("--seed", type=int, default=None, help="RNG seed (random if omitted)")
    ap.add_argument("--p1", type=float, default=0.002, help="1-qubit depolarizing prob.")
    ap.add_argument("--p2", type=float, default=0.02, help="2-qubit (CX) depolarizing prob.")
    ap.add_argument("--readout", type=float, default=0.02, help="readout flip prob.")
    ap.add_argument("--out", default="qft_ideal_vs_noisy.png", help="output image path")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.seed is None:
        args.seed = int(np.random.default_rng().integers(2**31))
    rng = np.random.default_rng(args.seed)
    print(f"Seed: {args.seed}")

    # 1. Random data
    state, freqs = generate_random_signal(args.qubits, rng)
    theory = exact_qft_probabilities(state)
    print(f"Injected frequencies: {list(freqs)}")

    # 2. Build and compile the circuit once, so both runs use the same gates
    qc = build_qft_circuit(state)
    tqc = transpile(qc, basis_gates=BASIS_GATES, optimization_level=1,
                    seed_transpiler=args.seed)
    ops = tqc.count_ops()
    print(f"Compiled circuit: depth={tqc.depth()}, CX gates={ops.get('cx', 0)}, "
          f"1q gates={ops.get('sx', 0) + ops.get('x', 0) + ops.get('rz', 0)}")

    # 3. Simulate without and with noise
    ideal_sim = AerSimulator()
    noisy_sim = AerSimulator(noise_model=build_noise_model(args.p1, args.p2, args.readout))

    ideal = counts_to_probs(run_counts(ideal_sim, tqc, args.shots, args.seed), args.qubits)
    noisy = counts_to_probs(run_counts(noisy_sim, tqc, args.shots, args.seed), args.qubits)

    print(f"Ideal  vs exact: fidelity={hellinger_fidelity(ideal, theory):.4f}")
    print(f"Noisy  vs exact: fidelity={hellinger_fidelity(noisy, theory):.4f}")

    # 4. Chart side by side
    plot_side_by_side(ideal, noisy, theory, args.qubits, freqs, args.out)


if __name__ == "__main__":
    main()
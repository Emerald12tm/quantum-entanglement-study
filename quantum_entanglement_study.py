"""
Does entanglement help a small hybrid quantum-classical neural network?

Compares four models on the same data (only the middle layer differs):
  1. classical       - a classical middle layer (20 params)
  1b. classical_small - a classical middle layer with 8 params, matching the circuits
  2. quantum        - a 4-qubit circuit WITH a ring of CNOTs (entangling)
  3. no_entangle    - the same circuit with the CNOTs removed

Each model is trained across several random seeds so results are not luck.
Results are printed and saved to results.csv.

Setup (once):
    pip install pennylane torch scikit-learn

Run:
    python quantum_entanglement_study.py
"""

import csv
import time

import numpy as np
import pennylane as qml
import torch
from torch import nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

# ---------------- Settings you will change while experimenting ----------------
N_QUBITS = 4
N_LAYERS = 2          # how many rotation (+ CNOT) blocks in the circuit
SEEDS = [0, 1, 2]     # use 10+ seeds for real results
EPOCHS = 30
LEARNING_RATE = 0.05
N_SAMPLES = 200       # data points per dataset
# -------------------------------------------------------------------------------

dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev, interface="torch")
def entangled_circuit(inputs, weights):
    """Angle-encode inputs, then rotations plus a ring of CNOTs."""
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
    qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))  # RX rotations + CNOT ring
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


@qml.qnode(dev, interface="torch")
def product_circuit(inputs, weights):
    """Same encoding and rotations, but NO CNOTs, so qubits never entangle."""
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
    for layer in range(N_LAYERS):
        for q in range(N_QUBITS):
            qml.RX(weights[layer, q], wires=q)
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


class ScaleTanh(nn.Module):
    """Per-feature scale and shift, then tanh: 2 x N_QUBITS = 8 parameters."""
    def __init__(self, n):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n))
        self.shift = nn.Parameter(torch.zeros(n))

    def forward(self, x):
        return torch.tanh(self.scale * x + self.shift)


def make_model(kind):
    """Same input and output layers for every model; only the middle changes."""
    if kind == "classical":
        # 20 trainable params in the middle (more than the circuits' 8)
        middle = nn.Sequential(nn.Linear(N_QUBITS, N_QUBITS), nn.Tanh())
    elif kind == "classical_small":
        # 8 trainable params in the middle -- same count as the circuits
        middle = ScaleTanh(N_QUBITS)
    else:
        circuit = entangled_circuit if kind == "quantum" else product_circuit
        weight_shapes = {"weights": (N_LAYERS, N_QUBITS)}
        middle = qml.qnn.TorchLayer(circuit, weight_shapes)
    return nn.Sequential(
        nn.Linear(2, N_QUBITS),   # 2 input features -> 4 values for the 4 qubits
        middle,
        nn.Linear(N_QUBITS, 1),   # 4 measurements -> 1 output score
    )


def get_data(name, seed):
    rng = np.random.default_rng(seed)
    if name == "xor":
        X = rng.uniform(-1, 1, size=(N_SAMPLES, 2))
        y = ((X[:, 0] > 0) != (X[:, 1] > 0)).astype(np.float32)
    elif name == "moons":
        X, y = make_moons(n_samples=N_SAMPLES, noise=0.2, random_state=seed)
    else:
        raise ValueError(name)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed
    )
    to_t = lambda a: torch.tensor(a, dtype=torch.float32)
    return to_t(X_train), to_t(X_test), to_t(y_train), to_t(y_test)


def train_and_test(kind, dataset, seed):
    torch.manual_seed(seed)
    X_train, X_test, y_train, y_test = get_data(dataset, seed)
    model = make_model(kind)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()

    start = time.time()
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = loss_fn(model(X_train).squeeze(), y_train)
        loss.backward()
        opt.step()
    seconds = time.time() - start

    with torch.no_grad():
        preds = (model(X_test).squeeze() > 0).float()
        accuracy = (preds == y_test).float().mean().item()
    n_params = sum(p.numel() for p in model.parameters())
    return accuracy, loss.item(), seconds, n_params


def main():
    rows = []
    for dataset in ["xor", "moons"]:
        for kind in ["classical", "classical_small", "quantum", "no_entangle"]:
            accs = []
            for seed in SEEDS:
                acc, loss, secs, n_params = train_and_test(kind, dataset, seed)
                accs.append(acc)
                rows.append([dataset, kind, seed, round(acc, 4), round(loss, 4),
                             round(secs, 2), n_params])
            print(f"{dataset:6s} {kind:15s} params={n_params:3d} "
                  f"accuracy mean={np.mean(accs):.3f} std={np.std(accs):.3f}")

    with open("results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "model", "seed", "test_accuracy",
                         "final_train_loss", "train_seconds", "n_params"])
        writer.writerows(rows)
    print("Saved results.csv")


if __name__ == "__main__":
    main()

# Does Entanglement Help a Small Hybrid Quantum Neural Network?

An independent research project by Shaurya Gupta.

## Question
Hybrid quantum-classical neural networks replace one layer of a regular
neural network with a small quantum circuit. Entanglement (created here by
CNOT gates) is often cited as the source of their power. This project tests
that claim with an ablation: the same circuit is trained with and without
its CNOT gates, alongside classical baselines with matched parameter counts.

## Models
| Model | Middle layer |
|---|---|
| classical | Linear(4,4) + tanh (20 params) |
| classical_small | per-feature scale and shift + tanh (8 params) |
| quantum | 4-qubit circuit with a CNOT ring (8 params) |
| no_entangle | the same circuit with CNOTs removed (8 params) |

All models share the same input and output layers and the same data splits.

## Status
Work in progress. Initial runs show the models are undertrained, so the
current results are not yet meaningful. See LAB_NOTEBOOK.md for progress.

## How to run
    pip install -r requirements.txt
    python quantum_entanglement_study.py

Tested with Python 3.15. Runs on a laptop CPU using PennyLane's simulator;
no quantum hardware needed.

## Related work
Bowles, Ahmed & Schuld (2024), "Better than classical? The subtle art of
benchmarking quantum machine learning models," arXiv:2403.07059.

# Lab Notebook

## 2026-12-02
Changed: first successful run (default settings: 30 epochs, 3 seeds)
Result: XOR: classical 66%, classical_small 81%, quantum 77%, no_entangle 89%
        Moons: all four 84–85%
Meaning: Not trustworthy. Largest model scored worst on XOR = undertrained.
         Quantum std of 11% on 3 seeds = too noisy to compare.
Next: understand every line of the script; then increase training and seeds.

# Ad Hoc Teamwork – Predator-Prey Simulation

This project reimplements the analysis framework for Ad Hoc Teamwork proposed in the AAMAS 2011 paper by Barrett et al., using a grid-based predator-prey environment.
It includes several predator policies, such as Greedy, Teammate-Aware, Probabilistic Destinations, and an MCTS-based Ad Hoc Agent.

## Requirements

- Python 3.10+
- No external libraries are needed (uses only Python standard library)

## How to Run

To launch the system, you can run either of this commands in your terminal:

python main.py

This opens an interactive menu with options:
1. Standard experiment (100 games with Greedy policy)
2. Single game with visualization
3. Parameter sweep (multiple configurations)
4. Custom configuration
5. Policy comparison (multiple predator policies)
6. Run individual policies separately
7. Framework experiments (as per project proposal)

python test_adhoc.py

This opens an interactive menu with options:
1. Single game with visualization
2. Performance test (50 games)
3. Compare against baseline
4. Quick demo

Pedro Abreu (ist1112243) and Gonçalo Duarte (ist192467)
Instituto Superior Técnico – AASMA Course Project

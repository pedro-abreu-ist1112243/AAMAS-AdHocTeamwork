"""
Main execution script for the predator-prey simulation experiments.
This script demonstrates the Ad Hoc Teamwork evaluation framework.
"""

import random
from simulation import (run_experiments, print_experiment_results, run_parameter_sweep,
                       run_single_game, run_policy_comparison, run_framework_experiments)
from agents import AgentPolicy


def main():
    """Main function to run the experiments"""

    # Set seed for reproducibility (optional - comment out for random results)
    # random.seed(42)

    print("Ad Hoc Teamwork - Predator-Prey Simulation")
    print("=" * 50)

    # Configuration
    DEFAULT_CONFIG = {
        'num_games': 100,
        'rows': 5,
        'cols': 5,
        'n_preds': 4,
        'n_preys': 1,
        'max_steps': 1000,
        'prey_policy': AgentPolicy.RANDOM
    }

    print("Choose experiment type:")
    print("1. Standard experiment (100 games with Greedy policy)")
    print("2. Single game with visualization")
    print("3. Parameter sweep (multiple configurations)")
    print("4. Custom configuration")
    print("5. Policy comparison (multiple predator policies)")
    print("6. Run individual policies separately")
    print("7. Framework experiments (as per project proposal)")

    choice = input("\nEnter your choice (1-7): ").strip()

    if choice == "1":
        # Standard experiment with Greedy policy
        print(f"\nRunning standard experiment with Greedy predators...")
        results = run_experiments(**DEFAULT_CONFIG, predator_policy=AgentPolicy.GREEDY)
        print_experiment_results(results)

    elif choice == "2":
        # Single game with visualization
        print(f"\nChoose predator policy for single game:")
        print("1. Greedy")
        print("2. Greedy Probabilistic")
        print("3. Probabilistic Destinations")
        print("4. Teammate Aware")
        print("5. Random")
        policy_choice = input("Enter choice (1-5): ").strip()

        policy_map = {
            "1": AgentPolicy.GREEDY,
            "2": AgentPolicy.GREEDY_PROBABILISTIC,
            "3": AgentPolicy.PROBABILISTIC_DESTINATIONS,
            "4": AgentPolicy.TEAMMATE_AWARE,
            "5": AgentPolicy.RANDOM
        }

        predator_policy = policy_map.get(policy_choice, AgentPolicy.GREEDY)

        print(f"\nRunning single game with {predator_policy.value} predators...")
        steps = run_single_game(
            rows=DEFAULT_CONFIG['rows'],
            cols=DEFAULT_CONFIG['cols'],
            n_preds=DEFAULT_CONFIG['n_preds'],
            n_preys=DEFAULT_CONFIG['n_preys'],
            max_steps=DEFAULT_CONFIG['max_steps'],
            verbose=True,
            predator_policy=predator_policy,
            prey_policy=DEFAULT_CONFIG['prey_policy']
        )

        if steps != -1:
            print(f"\nGame completed! Prey captured in {steps} steps.")
        else:
            print(f"\nGame ended without capture after {DEFAULT_CONFIG['max_steps']} steps.")

    elif choice == "3":
        # Parameter sweep
        print(f"\nChoose predator policy for parameter sweep:")
        print("1. Greedy")
        print("2. Greedy Probabilistic")
        print("3. Probabilistic Destinations")
        print("4. Teammate Aware")
        policy_choice = input("Enter choice (1-4): ").strip()

        policy_map = {
            "1": AgentPolicy.GREEDY,
            "2": AgentPolicy.GREEDY_PROBABILISTIC,
            "3": AgentPolicy.PROBABILISTIC_DESTINATIONS,
            "4": AgentPolicy.TEAMMATE_AWARE
        }

        predator_policy = policy_map.get(policy_choice, AgentPolicy.GREEDY)

        print(f"\nRunning parameter sweep with {predator_policy.value} predators...")
        grid_sizes = [(5, 5), (7, 7), (10, 10)]
        predator_counts = [3, 4, 5, 6]
        run_parameter_sweep(grid_sizes, predator_counts, num_games_per_config=30,
                          predator_policy=predator_policy,
                          prey_policy=DEFAULT_CONFIG['prey_policy'])

    elif choice == "4":
        # Custom configuration
        print(f"\nCustom configuration:")
        try:
            num_games = int(input("Number of games to run: "))
            rows = int(input("Grid rows: "))
            cols = int(input("Grid columns: "))
            n_preds = int(input("Number of predators: "))
            n_preys = int(input("Number of prey: "))
            max_steps = int(input("Maximum steps per game: "))

            print("Choose predator policy:")
            print("1. Greedy")
            print("2. Greedy Probabilistic")
            print("3. Probabilistic Destinations")
            print("4. Teammate Aware")
            print("5. Random")
            policy_choice = input("Enter choice (1-5): ").strip()

            policy_map = {
                "1": AgentPolicy.GREEDY,
                "2": AgentPolicy.GREEDY_PROBABILISTIC,
                "3": AgentPolicy.PROBABILISTIC_DESTINATIONS,
                "4": AgentPolicy.TEAMMATE_AWARE,
                "5": AgentPolicy.RANDOM
            }

            predator_policy = policy_map.get(policy_choice, AgentPolicy.GREEDY)

            print(f"\nRunning {num_games} games with {predator_policy.value} predators...")
            results = run_experiments(
                num_games=num_games,
                rows=rows,
                cols=cols,
                n_preds=n_preds,
                n_preys=n_preys,
                max_steps=max_steps,
                predator_policy=predator_policy,
                prey_policy=DEFAULT_CONFIG['prey_policy']
            )
            print_experiment_results(results)

        except ValueError:
            print("Invalid input. Please enter integer values.")
            return

    elif choice == "5":
        # Policy comparison
        print(f"\nRunning policy comparison experiment...")
        run_policy_comparison(**DEFAULT_CONFIG)

    elif choice == "6":
        # Run individual policies separately
        policies = [
            ("Greedy", AgentPolicy.GREEDY),
            ("Greedy Probabilistic", AgentPolicy.GREEDY_PROBABILISTIC),
            ("Probabilistic Destinations", AgentPolicy.PROBABILISTIC_DESTINATIONS),
            ("Teammate Aware", AgentPolicy.TEAMMATE_AWARE)
        ]

        for policy_name, policy in policies:
            print(f"\nRunning 100 games with {policy_name} predators...")
            results = run_experiments(**DEFAULT_CONFIG, predator_policy=policy)
            print_experiment_results(results)

    elif choice == "7":
        # Framework experiments
        print(f"\nRunning framework experiments...")
        run_framework_experiments(num_games=DEFAULT_CONFIG['num_games'])

    else:
        print("Invalid choice. Running standard experiment with Greedy predators...")
        results = run_experiments(**DEFAULT_CONFIG, predator_policy=AgentPolicy.GREEDY)
        print_experiment_results(results)


def run_quick_demo():
    """Run a quick demonstration of the system"""
    print("Quick Demo - Running 10 games with each policy...")

    config = {
        'num_games': 10,
        'rows': 5,
        'cols': 5,
        'n_preds': 4,
        'n_preys': 1,
        'max_steps': 100,
        'show_progress': True,
        'show_sample_games': True,
        'prey_policy': AgentPolicy.RANDOM
    }

    policies = [
        ("Greedy", AgentPolicy.GREEDY),
        ("Greedy Probabilistic", AgentPolicy.GREEDY_PROBABILISTIC),
        ("Probabilistic Destinations", AgentPolicy.PROBABILISTIC_DESTINATIONS)
    ]

    for policy_name, policy in policies:
        print(f"\n--- {policy_name} Policy Demo ---")
        results = run_experiments(predator_policy=policy, **config)
        print_experiment_results(results)


if __name__ == "__main__":
    # Uncomment the line below to run a quick demo instead of the interactive menu
    # run_quick_demo()

    # Uncomment the line below to run the framework experiments directly
    # run_framework_experiments()

    # Run the main interactive program
    main()

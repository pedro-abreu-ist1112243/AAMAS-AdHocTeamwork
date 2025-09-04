"""
Test script for AdHoc agent using existing simulation infrastructure.
This shows how to use the AdHoc agent with the current simulation.py module.
"""

import random
from agents import Agent, AgentPolicy
from adhoc_agent import AdHocAgent
from simulation import generate_random_positions
from environment import Env


def run_single_game_with_adhoc_agent(rows: int = 5, cols: int = 5, n_preds: int = 4, n_preys: int = 1,
                                    teammate_policy: AgentPolicy = AgentPolicy.GREEDY,
                                    adhoc_agent_index: int = 0, max_steps: int = 200,
                                    verbose: bool = False) -> int:
    """
    Run a single game with one AdHoc agent using existing simulation structure.

    Args:
        rows, cols: Grid dimensions
        n_preds: Number of predators
        n_preys: Number of prey
        teammate_policy: Policy that teammates follow
        adhoc_agent_index: Which predator is the AdHoc agent (0 to n_preds-1)
        max_steps: Maximum steps before giving up
        verbose: Whether to print game state

    Returns:
        Number of steps to capture prey, or -1 if not captured
    """
    # Generate random starting positions
    locations = generate_random_positions(n_preds + n_preys, rows, cols)

    # Create predator agents
    preds = []
    for i in range(n_preds):
        if i == adhoc_agent_index:
            # Create AdHoc agent at this position
            adhoc_agent = AdHocAgent(
                board_size=(rows, cols),
                teammate_policy=teammate_policy,
                agent_index=i,
                mcts_iterations=200  # Reduced for faster execution
            )
            adhoc_agent.position = locations[i]
            preds.append(adhoc_agent)
        else:
            # Create regular teammate agent
            teammate = Agent(board_size=(rows, cols),
                           policy=teammate_policy,
                           position=locations[i])
            preds.append(teammate)

    # Create prey agents
    preys = [Agent(board_size=(rows, cols),
                   policy=AgentPolicy.RANDOM,
                   position=locations[i])
             for i in range(n_preds, n_preds + n_preys)]

    # Get initial positions
    pred_locs = [agent.position for agent in preds]
    prey_locs = [agent.position for agent in preys]

    # Create environment
    env = Env(tuple(pred_locs), tuple(prey_locs), tuple(preds), tuple(preys), (rows, cols))

    if verbose:
        print(f"Starting game with AdHoc agent at position {adhoc_agent_index}")
        print(f"Teammates using {teammate_policy.value} policy")
        print("AdHoc agent uses MCTS planning")
        print(env)

    steps = 0
    while steps < max_steps:
        # Use the existing predator_prey_step method - it will call choose_action on each agent
        # The AdHoc agent will use MCTS, teammates will use their specified policy
        prey_captured = env.predator_prey_step()
        steps += 1

        #if verbose:
        #print(f"Step {steps}")
        #print(env)

        if prey_captured:
            if verbose:
                print(f"Prey captured in {steps} steps!")
            return steps

    return -1  # Not captured within max_steps


def run_adhoc_experiments(num_games: int = 100, teammate_policy: AgentPolicy = AgentPolicy.GREEDY,
                         adhoc_agent_index: int = 0) -> dict:
    """
    Run multiple games with AdHoc agent and collect statistics.

    Args:
        num_games: Number of games to run
        teammate_policy: Policy that teammates follow
        adhoc_agent_index: Position of the AdHoc agent

    Returns:
        Dictionary with results
    """
    capture_times = []
    successful_captures = 0

    print(f"Running {num_games} games with AdHoc agent and {teammate_policy.value} teammates...")
    print(f"AdHoc agent at position: {adhoc_agent_index}")

    for game_num in range(num_games):
        print(f"Completed {game_num + 1}/{num_games} games...")

        steps = run_single_game_with_adhoc_agent(
            teammate_policy=teammate_policy,
            adhoc_agent_index=adhoc_agent_index,
            verbose=False
        )

        if steps != -1:
            capture_times.append(steps)
            successful_captures += 1

    # Calculate results
    results = {
        'total_games': num_games,
        'successful_captures': successful_captures,
        'success_rate': successful_captures / num_games * 100,
        'capture_times': capture_times,
        'avg_steps': sum(capture_times) / len(capture_times) if capture_times else 0,
        'min_steps': min(capture_times) if capture_times else 0,
        'max_steps': max(capture_times) if capture_times else 0,
        'teammate_policy': teammate_policy.value,
        'agent_type': 'AdHoc_MCTS'
    }

    return results


def compare_adhoc_vs_baseline(num_games: int = 50):
    """
    Compare AdHoc agent vs baseline (all agents using same policy).
    """
    print("COMPARISON: AdHoc Agent vs Baseline")
    print("=" * 50)

    policies_to_test = [
        AgentPolicy.GREEDY,
        AgentPolicy.GREEDY_PROBABILISTIC,
        AgentPolicy.PROBABILISTIC_DESTINATIONS,
        AgentPolicy.TEAMMATE_AWARE
    ]

    for policy in policies_to_test:
        print(f"\n{'-' * 20} {policy.value.upper()} POLICY {'-' * 20}")

        # Test AdHoc agent
        print(f"Testing AdHoc agent with {policy.value} teammates...")
        adhoc_results = run_adhoc_experiments(
            num_games=num_games,
            teammate_policy=policy,
            adhoc_agent_index=0
        )

        # Test baseline (all agents same policy) - using existing simulation
        print(f"Testing baseline (all {policy.value} agents)...")
        from simulation import run_experiments
        baseline_results = run_experiments(
            num_games=num_games,
            predator_policy=policy,
            show_progress=False,
            show_sample_games=False
        )

        # Print comparison
        print(f"\nResults for {policy.value} policy:")
        print(f"  AdHoc Agent:")
        print(f"    Success Rate: {adhoc_results['success_rate']:.1f}%")
        if adhoc_results['successful_captures'] > 0:
            print(f"    Avg Steps: {adhoc_results['avg_steps']:.1f}")

        print(f"  Baseline ({policy.value}):")
        print(f"    Success Rate: {baseline_results['success_rate']:.1f}%")
        if baseline_results['successful_captures'] > 0:
            print(f"    Avg Steps: {baseline_results['avg_steps']:.1f}")

        # Calculate improvement
        success_improvement = adhoc_results['success_rate'] - baseline_results['success_rate']
        print(f"  Improvement: {success_improvement:+.1f}% success rate")


def main():
    """Main function for testing AdHoc agent"""
    print("Ad Hoc Teamwork - MCTS Agent Testing")
    print("=" * 50)

    print("Choose test:")
    print("1. Single game with visualization")
    print("2. Performance test (50 games)")
    print("3. Compare against baseline")
    print("4. Quick demo")

    choice = input("\nEnter choice (1-4): ").strip()

    if choice == "1":
        # Single game with visualization
        print("\nChoose teammate policy:")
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

        policy = policy_map.get(policy_choice, AgentPolicy.GREEDY)

        print(f"\nRunning game with AdHoc agent and {policy.value} teammates...")
        steps = run_single_game_with_adhoc_agent(
            teammate_policy=policy,
            verbose=True
        )

        if steps != -1:
            print(f"\nPrey captured in {steps} steps!")
        else:
            print("\nPrey not captured within time limit.")

    elif choice == "2":
        # Performance test
        print("\nChoose teammate policy:")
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

        policy = policy_map.get(policy_choice, AgentPolicy.GREEDY)

        results = run_adhoc_experiments(num_games=100, teammate_policy=policy)

        print(f"\nResults:")
        print(f"Success Rate: {results['success_rate']:.1f}%")
        print(f"Successful Captures: {results['successful_captures']}/{results['total_games']}")
        if results['successful_captures'] > 0:
            print(f"Average Steps: {results['avg_steps']:.1f}")
            print(f"Min Steps: {results['min_steps']}")
            print(f"Max Steps: {results['max_steps']}")

    elif choice == "3":
        # Compare against baseline
        compare_adhoc_vs_baseline(num_games=30)

    elif choice == "4":
        # Quick demo
        print("\nQuick demo - testing AdHoc agent with different teammate policies...")

        for policy in [AgentPolicy.GREEDY, AgentPolicy.GREEDY_PROBABILISTIC]:
            print(f"\n--- Testing with {policy.value} teammates ---")
            results = run_adhoc_experiments(num_games=10, teammate_policy=policy)
            print(f"Success Rate: {results['success_rate']:.1f}%")
            if results['successful_captures'] > 0:
                print(f"Average Steps: {results['avg_steps']:.1f}")

    else:
        print("Invalid choice. Running quick demo...")
        main()


if __name__ == "__main__":
    main()

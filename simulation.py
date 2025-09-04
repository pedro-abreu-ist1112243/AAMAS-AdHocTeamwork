"""
Simulation module for running predator-prey experiments.
Contains functions for running single games and collecting statistics.
"""

import random
from typing import List, Tuple, Optional

from environment import Env
from agents import Agent, AgentPolicy

# Type aliases
Pair = Tuple[int, int]


def generate_random_positions(n: int, rows: int, cols: int) -> List[Pair]:
    """Generate n unique random positions on the grid"""
    generated_pairs = set()
    pairs_list = []

    while len(generated_pairs) < n:
        new_pair = (random.randrange(rows), random.randrange(cols))
        if new_pair not in generated_pairs:
            generated_pairs.add(new_pair)
            pairs_list.append(new_pair)

    return pairs_list


def run_single_game(rows: int, cols: int, n_preds: int, n_preys: int,
                   max_steps: int = 1000, verbose: bool = False,
                   predator_policy: AgentPolicy = AgentPolicy.GREEDY,
                   prey_policy: AgentPolicy = AgentPolicy.RANDOM) -> int:
    """
    Run a single game and return the number of steps taken to capture the prey.

    Args:
        rows, cols: Grid dimensions
        n_preds: Number of predators
        n_preys: Number of prey
        max_steps: Maximum steps before giving up
        verbose: Whether to print game state
        predator_policy: Policy for predators to use
        prey_policy: Policy for prey to use

    Returns:
        Number of steps to capture prey, or -1 if not captured within max_steps
    """
    locations = generate_random_positions(n_preds + n_preys, rows, cols)

    # Create predator agents with their initial positions and policy
    preds = [Agent(board_size=(rows, cols),
                   policy=predator_policy,
                   position=locations[i]) for i in range(n_preds)]

    # Create prey agents with their initial positions and policy
    preys = [Agent(board_size=(rows, cols),
                   policy=prey_policy,
                   position=locations[i])
             for i in range(n_preds, n_preds + n_preys)]

    pred_locs = [i.position for i in preds]
    prey_locs = [x.position for x in preys]

    env = Env(tuple(pred_locs), tuple(prey_locs), tuple(preds), tuple(preys), (rows, cols))

    if verbose:
        print(f"Starting game with predators using {predator_policy.value} policy and prey using {prey_policy.value} policy:")
        print(env)

    steps = 0
    while steps < max_steps:
        prey_captured = env.predator_prey_step()
        steps += 1

        if verbose:
            print(f"Step {steps}")
            print(env)

        if prey_captured:
            if verbose:
                print(f"Prey captured in {steps} steps!")
                print("Final state:")
                print(env)
            return steps

    # Prey not captured within max_steps
    return -1


def run_experiments(num_games: int = 100, rows: int = 5, cols: int = 5,
                   n_preds: int = 4, n_preys: int = 1, max_steps: int = 1000,
                   show_progress: bool = True, show_sample_games: bool = True,
                   predator_policy: AgentPolicy = AgentPolicy.GREEDY,
                   prey_policy: AgentPolicy = AgentPolicy.RANDOM) -> dict:
    """
    Run multiple games and collect statistics.

    Args:
        num_games: Number of games to run
        rows, cols: Grid dimensions
        n_preds: Number of predators
        n_preys: Number of prey
        max_steps: Maximum steps per game
        show_progress: Whether to show progress updates
        show_sample_games: Whether to show details of first few successful games
        predator_policy: Policy for predators to use
        prey_policy: Policy for prey to use

    Returns:
        Dictionary containing experiment results
    """
    capture_times = []
    successful_captures = 0

    if show_progress:
        print(f"Running {num_games} games with {predator_policy.value} predators and {prey_policy.value} prey...")
        print(f"Grid size: {rows}x{cols}, Predators: {n_preds}, Prey: {n_preys}")
        print(f"Max steps per game: {max_steps}")
        print("-" * 50)

    for game_num in range(num_games):
        if show_progress and (game_num + 1) % 10 == 0:
            print(f"Completed {game_num + 1}/{num_games} games...")

        steps = run_single_game(rows, cols, n_preds, n_preys,
                               max_steps=max_steps, verbose=False,
                               predator_policy=predator_policy,
                               prey_policy=prey_policy)

        if steps != -1:  # Prey was captured
            capture_times.append(steps)
            successful_captures += 1
            if show_sample_games and successful_captures <= 5:  # Show details for first 5 captures
                print(f"Game {game_num + 1}: Prey captured in {steps} steps")

    # Prepare results dictionary
    results = {
        'total_games': num_games,
        'successful_captures': successful_captures,
        'failed_captures': num_games - successful_captures,
        'success_rate': successful_captures / num_games * 100,
        'capture_times': capture_times,
        'avg_steps': sum(capture_times) / len(capture_times) if capture_times else 0,
        'min_steps': min(capture_times) if capture_times else 0,
        'max_steps': max(capture_times) if capture_times else 0,
        'grid_size': (rows, cols),
        'n_predators': n_preds,
        'n_prey': n_preys,
        'max_steps_per_game': max_steps,
        'predator_policy': predator_policy.value,
        'prey_policy': prey_policy.value
    }

    return results


def print_experiment_results(results: dict) -> None:
    """Print formatted experiment results"""
    print("\n" + "=" * 50)
    print("EXPERIMENT RESULTS")
    print("=" * 50)

    print(f"Configuration:")
    print(f"  Grid size: {results['grid_size'][0]}x{results['grid_size'][1]}")
    print(f"  Predators: {results['n_predators']} ({results['predator_policy']} policy)")
    print(f"  Prey: {results['n_prey']} ({results['prey_policy']} policy)")
    print(f"  Max steps per game: {results['max_steps_per_game']}")
    print(f"  Total games: {results['total_games']}")

    print(f"\nResults:")
    if results['successful_captures'] > 0:
        print(f"  Successful captures: {results['successful_captures']}/{results['total_games']} "
              f"({results['success_rate']:.1f}%)")
        print(f"  Average steps to capture: {results['avg_steps']:.2f}")
        print(f"  Minimum steps to capture: {results['min_steps']}")
        print(f"  Maximum steps to capture: {results['max_steps']}")

        # Calculate distribution
        capture_times = results['capture_times']
        step_ranges = [
            (1, 10, "1-10 steps"),
            (11, 20, "11-20 steps"),
            (21, 50, "21-50 steps"),
            (51, 100, "51-100 steps"),
            (101, float('inf'), "100+ steps")
        ]

        print(f"\n  Distribution of capture times:")
        for min_range, max_range, label in step_ranges:
            count = sum(1 for steps in capture_times if min_range <= steps <= max_range)
            percentage = count / results['successful_captures'] * 100
            print(f"    {label}: {count} games ({percentage:.1f}%)")
    else:
        print("  No successful captures in any of the games!")

    if results['failed_captures'] > 0:
        failure_rate = results['failed_captures'] / results['total_games'] * 100
        print(f"  Failed captures: {results['failed_captures']}/{results['total_games']} "
              f"({failure_rate:.1f}%)")


def run_parameter_sweep(grid_sizes: List[Tuple[int, int]],
                       predator_counts: List[int],
                       num_games_per_config: int = 50,
                       predator_policy: AgentPolicy = AgentPolicy.GREEDY,
                       prey_policy: AgentPolicy = AgentPolicy.RANDOM) -> None:
    """
    Run experiments across different parameter configurations.

    Args:
        grid_sizes: List of (rows, cols) tuples to test
        predator_counts: List of predator counts to test
        num_games_per_config: Number of games to run per configuration
        predator_policy: Policy for predators to use
        prey_policy: Policy for prey to use
    """
    print(f"Running parameter sweep with {predator_policy.value} predators and {prey_policy.value} prey...")
    print("=" * 60)

    all_results = []

    for grid_size in grid_sizes:
        for n_preds in predator_counts:
            rows, cols = grid_size
            print(f"\nTesting: {rows}x{cols} grid, {n_preds} predators")

            results = run_experiments(
                num_games=num_games_per_config,
                rows=rows,
                cols=cols,
                n_preds=n_preds,
                n_preys=1,
                show_progress=False,
                show_sample_games=False,
                predator_policy=predator_policy,
                prey_policy=prey_policy
            )

            all_results.append(results)

            # Print summary for this configuration
            print(f"  Success rate: {results['success_rate']:.1f}% "
                  f"({results['successful_captures']}/{results['total_games']})")
            if results['successful_captures'] > 0:
                print(f"  Average capture time: {results['avg_steps']:.1f} steps")

    # Print overall summary
    print("\n" + "=" * 60)
    print(f"PARAMETER SWEEP SUMMARY ({predator_policy.value.upper()} PREDATORS, {prey_policy.value.upper()} PREY)")
    print("=" * 60)

    for results in all_results:
        grid_str = f"{results['grid_size'][0]}x{results['grid_size'][1]}"
        pred_str = f"{results['n_predators']} preds"
        success_str = f"{results['success_rate']:.1f}%"

        if results['successful_captures'] > 0:
            avg_str = f"avg: {results['avg_steps']:.1f} steps"
        else:
            avg_str = "avg: N/A"

        print(f"  {grid_str:>6} | {pred_str:>8} | success: {success_str:>6} | {avg_str}")


def run_policy_comparison(num_games: int = 100, rows: int = 5, cols: int = 5,
                         n_preds: int = 4, n_preys: int = 1, max_steps: int = 1000,
                         prey_policy: AgentPolicy = AgentPolicy.RANDOM) -> None:
    """
    Run experiments comparing different predator policies.

    Args:
        num_games: Number of games to run for each policy
        rows, cols: Grid dimensions
        n_preds: Number of predators
        n_preys: Number of prey
        max_steps: Maximum steps per game
        prey_policy: Policy for prey to use
    """
    print("POLICY COMPARISON EXPERIMENT")
    print("=" * 60)
    print(f"Running {num_games} games for each predator policy...")
    print(f"Prey using {prey_policy.value} policy")

    # List of predator policies to compare
    predator_policies = [
        AgentPolicy.GREEDY,
        AgentPolicy.GREEDY_PROBABILISTIC,
        AgentPolicy.PROBABILISTIC_DESTINATIONS
    ]

    results_dict = {}

    for policy in predator_policies:
        print(f"\n" + "=" * 30)
        print(f"{policy.value.upper()} PREDATOR POLICY")
        print("=" * 30)

        results = run_experiments(
            num_games=num_games,
            rows=rows,
            cols=cols,
            n_preds=n_preds,
            n_preys=n_preys,
            max_steps=max_steps,
            predator_policy=policy,
            prey_policy=prey_policy,
            show_progress=True,
            show_sample_games=False
        )

        results_dict[policy.value] = results

    # Print comparison summary
    print("\n" + "=" * 60)
    print("POLICY COMPARISON SUMMARY")
    print("=" * 60)

    print(f"{'Policy':<25} {'Success Rate':<12} {'Avg Steps':<10} {'Min Steps':<10} {'Max Steps':<10}")
    print("-" * 70)

    for policy_name, results in results_dict.items():
        success_rate = f"{results['success_rate']:.1f}%"
        avg_steps = f"{results['avg_steps']:.1f}" if results['successful_captures'] > 0 else "N/A"
        min_steps = f"{results['min_steps']}" if results['successful_captures'] > 0 else "N/A"
        max_steps = f"{results['max_steps']}" if results['successful_captures'] > 0 else "N/A"

        print(f"{policy_name:<25} {success_rate:<12} {avg_steps:<10} {min_steps:<10} {max_steps:<10}")

    # Print detailed results for each policy
    for policy_name, results in results_dict.items():
        print(f"\n{'-' * 20} {policy_name.upper()} DETAILED RESULTS {'-' * 20}")
        print_experiment_results(results)


def run_framework_experiments(num_games: int = 100) -> None:
    """
    Run the main framework experiments as specified in the project proposal.

    Args:
        num_games: Number of games to run per policy
    """
    print("Ad Hoc Teamwork Framework Experiments")
    print("=" * 60)
    print("Running experiments as specified in the project proposal...")

    # Configuration matching the project requirements
    config = {
        'num_games': num_games,
        'rows': 5,
        'cols': 5,
        'n_preds': 4,
        'n_preys': 1,
        'max_steps': 1000,
        'prey_policy': AgentPolicy.RANDOM
    }

    print(f"\nConfiguration: {config['rows']}x{config['cols']} grid, {config['n_preds']} predators, {config['n_preys']} prey")
    print(f"Games per strategy: {config['num_games']}")
    print(f"Max steps per game: {config['max_steps']}")
    print(f"Prey policy: {config['prey_policy'].value}")

    # Test different predator policies
    predator_policies = [
        AgentPolicy.GREEDY,
        AgentPolicy.GREEDY_PROBABILISTIC,
        AgentPolicy.PROBABILISTIC_DESTINATIONS
    ]

    all_results = []

    for policy in predator_policies:
        print(f"\n{policy.value.upper().replace('_', ' ')} PREDATOR STRATEGY")
        print("-" * 50)

        results = run_experiments(
            predator_policy=policy,
            show_progress=True,
            show_sample_games=False,
            **config
        )

        all_results.append((policy.value, results))
        print_experiment_results(results)

    # Summary comparison
    print("\n" + "=" * 60)
    print("FRAMEWORK EXPERIMENT SUMMARY")
    print("=" * 60)

    print(f"{'Strategy':<25} {'Success Rate':<12} {'Avg Steps':<12} {'Efficiency':<12}")
    print("-" * 63)

    for strategy_name, results in all_results:
        success_rate = f"{results['success_rate']:.1f}%"
        avg_steps = f"{results['avg_steps']:.2f}" if results['successful_captures'] > 0 else "N/A"

        # Calculate efficiency (success rate / average steps - higher is better)
        if results['successful_captures'] > 0:
            efficiency = f"{results['success_rate'] / results['avg_steps']:.3f}"
        else:
            efficiency = "N/A"

        print(f"{strategy_name.replace('_', ' '):<25} {success_rate:<12} {avg_steps:<12} {efficiency:<12}")

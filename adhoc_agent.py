"""
MCTS-based Ad Hoc Agent implementation for pursuit domain.
Uses state caching for performance optimization.
"""

import random
import math
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass, field

from agents import Agent, AgentPolicy
from environment import get_new_position, is_adjacent, ACTIONS
from state_cache import (
    StateCache, hash_state, hash_pursuit_state,
    create_state_cache, MCTSStats
)


@dataclass
class MCTSNode:
    """Node in the Monte Carlo Tree Search tree with state hashing"""
    state: Tuple  # (pred_locs, prey_locs)
    state_hash: int  # Precomputed hash for fast lookup
    action: int = -1  # Action that led to this state
    parent: Optional['MCTSNode'] = None
    children: List['MCTSNode'] = field(default_factory=list)
    children_by_action: Dict[int, 'MCTSNode'] = field(default_factory=dict)
    visits: int = 0
    value: float = 0.0
    untried_actions: List[int] = field(default_factory=list)

    def __post_init__(self):
        if not self.untried_actions:
            self.untried_actions = list(ACTIONS)

    def initialize_valid_actions(self, agent_pos: Tuple[int, int], pred_locs: List[Tuple[int, int]],
                                prey_locs: List[Tuple[int, int]], board_size: Tuple[int, int]) -> None:
        """Initialize untried_actions with only valid (non-colliding) actions"""
        temp_agent = Agent(board_size, AgentPolicy.GREEDY, position=agent_pos)
        valid_actions = temp_agent.filterInvalidActions(prey_locs, pred_locs)
        self.untried_actions = list(valid_actions)

    def get_child_by_action(self, action: int) -> Optional['MCTSNode']:
        """Get child node for specific action"""
        return self.children_by_action.get(action)

    def add_child(self, child: 'MCTSNode') -> None:
        """Add child node and update lookup dictionary"""
        self.children.append(child)
        self.children_by_action[child.action] = child

    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0

    def is_terminal(self, board_size: Tuple[int, int]) -> bool:
        """Check if this state represents a captured prey"""
        pred_locs, prey_locs = self.state
        if not prey_locs:
            return True

        # Check if prey is captured (all adjacent positions occupied by predators)
        prey_pos = prey_locs[0]
        x, y = prey_pos
        rows, cols = board_size

        adjacent_positions = [
            ((x - 1) % rows, y),
            ((x + 1) % rows, y),
            (x, (y - 1) % cols),
            (x, (y + 1) % cols)
        ]

        pred_positions_set = set(pred_locs)
        return all(adj_pos in pred_positions_set for adj_pos in adjacent_positions)

    def ucb1_value(self, exploration_param: float = 1.414) -> float:
        """Calculate UCB1 value for node selection"""
        if self.visits == 0:
            return float('inf')

        if self.parent is None or self.parent.visits == 0:
            return float('inf')

        exploitation = self.value / self.visits
        exploration = exploration_param * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploitation + exploration


class AdHocAgent(Agent):
    """
    MCTS-based Ad Hoc Agent that uses state caching for performance optimization.
    """

    def __init__(self, board_size: Tuple[int, int], teammate_policy: AgentPolicy,
                 agent_index: int = 0, mcts_iterations: int = 1000,
                 exploration_param: float = 1.414, max_depth: int = 50,
                 cache: Optional[StateCache] = None):
        """
        Initialize the MCTS Ad Hoc Agent.

        Args:
            board_size: Size of the game board (rows, cols)
            teammate_policy: Policy that all teammates follow
            agent_index: Index of this agent in the predator list (0-3)
            mcts_iterations: Number of MCTS iterations per action selection
            exploration_param: UCB1 exploration parameter
            max_depth: Maximum depth for rollouts
            cache: Optional StateCache instance (creates default if None)
        """
        super().__init__(board_size, AgentPolicy.GREEDY)
        self.teammate_policy = teammate_policy
        self.agent_index = agent_index
        self.mcts_iterations = mcts_iterations
        self.exploration_param = exploration_param
        self.max_depth = max_depth

        # Use provided cache or create default
        self.cache = cache if cache is not None else create_state_cache()

    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics including cache performance"""
        cache_stats = self.cache.get_cache_stats()
        return {
            'mcts_iterations': self.mcts_iterations,
            'exploration_param': self.exploration_param,
            'max_depth': self.max_depth,
            **cache_stats
        }

    def clear_cache(self) -> None:
        """Clear the agent's cache"""
        self.cache.clear_all_caches()

    def choose_and_move(self, state: int, prey_locs: List[Tuple[int, int]],
                     pred_locs: List[Tuple[int, int]]) -> int:
        """
        Choose action using MCTS planning with state caching.
        """
        # Update our position to match current state
        if self.agent_index < len(pred_locs):
            self.position = pred_locs[self.agent_index]

        # Quick check if prey is already captured
        if not prey_locs or self._is_prey_captured(prey_locs[0], tuple(pred_locs)):
            return 4  # Stay in place

        # Create initial state for MCTS with hash
        initial_state = (tuple(pred_locs), tuple(prey_locs))
        state_hash = hash_pursuit_state(pred_locs, prey_locs, self.board_size)

        root = MCTSNode(state=initial_state, state_hash=state_hash)

        # Initialize root with valid actions only
        root.initialize_valid_actions(self.position, pred_locs, prey_locs, self.board_size)

        if not root.untried_actions:
            return 4

        # Run MCTS iterations
        for i in range(self.mcts_iterations):
            try:
                self._mcts_iteration(root)
            except Exception as e:
                print(f"Error in MCTS iteration {i}: {e}")
                continue

            # Periodically manage cache size
            if i % 100 == 0:
                self.cache.manage_cache_size()

        # Select best action based on visit counts (most robust)
        if not root.children:
            return self._handle_no_children(root, state, prey_locs, pred_locs)

        best_child = max(root.children, key=lambda child: child.visits)
        chosen_action = best_child.action

        # Update our internal state
        self.position =get_new_position(self.position, chosen_action, self.board_size)
        self.prev_action = chosen_action
        self.prev_state = state

        return chosen_action

    def _handle_no_children(self, root: MCTSNode, state: int,
                           prey_locs: List, pred_locs: List) -> int:
        """Handle case where MCTS failed to create children"""
        print(f"Warning: MCTS failed to create children. Root visits: {root.visits}")
        print(f"Root untried actions: {root.untried_actions}")
        print(f"Root is terminal: {self._is_terminal_cached(root)}")
        print(f"Root state: {root.state}")

        # Fallback: try to expand root manually
        if root.untried_actions and not self._is_terminal_cached(root):
            print("Attempting manual expansion of root...")
            try:
                action = root.untried_actions[0]
                child_state = self._simulate_action_with_cache(root.state, root.state_hash, action)
                child_hash = hash_pursuit_state(child_state[0], child_state[1], self.board_size)
                child = MCTSNode(state=child_state, state_hash=child_hash, action=action, parent=root)

                pred_locs_new, prey_locs_new = child_state
                if self.agent_index < len(pred_locs_new):
                    child.initialize_valid_actions(pred_locs_new[self.agent_index], list(pred_locs_new),
                                                 list(prey_locs_new), self.board_size)

                root.add_child(child)
                root.untried_actions.remove(action)
                print(f"Manual expansion successful. Action: {action}")

                # Update internal state and return
                self.position =get_new_position(self.position, action, self.board_size)
                self.prev_action = action
                self.prev_state = state
                return action

            except Exception as e:
                print(f"Manual expansion failed: {e}")

        # If still no children, use fallback
        print("Using fallback action selection")
        if root.untried_actions:
            action = root.untried_actions[0]
        else:
            # Last resort: return first valid action
            temp_agent = Agent(self.board_size, AgentPolicy.GREEDY, position=self.position)
            valid_actions = temp_agent.filterInvalidActions(prey_locs, pred_locs)
            if valid_actions:
                action = list(valid_actions)[0]
                print(f"Last resort action: {action}")
            else:
                print("No valid actions available, staying in place")
                action = 4

        # Update internal state
        self.position =get_new_position(self.position, action, self.board_size)
        self.prev_action = action
        self.prev_state = state
        return action

    def _mcts_iteration(self, root: MCTSNode) -> None:
        """Run one iteration of MCTS with caching optimization"""
        # Selection: Navigate to a leaf node
        path = [root]
        node = root

        # Check if we have cached info for root
        cached_stats = self.cache.get_state_value(node.state_hash)
        if cached_stats and cached_stats.visits > 0:
            # Use cached value but still do expansion if needed
            if node.visits == 0:
                node.visits = 1
                node.value = cached_stats.average_value

        # Make sure root is visited at least once for UCB1 calculations
        if node.visits == 0:
            reward = self._rollout_with_cache(node.state, node.state_hash, depth=0)
            node.visits += 1
            node.value += reward
            self.cache.update_state_value(node.state_hash, reward)
            return

        # Standard MCTS selection with cached terminal state checks
        selection_depth = 0
        while not self._is_terminal_cached(node) and node.is_fully_expanded():
            if not node.children:
                break
            node = max(node.children, key=lambda child: child.ucb1_value(self.exploration_param))
            path.append(node)
            selection_depth += 1
            if selection_depth > 100:
                break

        # Expansion: Add a new child if possible
        if not self._is_terminal_cached(node) and not node.is_fully_expanded():
            if not node.untried_actions:
                print(f"Warning: Node not fully expanded but no untried actions. Terminal: {self._is_terminal_cached(node)}")
                return

            try:
                action = node.untried_actions.pop(random.randrange(len(node.untried_actions)))
                child_state = self._simulate_action_with_cache(node.state, node.state_hash, action)
                child_hash = hash_pursuit_state(child_state[0], child_state[1], self.board_size)

                child = MCTSNode(state=child_state, state_hash=child_hash, action=action, parent=node)

                # Initialize child with valid actions
                pred_locs, prey_locs = child_state
                if self.agent_index < len(pred_locs):
                    child.initialize_valid_actions(pred_locs[self.agent_index], list(pred_locs),
                                                 list(prey_locs), self.board_size)

                node.add_child(child)
                path.append(child)
                node = child
            except Exception as e:
                print(f"Error during expansion: {e}")
                print(f"Node state: {node.state}")
                print(f"Untried actions: {node.untried_actions}")
                return

        # Simulation: Rollout from current node (with caching)
        try:
            reward = self._rollout_with_cache(node.state, node.state_hash, depth=0)
        except Exception as e:
            print(f"Error during rollout: {e}")
            reward = 0.0

        # Backpropagation: Update all nodes in path and cache
        for node in path:
            node.visits += 1
            node.value += reward
            self.cache.update_state_value(node.state_hash, reward)

    def _is_terminal_cached(self, node: MCTSNode) -> bool:
        """Check if state is terminal using cache"""
        return self.cache.is_terminal_cached(
            node.state_hash,
            lambda: node.is_terminal(self.board_size)
        )

    def _simulate_action_with_cache(self, state: Tuple, state_hash: int, adhoc_action: int) -> Tuple:
        """Simulate action with transition caching"""
        return self.cache.get_or_compute_transition(
            state_hash,
            adhoc_action,
            lambda: self._simulate_action(state, adhoc_action)
        )

    def _simulate_action(self, state: Tuple, adhoc_action: int) -> Tuple:
        """
        Simulate one step given the ad hoc agent's action and teammate policies.
        """
        pred_locs, prey_locs = state
        new_pred_locs = list(pred_locs)
        new_prey_locs = list(prey_locs)

        # Move prey randomly (simplified - assume one prey)
        if prey_locs:
            prey_pos = prey_locs[0]
            temp_prey = Agent(self.board_size, AgentPolicy.RANDOM, position=prey_pos)
            valid_prey_actions = temp_prey.filterInvalidActions(list(prey_locs), list(pred_locs))
            prey_action = random.choice(valid_prey_actions) if valid_prey_actions else 4
            new_prey_locs[0] =get_new_position(prey_pos, prey_action, self.board_size)

        # Move ad hoc agent
        new_pred_locs[self.agent_index] =get_new_position(pred_locs[self.agent_index], adhoc_action, self.board_size)

        # Move teammates using their known policy
        for i in range(len(pred_locs)):
            if i != self.agent_index:  # Skip the ad hoc agent
                teammate_pos = pred_locs[i]
                teammate_action = self._get_teammate_action(teammate_pos, tuple(new_prey_locs), tuple(new_pred_locs))
                new_pred_locs[i] =get_new_position(teammate_pos, teammate_action, self.board_size)

        return (tuple(new_pred_locs), tuple(new_prey_locs))

    def _get_teammate_action(self, teammate_pos: Tuple[int, int], prey_locs: Tuple, pred_locs: Tuple) -> int:
        teammate = Agent(self.board_size, self.teammate_policy, position=teammate_pos)

        if self.teammate_policy == AgentPolicy.GREEDY:
            return teammate.chooseGreedy(prey_locs, pred_locs)
        elif self.teammate_policy == AgentPolicy.GREEDY_PROBABILISTIC:
            return teammate.chooseGreedyProbabilistic(0, prey_locs, pred_locs)
        elif self.teammate_policy == AgentPolicy.PROBABILISTIC_DESTINATIONS:
            return teammate.chooseProbabilisticDestinations(prey_locs, pred_locs)
        elif self.teammate_policy == AgentPolicy.TEAMMATE_AWARE:
            return teammate.chooseTeammateAware(prey_locs, pred_locs)
        else:  # Random fallback
            return teammate.chooseRandom(0, list(prey_locs), list(pred_locs))

    def _rollout_with_cache(self, state: Tuple, state_hash: int, depth: int) -> float:
        """Perform rollout with state value caching"""
        if depth >= self.max_depth:
            return 0.0

        if depth > 1000:  # Emergency brake
            return 0.0

        pred_locs, prey_locs = state

        # Check if prey is already captured (cached)
        if not prey_locs or self._is_prey_captured(prey_locs[0], pred_locs):
            return 100.0 * math.exp(-depth * 0.2)

        # Check cache for this state's rollout value
        cached_stats = self.cache.get_state_value(state_hash)
        if cached_stats and cached_stats.visits > 0:
            # Add some randomness to cached values to maintain exploration
            return cached_stats.average_value + random.uniform(-0.1, 0.1)

        # Use filterInvalidActions to get valid moves for ad hoc agent
        if self.agent_index < len(pred_locs):
            temp_agent = Agent(self.board_size, AgentPolicy.GREEDY, position=pred_locs[self.agent_index])
            valid_actions = temp_agent.filterInvalidActions(list(prey_locs), list(pred_locs))
        else:
            valid_actions = [4]

        if not valid_actions:
            return 0.0

        random_action = random.choice(valid_actions)
        next_state = self._simulate_action_with_cache(state, state_hash, random_action)
        next_hash = hash_pursuit_state(next_state[0], next_state[1], self.board_size)

        # Continue rollout
        reward = self._rollout_with_cache(next_state, next_hash, depth + 1)

        # Cache the result
        self.cache.update_state_value(state_hash, reward)

        return reward

    def _is_prey_captured(self, prey_pos: Tuple[int, int], pred_locs: Tuple[Tuple[int, int], ...]) -> bool:
        """Check if prey is captured (all adjacent positions occupied by predators)"""
        x, y = prey_pos
        rows, cols = self.board_size

        adjacent_positions = [
            ((x - 1) % rows, y),
            ((x + 1) % rows, y),
            (x, (y - 1) % cols),
            (x, (y + 1) % cols)
        ]

        pred_positions_set = set(pred_locs)
        return all(adj_pos in pred_positions_set for adj_pos in adjacent_positions)


# Factory functions for easy agent creation
def create_mcts_adhoc_agent(board_size: Tuple[int, int], teammate_policy: AgentPolicy,
                           agent_index: int = 0, mcts_iterations: int = 500,
                           use_caching: bool = True, max_cache_size: int = 50000) -> AdHocAgent:
    """
    Factory function to create an MCTS AdHoc agent with caching.

    Args:
        board_size: Size of the game board
        teammate_policy: Policy that teammates follow
        agent_index: Which predator position this agent controls
        mcts_iterations: Number of MCTS iterations per action
        use_caching: Whether to enable state caching for speedup
        max_cache_size: Maximum cache size to control memory usage

    Returns:
        Configured MCTS AdHoc agent
    """
    cache = create_state_cache(max_size=max_cache_size, enable=use_caching)

    return AdHocAgent(
        board_size=board_size,
        teammate_policy=teammate_policy,
        agent_index=agent_index,
        mcts_iterations=mcts_iterations,
        exploration_param=1.414,
        max_depth=20,
        cache=cache
    )








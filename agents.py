"""
Agent module for the predator-prey simulation.
Contains agent classes and their behavioral strategies.
"""

import random
import math
from enum import Enum
from dataclasses import dataclass, field
from typing import Tuple, List, Dict

from environment import ACTIONS, get_new_position, is_adjacent

from heapq import heappush, heappop

# Type aliases
Action = int
Pair = Tuple[int, int]


class AgentPolicy(Enum):
    """Enumeration of available agent policies"""
    GREEDY = "greedy"
    GREEDY_PROBABILISTIC = "greedy_probabilistic"
    TEAMMATE_AWARE = "teammate_aware"
    PROBABILISTIC_DESTINATIONS = "probabilistic_destinations"
    RANDOM = "random"


@dataclass
class Agent:
    """Base agent class"""
    board_size: Pair
    policy: AgentPolicy
    prev_action: Action = -1
    prev_state: int = -1
    epsilon: float = 0.05
    position: Tuple = (0, 0)

    def choose_and_move(self, state: int, prey_locs: List[Pair], pred_locs: List[Pair]) -> Action:
        """
        Choose an action based on the agent's policy and update state.

        Args:
            state: Current state hash
            prey_locs: List of prey positions
            pred_locs: List of predator positions (teammates for predators, empty for prey)

        Returns:
            Action to take
        """
        action = self.select_action(state,prey_locs, pred_locs)

        # Update state after choosing action
        self.prev_action = action
        self.prev_state = state
        self.position = get_new_position(self.position, action, self.board_size)

        return action

    def select_action(self, state: int, prey_locs: List[Pair], pred_locs: List[Pair]) -> Action:
        if self.policy == AgentPolicy.GREEDY:
            return self.chooseGreedy(prey_locs, pred_locs)
        elif self.policy == AgentPolicy.GREEDY_PROBABILISTIC:
            return self.chooseGreedyProbabilistic(state, prey_locs, pred_locs)
        elif self.policy == AgentPolicy.TEAMMATE_AWARE:
            return self.chooseTeammateAware(prey_locs, pred_locs)
        elif self.policy == AgentPolicy.PROBABILISTIC_DESTINATIONS:
            return self.chooseProbabilisticDestinations(prey_locs, pred_locs)
        elif self.policy == AgentPolicy.RANDOM:
            return self.chooseRandom(state, prey_locs, pred_locs)
        else:
            raise ValueError(f"Unknown policy: {self.policy}")


    @staticmethod
    def calculate_distance(pos1: Pair, pos2: Pair) -> int:
        """Calculate Manhattan distance between two positions."""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def filterInvalidActions(self, prey_pos: List[Pair], pred_pos: List[Pair]) -> Tuple[Action, ...]:
        """Filter out actions that would result in collisions"""
        valid_actions = []

        # Get all occupied positions (prey + teammates)
        occupied_positions = set()
        occupied_positions.update(prey_pos)
        occupied_positions.update(pred_pos)

        # Check each possible action
        for action in ACTIONS:
            # Calculate where this action would take us
            new_position = get_new_position(self.position, action, self.board_size)

            # If the new position is not occupied, it's a valid action
            if new_position not in occupied_positions:
                valid_actions.append(action)

        # If no valid actions (completely surrounded), at least allow staying in place
        if not valid_actions:
            valid_actions.append(4)  # stay action

        return tuple(valid_actions)

    def chooseRandom(self, state, prey_locs: List[Pair], predator_positions: List[Pair]) -> Action:
        """Choose a random valid action"""
        return random.choice(self.filterInvalidActions(prey_locs, predator_positions))

    def chooseGreedy(self, prey_locs: Tuple[Pair, ...], predator_positions: Tuple[Pair, ...]) -> Action:
        """Choose greedy action towards nearest prey using specified algorithm"""
        if not prey_locs:
            # No prey available, stay in place
            return 4

        nearest_prey = min(prey_locs, key=lambda prey: self.calculate_distance(self.position, prey))
        prey_pos = prey_locs[0]  # Assuming single prey scenario

        # Rule 1: If already neighboring the prey, stay in place
        if is_adjacent(self.position, prey_pos, self.board_size):
            return 4

        # Calculate the direction to move toward nearest prey
        dx = nearest_prey[0] - self.position[0]
        dy = nearest_prey[1] - self.position[1]

        if abs(dx) + abs(dy) == 1:
            return 4  # Adjacent to prey so should stay

        # Rule 2: Choose the nearest unoccupied cell neighboring the prey as destination
        prey_neighbors = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:  # up, down, left, right
            neighbor = ((prey_pos[0] + dx) % self.board_size[0],
                       (prey_pos[1] + dy) % self.board_size[1])
            if neighbor not in predator_positions:  # unoccupied
                prey_neighbors.append(neighbor)

        if not prey_neighbors:
            # All cells around prey are occupied, stay in place
            return 4

        # Find nearest unoccupied neighbor to prey
        destination = min(prey_neighbors,
                         key=lambda pos: self.calculate_distance(self.position, pos))

        # Calculate movement needed to reach destination
        dx_dest = destination[0] - self.position[0]
        dy_dest = destination[1] - self.position[1]

        # Handle toroidal wrapping - choose shorter path
        if abs(dx_dest) > self.board_size[0] // 2:
            dx_dest = -(dx_dest // abs(dx_dest)) * (self.board_size[0] - abs(dx_dest))
        if abs(dy_dest) > self.board_size[1] // 2:
            dy_dest = -(dy_dest // abs(dy_dest)) * (self.board_size[1] - abs(dy_dest))

        # Determine dimmax and dimmin based on distances
        if abs(dx_dest) >= abs(dy_dest):
            dimmax = 'x'
            dimmin = 'y'
        else:
            dimmax = 'y'
            dimmin = 'x'

        # Helper function to check if a move is blocked
        def is_move_blocked(action: Action) -> bool:
            new_pos = get_new_position(self.position, action, self.board_size)
            return new_pos in predator_positions

        # Rule 3: Let d = dimmax. If move in dimmax direction is not blocked, take it.
        if dimmax == 'x':
            if dx_dest > 0:  # move down
                if not is_move_blocked(1):
                    return 1
            elif dx_dest < 0:  # move up
                if not is_move_blocked(0):
                    return 0
        else:  # dimmax == 'y'
            if dy_dest > 0:  # move right
                if not is_move_blocked(3):
                    return 3
            elif dy_dest < 0:  # move left
                if not is_move_blocked(2):
                    return 2

        # Rule 4: Let d = dimmin. If move in dimmin direction is not blocked, take it.
        if dimmin == 'x':
            if dx_dest > 0:  # move down
                if not is_move_blocked(1):
                    return 1
            elif dx_dest < 0:  # move up
                if not is_move_blocked(0):
                    return 0
        else:  # dimmin == 'y'
            if dy_dest > 0:  # move right
                if not is_move_blocked(3):
                    return 3
            elif dy_dest < 0:  # move left
                if not is_move_blocked(2):
                    return 2

        # Rule 5: Otherwise, move randomly (but avoid blocked moves if possible)
        valid_actions = []
        for action in ACTIONS:
            if not is_move_blocked(action):
                valid_actions.append(action)

        if valid_actions:
            return random.choice(valid_actions)
        else:
            # All moves blocked, stay in place
            return 4

    def chooseGreedyProbabilistic(self, state: int, prey_locs: Tuple[Pair, ...],
                                 predator_positions: Tuple[Pair, ...]) -> Action:
        """
        Greedy Probabilistic Predator following the paper's algorithm.
        Uses softmax to probabilistically choose dimensions and moves.
        """
        if not prey_locs:
            return 4

        prey_pos = prey_locs[0]  # Assuming single prey scenario

        # If already neighboring the prey, stay in place (ignoring "move towards prey" rule)
        if is_adjacent(self.position, prey_pos, self.board_size):
            return 4

        # Choose the nearest unoccupied cell neighboring the prey as destination
        prey_neighbors = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:  # up, down, left, right
            neighbor = ((prey_pos[0] + dx) % self.board_size[0],
                       (prey_pos[1] + dy) % self.board_size[1])
            if neighbor not in predator_positions:  # unoccupied
                prey_neighbors.append(neighbor)

        if not prey_neighbors:
            # All cells around prey are occupied, stay in place
            return 4

        # Find nearest unoccupied neighbor to prey
        destination = min(prey_neighbors,
                         key=lambda pos: self.calculate_distance(self.position, pos))

        # Calculate movement needed to reach destination
        dx_dest = destination[0] - self.position[0]
        dy_dest = destination[1] - self.position[1]

        # Handle toroidal wrapping - choose shorter path
        if abs(dx_dest) > self.board_size[0] // 2:
            dx_dest = -(dx_dest // abs(dx_dest)) * (self.board_size[0] - abs(dx_dest))
        if abs(dy_dest) > self.board_size[1] // 2:
            dy_dest = -(dy_dest // abs(dy_dest)) * (self.board_size[1] - abs(dy_dest))

        # Calculate distances for dimension selection
        dist_x = abs(dx_dest)
        dist_y = abs(dy_dest)

        # Choose dimension using softmax with temperature 0.5
        # Higher distance gets higher probability (we want to minimize the larger distance first)
        temp = 0.5
        v_x = min(dist_x / temp, 700)  # Cap to prevent overflow
        v_y = min(dist_y / temp, 700)  # Cap to prevent overflow

        # Stable softmax implementation
        max_val = max(v_x, v_y)
        exp_x = math.exp(v_x - max_val)
        exp_y = math.exp(v_y - max_val)
        prob_x = exp_x / (exp_x + exp_y)

        # Choose dimension to minimize
        chosen_dim = 'x' if random.random() < prob_x else 'y'

        # Helper function to check if a move is blocked
        def is_move_blocked(action: Action) -> bool:
            new_pos = get_new_position(self.position, action, self.board_size)
            return new_pos in predator_positions

        possible_actions = []

        if chosen_dim == 'x' and dx_dest != 0:
            if dx_dest > 0:  # move down
                action = 1
                if not is_move_blocked(action):
                    possible_actions.append(action)
            elif dx_dest < 0:  # move up
                action = 0
                if not is_move_blocked(action):
                    possible_actions.append(action)
        elif chosen_dim == 'y' and dy_dest != 0:
            if dy_dest > 0:  # move right
                action = 3
                if not is_move_blocked(action):
                    possible_actions.append(action)
            elif dy_dest < 0:  # move left
                action = 2
                if not is_move_blocked(action):
                    possible_actions.append(action)

        # If no moves in chosen dimension, try other dimension
        if not possible_actions:
            other_dim = 'y' if chosen_dim == 'x' else 'x'

            if other_dim == 'x' and dx_dest != 0:
                if dx_dest > 0:  # move down
                    action = 1
                    if not is_move_blocked(action):
                        possible_actions.append(action)
                elif dx_dest < 0:  # move up
                    action = 0
                    if not is_move_blocked(action):
                        possible_actions.append(action)
            elif other_dim == 'y' and dy_dest != 0:
                if dy_dest > 0:  # move right
                    action = 3
                    if not is_move_blocked(action):
                        possible_actions.append(action)
                elif dy_dest < 0:  # move left
                    action = 2
                    if not is_move_blocked(action):
                        possible_actions.append(action)

        # If still no valid moves, use all valid actions from filterInvalidActions
        if not possible_actions:
            valid_actions = self.filterInvalidActions(list(prey_locs), list(predator_positions))
            possible_actions = list(valid_actions)

        # Select action - if only one option, take it; otherwise use softmax
        if len(possible_actions) == 1:
            chosen_action = possible_actions[0]
        else:
            chosen_action = random.choice(possible_actions)

        return chosen_action

    def get_adjacent_positions(self, position: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Get all adjacent positions (4-connected neighbors)."""
        x, y = position
        return [(x-1, y), (x+1, y), (x, y-1), (x, y+1)]

    def is_prey_capturable(self, prey_pos: Tuple[int, int],
                          teammate_positions: List[Tuple[int, int]],
                          my_new_position: Tuple[int, int]) -> bool:
        """
        Check if a prey can be captured given current teammate positions
        and my intended new position.
        """
        prey_adjacent = set(self.get_adjacent_positions(prey_pos))
        occupied_positions = set(teammate_positions + [my_new_position])
        return prey_adjacent.issubset(occupied_positions)

    def chooseTeammateAware(self, prey_locs: tuple[Pair, ...], other_predator_locs: tuple[Pair, ...]) -> Action:
        """
        Teammate-aware strategy: coordinate destination assignment and move via A*.
        """
        if not prey_locs:
            return 4

        prey = prey_locs[0]
        grid_size = self.board_size

        if is_adjacent(self.position, prey, self.board_size):
            return 4

        # Get neighboring cells around prey
        neighbors = [((prey[0] + dx) % grid_size[0], (prey[1] + dy) % grid_size[1])
                    for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]]

        # Get all predator distances to neighbors
        predator_positions = list(other_predator_locs) + [self.position]
        distances = {}
        for p in predator_positions:
            distances[p] = {}
            for n in neighbors:
                d = self.calculate_distance(p, n)
                distances[p][n] = d

        # Sort predators by worst distance to any neighbor
        sorted_preds = sorted(predator_positions, key=lambda pos: (max(distances[pos].values()), pos))

        # Assign destinations greedily (each predator picks best available)
        assigned = {}
        used = set()
        for p in sorted_preds:
            best_n = min((n for n in neighbors if n not in used),
                        key=lambda n: distances[p][n],
                        default=None)
            if best_n:
                assigned[p] = best_n
                used.add(best_n)

        # Check if this agent got assigned a destination
        my_dest = assigned.get(self.position)
        if not my_dest:
            return 4  # No assigned spot

        # If already there, move onto prey if possible
        if self.position == my_dest:
            if is_adjacent(self.position, prey, self.board_size):
                dx, dy = prey[0] - self.position[0], prey[1] - self.position[1]

                if abs(dx) > grid_size[0] // 2:
                    dx = -dx // abs(dx) * (grid_size[0] - abs(dx))
                if abs(dy) > grid_size[1] // 2:
                    dy = -dy // abs(dy) * (grid_size[1] - abs(dy))

                move_map = {(0, -1): 2, (0, 1): 3, (-1, 0): 0, (1, 0): 1}
                move_dir = move_map.get((dx, dy), 4)
                new_pos = get_new_position(self.position, move_dir, grid_size)
                if new_pos not in other_predator_locs:
                    return move_dir
            return 4

        # Use A* to get to assigned destination
        obstacles = set(other_predator_locs)
        path = self.astar(self,self.position, my_dest, grid_size, obstacles)
        if path:
            next_pos = path[0]
            for action in ACTIONS:
                if get_new_position(self.position, action, grid_size) == next_pos:
                    return action

        return 4  # No path found

    @staticmethod
    def astar(self, start, goal, board_size, obstacles):
        """A* search on a toroidal grid avoiding obstacles."""
        rows, cols = board_size
        frontier = [(0, start)]
        came_from = {start: None}
        cost_so_far = {start: 0}

        def neighbors(pos):
            for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]:
                nx, ny = (pos[0] + dx) % rows, (pos[1] + dy) % cols
                if (nx, ny) not in obstacles:
                    yield (nx, ny)

        while frontier:
            _, current = heappop(frontier)
            if current == goal:
                break
            for next_pos in neighbors(current):
                new_cost = cost_so_far[current] + 1
                if next_pos not in cost_so_far or new_cost < cost_so_far[next_pos]:
                    cost_so_far[next_pos] = new_cost
                    priority = new_cost + self.toroidal_distance(self, goal, next_pos)
                    heappush(frontier, (priority, next_pos))
                    came_from[next_pos] = current

        # Reconstruct path
        if goal not in came_from:
            return []  # No path found
        path = []
        node = goal
        while node != start:
            path.append(node)
            node = came_from[node]
        path.reverse()
        return path

    @staticmethod
    def toroidal_distance(self, a: Pair, b: Pair) -> int:
        dx = min(abs(a[0] - b[0]), self.board_size[0] - abs(a[0] - b[0]))
        dy = min(abs(a[1] - b[1]), self.board_size[1] - abs(a[1] - b[1]))
        return dx + dy

    def chooseProbabilisticDestinations(self, prey_locs: tuple[Pair, ...], predator_positions: tuple[Pair, ...]) -> Action:
        """
        Probabilistic Destinations Predator behavior.
        Chooses a destination near the prey probabilistically and moves toward it.
        """
        if not prey_locs:
            return 4 # No prey available, stay in place

        prey_pos = prey_locs[0]  # Assuming single prey scenario

        # If already neighboring the prey, stay in place (ignoring "move towards prey" rule)
        if is_adjacent(self.position, prey_pos, self.board_size):
            return 4

        # Choose the nearest unoccupied cell neighboring the prey as destination
        prey_neighbors = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:  # up, down, left, right
            neighbor = ((prey_pos[0] + dx) % self.board_size[0],
                       (prey_pos[1] + dy) % self.board_size[1])
            if neighbor not in predator_positions:  # unoccupied
                prey_neighbors.append(neighbor)

        if not prey_neighbors:
            # All cells around prey are occupied, stay in place
            return 4

        # Assign probability to each destination based on distance
        distances = [self.calculate_distance(self.position, cell) for cell in prey_neighbors]
        inv_dists = [1 / (d + 1e-5) for d in distances]  # avoid zero division

        # Softmax
        max_val = max(inv_dists)
        exp_vals = [math.exp(v - max_val) for v in inv_dists]
        total = sum(exp_vals)
        probs = [v / total for v in exp_vals]

        # Sample a destination
        destination = random.choices(prey_neighbors, weights=probs, k=1)[0]

        # Calculate movement needed to reach destination (re-use greedy movement logic)
        dx_dest = destination[0] - self.position[0]
        dy_dest = destination[1] - self.position[1]

        # Handle toroidal wrapping - choose shorter path
        if abs(dx_dest) > self.board_size[0] // 2:
            dx_dest = -(dx_dest // abs(dx_dest)) * (self.board_size[0] - abs(dx_dest))
        if abs(dy_dest) > self.board_size[1] // 2:
            dy_dest = -(dy_dest // abs(dy_dest)) * (self.board_size[1] - abs(dy_dest))

        # Prefer larger dimension first
        primary = 'x' if abs(dx_dest) >= abs(dy_dest) else 'y'

        # Helper function to check if a move is blocked
        def is_move_blocked(action: Action) -> bool:
            new_pos = get_new_position(self.position, action, self.board_size)
            return new_pos in predator_positions

        # Try moving in primary direction
        if primary == 'x':
            if dx_dest > 0 and not is_move_blocked(1):
                return 1
            elif dx_dest < 0 and not is_move_blocked(0):
                return 0
        else:
            if dy_dest > 0 and not is_move_blocked(3):
                return 3
            elif dy_dest < 0 and not is_move_blocked(2):
                return 2

        # Try secondary direction
        if primary == 'y':
            if dx_dest > 0 and not is_move_blocked(1):
                return 1
            elif dx_dest < 0 and not is_move_blocked(0):
                return 0
        else:
            if dy_dest > 0 and not is_move_blocked(3):
                return 3
            elif dy_dest < 0 and not is_move_blocked(2):
                return 2

        # Fallback: move randomly to valid unblocked direction
        valid_actions = self.filterInvalidActions([prey_pos], list(predator_positions))
        return random.choice(valid_actions)

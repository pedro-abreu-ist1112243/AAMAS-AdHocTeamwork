"""
Environment module for the predator-prey simulation.
Contains the main game environment and utility functions.
"""

from dataclasses import dataclass
from typing import Tuple, List, Callable
from enum import Enum

# Type aliases
Action = int
Pair = Tuple[int, int]

# Constants
ACTIONS = (0, 1, 2, 3, 4)
ACTION_TO_STRING = ("up", "down", "left", "right", "stay")
ACTION_TO_PAIR = ((-1, 0), (1, 0), (0, -1), (0, 1), (0, 0))


@dataclass
class Env:
    """A predator-prey environment"""
    pred_locs: Tuple[Pair, ...]
    prey_locs: Tuple[Pair, ...]
    preds: Tuple["Agent", ...]
    preys: Tuple["Agent", ...]
    size: Pair


    def predator_prey_step(self) -> bool:
        """
        Execute one step of the simulation with the specified predator policy.

        Args:
            predator_policy: The policy for predators to use

        Returns:
            True if prey is captured, False otherwise.
        """
        h = self.hash()
        pred_locs = list(self.pred_locs)
        prey_locs = list(self.prey_locs)

        # Move prey first (always random)
        for i, py in enumerate(self.preys):
            action = py.choose_and_move(h, prey_locs, pred_locs)
            prey_locs[i] = get_new_position(prey_locs[i], action, self.size)

        # Move predators
        for i, pd in enumerate(self.preds):
            action = pd.choose_and_move(h, tuple(prey_locs), tuple(pred_locs))
            pred_locs[i] = get_new_position(pred_locs[i], action, self.size)

        # Check for position collisions
        all_positions = pred_locs + prey_locs
        position_count = {}

        # Count occurrences of each position
        for pos in all_positions:
            position_count[pos] = position_count.get(pos, 0) + 1

        collisions = [(pos, count) for pos, count in position_count.items() if count > 1]

        if collisions:
            print("\n COLLISION DETECTED! ")
            print("Multiple agents at the same position:")

            for pos, count in collisions:
                print(f"Position {pos}: {count} agents")

                # Identify which agents are at this position
                agents_at_pos = []
                for i, pred_pos in enumerate(pred_locs):
                    if pred_pos == pos:
                        agents_at_pos.append(f"Predator {i}")
                for i, prey_pos in enumerate(prey_locs):
                    if prey_pos == pos:
                        agents_at_pos.append(f"Prey {i}")

                print(f"  Agents: {', '.join(agents_at_pos)}")

            # Terminate program execution
            print(self)
            raise RuntimeError("Agent collision detected! Two or more agents occupy the same position.")

        # Update environment state
        self.pred_locs = tuple(pred_locs)
        self.prey_locs = tuple(prey_locs)

        # Check if prey is captured
        if self.is_prey_captured(prey_locs[0]):
            return True

        return False

    def greedyPredatorRandomPrey(self) -> bool:
        """
        Execute one step of the simulation.
        Returns True if prey is captured, False otherwise.
        """
        h = self.hash()
        pred_locs = list(self.pred_locs)
        prey_locs = list(self.prey_locs)

        # Move prey first
        for i, py in enumerate(self.preys):
            action = py.chooseRandom(h, prey_locs, pred_locs)
            prey_locs[i] = get_new_position(prey_locs[i], action, self.size)

        # Move predators
        for i, pd in enumerate(self.preds):
            action = pd.chooseGreedy(prey_locs, pred_locs)
            pred_locs[i] = get_new_position(pred_locs[i], action, self.size)

        # Check for position collisions
        all_positions = pred_locs + prey_locs
        position_count = {}

        # Count occurrences of each position
        for pos in all_positions:
            position_count[pos] = position_count.get(pos, 0) + 1

        collisions = [(pos, count) for pos, count in position_count.items() if count > 1]

        if collisions:
            print("\n COLLISION DETECTED! ")
            print("Multiple agents at the same position:")

            for pos, count in collisions:
                print(f"Position {pos}: {count} agents")

                # Identify which agents are at this position
                agents_at_pos = []
                for i, pred_pos in enumerate(pred_locs):
                    if pred_pos == pos:
                        agents_at_pos.append(f"Predator {i}")
                for i, prey_pos in enumerate(prey_locs):
                    if prey_pos == pos:
                        agents_at_pos.append(f"Prey {i}")

                print(f"  Agents: {', '.join(agents_at_pos)}")

            # Terminate program execution
            raise RuntimeError("Agent collision detected! Two or more agents occupy the same position.")

        # Update environment state
        self.pred_locs = tuple(pred_locs)
        self.prey_locs = tuple(prey_locs)

        # Check if prey is captured
        if self.is_prey_captured(prey_locs[0]):
            return True

        return False

    def manual_transition(self, pred_actions: List[Action], prey_actions: List[Action]) -> None:
        """Move agents with manually specified actions for testing"""
        pred_locs = list(self.pred_locs)
        for i, action in enumerate(pred_actions):
            if i < len(pred_locs):
                pred_locs[i] = get_new_position(pred_locs[i], action, self.size)
        prey_locs = list(self.prey_locs)
        for i, action in enumerate(prey_actions):
            if i < len(prey_locs):
                prey_locs[i] = get_new_position(prey_locs[i], action, self.size)
        self.pred_locs = tuple(pred_locs)
        self.prey_locs = tuple(prey_locs)


    def is_prey_captured(self, prey_pos: Pair) -> bool:
        """
        Check if a prey at given position is captured.
        Prey is captured when all 4 adjacent positions (up, down, left, right) are occupied by predators.
        Takes into account environment wrapping at edges.
        """
        x, y = prey_pos
        rows, cols = self.size

        # Calculate the 4 adjacent positions with wrapping
        adjacent_positions = [
            ((x - 1) % rows, y),  # up (wraps to bottom if at top edge)
            ((x + 1) % rows, y),  # down (wraps to top if at bottom edge)
            (x, (y - 1) % cols),  # left (wraps to right if at left edge)
            (x, (y + 1) % cols)   # right (wraps to left if at right edge)
        ]

        # Check if all 4 adjacent positions are occupied by predators
        pred_positions_set = set(self.pred_locs)

        for adj_pos in adjacent_positions:
            if adj_pos not in pred_positions_set:
                return False

        return True

    def hash(self) -> int:
        return hash((self.pred_locs, self.prey_locs))

    def __repr__(self) -> str:
        """Display environment as grid"""
        grid = [[" "] * self.size[1] for _ in range(self.size[0])]
        for pdl in self.pred_locs:
            grid[pdl[0]][pdl[1]] = "X"
        for prl in self.prey_locs:
            grid[prl[0]][prl[1]] = "O"

        return (
            ("_" * self.size[1] * 2 + "\n")
            + "\n".join("|" + " ".join(row) + "|" for row in grid)
            + ("\n" + " ̅" * self.size[1] * 2 + "\n")
        )


def get_new_position(start: Pair, action: Action, size: Pair) -> Pair:
    """Move pair in direction of action with toroidal wrapping"""
    if action < 0 or action >= len(ACTION_TO_PAIR):
        return start

    direction = ACTION_TO_PAIR[action]
    return ((start[0] + direction[0]) % size[0], (start[1] + direction[1]) % size[1])


def is_adjacent(p: Pair, q: Pair, size: Pair) -> bool:
    """Check if two positions are adjacent (4-connected) considering toroidal wrapping"""
    dx = abs(p[0] - q[0])
    dy = abs(p[1] - q[1])

    # Consider wrapping - take minimum distance
    dx = min(dx, size[0] - dx)
    dy = min(dy, size[1] - dy)

    # For 4-directional movement: adjacent means exactly 1 step away
    # Either dx=1 and dy=0, or dx=0 and dy=1
    return (dx == 1 and dy == 0) or (dx == 0 and dy == 1)

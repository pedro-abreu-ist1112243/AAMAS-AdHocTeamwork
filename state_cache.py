"""
State hashing and caching utilities for MCTS-based agents.
Provides order-invariant state hashing and memoization capabilities.
"""

import random
from typing import Tuple, Dict, Optional
from dataclasses import dataclass


def hash_state(pred_locs: Tuple[Tuple[int, int], ...],
               prey_locs: Tuple[Tuple[int, int], ...],
               board_size: Tuple[int, int]) -> int:
    """
    Compute order-invariant hash of the game state for memoization.

    Args:
        pred_locs: Tuple of predator positions
        prey_locs: Tuple of prey positions
        board_size: Board dimensions

    Returns:
        Integer hash of the state
    """
    rows, cols = board_size

    # Method 1: Sum-based hash (order invariant)
    # Convert positions to single integers and sum them
    pred_hash = 0
    for x, y in pred_locs:
        pos_val = x * cols + y
        # Use a prime multiplier to reduce hash collisions
        pred_hash += pos_val * 31 + pos_val * pos_val

    # Hash prey positions separately (order invariant)
    prey_hash = 0
    for x, y in prey_locs:
        pos_val = x * cols + y
        prey_hash += pos_val * 37 + pos_val * pos_val

    # Combine predator and prey hashes with different weights
    # Use large prime numbers to separate predator and prey contributions
    total_positions = rows * cols
    return pred_hash * 982451653 + prey_hash * 982451629


def hash_state_with_adhoc_position(pred_locs: Tuple[Tuple[int, int], ...],
                                  prey_locs: Tuple[Tuple[int, int], ...],
                                  board_size: Tuple[int, int],
                                  adhoc_agent_index: int) -> int:
    rows, cols = board_size

    # Hash ad-hoc agent position specially
    if adhoc_agent_index < len(pred_locs):
        adhoc_x, adhoc_y = pred_locs[adhoc_agent_index]
        adhoc_hash = (adhoc_x * cols + adhoc_y) * 982451653
    else:
        adhoc_hash = 0

    # Hash other predator positions (order invariant)
    teammate_hash = 0
    for i, (x, y) in enumerate(pred_locs):
        if i != adhoc_agent_index:
            pos_val = x * cols + y
            teammate_hash += pos_val * 31 + pos_val * pos_val

    # Hash prey positions (order invariant)
    prey_hash = 0
    for x, y in prey_locs:
        pos_val = x * cols + y
        prey_hash += pos_val * 37 + pos_val * pos_val

    # Combine with different weights
    return adhoc_hash + teammate_hash * 982451629 + prey_hash * 982451567


def hash_state_action(state_hash: int, action: int) -> int:
    """Create hash for state-action pair"""
    return hash((state_hash, action))


@dataclass
class MCTSStats:
    """Statistics for a state or state-action pair"""
    visits: int = 0
    total_value: float = 0.0

    @property
    def average_value(self) -> float:
        return self.total_value / self.visits if self.visits > 0 else 0.0

    def update(self, value: float) -> None:
        self.visits += 1
        self.total_value += value


class StateCache:
    def __init__(self, max_cache_size: int = 100000, enable_caching: bool = True):
        """
        Initialize the state cache.

        Args:
            max_cache_size: Maximum number of entries per cache
            enable_caching: Whether caching is enabled
        """
        self.max_cache_size = max_cache_size
        self.enable_caching = enable_caching

        # Different cache types
        self.state_value_cache: Dict[int, MCTSStats] = {}
        self.state_action_cache: Dict[int, MCTSStats] = {}
        self.terminal_cache: Dict[int, bool] = {}
        self.transition_cache: Dict[Tuple[int, int], Tuple] = {}  # (state_hash, action) -> new_state

        # Performance tracking
        self.cache_hits = 0
        self.cache_misses = 0

    def clear_all_caches(self) -> None:
        """Clear all caches and reset statistics"""
        self.state_value_cache.clear()
        self.state_action_cache.clear()
        self.terminal_cache.clear()
        self.transition_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    def get_cache_stats(self) -> Dict[str, float]:
        """Get cache performance statistics"""
        total_accesses = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total_accesses if total_accesses > 0 else 0.0

        return {
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'hit_rate': hit_rate,
            'state_cache_size': len(self.state_value_cache),
            'action_cache_size': len(self.state_action_cache),
            'terminal_cache_size': len(self.terminal_cache),
            'transition_cache_size': len(self.transition_cache),
            'total_cache_entries': (len(self.state_value_cache) +
                                  len(self.state_action_cache) +
                                  len(self.terminal_cache) +
                                  len(self.transition_cache))
        }

    def manage_cache_size(self) -> None:
        """Manage cache size by removing entries if needed"""
        if not self.enable_caching:
            return

        # Simple random eviction when cache gets too large
        def trim_cache(cache_dict: Dict, name: str) -> None:
            if len(cache_dict) > self.max_cache_size:
                # Remove 20% of entries randomly
                to_remove = len(cache_dict) // 5
                if to_remove > 0:
                    keys_to_remove = random.sample(list(cache_dict.keys()), to_remove)
                    for key in keys_to_remove:
                        cache_dict.pop(key, None)

        trim_cache(self.state_value_cache, "state_value")
        trim_cache(self.state_action_cache, "state_action")
        trim_cache(self.terminal_cache, "terminal")
        trim_cache(self.transition_cache, "transition")

    def get_state_value(self, state_hash: int) -> Optional[MCTSStats]:
        """Get cached state value statistics"""
        if not self.enable_caching:
            return None

        if state_hash in self.state_value_cache:
            self.cache_hits += 1
            return self.state_value_cache[state_hash]
        else:
            self.cache_misses += 1
            return None

    def update_state_value(self, state_hash: int, value: float) -> None:
        """Update cached state value"""
        if not self.enable_caching:
            return

        if state_hash not in self.state_value_cache:
            self.state_value_cache[state_hash] = MCTSStats()
        self.state_value_cache[state_hash].update(value)

    def get_state_action_value(self, state_hash: int, action: int) -> Optional[MCTSStats]:
        """Get cached state-action value statistics"""
        if not self.enable_caching:
            return None

        key = hash_state_action(state_hash, action)
        if key in self.state_action_cache:
            self.cache_hits += 1
            return self.state_action_cache[key]
        else:
            self.cache_misses += 1
            return None

    def update_state_action_value(self, state_hash: int, action: int, value: float) -> None:
        """Update cached state-action value"""
        if not self.enable_caching:
            return

        key = hash_state_action(state_hash, action)
        if key not in self.state_action_cache:
            self.state_action_cache[key] = MCTSStats()
        self.state_action_cache[key].update(value)

    def is_terminal_cached(self, state_hash: int, fallback_check=None) -> bool:
        """Check if state is terminal using cache"""
        if not self.enable_caching:
            if fallback_check:
                return fallback_check()
            return False

        if state_hash in self.terminal_cache:
            self.cache_hits += 1
            return self.terminal_cache[state_hash]

        self.cache_misses += 1
        if fallback_check:
            is_terminal = fallback_check()
            self.terminal_cache[state_hash] = is_terminal
            return is_terminal
        return False

    def cache_terminal_state(self, state_hash: int, is_terminal: bool) -> None:
        """Cache whether a state is terminal"""
        if self.enable_caching:
            self.terminal_cache[state_hash] = is_terminal

    def get_transition(self, state_hash: int, action: int) -> Optional[Tuple]:
        """Get cached state transition"""
        if not self.enable_caching:
            return None

        key = (state_hash, action)
        if key in self.transition_cache:
            self.cache_hits += 1
            return self.transition_cache[key]
        else:
            self.cache_misses += 1
            return None

    def cache_transition(self, state_hash: int, action: int, new_state: Tuple) -> None:
        """Cache a state transition"""
        if self.enable_caching:
            key = (state_hash, action)
            self.transition_cache[key] = new_state

    def get_or_compute_transition(self, state_hash: int, action: int,
                                compute_func) -> Tuple:
        """Get cached transition or compute and cache it"""
        cached_result = self.get_transition(state_hash, action)
        if cached_result is not None:
            return cached_result

        # Compute new transition
        new_state = compute_func()
        self.cache_transition(state_hash, action, new_state)
        return new_state


# Factory function for easy cache creation
def create_state_cache(max_size: int = 50000, enable: bool = True) -> StateCache:

    return StateCache(max_cache_size=max_size, enable_caching=enable)


# Utility functions for common hashing patterns
def hash_pursuit_state(pred_locs: list, prey_locs: list,
                      board_size: Tuple[int, int]) -> int:
    """Convenience function for hashing pursuit game states"""
    return hash_state(tuple(tuple(p) for p in pred_locs),
                     tuple(tuple(p) for p in prey_locs),
                     board_size)


def hash_pursuit_state_with_agent(pred_locs: list, prey_locs: list,
                                 board_size: Tuple[int, int],
                                 agent_index: int) -> int:
    """Convenience function for hashing with agent position awareness"""
    return hash_state_with_adhoc_position(tuple(tuple(p) for p in pred_locs),
                                         tuple(tuple(p) for p in prey_locs),
                                         board_size, agent_index)

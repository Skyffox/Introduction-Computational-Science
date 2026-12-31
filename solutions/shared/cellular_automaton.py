"""Helpers for 1D cellular automata, shared by assignments 2, 3 and 4."""

import numpy as np


def decimal_to_base_k(n, k):
    """
    Converts a decimal integer to the list of its digits in base k, most
    significant digit first.
    For example, for n=34 and k=3 this function returns [1, 0, 2, 1].
    """
    if n == 0:
        return [0]

    digits = []
    while n:
        n, digit = divmod(n, k)
        digits.append(int(digit))
    return digits[::-1]


def build_rule_set(rule, k, r):
    """
    Returns the rule set for a rule number: a list with the new state for every
    neighbourhood, ordered from the highest neighbourhood to the lowest.
    For example, for rule=34, k=3, r=1 this function returns
    [0, ..., 0, 1, 0, 2, 1] (length 27). This means that for example
    [2, 2, 2] -> 0 and [0, 0, 1] -> 2.
    """
    digits = decimal_to_base_k(rule, k)
    return [0] * (k ** (2 * r + 1) - len(digits)) + digits


def neighbourhood_indices(row, k, r):
    """
    Returns, for every cell, its neighbourhood of 2r+1 cells read as a base-k
    number. The row wraps around, so the first and last cell are neighbours.
    """
    row = np.asarray(row, dtype=int)
    indices = np.zeros_like(row)
    for offset in range(-r, r + 1):
        indices = indices * k + np.roll(row, -offset)
    return indices


def apply_rule_set(rule_set, indices):
    """Returns the new state of every cell, given its neighbourhood index."""
    # The rule set starts with the highest neighbourhood, hence the reversal.
    return np.asarray(rule_set)[::-1][indices]

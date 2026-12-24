"""
Shared settings and test choice for Boschloo's exact test in hexkit.

Small Sample Analysis runs Boschloo on a comparison (control against one
challenger) when its runtime is acceptable, and Experiment Analysis suggests
the page in the same cases. Runtime grows with the product of the two arm
sizes (scipy evaluates every possible table), not with the largest arm:
120 x 2,000 costs about what 500 x 500 does. One run blocks a Streamlit
worker, so the product is capped.

- Smallest arm at most BOSCHLOO_MAX_PER_ARM and n1 x n2 at most
  BOSCHLOO_MAX_PRODUCT (500 x 500): Boschloo. This includes unequal splits
  such as a 90/10 holdout, where the z-test is conservative.
- Sparse counts (an arm with fewer than SPARSE_COUNT successes or failures)
  and n1 x n2 at most BOSCHLOO_SPARSE_MAX_PRODUCT (1,000 x 1,000): Boschloo.
  This covers rare conversions above 500 per arm, where the z-test loses power.
- Otherwise the z-test. It keeps the false-positive rate at that size, and the
  exact test would take too long.

Measured locally with FOE 3.7.0 for one comparison: about 3s at 500 x 500 and
120 x 2,000, 6-9s at 1,000 x 1,000, 20s at 100 x 10,000.
"""

from typing import List, Sequence

BOSCHLOO_MAX_PER_ARM = 500
BOSCHLOO_MAX_PRODUCT = BOSCHLOO_MAX_PER_ARM ** 2
BOSCHLOO_SPARSE_MAX_PRODUCT = 1000 ** 2

# Fewer successes or failures than this in an arm counts as sparse: the
# z-test's normal approximation is weak there, so a larger product is allowed.
SPARSE_COUNT = 10


def is_sparse(n: int, c: int) -> bool:
    """True when the arm has fewer than SPARSE_COUNT successes or failures."""
    return min(c, n - c) < SPARSE_COUNT


def boschloo_fits_pair(n1: int, c1: int, n2: int, c2: int) -> bool:
    """Whether Boschloo runs in acceptable time for one control-challenger pair."""
    # A product at most 500 x 500 implies the smallest arm is at most 500.
    product = n1 * n2
    if product <= BOSCHLOO_MAX_PRODUCT:
        return True
    sparse = is_sparse(n1, c1) or is_sparse(n2, c2)
    return sparse and product <= BOSCHLOO_SPARSE_MAX_PRODUCT


def boschloo_fits(visitors: Sequence[int], conversions: Sequence[int]) -> bool:
    """
    Whether every challenger-vs-control comparison fits Boschloo. The page uses
    one test for all comparisons, so a single comparison that is too large
    sends the whole analysis to the z-test.
    """
    n0, c0 = visitors[0], conversions[0]
    return all(
        boschloo_fits_pair(n0, c0, n, c)
        for n, c in zip(visitors[1:], conversions[1:])
    )


def oversized_pairs(visitors: Sequence[int], conversions: Sequence[int]) -> List[int]:
    """Indices of the challengers whose comparison is too large for Boschloo."""
    n0, c0 = visitors[0], conversions[0]
    return [
        i for i in range(1, len(visitors))
        if not boschloo_fits_pair(n0, c0, visitors[i], conversions[i])
    ]

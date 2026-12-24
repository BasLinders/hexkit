"""Test choice for Small Sample Analysis (utility.small_sample)."""

import pytest

from utility.small_sample import boschloo_fits, boschloo_fits_pair, oversized_pairs


@pytest.mark.parametrize(
    "n1, c1, n2, c2, expected",
    [
        (500, 50, 500, 60, True),        # 500 x 500: at the cap
        (120, 12, 2000, 200, True),      # unequal split, same cost as 500 x 500
        (500, 50, 501, 60, False),       # just over the product cap
        (120, 12, 5000, 500, False),     # small arm, but product too large
        (1000, 2, 1000, 6, True),        # rare conversions: sparse cap
        (1000, 995, 1000, 990, True),    # few failures counts as sparse too
        (1000, 100, 1000, 120, False),   # not sparse, over the product cap
        (1001, 2, 1000, 6, False),       # sparse but over the sparse cap
        (800, 9, 1200, 40, True),        # one sparse arm is enough
    ],
)
def test_boschloo_fits_pair(n1, c1, n2, c2, expected):
    assert boschloo_fits_pair(n1, c1, n2, c2) is expected


def test_every_comparison_must_fit():
    visitors, conversions = [400, 400, 5000], [40, 40, 500]
    assert not boschloo_fits(visitors, conversions)
    assert oversized_pairs(visitors, conversions) == [2]
    assert boschloo_fits(visitors[:2], conversions[:2])

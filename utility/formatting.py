"""Display formatting shared by the pages."""

import math


def fmt_money(x) -> str:
    """A euro amount for display; an unbounded (or missing) interval edge shows as 'Unbounded'."""
    if x is None or (isinstance(x, float) and (math.isinf(x) or math.isnan(x))):
        return "Unbounded"
    return f"€{x:,.0f}"

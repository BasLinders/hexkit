"""
The Automation page's wizard steps (pages/automation.py), one module each:

    fetch       Step 1 — fetch experiment (and pre-test baseline) data from BigQuery
    configure   Step 2 — choose the analysis method(s) and their settings, and run them
    results     Step 3 — review the results and build the Airtable payload
    conclusion  Step 4 — optional AI conclusion and/or the user's own
    lookup      Step 4's lookup of the experiment's Airtable record
    send        Step 5 — send the payload to Airtable

_airtable holds the Airtable base/table loading and field guessing that
Steps 4 and 5 share. The statistics live in utility/automation_engine.py.

The page's admin gate must run before any of these are imported.
"""

from .fetch import render_stage_fetch
from .configure import render_stage_configure
from .results import render_stage_results
from .conclusion import render_stage_ai
from .send import render_stage_send

__all__ = [
    "render_stage_fetch",
    "render_stage_configure",
    "render_stage_results",
    "render_stage_ai",
    "render_stage_send",
]

"""
The Experiment Analysis page's building blocks (pages/experiment_analysis.py):

    docs                 the method documentation shown above the inputs
    inputs               the input forms for both methods, and their validation
    variance_reduction   the optional overdispersion correction (historical upload)
    bayesian             Bayesian analysis: FOE run, charts, results summary, flow
    frequentist          Frequentist statistics (FOE test, SRM, non-inferiority)
    frequentist_charts   the Frequentist result charts
    frequentist_results  the Frequentist results summary and flow

All statistics run in FOE; these modules build its inputs and render its output.
"""

from .bayesian import render_bayesian_analysis
from .docs import display_dynamic_documentation
from .frequentist_results import render_frequentist_analysis
from .inputs import initialize_session_state

__all__ = [
    "display_dynamic_documentation",
    "initialize_session_state",
    "render_bayesian_analysis",
    "render_frequentist_analysis",
]

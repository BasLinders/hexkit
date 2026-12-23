"""
The Pre-test Analysis page's building blocks (pages/pre_test_analysis.py):

    models              the input and result types
    calculations        power, sample size, MDE and the distribution fits (all via FOE)
    distribution        continuous-KPI inputs: summary statistics, or a sample and a fitted model
    inputs              the baseline inputs shared by the MDE, sample-size and power modes
    mde                 MDE mode: MDE per week and its sensitivity to traffic
    sample_size_power   sample-size mode and power mode
    seasonal            seasonal mode: MDE from a Prophet traffic forecast

_common holds the small display helpers the modes share.
"""

from .mde import render_mde_mode
from .sample_size_power import render_power_mode, render_sample_size_mode
from .seasonal import render_seasonal_mode

__all__ = [
    "render_mde_mode",
    "render_power_mode",
    "render_sample_size_mode",
    "render_seasonal_mode",
]

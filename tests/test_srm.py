"""
SRM results in Hexkit against FOE 3.0's SrmCheck model (FOE PR #66).

SRMEngine.calculate_chi_squared returns an SrmCheck model instead of a dict;
the SRM Check page and Experiment Analysis read its fields as attributes.
Expected values come from scipy's chi-squared goodness-of-fit test.
"""

import pytest
from scipy.stats import chisquare

from utility.experiment_analysis_ui import frequentist as experiment_analysis
import pages.srm_calculator as srm_calculator


def _scipy_p(observed, proportions):
    total = sum(observed)
    expected = [total * p / sum(proportions) for p in proportions]
    return chisquare(observed, expected).pvalue


def test_srm_page_balanced_split_is_not_a_mismatch():
    result = srm_calculator.calculate_srm([10000, 10120], [50.0, 50.0])
    assert result["p_value"] == pytest.approx(_scipy_p([10000, 10120], [50, 50]), rel=1e-9)
    assert result["is_mismatch"] is False
    assert result["expected_counts"] == pytest.approx([10060.0, 10060.0])


def test_srm_page_flags_a_mismatch_with_uneven_expected_split():
    observed, props = [10000, 9000, 6000], [40.0, 40.0, 20.0]
    result = srm_calculator.calculate_srm(observed, props)
    assert result["p_value"] == pytest.approx(_scipy_p(observed, props), rel=1e-9)
    assert result["p_value"] < srm_calculator.SRM_ALPHA
    assert result["is_mismatch"] is True


def test_experiment_analysis_reports_srm_from_foe():
    visitors, conversions = [10000, 9000], [500, 480]
    results = experiment_analysis.calculate_frequentist_statistics(
        visitors, conversions, confidence_level=95, tail="Greater"
    )
    assert results["srm_p_value"] == pytest.approx(_scipy_p(visitors, [1, 1]), rel=1e-9)
    assert results["srm_mismatch"] is True


def test_experiment_analysis_no_srm_on_balanced_traffic():
    results = experiment_analysis.calculate_frequentist_statistics(
        [10000, 10050], [500, 540], confidence_level=95, tail="Greater"
    )
    assert results["srm_mismatch"] is False

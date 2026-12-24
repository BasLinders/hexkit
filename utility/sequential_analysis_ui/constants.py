"""Names and settings shared across the Sequential Analysis page."""

TEST_TYPE_ONE_SAMPLE = "One-sample (fixed baseline)"
TEST_TYPE_MULTI_SAMPLE = "Multi-sample (Control vs. Variants)"

# Session-state keys for the ad-hoc Revenue Impact overlay, reset whenever a
# new or different experiment is loaded so settings never leak between them.
REVENUE_SETTINGS_KEYS = (
    "seq_aov", "seq_aov_cv", "seq_use_lift_prior",
    "seq_expected_lift_pct", "seq_skepticism",
)

BUSINESS_PROJECTION_DAYS = 183  # ~6 months, matches the Business Case page

"""
Pros, cons and guidance for each method's "effect on revenue" estimate.
"""
from __future__ import annotations

# Each method's monetary estimate rests on different assumptions and is
# appropriate in different situations -- surfaced both in the Step 3 UI and
# in the AI-conclusion payload, so a human (or Gemini) picking which
# "effect on revenue" number to trust for a given experiment can weigh the
# trade-offs rather than treating all three as interchangeable.
MONETARY_METHOD_NOTES: dict[str, dict[str, list[str]]] = {
    "frequentist": {
        "pros": [
            "Deterministic, closed-form estimate tied directly to the same confidence interval as the significance test -- no simulation noise, identical result every run.",
            "Correctly handles one-sided tests: an unbounded CI renders as an explicit 'at least X' / 'at most Y' claim rather than a fabricated number.",
            "Cheapest to compute and the easiest of the three to explain to a non-technical audience.",
        ],
        "cons": [
            "Decomposes revenue into rate x AOV separately, rather than modelling revenue's actual (right-skewed, non-negative) distribution.",
            "Relies on a normal approximation (CLT); the interval can be less reliable on small samples or highly variable AOV.",
            "A non-significant result renders only as a blunt 'treat as illustrative' hedge -- no expected-value read on whether shipping anyway would be a reasonable bet.",
        ],
    },
    "bayesian": {
        "pros": [
            "Full posterior distribution, not just a point estimate + CI -- captures asymmetric uncertainty naturally instead of assuming a symmetric normal spread.",
            "Separates expected upside from expected downside risk explicitly, giving a decision-theoretic 'is this bet worth it' read even before conventional significance is reached.",
            "A lift prior ties the variants together and guards against small-sample overestimation of implausibly large effects. This automation flow uses FOE's default: a wide prior centred on 0% (N(0, 1) on the log lift), which favours neither variant and barely moves realistic lifts.",
        ],
        "cons": [
            "Monte Carlo based -- more expensive to compute, and the exact figure carries sampling noise across runs (controlled by the sample-size setting, but never fully eliminated).",
            "Always produces an expected-value number, even for a genuinely inconclusive result -- read alongside prob_beat_control/prob_being_best, never the money figure alone.",
            "Each arm's average AOV is treated as uncertain, with SD = AOV x CV / sqrt(conversions) -- the same model Frequentist uses. The CV is an assumption: if it's off, the spread of uplift and risk is affected, not the net effect on revenue.",
            "Projects revenue at the AVERAGE daily traffic of ONE arm (mean visitors per variant / runtime_days), applied equally to control and variation -- i.e. the difference per arm's worth of traffic, not a full rollout. Frequentist/Continuous instead scale a single combined daily-visitor figure -- i.e. assume the winner is rolled out to 100% of future traffic. The two are not projecting the same future and their revenue figures are not directly comparable.",
        ],
    },
    "continuous": {
        "pros": [
            "Uses the actual row-level revenue data directly (Gamma-fitted), rather than reconstructing revenue from rate x AOV -- the most direct measure when revenue itself is the KPI.",
            "RPV vs RPT isolates whether an effect comes from more people converting, from each buyer spending more, or both.",
            "Correctly models revenue's right-skewed, non-negative shape instead of assuming normality on the raw values.",
        ],
        "cons": [
            "Still uses a normal-approximation (delta-method) CI on top of the Gamma-fitted group means -- inherits the same CLT caveats as Frequentist, just applied to fitted statistics instead of a raw proportion.",
            "RPT counts buyers only, so its effective sample size can be much smaller than RPV's -- wider, less stable intervals on modest traffic. Its unit is the buyer (orders grouped per buyer, delta method), so many repeat orders from few buyers don't narrow the interval.",
            "Needs the separate continuous/row-level data fetch (extra BigQuery scan cost) that the other two methods don't require.",
        ],
    },
}

MONETARY_METHOD_GUIDANCE = (
    "Rough guide to which source tends to fit best: a rate-based test with fairly stable AOV -- "
    "Frequentist or Bayesian on binomial data is simplest and cheapest. Revenue or AOV itself is the "
    "KPI (pricing, upsell, merchandising) -- Continuous is the most direct measure. Small sample or a "
    "pre-significance ship/hold decision -- Bayesian's expected-value framing is more informative than "
    "a flat non-significant verdict. Need a simple, easily-defensible number for a non-technical or "
    "finance audience -- Frequentist's closed-form CI is the most transparent. IMPORTANT: the three "
    "figures are not a like-for-like comparison even before uncertainty is considered -- Frequentist "
    "and Continuous project revenue assuming the winning variant is rolled out to 100% of future "
    "traffic (today's combined daily visitors), while Bayesian projects the difference at ONE arm's "
    "average daily traffic (mean visitors per variant), the same for control and variation. In a "
    "two-arm test, Bayesian's figure will therefore run roughly half of Frequentist/Continuous's "
    "for a comparable effect size -- that gap reflects differing rollout assumptions, not disagreement "
    "about the underlying effect."
)

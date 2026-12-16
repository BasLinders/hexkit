"""
Shared settings for Boschloo's exact test in hexkit.

BOSCHLOO_MAX_PER_ARM is the largest arm that Small Sample Analysis runs
Boschloo on, and the size below which Experiment Analysis suggests it. It is
passed to BoschlooEngine explicitly instead of relying on foe's default (1,000),
because the runtime grows steeply with sample size and one run blocks a
Streamlit worker. With FOE 3.3.0's exact score interval it takes about 16s at
500 per arm, and an estimated 90s at 1,000. Above this limit the z-test is
used, which is accurate at that size.
"""

BOSCHLOO_MAX_PER_ARM = 500

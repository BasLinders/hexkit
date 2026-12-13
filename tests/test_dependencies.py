"""
Dependency contract with FOE.

FOE (from a67b13b, FOE PR #45) no longer installs statsmodels or patsy.
Hexkit imports statsmodels itself (and statsmodels.formula needs patsy), so
both must be listed in Hexkit's own requirements.txt rather than arriving
through FOE. Modelled on FOE's tests/test_dependency_boundary.py.
"""

import ast
import re
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REQUIREMENTS = (REPO / "requirements.txt").read_text()
# The FOE ref requirements.txt pins: a release tag (e.g. "v3.0.0") or a full commit SHA.
FOE_REF = "b6a4c5e5817d6891b719f8be3befbd9b2c99b028"

LOCAL = {"pages", "utility", "hidden_pages"}

# Import name -> requirement names that provide it. A module not listed here
# fails the test, so a new third-party import gets an explicit decision.
PROVIDED_BY = {
    "altair": {"streamlit"},  # streamlit depends on altair
    "foe": {"foe"},
    "google": {"google-cloud-bigquery", "google-auth-oauthlib", "google-genai",
               "google-cloud-resource-manager"},
    "google_auth_oauthlib": {"google-auth-oauthlib"},
    "gspread": {"gspread"},
    "gspread_dataframe": {"gspread-dataframe"},
    "matplotlib": {"matplotlib"},
    "numpy": {"numpy"},
    "pandas": {"pandas"},
    "patsy": {"patsy"},
    "plotly": {"plotly"},
    "prophet": {"prophet"},
    "pydantic": {"pydantic"},
    "requests": {"requests"},
    "scipy": {"scipy"},
    "seaborn": {"seaborn"},
    "sklearn": {"scikit-learn"},
    "st_supabase_connection": {"st_supabase_connection"},
    "statsmodels": {"statsmodels"},
    "streamlit": {"streamlit"},
}


def _requirement_names() -> set:
    names = set()
    for line in REQUIREMENTS.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name = re.split(r"[\s\[<>=!~@;]", line, maxsplit=1)[0]
        names.add(name.lower())
    return names


def _source_files():
    files = [REPO / "main.py"]
    for folder in ("pages", "utility", "hidden_pages"):
        files += sorted((REPO / folder).glob("*.py"))
    return files


def _imports(path: Path) -> set:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module)
    return found


def test_foe_pinned_to_expected_ref():
    pins = re.findall(r"first-order-engine\.git@([^\s#;\]]+)", REQUIREMENTS)
    assert pins == [FOE_REF]


def test_every_third_party_import_is_a_hexkit_requirement():
    requirements = _requirement_names()
    missing = {}
    for path in _source_files():
        for module in _imports(path):
            top = module.split(".")[0]
            if top in sys.stdlib_module_names or top in LOCAL:
                continue
            providers = PROVIDED_BY.get(top)
            assert providers is not None, (
                f"{path.relative_to(REPO)} imports '{top}', which has no entry in "
                "PROVIDED_BY: add it to requirements.txt and to the map"
            )
            if not providers & requirements:
                missing.setdefault(top, []).append(str(path.relative_to(REPO)))
    assert not missing, f"imported but not in requirements.txt: {missing}"


def test_statsmodels_formula_users_also_require_patsy():
    users = [p for p in _source_files() if any(m.startswith("statsmodels.formula") for m in _imports(p))]
    assert users, "expected pages/user_level_analysis.py to use statsmodels.formula"
    assert "patsy" in _requirement_names()
    assert "statsmodels" in _requirement_names()


def test_foe_imports_without_statsmodels_or_patsy():
    """FOE itself must not need either package any more."""
    code = textwrap.dedent("""
        import sys
        sys.modules["statsmodels"] = None
        sys.modules["patsy"] = None
        from foe.continuous import ContinuousMetricEngine
        from foe.interaction import InteractionEngine
        import pandas as pd
        df = pd.DataFrame({"t1": list("AABB"), "t2": list("ABAB"),
                           "visitors": [1000] * 4, "conversions": [30, 35, 32, 40]})
        InteractionEngine().run_interaction_analysis(df, ["t1", "t2"])
        print("ok")
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"

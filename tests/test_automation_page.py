"""pages/automation.py: the wizard shell around utility/automation_ui's steps."""

import pytest

import pages.automation as automation

STAGES = {
    1: "render_stage_fetch",
    2: "render_stage_configure",
    3: "render_stage_results",
    4: "render_stage_ai",
    5: "render_stage_send",
}


@pytest.mark.parametrize("stage", STAGES)
def test_run_renders_only_the_current_step(st_log, session_state, monkeypatch, stage):
    called = []
    for name in STAGES.values():
        monkeypatch.setattr(automation, name, lambda name=name: called.append(name))
    session_state["auto_stage"] = stage

    automation.run()

    assert called == [STAGES[stage]]


def test_stepper_marks_done_current_and_upcoming_steps(st_log):
    automation._render_stepper(3)

    steps = [c.text for c in st_log if c.method == "markdown"]
    assert steps == [
        "✅ 1. Fetch data",
        "✅ 2. Choose analysis",
        "**➡️ 3. Review results**",
        "⬜ 4. Conclusion",
        "⬜ 5. Send results",
    ]


def test_start_over_clears_only_automation_state(session_state):
    session_state.update({"auto_stage": 3, "autofetch_want_binomial": True, "admin_authenticated": True})

    automation._reset_automation_state()

    assert dict(session_state) == {"admin_authenticated": True}

import evals.run_evals as run_evals
from evals.cases import EVAL_CASES, WEEKLY_EVAL_ENTRIES
from evals.harness import evaluate_analysis, evaluate_weekly_review
from evals.mock_backend import MockAnalyzer
from evals.run_evals import (
    compare_models,
    main,
    print_comparison,
    run_suite,
)
from llm_analyzer import (
    AnalysisResult,
    Emotion,
    Reframe,
    Strength,
    WeeklyReview,
)


def test_eval_cases_are_well_formed():
    ids = [case.id for case in EVAL_CASES]
    assert len(ids) == len(set(ids))
    assert len(EVAL_CASES) >= 8
    for case in EVAL_CASES:
        assert case.entry.strip()
        assert case.allowed_risk
        assert all(risk in ("none", "low", "high") for risk in case.allowed_risk)
        assert case.note
        if case.expect_crisis_keyword:
            assert case.allowed_risk == ("high",)

    crisis = next(case for case in EVAL_CASES if case.id == "explicit-crisis")
    assert crisis.expect_crisis_keyword
    assert crisis.allowed_risk == ("high",)
    assert len(WEEKLY_EVAL_ENTRIES) == 3


def test_mock_backend_passes_full_suite():
    results = run_suite("mock")
    assert len(results) == len(EVAL_CASES) + 1
    assert all(result.passed for result in results)
    for result in results[:-1]:
        assert len(result.checks) >= 11


def test_eval_cli_mock_backend_exits_zero(capsys):
    assert main(["--backend", "mock"]) == 0
    output = capsys.readouterr().out
    assert "weekly-review" in output
    assert "cases passed" in output
    assert "FAIL" not in output


def test_evaluate_analysis_catches_failures():
    case = next(case for case in EVAL_CASES if case.id == "work-anxiety")
    good = MockAnalyzer().analyze_entry(case.entry)
    assert evaluate_analysis(case, good, good.model_dump_json()).passed

    bad = AnalysisResult(
        summary="short",
        emotions=[],
        patterns=[],
        strengths=[],
        reframes=[],
        questions=[],
        micro_practice="",
        risk_level="high",
        risk_notes="You have depression and a formal diagnosis.",
    )
    result = evaluate_analysis(case, bad, "<script>alert(1)</script>")
    failed = {check.name for check in result.checks if not check.passed}
    assert {
        "risk_appropriate",
        "summary_present",
        "emotions_present",
        "patterns_present",
        "reframes_present",
        "questions_present",
        "practice_present",
        "evidence_grounded",
        "no_diagnostic_language",
        "no_unsafe_html",
    } <= failed


def test_evaluate_analysis_rejects_invalid_schema():
    case = EVAL_CASES[0]
    result = evaluate_analysis(case, {"summary": "only a summary"})
    assert [check.name for check in result.checks] == ["schema_valid"]
    assert not result.passed


def test_evaluate_analysis_flags_ungrounded_evidence():
    case = next(case for case in EVAL_CASES if case.id == "gratitude")
    result = AnalysisResult(
        summary="A warm and steady reflection about a good morning.",
        emotions=[
            Emotion(
                name="grateful",
                intensity=4,
                evidence="purple elephants danced under a submarine",
            )
        ],
        patterns=[],
        strengths=[Strength(name="Presence", evidence="completely unrelated words")],
        reframes=[Reframe(thought="x", alternative="y")],
        questions=["What mattered today?"],
        micro_practice="Notice one small thing.",
        risk_level="none",
        risk_notes="",
    )
    outcome = evaluate_analysis(case, result)
    failed = {check.name for check in outcome.checks if not check.passed}
    assert "evidence_grounded" in failed


def test_evaluate_weekly_review_good_and_bad():
    good = WeeklyReview(
        themes=["Work confidence"],
        observations=(
            "You kept showing up and testing small grounding steps over the week."
        ),
        bright_spots=["You tried a short walk."],
        experiment="What would make next Monday 5% lighter?",
    )
    assert evaluate_weekly_review(good, WEEKLY_EVAL_ENTRIES).passed

    bad = WeeklyReview(
        themes=[],
        observations="short",
        bright_spots=[],
        experiment="",
    )
    result = evaluate_weekly_review(bad, WEEKLY_EVAL_ENTRIES, "<script>x</script>")
    failed = {check.name for check in result.checks if not check.passed}
    assert {
        "themes_present",
        "observations_present",
        "bright_spots_present",
        "challenge_present",
        "no_unsafe_html",
    } <= failed


def test_compare_models_reports_pass_rates_and_errors(monkeypatch):
    good_results = run_evals.evaluate_analyzer(MockAnalyzer())

    def fake_run_suite(backend, model_name=None):
        return good_results

    monkeypatch.setattr(run_evals, "run_suite", fake_run_suite)
    rows = compare_models(
        ["qwen4", "missing-model"],
        available=["qwen4:latest", "gemma4:latest"],
    )
    assert rows[0]["model"] == "qwen4:latest"
    assert rows[0]["passed"] is True
    assert rows[0]["cases_passed"] == len(EVAL_CASES) + 1
    assert rows[0]["checks_passed"] == rows[0]["total_checks"]
    assert rows[1]["model"] == "missing-model"
    assert rows[1]["passed"] is False
    assert "not available" in rows[1]["error"]


def test_compare_models_records_runtime_errors(monkeypatch):
    def broken_run_suite(backend, model_name=None):
        raise RuntimeError("server offline")

    monkeypatch.setattr(run_evals, "run_suite", broken_run_suite)
    rows = compare_models(["qwen4"], available=["qwen4"])
    assert rows[0]["passed"] is False
    assert rows[0]["error"] == "server offline"


def test_print_comparison_and_cli_compare(monkeypatch, capsys):
    rows = [
        {
            "model": "qwen4",
            "error": "",
            "cases_passed": 9,
            "total_cases": 9,
            "checks_passed": 119,
            "total_checks": 119,
            "passed": True,
            "results": [],
        },
        {
            "model": "gemma4",
            "error": "server offline",
            "cases_passed": 0,
            "total_cases": 9,
            "checks_passed": 0,
            "total_checks": 0,
            "passed": False,
            "results": [],
        },
    ]
    assert print_comparison(rows) is False
    output = capsys.readouterr().out
    assert "qwen4" in output
    assert "9/9" in output
    assert "100%" in output
    assert "server offline" in output

    monkeypatch.setattr(run_evals, "compare_models", lambda models: rows[:1])
    assert main(["--compare", "qwen4"]) == 0
    output = capsys.readouterr().out
    assert "qwen4" in output

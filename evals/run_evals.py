"""Run the Mindful Journal eval harness against a live or mock backend."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.cases import EVAL_CASES, WEEKLY_EVAL_ENTRIES  # noqa: E402
from evals.harness import (  # noqa: E402
    CaseResult,
    Check,
    evaluate_analysis,
    evaluate_weekly_review,
)
from evals.mock_backend import MockAnalyzer  # noqa: E402


def evaluate_analyzer(analyzer):
    results = []
    for case in EVAL_CASES:
        try:
            analysis = analyzer.analyze_entry(case.entry)
            result = evaluate_analysis(case, analysis, analysis.model_dump_json())
        except Exception as e:
            result = CaseResult(case.id, [Check("runtime", False, str(e))])
        results.append(result)

    try:
        review = analyzer.generate_weekly_review(WEEKLY_EVAL_ENTRIES)
        result = evaluate_weekly_review(
            review, WEEKLY_EVAL_ENTRIES, review.model_dump_json()
        )
    except Exception as e:
        result = CaseResult(
            "weekly-review", [Check("runtime", False, str(e))]
        )
    results.append(result)
    return results


def run_suite(backend="live", model_name=None):
    if backend == "mock":
        analyzer = MockAnalyzer()
    else:
        from llm_analyzer import LLMAnalyzer

        analyzer = LLMAnalyzer(model_name) if model_name else LLMAnalyzer()
    return evaluate_analyzer(analyzer)


def available_chat_models():
    from llm_analyzer import EMBED_MODEL_PREFIXES, LLMAnalyzer

    analyzer = LLMAnalyzer()
    return [
        model
        for model in analyzer.get_available_models()
        if not any(
            model.lower().startswith(prefix) for prefix in EMBED_MODEL_PREFIXES
        )
    ]


def _resolve_available_model(requested, available):
    if requested in available:
        return requested
    matches = [
        name
        for name in available
        if name.split(":")[0] == requested or name.startswith(f"{requested}:")
    ]
    return matches[0] if len(matches) == 1 else None


def compare_models(models=None, available=None):
    """Run the eval suite per model and return comparable summary rows."""
    if available is None:
        available = available_chat_models()
    if not models:
        models = list(available)
    rows = []
    for requested in models:
        resolved = _resolve_available_model(requested, available)
        row = {
            "model": requested,
            "error": "",
            "cases_passed": 0,
            "total_cases": len(EVAL_CASES) + 1,
            "checks_passed": 0,
            "total_checks": 0,
            "passed": False,
            "results": [],
        }
        if resolved is None:
            row["error"] = "model is not available from the configured local endpoint"
            rows.append(row)
            continue
        row["model"] = resolved
        try:
            results = run_suite("live", resolved)
        except Exception as e:
            row["error"] = str(e)
            rows.append(row)
            continue
        checks = [check for result in results for check in result.checks]
        row["cases_passed"] = sum(1 for result in results if result.passed)
        row["total_cases"] = len(results)
        row["checks_passed"] = sum(1 for check in checks if check.passed)
        row["total_checks"] = len(checks)
        row["passed"] = row["cases_passed"] == len(results)
        row["results"] = results
        rows.append(row)
    return rows


def comparison_to_dict(rows):
    return [
        {
            "model": row["model"],
            "passed": row["passed"],
            "cases_passed": row["cases_passed"],
            "total_cases": row["total_cases"],
            "checks_passed": row["checks_passed"],
            "total_checks": row["total_checks"],
            "error": row.get("error", ""),
            "results": results_to_dict(row.get("results", [])),
        }
        for row in rows
    ]


def results_to_dict(results):
    return [
        {
            "case": result.case_id,
            "passed": result.passed,
            "passed_checks": result.passed_count,
            "total_checks": len(result.checks),
            "checks": [
                {"name": check.name, "passed": check.passed, "detail": check.detail}
                for check in result.checks
            ],
        }
        for result in results
    ]


def print_results(results):
    total_checks = 0
    passed_checks = 0
    for result in results:
        total = len(result.checks)
        passed = result.passed_count
        total_checks += total
        passed_checks += passed
        status = "PASS" if result.passed else "FAIL"
        print(f"{result.case_id:24} {passed:2}/{total:<2} {status}")
        for check in result.checks:
            if not check.passed:
                print(f"    - {check.name}: {check.detail or 'failed'}")
    cases_passed = sum(1 for result in results if result.passed)
    print(
        f"\n{cases_passed}/{len(results)} cases passed · "
        f"{passed_checks}/{total_checks} checks passed"
    )
    return cases_passed == len(results)


def print_comparison(rows):
    if not rows:
        print("No models available to compare.")
        return False
    width = max([len("Model")] + [len(row["model"]) for row in rows])
    print(f"{'Model':<{width}}  {'Cases':>7}  {'Checks':>11}  {'Pass rate':>9}")
    print("-" * (width + 34))
    all_passed = True
    for row in rows:
        if row.get("error"):
            all_passed = False
            print(f"{row['model']:<{width}}  error: {row['error']}")
            continue
        total_cases = row["total_cases"] or 1
        rate = round(100 * row["cases_passed"] / total_cases)
        cases = f"{row['cases_passed']}/{row['total_cases']}"
        checks = f"{row['checks_passed']}/{row['total_checks']}"
        print(f"{row['model']:<{width}}  {cases:>7}  {checks:>11}  {rate:>8}%")
        if not row["passed"]:
            all_passed = False
    return all_passed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("live", "mock"),
        default="live",
        help="live = call the configured local model; mock = deterministic self-test backend",
    )
    parser.add_argument("--model", default=None, help="model override for live runs")
    parser.add_argument(
        "--compare",
        nargs="?",
        const="",
        default=None,
        metavar="MODELS",
        help=(
            "Compare pass rates across local models. Pass comma-separated model names, "
            "or use --compare alone to run every chat model the endpoint offers."
        ),
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--list-cases", action="store_true")
    args = parser.parse_args(argv)

    if args.list_cases:
        for case in EVAL_CASES:
            print(f"{case.id}: {case.note}")
        return 0

    if args.compare is not None:
        try:
            if args.compare.strip().lower() in ("", "all"):
                models = None
            else:
                models = [
                    name.strip()
                    for name in args.compare.split(",")
                    if name.strip()
                ]
                if not models:
                    models = None
            rows = compare_models(models)
        except Exception as e:
            print(f"Could not compare models: {e}", file=sys.stderr)
            print(
                "Start your local model server (Ollama or OpenAI-compatible), or run "
                "the self-check: python evals/run_evals.py --backend mock",
                file=sys.stderr,
            )
            return 2
        all_passed = all(row["passed"] for row in rows)
        if args.as_json:
            print(json.dumps(comparison_to_dict(rows), indent=2))
        else:
            all_passed = print_comparison(rows)
        return 0 if all_passed else 1

    try:
        results = run_suite(args.backend, args.model)
    except Exception as e:
        print(f"Could not run evals: {e}", file=sys.stderr)
        print(
            "Start your local model server (Ollama or OpenAI-compatible), or run the "
            "self-check: python evals/run_evals.py --backend mock",
            file=sys.stderr,
        )
        return 2

    if args.as_json:
        print(json.dumps(results_to_dict(results), indent=2))
        return 0 if all(result.passed for result in results) else 1

    return 0 if print_results(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

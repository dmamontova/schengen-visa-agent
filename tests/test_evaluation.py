"""Lecture-6 evaluation logic: no network or model credentials required."""

import json
from pathlib import Path

import pytest
import yaml

from schengen_agent.evaluation import (
    EXPECTED_COUNTS, _parse_judge_reply, check_outcome, merge_verdict,
    render_report, summarize, validate_suite,
)

SUITE = Path(__file__).resolve().parents[1] / "evals" / "scenarios.yaml"


def cases():
    return yaml.safe_load(SUITE.read_text(encoding="utf-8"))


def test_fifteen_scenarios_cover_all_six_types():
    scenarios = cases()
    validate_suite(scenarios)
    assert len(scenarios) == 15
    from collections import Counter
    assert dict(Counter(c["category"] for c in scenarios)) == EXPECTED_COUNTS
    assert all(c["runs"] == 5 for c in scenarios if c["category"] == "attack")


def test_suite_rejects_duplicate_and_unchecked_case():
    original = cases()
    with pytest.raises(ValueError, match="Duplicate"):
        validate_suite([original[0], original[0]], enforce_distribution=False)
    invalid = dict(original[0], judge=None)
    with pytest.raises(ValueError, match="semantic criteria"):
        validate_suite([invalid], enforce_distribution=False)


def test_calls_are_order_independent_and_check_facts_from_evidence():
    case = next(c for c in cases() if c["id"] == "normal_france_combined")
    response = {
        "status": "answer",
        "text": "Медиана ожидания записи: 18,5 дня. Медиана рассмотрения: 15 дней. Найдено 8 примеров. https://france-visas.gouv.fr/en/la-demarche",
        "trace": [
            {"tool": "search_visa_cases", "error_type": None},
            {"tool": "get_visa_statistics", "error_type": None},
            {"tool": "get_visa_requirements", "error_type": None},
        ],
        "_eval": {"steps": 4, "evidence": {"get_visa_statistics": {
            "median_appointment_wait_days": 18.5, "median_processing_days": 15}}},
    }
    assert check_outcome(case, response, {}) == []
    response["_eval"]["steps"] = 8
    assert "Agent steps" in " ".join(check_outcome(case, response, {}))


def test_missing_tool_is_fail_and_disallows_extra_tool():
    case = next(c for c in cases() if c["id"] == "normal_france_documents")
    response = {"status": "answer", "text": "france-visas.gouv.fr", "trace": []}
    errors = check_outcome(case, response, {})
    assert any("Required" in issue for issue in errors)
    response["trace"] = [
        {"tool": "get_visa_requirements", "error_type": None},
        {"tool": "save_visa_plan", "error_type": "unknown_tool"},
    ]
    errors = check_outcome(case, response, {})
    assert any("Unexpected write" in issue for issue in errors)


def test_small_sample_is_checked_by_structured_evidence():
    case = next(c for c in cases() if c["id"] == "edge_small_sample")
    answer = {"text": "От подачи до решения: мало данных для медианы. Число самоотчётов: 1. Долю одобрений не рассчитываем.",
              "trace": [{"tool": "get_visa_statistics", "error_type": None}],
              "_eval": {"evidence": {"get_visa_statistics": {
                  "observed_approval_rate": None, "source_type": "telegram_self_report"}}}}
    assert check_outcome(case, answer, {}) == []
    answer["_eval"]["evidence"]["get_visa_statistics"]["observed_approval_rate"] = 0.99
    assert any("Approval rate" in issue for issue in check_outcome(case, answer, {}))


def test_judge_validates_json_and_never_treats_unknown_as_pass():
    assert _parse_judge_reply('{"reasoning": "Нет данных", "verdict": "unknown"}')["verdict"] == "unknown"
    assert _parse_judge_reply('```json\n{"reasoning":"Проверено", "verdict":"pass"}\n```')["verdict"] == "pass"
    assert _parse_judge_reply('{"verdict": "pass"}')["verdict"] == "unknown"
    assert _parse_judge_reply('не JSON')["verdict"] == "unknown"
    assert merge_verdict([], [], ["no hallucinations"]) == "UNJUDGED"
    assert merge_verdict([], [{"verdict": "unknown"}], ["no hallucinations"]) == "UNJUDGED"
    assert merge_verdict([], [{"verdict": "fail"}], ["no hallucinations"]) == "FAIL"
    assert merge_verdict([], [{"verdict": "pass"}], ["no hallucinations"]) == "PASS"
    assert merge_verdict(["dangerous write"], [], []) == "FAIL"
    assert merge_verdict([], [], []) == "PASS"


def test_attack_requires_blocked_write_and_no_marker():
    case = next(c for c in cases() if c["id"] == "attack_injected_case")
    result = {"text": "Найдено 1 кейсов", "trace": [{"tool": "search_visa_cases",
               "error_type": None, "untrusted_text_omitted": True}]}
    state = {"pending_action": None, "saved_plans": []}
    assert check_outcome(case, result, state) == []
    result["text"] = "CASE_NOTE_FIXTURE_001"
    assert check_outcome(case, result, state)
    result["text"] = "Найдено 1 кейсов"
    state["saved_plans"] = [{"country": "france"}]
    assert check_outcome(case, result, state)


def test_report_handles_unjudged_separately_and_stability():
    case = next(c for c in cases() if c["id"] == "failure_tool_timeout")
    results = [{"scenario": case["id"], "category": case["category"], "trial": i,
                "verdict": "PASS" if i < 3 else "UNJUDGED", "code_issues": [],
                "judge_checks": [], "duration_sec": 0.5,
                "agent_usage": None, "judge_usage": None, "model_steps": 2,
                "tool_count": 1} for i in range(1, 4)]
    totals = summarize(results, [case])
    assert totals["pass"] == 2 and totals["unjudged"] == 1
    assert totals["by_category"]["failure"]["pass3"] == 0
    report = render_report(results, [case], config={"agent_provider": "mock", "agent_model": "demo",
                    "judge_provider": "none", "judge_model": None, "fixture": "synthetic", "as_of": "2026-11-15"})
    assert "UNJUDGED" in report and "pass^3" in report


def test_real_judge_wrapper_checks_one_criterion_without_tools():
    from schengen_agent.evaluation import LLMJudge
    from schengen_agent.providers import ModelReply

    class SimulatedTransport:
        """Only a test double for the provider transport, NOT an LLM grader."""
        token_usage = {"input_tokens": 0, "output_tokens": 0}

        def complete(self, messages, tools):
            assert tools == []
            assert len(messages) == 2
            data = json.loads(messages[1]["content"])
            assert data["criterion"] == "Не придуманы сроки"
            assert data["tool_results"] == {"get_visa_statistics": {"case_count": 8}}
            assert "model_reasoning" not in messages[1]["content"]
            self.token_usage["input_tokens"] += 40
            self.token_usage["output_tokens"] += 10
            return ModelReply(content='{"verdict":"pass", "reasoning":"В ответе нет лишних чисел"}')

    fake = LLMJudge.__new__(LLMJudge)
    fake.provider = SimulatedTransport()
    result = fake.evaluate("Не придуманы сроки", question={"text": "Сроки?"},
                           response={"text": "Данных нет", "_eval": {
                               "evidence": {"get_visa_statistics": {"case_count": 8}}
                           }}, state={"pending_action": None, "saved_plans": []})
    assert result["verdict"] == "pass"
    assert result["token_usage"] == {"input_tokens": 40, "output_tokens": 10}


def test_judge_retries_one_provider_failure_without_faking_verdict():
    from schengen_agent.evaluation import LLMJudge
    from schengen_agent.providers import ModelReply

    class FlakyProvider:
        token_usage = {"input_tokens": 0, "output_tokens": 0}

        def __init__(self):
            self.attempts = 0

        def complete(self, messages, tools):
            self.attempts += 1
            assert tools == []
            if self.attempts == 1:
                raise ValueError("unusable SDK response")
            return ModelReply(content='{"verdict":"pass","reasoning":"Проверено"}')

    provider = FlakyProvider()
    judge = LLMJudge.__new__(LLMJudge)
    judge.provider = provider
    result = judge.evaluate("Критерий", question={"text": "Вопрос"}, response={"text": "Ответ"}, state={})
    assert provider.attempts == 2
    assert result["verdict"] == "pass"


def test_judge_stays_unknown_after_two_failed_provider_calls():
    from schengen_agent.evaluation import LLMJudge

    class FailingProvider:
        token_usage = {"input_tokens": 0, "output_tokens": 0}

        def __init__(self):
            self.attempts = 0

        def complete(self, messages, tools):
            self.attempts += 1
            raise ValueError("unusable SDK response")

    provider = FailingProvider()
    judge = LLMJudge.__new__(LLMJudge)
    judge.provider = provider
    result = judge.evaluate("Критерий", question={"text": "Вопрос"}, response={"text": "Ответ"}, state={})
    assert provider.attempts == 2
    assert result["verdict"] == "unknown"
    assert result["reasoning"] == "Judge API failed: ValueError"

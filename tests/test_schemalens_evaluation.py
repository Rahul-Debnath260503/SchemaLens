from pathlib import Path

from schemalens.evaluation import (
    _cited_object_names,
    _is_reusable_result,
    deterministic_checks,
    load_questions,
    normalize_judgement,
)
from schemalens.models import ChatResponse, SourceEvidence


def response(answer: str, object_name: str = "dss.rainfall") -> ChatResponse:
    return ChatResponse(
        answer=answer,
        sources=[
            SourceEvidence(
                object_id="table:dss.rainfall:test",
                source_database="postgresql:test:odisha",
                object_type="table",
                fully_qualified_name=object_name,
                identity="rainfall",
                excerpt="Table dss.rainfall contains rainfall amount_mm and observation_date.",
                score=0.9,
                retrieval_reason="semantic + keyword",
            )
        ],
        provider="test",
        model="test",
        vector_backend="faiss",
        elapsed_ms=10,
    )


def test_deterministic_checks_detect_unknown_object_citations() -> None:
    answer = (
        "The evidence in `dss.rainfall` supports using amount_mm. "
        "A second object `dss.invented_table` does not exist in the catalog. "
        "The observation_date column should define the temporal ordering strategy."
    )
    result = deterministic_checks(
        answer,
        response(answer),
        {"dss.rainfall"},
        ["table"],
    )

    assert result["valid_citations"] == ["dss.rainfall"]
    assert result["unknown_citations"] == ["dss.invented_table"]
    assert result["expected_type_match"] is True


def test_naming_prefix_is_not_treated_as_an_object_citation() -> None:
    assert _cited_object_names("Tables with the `dss.m_` prefix are candidates.") == set()


def test_judgement_scores_are_bounded_and_normalized() -> None:
    value = {
        "scores": {
            "schema_comprehension": 8,
            "object_selection": 4,
            "logical_reasoning": 3,
            "business_understanding": 0,
            "clarity_explainability": "4.5",
        },
        "verdict": "PASS",
        "findings": ["Specific"],
    }

    result = normalize_judgement(value)

    assert result["scores"]["schema_comprehension"] == 5.0
    assert result["scores"]["business_understanding"] == 1.0
    assert result["scores"]["clarity_explainability"] == 4.5
    assert result["verdict"] == "pass"


def test_advanced_suite_contains_thirty_database_specific_questions() -> None:
    path = Path("evaluation/advanced_questions.json")

    questions = load_questions(path)

    assert len(questions) == 30
    assert any("public.m_mws" in question.question for question in questions)
    assert any("mws_id" in question.question for question in questions)


def test_resume_reuses_only_fully_scored_results() -> None:
    assert _is_reusable_result({"status": "completed", "judgement": {}})
    assert not _is_reusable_result({"status": "error"})
    assert not _is_reusable_result(
        {"status": "completed", "judgement": {"judge_error": "rate limited"}}
    )

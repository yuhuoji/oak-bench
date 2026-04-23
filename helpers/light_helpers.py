"""CUGA-SDK-free helpers for remote HTTP-based evaluation.

Extracted from sdk_eval_helpers.py so that eval_cuga_remote.py can run without
importing the local CUGA package (which requires a full toml/config setup).
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Dict, List, Optional, TypedDict

from loguru import logger


class MetricsConfig(TypedDict, total=False):
    enable_similarity: bool
    enable_llm_judge: bool
    enable_api_metrics: bool
    llm_judge_provider: str
    expected_output_key: str
    final_score_threshold_exact: float
    final_score_threshold_inexact: float
    similarity_method: str


class _InstructorJudge:
    _SYSTEM_PROMPT = (
        "You are an expert evaluator. Compare the predicted answer against the expected answer.\n"
        "Score correctness from 0.0 (completely wrong) to 1.0 (perfectly correct).\n"
        "Partial credit is allowed for partially correct answers."
    )

    def __init__(self, model: str):
        import instructor
        from openai import OpenAI
        from pydantic import BaseModel, Field

        class _JudgeResult(BaseModel):
            score: float = Field(ge=0.0, le=1.0)
            rationale: str

        self.name = f"instructor-judge-{model}"
        self._client = instructor.from_openai(OpenAI(), mode=instructor.Mode.MD_JSON)
        self._model = model
        self._result_model = _JudgeResult

    async def judge(
        self,
        predicted: str,
        expected: str,
        task_context: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        context = task_context or {}
        utterance = context.get("utterance", "")

        user_msg = (
            f"Task: {utterance}\n\n"
            f"Expected answer:\n{expected}\n\n"
            f"Predicted answer:\n{predicted}"
        )

        def _call():
            return self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": self._SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0,
                response_model=self._result_model,
            )

        result = await asyncio.to_thread(_call)
        return {"score": result.score, "rationale": result.rationale}


def check_keywords(response: str, expected_keywords: List[str]) -> Dict[str, Any]:
    """Check expected keywords in response. Supports 'a|b' OR alternatives."""
    answer_str = (
        response.replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2011", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    response_lower = answer_str.lower()
    found_keywords: List[str] = []
    missing_keywords: List[str] = []

    for keyword in expected_keywords:
        if "|" in keyword:
            alternatives = [alt.strip() for alt in keyword.split("|")]
            matched = any(alt.lower() in response_lower for alt in alternatives)
            (found_keywords if matched else missing_keywords).append(keyword)
        else:
            if keyword.lower() in response_lower:
                found_keywords.append(keyword)
            else:
                missing_keywords.append(keyword)

    all_found = len(missing_keywords) == 0
    match_rate = len(found_keywords) / len(expected_keywords) if expected_keywords else 0.0

    return {
        "all_found": all_found,
        "match_rate": match_rate,
        "found_keywords": found_keywords,
        "missing_keywords": missing_keywords,
        "total_keywords": len(expected_keywords),
        "found_count": len(found_keywords),
    }

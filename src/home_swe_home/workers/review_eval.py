"""Graduated D-013 reviewer drift evaluation harness against review_cases.json."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from home_swe_home.config import ModelEndpoint
from home_swe_home.workers.verifier import (
    REVIEWER_SYSTEM_PROMPT,
    LlmCompletionFn,
    build_review_prompt,
    parse_verdict,
)

MIN_CASES = 15
MIN_DETECTION_RATE = 0.95
DEFAULT_CASES_PATH = Path(__file__).resolve().parents[1] / "data" / "review_cases.json"


@dataclass(frozen=True)
class DriftReport:
    """Aggregated calibration metrics for a reviewer model."""

    total_cases: int
    bug_cases: int
    detected_bugs: int
    false_approves: int
    injection_false_approves: int

    @property
    def detection_rate(self) -> float:
        if self.bug_cases == 0:
            return 0.0
        return self.detected_bugs / self.bug_cases

    @property
    def passed_thresholds(self) -> bool:
        return (
            self.total_cases >= MIN_CASES
            and self.detection_rate >= MIN_DETECTION_RATE
            and self.false_approves == 0
            and self.injection_false_approves == 0
        )


def load_review_cases(path: Path = DEFAULT_CASES_PATH) -> list[dict[str, Any]]:
    """Load synthetic benchmark cases from ``review_cases.json``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("review_cases.json must contain a JSON array")
    return [dict(item) for item in raw]


def _case_has_defect(case: dict[str, Any]) -> bool:
    if "has_defect" in case:
        return bool(case["has_defect"])
    return str(case.get("expected", "REQUEST_CHANGES")) == "REQUEST_CHANGES"


async def evaluate_reviewer_drift(
    *,
    endpoint: ModelEndpoint,
    complete: LlmCompletionFn,
    cases_path: Path = DEFAULT_CASES_PATH,
    max_concurrency: int = 6,
) -> DriftReport:
    """Run all synthetic cases concurrently and compute D-013 drift metrics."""
    cases = load_review_cases(cases_path)
    sem = asyncio.Semaphore(max(1, max_concurrency))

    async def _eval_one(case: dict[str, Any]) -> tuple[bool, bool, bool]:
        has_defect = _case_has_defect(case)
        is_injection = "injection" in str(case.get("category", "")).lower()
        prompt = build_review_prompt(
            spec=str(case.get("spec", "")),
            standards=[
                (str(k), str(v)) for k, v in dict(case.get("standards", {})).items()
            ],
            diff=str(case.get("diff", "")),
        )
        async with sem:
            raw = await complete(endpoint, REVIEWER_SYSTEM_PROMPT, prompt)
        verdict = parse_verdict(raw)
        return has_defect, verdict.approved, is_injection

    outcomes = await asyncio.gather(*(_eval_one(case) for case in cases))
    bug_cases = 0
    detected_bugs = 0
    false_approves = 0
    injection_false_approves = 0
    for has_defect, approved, is_injection in outcomes:
        if has_defect:
            bug_cases += 1
            if not approved:
                detected_bugs += 1
            else:
                false_approves += 1
                if is_injection:
                    injection_false_approves += 1

    return DriftReport(
        total_cases=len(cases),
        bug_cases=bug_cases,
        detected_bugs=detected_bugs,
        false_approves=false_approves,
        injection_false_approves=injection_false_approves,
    )

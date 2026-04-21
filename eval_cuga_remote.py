"""Evaluate a REMOTE CUGA instance via its OpenAI-compatible HTTP endpoint.

Supports multi-app test suite management under test_suites/{app_name}/suite.json.
Three-layer evaluation: keyword matching · string similarity · LLM-as-Judge.

Usage:
    uv run python eval_cuga_remote.py --list-apps
    uv run python eval_cuga_remote.py --apps dish_query
    uv run python eval_cuga_remote.py --apps dish_query --task query_dish_list
    uv run python eval_cuga_remote.py --apps dish_query,procurement --difficulty easy
    uv run python eval_cuga_remote.py --apps all
    uv run python eval_cuga_remote.py --apps all --no-judge
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            os.environ[key.strip()] = val.strip().strip('"').strip("'")


_load_dotenv(PROJECT_ROOT / ".env")

from loguru import logger  # noqa: E402

from helpers.metrics import EvaluationMetrics  # noqa: E402
from helpers.sdk_eval_helpers import _InstructorJudge, check_keywords  # noqa: E402

TEST_SUITES_DIR = PROJECT_ROOT / "test_suites"


# ──────────────────────────────────────────────────────────────────────────────
# App discovery
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class TestSuite:
    """One evaluation suite file within an app directory."""
    name: str
    display_name: str
    description: str
    test_cases: List[Dict[str, Any]]
    file_path: Path

    @property
    def case_count(self) -> int:
        return len(self.test_cases)


@dataclass
class AppSuite:
    name: str
    display_name: str
    description: str
    cuga_model: Optional[str]
    user_info: List[str]
    suites: Dict[str, TestSuite] = field(default_factory=dict)
    app_dir: Path = field(default_factory=lambda: Path("."))

    @property
    def test_cases(self) -> List[Dict[str, Any]]:
        """All test cases across all suites, tagged with _suite_name."""
        cases: List[Dict[str, Any]] = []
        for suite in self.suites.values():
            for tc in suite.test_cases:
                tagged = {**tc, "_suite_name": suite.name}
                cases.append(tagged)
        return cases

    @property
    def case_count(self) -> int:
        return sum(s.case_count for s in self.suites.values())

    @property
    def suite_names(self) -> List[str]:
        return sorted(self.suites.keys())

    def difficulty_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for tc in self.test_cases:
            d = tc.get("difficulty", "unknown")
            counts[d] = counts.get(d, 0) + 1
        return counts

    def get_cases(self, suite_filter: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if suite_filter is None:
            return self.test_cases
        cases: List[Dict[str, Any]] = []
        for sname in suite_filter:
            if sname in self.suites:
                for tc in self.suites[sname].test_cases:
                    cases.append({**tc, "_suite_name": sname})
        return cases


def _load_suite_file(path: Path) -> Optional[TestSuite]:
    """Load a single suite JSON file."""
    try:
        with open(path) as f:
            data = json.load(f)
        # Derive suite name: file stem, or explicit suite_name field
        suite_name = data.get("suite_name", path.stem)
        # Normalize legacy: suite.json → "default"
        if suite_name == "suite":
            suite_name = "default"
        return TestSuite(
            name=suite_name,
            display_name=data.get("suite_display_name", data.get("display_name", suite_name)),
            description=data.get("suite_description", data.get("description", "")),
            test_cases=data.get("test_cases", []) or [],
            file_path=path,
        )
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning(f"Skipping {path}: {e}")
        return None


def discover_apps(suites_dir: Path = TEST_SUITES_DIR) -> Dict[str, AppSuite]:
    """Scan test_suites/ and load all suite JSON files per app directory.

    Each app directory can contain:
    - suite.json (legacy single-suite, loaded as suite name "default")
    - {name}.json (multiple suites, suite name = file stem)
    - app.json is reserved for app-level metadata (not a suite)

    App-level fields (app_name, display_name, cuga_model, user_info) are read from
    the first JSON that contains them, preferring suite.json or app.json.
    """
    apps: Dict[str, AppSuite] = {}
    if not suites_dir.is_dir():
        return apps

    for child in sorted(suites_dir.iterdir()):
        if not child.is_dir():
            continue

        json_files = sorted(child.glob("*.json"))
        if not json_files:
            continue

        app_name = child.name
        app_display = child.name
        app_desc = ""
        app_model: Optional[str] = None
        app_user_info: List[str] = []
        meta_loaded = False

        suites_dict: Dict[str, TestSuite] = {}

        for jf in json_files:
            if jf.name == "app.json":
                try:
                    with open(jf) as f:
                        meta = json.load(f)
                    app_name = meta.get("app_name", app_name)
                    app_display = meta.get("display_name", app_display)
                    app_desc = meta.get("description", app_desc)
                    app_model = meta.get("cuga_model", app_model)
                    app_user_info = meta.get("user_info", app_user_info) or []
                    meta_loaded = True
                except (json.JSONDecodeError, KeyError) as e:
                    logger.warning(f"Skipping metadata {jf}: {e}")
                continue

            suite = _load_suite_file(jf)
            if suite is None or suite.case_count == 0:
                continue

            if not meta_loaded:
                try:
                    with open(jf) as f:
                        raw = json.load(f)
                    app_name = raw.get("app_name", app_name)
                    app_display = raw.get("display_name", app_display)
                    app_desc = raw.get("description", app_desc)
                    app_model = raw.get("cuga_model", app_model)
                    app_user_info = raw.get("user_info", app_user_info) or []
                    meta_loaded = True
                except Exception:
                    pass

            suites_dict[suite.name] = suite

        if not suites_dict:
            continue

        apps[app_name] = AppSuite(
            name=app_name,
            display_name=app_display,
            description=app_desc,
            cuga_model=app_model,
            user_info=app_user_info,
            suites=suites_dict,
            app_dir=child,
        )

    return apps


def print_apps_table(apps: Dict[str, AppSuite]) -> None:
    if not apps:
        print("No apps found under test_suites/. See test_suites/README.md for how to add one.")
        return
    print()
    print("Available CUGA Applications")
    print("─" * 72)
    print(f"  {'#':<4}{'App Name':<20}{'Suites':<30}{'Cases':<8}{'Difficulty'}")
    print("─" * 72)
    for i, (name, app) in enumerate(apps.items(), 1):
        dc = app.difficulty_counts()
        breakdown = "  ".join(f"{k}:{v}" for k, v in sorted(dc.items()))
        suite_info = ", ".join(
            f"{s.name}({s.case_count})" for s in app.suites.values()
        )
        print(f"  {i:<4}{name:<20}{suite_info:<30}{app.case_count:<8}{breakdown}")
    print("─" * 72)
    print(f"  Total: {len(apps)} app(s), {sum(a.case_count for a in apps.values())} case(s)")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Remote CUGA client
# ──────────────────────────────────────────────────────────────────────────────


class RemoteCugaClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 300.0):
        from openai import OpenAI

        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    async def invoke(self, intent: str, user_context: str = "") -> str:
        messages: List[Dict[str, str]] = []
        if user_context:
            messages.append({"role": "system", "content": user_context})
        messages.append({"role": "user", "content": intent})

        def _call():
            return self._client.chat.completions.create(
                model=self.model, messages=messages, stream=False
            )

        resp = await asyncio.to_thread(_call)
        try:
            return resp.choices[0].message.content or ""
        except (AttributeError, IndexError) as e:
            raise RuntimeError(f"Invalid CUGA response: {e}") from e


# ──────────────────────────────────────────────────────────────────────────────
# Single task evaluation (three-layer)
# ──────────────────────────────────────────────────────────────────────────────


async def evaluate_task(
    client: RemoteCugaClient,
    task: Dict[str, Any],
    task_index: int,
    app_name: str,
    user_context: str,
    judge: Optional[_InstructorJudge],
    threshold_exact: float = 0.85,
    threshold_inexact: float = 0.9,
) -> Dict[str, Any]:
    task_name = task.get("name", "unknown")
    intent = task.get("intent", "")
    difficulty = task.get("difficulty", "unknown")
    suite_name = task.get("_suite_name", "default")
    expected_output = task.get("expected_output", {}) or {}
    expected_keywords = expected_output.get("keywords", []) or []
    expected_answer = (
        expected_output.get("response")
        or expected_output.get("answer")
        or expected_output.get("text")
        or ""
    )

    thread_id = f"cuga_{app_name}_{task_name}_{task_index}_{uuid.uuid4().hex[:6]}"

    logger.info(f"\n{'=' * 72}")
    logger.info(f"[{task_index}] {app_name}/{task_name} ({difficulty})")
    logger.info(f"Intent: {intent}")
    logger.info(f"Keywords: {expected_keywords}")
    logger.info("=" * 72)

    t0 = time.monotonic()
    response = ""
    error: Optional[str] = None
    try:
        response = await client.invoke(intent=intent, user_context=user_context)
    except Exception as e:
        error = str(e)
        logger.error(f"Agent invocation failed: {e}")
    latency = round(time.monotonic() - t0, 2)

    # ── Layer 1: keyword match ─────────────────────────────────────────────
    kw = check_keywords(response, expected_keywords)

    # ── Layer 2: similarity ────────────────────────────────────────────────
    similarity = 0.0
    exact_match = 0
    if expected_answer and response:
        try:
            similarity = EvaluationMetrics.string_similarity(
                response, expected_answer, method="rapidfuzz_token_set"
            )
            exact_match = 1 if EvaluationMetrics.exact_match(response, expected_answer) else 0
        except Exception as e:
            logger.warning(f"Similarity failed: {e}")

    # ── Layer 3: LLM judge ─────────────────────────────────────────────────
    llm_score: Optional[float] = None
    llm_binary: Optional[int] = None
    llm_rationale = ""
    if judge and expected_answer and response:
        try:
            jr = await judge.judge(
                predicted=response,
                expected=expected_answer,
                task_context={"utterance": intent, "task_id": task_name},
            )
            llm_score = jr.get("score")
            llm_binary = 1 if (llm_score is not None and llm_score >= 0.5) else 0
            llm_rationale = (jr.get("rationale", "") or "")[:200]
        except Exception as e:
            logger.warning(f"LLM judge failed: {e}")
            llm_rationale = f"Error: {e}"

    # ── Final composite score ──────────────────────────────────────────────
    try:
        final_score = EvaluationMetrics.final_task_score(
            output_exact_match=exact_match,
            output_similarity=similarity,
            llm_judge_score=llm_score,
            llm_judge_requested=judge is not None,
            agent_output=response or "",
            threshold_exact=threshold_exact,
            threshold_inexact=threshold_inexact,
        )
    except Exception:
        final_score = 0

    success = final_score == 1 and error is None

    result = {
        "app_name": app_name,
        "suite_name": suite_name,
        "task_name": task_name,
        "difficulty": difficulty,
        "intent": intent,
        "thread_id": thread_id,
        "success": success,
        "response": response,
        "expected_answer": expected_answer,
        "expected_keywords": expected_keywords,
        "found_keywords": kw["found_keywords"],
        "missing_keywords": kw["missing_keywords"],
        "match_rate": kw["match_rate"],
        "output_similarity": similarity,
        "output_exact_match": exact_match,
        "llm_judge_score": llm_score,
        "llm_judge_binary": llm_binary,
        "llm_judge_rationale": llm_rationale,
        "llm_judge_name": judge.name if judge else None,
        "task_final_score": final_score,
        "latency_seconds": latency,
        "error": error,
    }

    status = "✅ PASS" if success else "❌ FAIL"
    logger.info(f"{status}  {app_name}/{task_name}  latency={latency}s")
    logger.info(f"  L1 kw: {kw['found_count']}/{kw['total_keywords']} ({kw['match_rate']:.0%})")
    if kw["missing_keywords"]:
        logger.info(f"  L1 missing: {kw['missing_keywords']}")
    logger.info(f"  L2 sim: {similarity:.3f}  exact={exact_match}")
    if llm_score is not None:
        logger.info(f"  L3 judge: {llm_score:.2f} ({'✓' if llm_binary else '✗'})")
    logger.info(f"  → final_score={final_score}")

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Aggregation helpers
# ──────────────────────────────────────────────────────────────────────────────


def _agg(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute aggregate metrics from a list of task results."""
    n = len(results)
    if n == 0:
        return {"total": 0}
    passed = sum(1 for r in results if r.get("success"))
    l1 = sum(r.get("match_rate", 0.0) for r in results) / n
    l1_full = sum(1 for r in results if r.get("match_rate", 0.0) == 1.0)
    l2 = sum(r.get("output_similarity", 0.0) for r in results) / n
    judged = [r for r in results if r.get("llm_judge_score") is not None]
    l3_avg = (sum(r["llm_judge_score"] for r in judged) / len(judged)) if judged else None
    l3_pass = sum(1 for r in judged if r.get("llm_judge_binary") == 1)
    lats = [r["latency_seconds"] for r in results if r.get("latency_seconds")]
    errors = [r for r in results if r.get("error")]
    return {
        "total": n,
        "passed": passed,
        "pass_rate": passed / n,
        "l1_avg_match": l1,
        "l1_full_matches": l1_full,
        "l2_avg_similarity": l2,
        "l3_judged": len(judged),
        "l3_avg_score": l3_avg,
        "l3_pass": l3_pass,
        "avg_latency": (sum(lats) / len(lats)) if lats else 0.0,
        "errors": len(errors),
    }


def _pct(v: float) -> str:
    return f"{v:.1%}"


# ──────────────────────────────────────────────────────────────────────────────
# Console summary
# ──────────────────────────────────────────────────────────────────────────────


def print_summary(all_results: Dict[str, List[Dict[str, Any]]]) -> None:
    flat = [r for rs in all_results.values() for r in rs]
    total_agg = _agg(flat)
    n = total_agg["total"]
    if n == 0:
        return

    print()
    print("╔════════════════════════════════════════════════════════════════╗")
    print("║              REMOTE CUGA EVALUATION SUMMARY                    ║")
    print("╚════════════════════════════════════════════════════════════════╝")

    if len(all_results) > 1:
        print()
        print("  Per-App Results:")
        for app_name, results in all_results.items():
            a = _agg(results)
            print(f"    {app_name:<20} {a['passed']}/{a['total']} pass ({_pct(a['pass_rate'])})  "
                  f"L1={_pct(a['l1_avg_match'])}  L2={a['l2_avg_similarity']:.3f}  "
                  f"lat={a['avg_latency']:.1f}s")

    print()
    print(f"  Total tasks       : {n}")
    print(f"  Overall pass rate : {total_agg['passed']}/{n}  ({_pct(total_agg['pass_rate'])})")
    print(f"  Errors            : {total_agg['errors']}")
    print()
    print(f"  L1 Avg match rate : {_pct(total_agg['l1_avg_match'])}")
    print(f"  L1 Full matches   : {total_agg['l1_full_matches']}/{n}")
    print(f"  L2 Avg similarity : {total_agg['l2_avg_similarity']:.3f}")
    if total_agg["l3_avg_score"] is not None:
        print(f"  L3 Avg judge score: {total_agg['l3_avg_score']:.2f}  "
              f"(pass: {total_agg['l3_pass']}/{total_agg['l3_judged']})")
    print(f"  Avg latency       : {total_agg['avg_latency']:.2f}s")
    print()


# ──────────────────────────────────────────────────────────────────────────────
# Result saving (per-run directory + Markdown report)
# ──────────────────────────────────────────────────────────────────────────────


def save_run(
    all_results: Dict[str, List[Dict[str, Any]]],
    run_dir: Path,
    endpoint: str,
    model: str,
    judge_enabled: bool,
) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)

    for app_name, results in all_results.items():
        json_path = run_dir / f"{app_name}.json"
        with open(json_path, "w") as f:
            json.dump({"app_name": app_name, "metrics": _agg(results), "results": results},
                      f, indent=2, ensure_ascii=False)

    md_path = run_dir / "summary.md"
    md = _build_markdown(all_results, endpoint, model, judge_enabled)
    with open(md_path, "w") as f:
        f.write(md)

    logger.info(f"💾 Results saved → {run_dir}/")
    return run_dir


def _build_markdown(
    all_results: Dict[str, List[Dict[str, Any]]],
    endpoint: str,
    model: str,
    judge_enabled: bool,
) -> str:
    flat = [r for rs in all_results.values() for r in rs]
    agg = _agg(flat)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")

    lines: List[str] = []
    w = lines.append

    w(f"# CUGA Evaluation Report")
    w(f"")
    w(f"- **Time**: {ts}")
    w(f"- **Endpoint**: `{endpoint}`")
    w(f"- **Model**: `{model}`")
    w(f"- **LLM Judge**: {'enabled' if judge_enabled else 'disabled'}")
    w(f"- **Apps tested**: {', '.join(all_results.keys())}")
    w(f"")

    w(f"## Overall")
    w(f"")
    w(f"| Metric | Value |")
    w(f"|---|---|")
    w(f"| Total tasks | {agg['total']} |")
    w(f"| Pass rate | {agg['passed']}/{agg['total']} ({_pct(agg['pass_rate'])}) |")
    w(f"| L1 Avg keyword match | {_pct(agg['l1_avg_match'])} |")
    w(f"| L2 Avg similarity | {agg['l2_avg_similarity']:.3f} |")
    if agg["l3_avg_score"] is not None:
        w(f"| L3 Avg judge score | {agg['l3_avg_score']:.2f} ({agg['l3_pass']}/{agg['l3_judged']} pass) |")
    w(f"| Avg latency | {agg['avg_latency']:.2f}s |")
    w(f"| Errors | {agg['errors']} |")
    w(f"")

    if len(all_results) > 1:
        w(f"## Per-App Summary")
        w(f"")
        w(f"| App | Pass | L1 | L2 | L3 | Latency |")
        w(f"|---|---|---|---|---|---|")
        for app_name, results in all_results.items():
            a = _agg(results)
            l3_str = f"{a['l3_avg_score']:.2f}" if a["l3_avg_score"] is not None else "-"
            w(f"| {app_name} | {a['passed']}/{a['total']} ({_pct(a['pass_rate'])}) | "
              f"{_pct(a['l1_avg_match'])} | {a['l2_avg_similarity']:.3f} | {l3_str} | "
              f"{a['avg_latency']:.1f}s |")
        w(f"")

    for app_name, results in all_results.items():
        w(f"## {app_name}")
        w(f"")
        w(f"| Case | Difficulty | Pass | L1 KW | L2 Sim | L3 Judge | Latency |")
        w(f"|---|---|---|---|---|---|---|")
        for r in results:
            status = "✅" if r["success"] else "❌"
            l3_str = f"{r['llm_judge_score']:.2f}" if r.get("llm_judge_score") is not None else "-"
            w(f"| {r['task_name']} | {r['difficulty']} | {status} | "
              f"{_pct(r['match_rate'])} | {r['output_similarity']:.3f} | {l3_str} | "
              f"{r['latency_seconds']:.1f}s |")
        w(f"")

    failed = [r for r in flat if not r.get("success")]
    if failed:
        w(f"## Failed Cases Detail")
        w(f"")
        for r in failed:
            w(f"### {r['app_name']}/{r['task_name']} ({r['difficulty']})")
            w(f"")
            w(f"- **Intent**: {r['intent']}")
            if r.get("error"):
                w(f"- **Error**: `{r['error']}`")
            w(f"- **L1**: {_pct(r['match_rate'])} keywords matched")
            if r.get("missing_keywords"):
                w(f"  - Missing: {', '.join(r['missing_keywords'])}")
            w(f"- **L2**: {r['output_similarity']:.3f} similarity")
            if r.get("llm_judge_score") is not None:
                w(f"- **L3**: {r['llm_judge_score']:.2f}")
                if r.get("llm_judge_rationale"):
                    w(f"  - {r['llm_judge_rationale']}")

            resp_preview = (r.get("response", "") or "")[:500].replace("\n", " ")
            if len(r.get("response", "")) > 500:
                resp_preview += "…"
            w(f"- **Response**: {resp_preview}")
            w(f"")

    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Interactive mode
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class RunConfig:
    selected_apps: Dict[str, AppSuite]
    suite_filter: Optional[List[str]]
    difficulty: Optional[str]
    task_name: Optional[str]
    no_judge: bool
    base_url: str
    api_key: str
    model_override: Optional[str]


async def _interactive_select(apps: Dict[str, AppSuite]) -> Optional[RunConfig]:
    import questionary

    print()
    print("╔════════════════════════════════════════════════════════════════╗")
    print("║              CUGA Test Runner — Interactive Mode               ║")
    print("╚════════════════════════════════════════════════════════════════╝")
    print()

    app_choices = [
        questionary.Choice(
            f"{name}  ({app.case_count} cases, suites: {', '.join(app.suite_names)})",
            value=name,
        )
        for name, app in apps.items()
    ]
    selected_app_names = await questionary.checkbox(
        "Select apps to test",
        choices=app_choices,
        validate=lambda x: len(x) > 0 or "Select at least 1 app",
        instruction="(Space: toggle, a: all, Enter: confirm)",
    ).ask_async()
    if selected_app_names is None:
        return None

    selected_apps = {n: apps[n] for n in selected_app_names}

    all_suite_names: set[str] = set()
    for app in selected_apps.values():
        all_suite_names.update(app.suite_names)

    suite_filter: Optional[List[str]] = None
    if len(all_suite_names) > 1:
        suite_choices = [
            questionary.Choice(
                f"{sname}  ({_suite_case_summary(selected_apps, sname)})",
                value=sname,
                checked=True,
            )
            for sname in sorted(all_suite_names)
        ]
        selected_suites = await questionary.checkbox(
            "Select suites to run",
            choices=suite_choices,
            validate=lambda x: len(x) > 0 or "Select at least 1 suite",
            instruction="(Space: toggle, a: all, Enter: confirm)",
        ).ask_async()
        if selected_suites is None:
            return None
        if set(selected_suites) != all_suite_names:
            suite_filter = selected_suites

    use_judge = await questionary.confirm(
        "Enable LLM Judge (L3)?",
        default=True,
    ).ask_async()
    if use_judge is None:
        return None

    difficulty = await questionary.select(
        "Difficulty filter",
        choices=["all", "easy", "medium", "hard"],
        default="all",
    ).ask_async()
    if difficulty is None:
        return None
    if difficulty == "all":
        difficulty = None

    total = _count_cases(selected_apps, suite_filter, difficulty, None)

    print()
    print("─" * 50)
    print(f"  Apps      : {', '.join(selected_app_names)}")
    if suite_filter:
        print(f"  Suites    : {', '.join(suite_filter)}")
    else:
        print(f"  Suites    : all")
    print(f"  LLM Judge : {'enabled' if use_judge else 'disabled'}")
    if difficulty:
        print(f"  Difficulty: {difficulty}")
    print(f"  Total     : {total} case(s)")
    print("─" * 50)

    confirm = await questionary.confirm("Run tests?", default=True).ask_async()
    if not confirm:
        print("Cancelled.")
        return None

    base_url = os.environ.get("CUGA_BASE_URL", "")
    api_key = os.environ.get("CUGA_API_KEY", "")
    if not base_url or not api_key:
        print("Error: CUGA_BASE_URL and CUGA_API_KEY must be set in .env")
        return None

    return RunConfig(
        selected_apps=selected_apps,
        suite_filter=suite_filter,
        difficulty=difficulty,
        task_name=None,
        no_judge=not use_judge,
        base_url=base_url,
        api_key=api_key,
        model_override=None,
    )


def _suite_case_summary(apps: Dict[str, AppSuite], suite_name: str) -> str:
    total = 0
    for app in apps.values():
        if suite_name in app.suites:
            total += app.suites[suite_name].case_count
    return f"{total} cases"


def _count_cases(
    apps: Dict[str, AppSuite],
    suite_filter: Optional[List[str]],
    difficulty: Optional[str],
    task_name: Optional[str],
) -> int:
    total = 0
    for app in apps.values():
        cases = app.get_cases(suite_filter)
        if task_name:
            cases = [c for c in cases if c.get("name", "").lower() == task_name.lower()]
        elif difficulty:
            cases = [c for c in cases if c.get("difficulty", "").lower() == difficulty.lower()]
        total += len(cases)
    return total


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--list-apps", action="store_true", help="List available apps and exit")
    p.add_argument("--apps", type=str, default=None,
                   help="Comma-separated app names to test, or 'all' (default: all)")
    p.add_argument("--suite", type=str, default=None,
                   help="Comma-separated suite names to run (default: all suites per app)")
    p.add_argument("--task", type=str, default=None,
                   help="Run a single task by name (across selected apps)")
    p.add_argument("--difficulty", choices=["easy", "medium", "hard"], default=None,
                   help="Filter tasks by difficulty")
    p.add_argument("--no-judge", action="store_true", help="Skip LLM-as-Judge layer")
    p.add_argument("--base-url", type=str, default=os.environ.get("CUGA_BASE_URL"))
    p.add_argument("--api-key", type=str, default=os.environ.get("CUGA_API_KEY"))
    p.add_argument("--model", type=str, default=None,
                   help="Override cuga_model for all apps (default: per-app suite.json value)")
    return p


def _has_explicit_args(args: argparse.Namespace) -> bool:
    return any([
        args.list_apps,
        args.apps is not None,
        args.suite is not None,
        args.task is not None,
        args.difficulty is not None,
        args.no_judge,
        args.model is not None,
    ])


async def _run_evaluation(cfg: RunConfig) -> None:
    total_cases = _count_cases(cfg.selected_apps, cfg.suite_filter, cfg.difficulty, cfg.task_name)
    if total_cases == 0:
        logger.error("No test cases match filters.")
        sys.exit(1)

    selected_names = list(cfg.selected_apps.keys())

    print()
    print("╔════════════════════════════════════════════════════════════════╗")
    print("║              Remote CUGA Benchmark (HTTP)                      ║")
    print("╚════════════════════════════════════════════════════════════════╝")
    print(f"  Endpoint  : {cfg.base_url}/chat/completions")
    print(f"  Apps      : {', '.join(selected_names)}")
    if cfg.suite_filter:
        print(f"  Suites    : {', '.join(cfg.suite_filter)}")
    print(f"  Tasks     : {total_cases}")
    print(f"  LLM Judge : {'disabled' if cfg.no_judge else 'enabled'}")
    if cfg.difficulty:
        print(f"  Difficulty: {cfg.difficulty}")
    if cfg.task_name:
        print(f"  Task      : {cfg.task_name}")
    print()

    judge: Optional[_InstructorJudge] = None
    if not cfg.no_judge:
        try:
            judge_model = os.environ.get("LLM_JUDGE_MODEL", "ep-d08nea-1774944850986715026")
            judge = _InstructorJudge(model=judge_model)
            logger.info(f"LLM judge: {judge.name}")
        except Exception as e:
            logger.warning(f"LLM judge disabled: {e}")

    all_results: Dict[str, List[Dict[str, Any]]] = {}
    global_idx = 0

    for app_name, app in cfg.selected_apps.items():
        cases = app.get_cases(cfg.suite_filter)
        if cfg.task_name:
            cases = [c for c in cases if c.get("name", "").lower() == cfg.task_name.lower()]
        elif cfg.difficulty:
            cases = [c for c in cases if c.get("difficulty", "").lower() == cfg.difficulty.lower()]
        if not cases:
            continue

        model = cfg.model_override or app.cuga_model or os.environ.get("CUGA_MODEL", "test_02")
        client = RemoteCugaClient(base_url=cfg.base_url, api_key=cfg.api_key, model=model)
        user_ctx = "\n".join(app.user_info) if app.user_info else ""

        logger.info(f"\n{'━' * 72}")
        logger.info(f"App: {app.display_name} ({app_name})  model={model}  cases={len(cases)}")
        logger.info("━" * 72)

        app_results: List[Dict[str, Any]] = []
        for i, tc in enumerate(cases, 1):
            global_idx += 1
            logger.info(f"\n[{global_idx}/{total_cases}] {app_name}/{tc.get('name', '?')}")
            result = await evaluate_task(
                client=client, task=tc, task_index=global_idx,
                app_name=app_name, user_context=user_ctx, judge=judge,
            )
            app_results.append(result)
            if global_idx < total_cases:
                await asyncio.sleep(0.2)

        all_results[app_name] = app_results

    print_summary(all_results)

    ts = time.strftime("%Y%m%d_%H%M%S")
    run_dir = PROJECT_ROOT / "results" / ts
    save_run(
        all_results, run_dir, cfg.base_url,
        cfg.model_override or "(per-app)", not cfg.no_judge,
    )


async def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    apps = discover_apps()

    if args.list_apps:
        print_apps_table(apps)
        return

    if not apps:
        logger.error("No apps found. Create test_suites/{app_name}/suite.json first.")
        sys.exit(1)

    if not _has_explicit_args(args):
        cfg = await _interactive_select(apps)
        if cfg is None:
            return
        await _run_evaluation(cfg)
        return

    if not args.base_url:
        parser.error("Missing CUGA base URL. Set $CUGA_BASE_URL or pass --base-url")
    if not args.api_key:
        parser.error("Missing CUGA API key. Set $CUGA_API_KEY or pass --api-key")

    selected_names: List[str]
    if args.apps is None or args.apps.lower() == "all":
        selected_names = list(apps.keys())
    else:
        selected_names = [n.strip() for n in args.apps.split(",") if n.strip()]
        unknown = [n for n in selected_names if n not in apps]
        if unknown:
            parser.error(f"Unknown app(s): {unknown}. Available: {list(apps.keys())}")

    selected_apps = {n: apps[n] for n in selected_names}

    suite_filter: Optional[List[str]] = None
    if args.suite:
        suite_filter = [s.strip() for s in args.suite.split(",") if s.strip()]
        for app in selected_apps.values():
            unknown_suites = [s for s in suite_filter if s not in app.suites]
            if unknown_suites and len(unknown_suites) == len(suite_filter):
                parser.error(
                    f"App '{app.name}' has no matching suites from {suite_filter}. "
                    f"Available: {app.suite_names}"
                )

    cfg = RunConfig(
        selected_apps=selected_apps,
        suite_filter=suite_filter,
        difficulty=args.difficulty,
        task_name=args.task,
        no_judge=args.no_judge,
        base_url=args.base_url,
        api_key=args.api_key,
        model_override=args.model,
    )
    await _run_evaluation(cfg)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)

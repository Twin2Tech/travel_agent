"""Прогон контрольных диалогов на реальной LLM: `uv run python -m evals.run [--limit 10]`.

Каждый диалог идёт от имени отдельного пользователя с демо-семьёй. Проверяются интент,
вызванные инструменты и итоговое состояние поездки в БД.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import socket
import statistics
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import uvicorn
from langchain_core.language_models import BaseChatModel
from langchain_gigachat import GigaChat

from core_service.config import CoreSettings
from core_service.db import init_db, make_engine
from core_service.main import create_app as create_core
from core_service.seed import ensure_catalog, ensure_demo_travelers
from core_service.services import trips
from ml_service.graph.builder import build_graph
from ml_service.llm.gateway import LLMGateway
from ml_service.settings import Settings
from ml_service.tools.domains import WRITE_TOOLS
from ml_service.tools.mcp_client import call_tool, load_tools

CASES = Path(__file__).with_name("cases.json")
GIGA4_BASE_URL = "https://gigachat.ift.sberdevices.ru/v1"
GIGA4_MODEL = "GigaChat-4-708B-A41B"


class CountingGateway(LLMGateway):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.calls = 0

    async def invoke(self, runnable: Any, messages: Any, config: Any = None) -> Any:
        self.calls += 1
        return await super().invoke(runnable, messages, config)


def _env_file_value(key: str) -> str:
    path = Path(".env")
    if not path.exists():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{key}="):
            return line.split("=", 1)[1].strip()
    return ""


def _giga4_userpass() -> tuple[str, str]:
    raw = (os.environ.get("GIGACHAT4_CREDENTIALS") or _env_file_value("GIGACHAT4_CREDENTIALS")).strip()
    if not raw:
        raise RuntimeError("Нет ключа GigaChat 4: задайте GIGACHAT4_CREDENTIALS")
    decoded = raw if ":" in raw else base64.b64decode(raw).decode()
    user, password = decoded.split(":", 1)
    return user, password


class Giga4Gateway(CountingGateway):
    """Эвал на IFT: логин/пароль и /v1/token, без корпоративного OAuth GigaChat-2-Max."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._giga4_user, self._giga4_password = _giga4_userpass()

    def _build(self, model: str, temperature: float) -> BaseChatModel:
        s = self._settings
        optional = {"ca_bundle_file": s.gigachat_ca_bundle_file}
        return GigaChat(
            user=self._giga4_user, password=self._giga4_password, base_url=s.gigachat_base_url or GIGA4_BASE_URL,
            model=model, temperature=temperature, verify_ssl_certs=s.gigachat_verify_ssl,
            timeout=s.gigachat_timeout_seconds, **{k: v for k, v in optional.items() if v},
        )


def load_cases(path: Path = CASES) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _get(data: dict[str, Any], dotted: str) -> Any:
    value: Any = data
    for key in dotted.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    return value


def evaluate(case: dict[str, Any], final: dict[str, Any], before: dict[str, Any] | None,
             after: dict[str, Any] | None, travelers: int) -> list[str]:
    """Список расхождений; пустой — диалог прошёл."""
    problems = []
    if case["intent"] not in (final.get("intents") or []):
        problems.append(f"интент {final.get('intents')}, ожидался {case['intent']}")
    results = [r for o in (final.get("subagent_outputs") or {}).values() for r in o.get("results") or []]
    used = {r["op"] for r in results}
    for tool in case["tools"]:
        if tool not in used:
            problems.append(f"не вызван {tool} (вызваны: {sorted(used)})")
    writes = [r["op"] for r in results if r["ok"] and r["op"] in WRITE_TOOLS]
    for key, expected in case["check"].items():
        if key == "no_write":
            if writes:
                problems.append(f"лишняя запись: {writes}")
        elif key == "deleted":
            if after is not None:
                problems.append("поездка не удалена")
        elif key == "travelers":
            if travelers != expected:
                problems.append(f"путешественников {travelers}, ожидалось {expected}")
        elif after is None:
            problems.append("поездки нет")
            break
        elif key == "shift":
            moved = date.fromisoformat(after["params"]["date_from"]) - date.fromisoformat(before["params"]["date_from"])
            if moved.days != expected:
                problems.append(f"сдвиг {moved.days}, ожидался {expected}")
        elif _get(after, key) != expected:
            problems.append(f"{key}={_get(after, key)!r}, ожидалось {expected!r}")
    return problems


async def run(cases: list[dict[str, Any]], settings: Settings, gateway: CountingGateway) -> list[dict[str, Any]]:
    today = date.today()
    start = today + timedelta(days=21)
    end = start + timedelta(days=7)
    report = []
    with tempfile.TemporaryDirectory() as tmp:
        url = f"sqlite+aiosqlite:///{tmp}/core.db"
        engine = make_engine(url)
        sessions = await init_db(engine)
        await ensure_catalog(sessions, today=today, horizon=45)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        core = create_core(CoreSettings(_env_file=None, core_database_url=url, catalog_horizon_days=45,
                                        seed_demo_travelers=False))
        server = uvicorn.Server(uvicorn.Config(core, host="127.0.0.1", port=port, log_config=None))
        task = asyncio.create_task(server.serve())
        while not server.started:
            if task.done():
                raise RuntimeError("core-сервис не поднялся")
            await asyncio.sleep(0.05)
        settings = settings.model_copy(update={"mcp_base_url": f"http://127.0.0.1:{port}/mcp/", "auth_secret": ""})
        graph = build_graph(gateway)
        try:
            for n, case in enumerate(cases, start=1):
                await ensure_demo_travelers(sessions, user_id=n)
                if case["has_trip"]:
                    base = {"origin": "Москва", "destination": "Сочи", "date_from": start, "date_to": end,
                            "priority": "comfort"} | case.get("base", {})
                    async with sessions.begin() as db:
                        await trips.create(db, n, base, today)
                        if change := case.get("pre_change"):
                            await trips.update(db, n, None, change, [], today)
                tools = await load_tools(settings, user_id=n, timezone_offset=3)

                async def trip(tools: dict = tools) -> dict[str, Any] | None:
                    return (await call_tool(tools["trip_get"], {}, call_id="eval", config={})).get("trip")

                before = await trip()
                text = case["message"].format(d1=f"{start:%d.%m.%Y}", d2=f"{end:%d.%m.%Y}")
                gateway.calls, began = 0, time.perf_counter()
                try:
                    final = await graph.ainvoke({"user_text": text, "history": []}, config={
                        "configurable": {"tools": tools, "timezone_offset": 3,
                                         "preference_review_enabled": settings.preference_review_enabled},
                        "recursion_limit": 25,
                    })
                    group = await call_tool(tools["traveler_list"], {}, call_id="eval", config={})
                    problems = evaluate(case, final, before, await trip(), len(group["travelers"]))
                except Exception as exc:
                    final, problems = {}, [f"сбой: {type(exc).__name__}: {exc}"]
                row = {"id": case["id"], "ok": not problems, "problems": problems, "llm_calls": gateway.calls,
                       "seconds": round(time.perf_counter() - began, 2), "answer": final.get("answer", "")}
                report.append(row)
                print(f"{'OK  ' if row['ok'] else 'FAIL'} {case['id']}: {'; '.join(problems)}", flush=True)
        finally:
            server.should_exit = True
            await task
            await engine.dispose()
    return report


def summary(report: list[dict[str, Any]]) -> dict[str, Any]:
    times = sorted(r["seconds"] for r in report)
    return {
        "cases": len(report), "passed": sum(r["ok"] for r in report),
        "pass_rate": round(sum(r["ok"] for r in report) / max(len(report), 1), 3),
        "avg_llm_calls": round(statistics.mean(r["llm_calls"] for r in report), 2) if report else 0,
        "p50_seconds": times[len(times) // 2] if times else 0,
        "p95_seconds": times[min(len(times) - 1, int(len(times) * 0.95))] if times else 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", default="", help="id диалогов через запятую")
    parser.add_argument("--out", default="evals/report.json")
    parser.add_argument("--giga4", action="store_true", help="GigaChat-4 на IFT, отчёт по умолчанию в evals/report_giga4.json")
    args = parser.parse_args()
    cases = load_cases()
    if args.only:
        cases = [c for c in cases if c["id"] in args.only.split(",")]
    if args.limit:
        cases = cases[: args.limit]
    settings = Settings(log_level="WARNING")
    gateway: CountingGateway
    out = args.out
    if args.giga4:
        if Path(out).resolve() == Path("evals/report.json").resolve():
            out = "evals/report_giga4.json"
        settings = settings.model_copy(update={
            "gigachat_model": GIGA4_MODEL, "gigachat_base_url": GIGA4_BASE_URL,
            "gigachat_auth_url": "", "gigachat_max_concurrent": 1,
        })
        gateway = Giga4Gateway(settings)
        print(f"LLM model={settings.gigachat_model} base_url={settings.gigachat_base_url}", flush=True)
    else:
        gateway = CountingGateway(settings)
    report = asyncio.run(run(cases, settings, gateway))
    result = {"summary": summary(report), "cases": report}
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()

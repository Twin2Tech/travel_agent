"""Предпросмотр, ревизии, предложения поставщиков, справочные источники и быстрый путь."""
from __future__ import annotations

import asyncio
import socket
from datetime import timedelta

import httpx
import pytest
import uvicorn
from conftest import START, TODAY
from fakes import FakeGateway, tool_call
from langchain_core.messages import AIMessage
from sqlalchemy import update

from core_service import auth
from core_service.config import CoreSettings
from core_service.db import Hotel, init_db, make_engine
from core_service.main import create_app as create_core
from core_service.migrations import MIGRATIONS, current_version, migrate
from core_service.providers.base import OfferGone, ProviderError
from core_service.providers.synthetic import SyntheticProvider
from core_service.providers.tourvisor import TourvisorProvider
from core_service.schemas import BusinessError
from core_service.services import trips
from core_service.services.offers import OfferService
from evals.run import CountingGateway, evaluate, load_cases, run, summary
from ml_service import fast_path
from ml_service.calendar import trip_ics
from ml_service.core.logging import redact
from ml_service.graph.requirements import is_hypothetical
from ml_service.main import create_app as create_ml
from ml_service.settings import Settings
from ml_service.tools.mcp_client import call_tool, load_tools
from research_service.main import ResearchSettings
from research_service.main import create_app as create_research
from research_service.sources import SourceError, Sources

BASE = {"origin": "Москва", "destination": "Сочи", "date_from": START, "date_to": START + timedelta(days=7)}


async def make(sessions, **extra):
    async with sessions.begin() as db:
        return (await trips.create(db, 1, BASE | extra, TODAY))["trip"]


async def current(sessions):
    async with sessions() as db:
        return await trips.view(db, await trips.get(db, 1, None))


async def preview(sessions, patch):
    async with sessions.begin() as db:
        return (await trips.preview(db, 1, None, patch, [], TODAY))["preview"]


async def test_preview_does_not_change_trip_and_apply_uses_chosen_option(sessions):
    before = await make(sessions, priority="comfort")
    pv = await preview(sessions, {"priority": "cheap"})
    assert await current(sessions) == before
    chosen = pv["options"][1]["plan"]
    async with sessions.begin() as db:
        after = (await trips.apply_preview(db, 1, pv["id"], 2, TODAY))["trip"]
    assert after["plan"] == chosen and after["revision"] == 2 and after["params"]["priority"] == "cheap"


async def test_preview_is_bound_to_user_and_revision(sessions):
    await make(sessions)
    pv = await preview(sessions, {"priority": "cheap"})
    with pytest.raises(BusinessError) as err:
        async with sessions.begin() as db:
            await trips.apply_preview(db, 2, pv["id"], 1, TODAY)
    assert err.value.code == "PREVIEW_NOT_FOUND"
    async with sessions.begin() as db:
        await trips.update(db, 1, None, {"priority": "comfort"}, [], TODAY)
    with pytest.raises(BusinessError) as err:
        async with sessions.begin() as db:
            await trips.apply_preview(db, 1, pv["id"], 1, TODAY)
    assert err.value.code == "STALE_REVISION"


async def test_preview_refuses_changed_price(sessions):
    await make(sessions, transport="train")
    pv = await preview(sessions, {"priority": "cheap"})
    hotel = pv["options"][0]["plan"]["hotel"]["id"]
    async with sessions.begin() as db:
        await db.execute(update(Hotel).where(Hotel.id == hotel).values(price_per_night=Hotel.price_per_night + 100))
    with pytest.raises(BusinessError) as err:
        async with sessions.begin() as db:
            await trips.apply_preview(db, 1, pv["id"], 1, TODAY)
    assert err.value.code == "PRICE_CHANGED"


async def test_stale_revision_is_refused(sessions):
    await make(sessions)
    async with sessions.begin() as db:
        await trips.update(db, 1, None, {"priority": "cheap"}, [], TODAY, expected_revision=1)
    with pytest.raises(BusinessError) as err:
        async with sessions.begin() as db:
            await trips.update(db, 1, None, {"priority": "comfort"}, [], TODAY, expected_revision=1)
    assert err.value.code == "STALE_REVISION"


async def test_pin_conflict_keeps_plan(sessions):
    before = await make(sessions, priority="cheap")
    stars = before["plan"]["hotel"]["stars"]
    assert stars < 5
    with pytest.raises(BusinessError) as err:
        async with sessions.begin() as db:
            await trips.update(db, 1, None, {"hotel_min_stars": 5}, ["hotel"], TODAY)
    assert err.value.code == "PIN_CONFLICT" and await current(sessions) == before


async def test_soft_preference_never_blocks(sessions):
    trip = await make(sessions, preferred_amenities=["спа", "бассейн", "детский клуб"])
    assert trip["plan"]["total"] > 0


async def test_migrations_are_idempotent(tmp_path):
    engine = make_engine(f"sqlite+aiosqlite:///{tmp_path / 'm.db'}")
    await init_db(engine)
    async with engine.begin() as conn:
        assert await conn.run_sync(migrate) == MIGRATIONS[-1][0]
        assert await conn.run_sync(current_version) == MIGRATIONS[-1][0]
    await engine.dispose()


def test_tokens():
    token = auth.issue_token("s", 7)
    assert auth.read_token("s", token) == 7
    assert auth.read_token("other", token) is None
    assert auth.read_token("s", token.replace("7.", "8.", 1)) is None
    assert redact(None, "", {"error": "http://x/mcp/?user_id=1&sig=abc"})["error"].endswith("sig=***")


async def test_ics_export(sessions):
    trip = await make(sessions, transport="train")
    ics = trip_ics(trip)
    assert ics.count("BEGIN:VEVENT") == 3 and all(len(line.encode()) <= 75 for line in ics.split("\r\n"))


SEARCH = {"origin": "Москва", "destination": "Сочи", "date_from": START, "date_to": START + timedelta(days=3),
          "nights": 7, "traveler_ids": [], "adults": 0, "children": 0}


async def test_synthetic_offers_mark_unknown_conditions(sessions):
    service = OfferService(sessions, SyntheticProvider(sessions))
    result = await service.search(1, TODAY, **SEARCH, no_night=True, baggage=True)
    assert result["offers"]
    for offer in result["offers"]:
        assert offer["checks"] == {"без ночных рейсов": "ok", "багаж": "unknown"} and offer["verdict"] == "unknown"
    offer_id = result["offers"][0]["id"]
    assert (await service.recheck(1, offer_id))["offer_changes"] == []
    with pytest.raises(BusinessError):
        await service.recheck(2, offer_id)


def tourvisor_transport(state):
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tkn"
        path = request.url.path
        tour = {"id": "555", "name": "Тур", "date": START.isoformat(), "nights": 7, "price": state["price"],
                "meal": {"name": "AI"}, "operator": {"name": "Op"}, "roomType": "STD", "fuelCharge": 0}
        hotel = {"id": 9, "name": "Sea Hotel", "category": 5, "rating": 4.5, "region": {"name": "Сочи"}}
        if state.get("down"):
            return httpx.Response(503)
        if path == "/departures":
            return httpx.Response(200, json=[{"id": 1, "name": "Москва"}])
        if path == "/regions":
            return httpx.Response(200, json=[{"id": 3, "countryId": 47, "name": "Сочи"}])
        if path == "/tours/search":
            state["params"] = request.url.params
            return httpx.Response(200, json={"searchId": 42})
        if path == "/tours/search/42/status":
            return httpx.Response(200, json={"progress": 100})
        if path == "/tours/search/42":
            return httpx.Response(200, json=[hotel | {"tours": [tour]}])
        if path == "/tours/555":
            if state.get("gone"):
                return httpx.Response(404)
            return httpx.Response(200, json=tour | {"hotel": hotel, "operatorLink": "https://op.example/555"})
        if path == "/tours/555/flights":
            leg = {"departure": {"time": "10:00"}, "arrival": {"time": "13:00"}, "baggage": 20}
            return httpx.Response(200, json={
                "flights": [{"isDefault": True, "forward": [leg], "backward": [leg],
                             "price": {"value": state["price"], "currency": "RUB"}}],
                "info": {"flags": {"noFlight": False, "noTransfer": False},
                         "surcharges": [{"name": "виза", "amount": 1000, "currency": "RUB"}]},
            })
        return httpx.Response(404)
    return httpx.MockTransport(handler)


async def test_tourvisor_search_and_recheck(sessions):
    state = {"price": 100_000}
    client = httpx.AsyncClient(base_url="https://tv", transport=tourvisor_transport(state))
    service = OfferService(sessions, TourvisorProvider("tkn", client=client, poll_seconds=0))
    offer = (await service.search(1, TODAY, **SEARCH, no_night=True))["offers"][0]
    assert offer["verdict"] == "unknown" and offer["rating"] == 9.0 and offer["price_status"] == "found"
    assert state["params"]["adults"] == "2" and state["params"]["onlyCharter"] == "false"
    assert state["params"].get_list("childs")

    state["price"] = 105_000
    checked = await service.recheck(1, offer["id"])
    assert checked["offer"]["total"] == 106_000 and checked["offer"]["verdict"] == "ok"
    assert checked["offer"]["price_status"] == "rechecked" and checked["offer"]["link"] == "https://op.example/555"
    assert "105 000" not in checked["offer_changes"][0] and "106 000" in checked["offer_changes"][0]

    state["gone"] = True
    with pytest.raises(BusinessError) as err:
        await service.recheck(1, offer["id"])
    assert err.value.code == "OFFER_GONE"
    state["down"] = True
    with pytest.raises(BusinessError) as err:
        await service.search(1, TODAY, **SEARCH)
    assert err.value.code == "PROVIDER_UNAVAILABLE"


def test_provider_errors_are_distinct():
    assert not issubclass(OfferGone, ProviderError)


def research_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        if host.endswith("open-meteo.com"):
            return httpx.Response(200, json={"daily": {
                "temperature_2m_max": [20, 22], "temperature_2m_min": [10, 12], "precipitation_sum": [0, 3]}})
        if host == "ru.wikivoyage.org":
            text = "Вступление.\n== Понять ==\nОбзор.\n== Достопримечательности ==\nПарк.\n== Еда ==\nХинкали."
            return httpx.Response(200, json={"query": {"pages": {"1": {"title": "Сочи", "extract": text}}}})
        if host == "www.cbr.ru":
            xml = ('<?xml version="1.0" encoding="windows-1251"?><ValCurs Date="01.03.2026"><Valute>'
                   "<CharCode>TRY</CharCode><Nominal>10</Nominal><Name>Лира</Name><Value>25,5</Value></Valute></ValCurs>")
            return httpx.Response(200, content=xml.encode("windows-1251"))
        if host == "search.redai.pl":
            return httpx.Response(200, json={"results": [{
                "name": "Barcelona Love", "description": "Путеводитель по Барселоне.",
                "url": "https://barcelonalove.es/",
            }]})
        return httpx.Response(500)
    return httpx.MockTransport(handler)


async def test_research_sources():
    sources = Sources(client=httpx.AsyncClient(transport=research_transport()))
    near = await sources.weather("Сочи", TODAY + timedelta(days=1), TODAY + timedelta(days=2), TODAY)
    far = await sources.weather("Сочи", TODAY + timedelta(days=90), TODAY + timedelta(days=91), TODAY)
    assert near["weather"]["kind"] == "forecast" and near["weather"]["day_c"] == 21
    assert far["weather"]["kind"] == "history" and far["weather"]["rainy_days"] == 1
    assert (await sources.guide("Сочи", "food"))["guide"]["text"] == "Хинкали."
    assert (await sources.currency("try"))["currency"]["rub_per_unit"] == 2.55
    with pytest.raises(SourceError):
        await sources.places("Сочи", "музей")
    found = await Sources(redai_key="rk", client=httpx.AsyncClient(transport=research_transport())).web_search(
        "музеи Барселона")
    assert found["web_results"][0]["title"] == "Barcelona Love"
    with pytest.raises(SourceError, match="Европы"):
        await Sources(redai_key="rk", client=httpx.AsyncClient(transport=research_transport())).web_search(
            "что посмотреть в Сочи")


@pytest.mark.parametrize(("text", "tool"), [
    ("Подешевле", "trip_plan_update"), ("Верни как было", "trip_rollback"), ("Бюджет 150 тысяч", "trip_plan_update"),
    ("Сдвинь на неделю", "trip_plan_update"), ("А если подешевле?", "trip_preview"),
    ("Подешевле и с бассейном", None), ("Сдвинь на 3", None), ("Применяй", None),
])
def test_fast_path_parser(text, tool):
    command = fast_path.parse(text, [])
    assert (command.tool if command else None) == tool


def test_fast_path_apply_and_hypothetical():
    history = [AIMessage("...\n[Показанные варианты: предпросмотр preview_id=4 вариант 1 «X»]")]
    assert fast_path.parse("Давай второй вариант", history).args == {"preview_id": 4, "option": 2}
    assert fast_path.parse("бюджет 150к", []).args == {"budget": 150_000}
    assert is_hypothetical("А если бюджет 100 тысяч?") and not is_hypothetical("Отель не меняй, билеты дешевле")


async def serve(app):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None))
    task = asyncio.create_task(server.serve())
    while not server.started:
        assert not task.done()
        await asyncio.sleep(0.05)
    return server, task, f"http://127.0.0.1:{port}/mcp/"


async def test_actions_auth_idempotency_and_research(tmp_path):
    from datetime import date

    from ml_service.graph.nodes.classifier import ClassifierOutput, Task
    from ml_service.guards.chain import InjectionVerdict

    core = await serve(create_core(CoreSettings(_env_file=None, core_database_url=f"sqlite+aiosqlite:///{tmp_path}/c.db",
                                                catalog_horizon_days=30, auth_secret="sec")))
    research = await serve(create_research(ResearchSettings(_env_file=None),
                                           Sources(client=httpx.AsyncClient(transport=research_transport()))))
    try:
        settings = Settings(_env_file=None, mcp_base_url=core[2], research_mcp_url=research[2], auth_secret="sec",
                            gigachat_credentials="x", history_database_url=f"sqlite+aiosqlite:///{tmp_path}/h.db")
        start = date.today() + timedelta(days=10)
        args = {"origin": "Москва", "destination": "Сочи", "date_from": start.isoformat(),
                "date_to": (start + timedelta(days=5)).isoformat(), "priority": "comfort"}
        for _ in range(2):  # повтор того же запроса после сбоя
            tools = await load_tools(settings, user_id=1, timezone_offset=3, request_id="r1")
            trip = (await call_tool(tools["trip_plan_create"], args, call_id="c", config={}))["trip"]
        assert len((await call_tool(tools["trip_list"], {}, call_id="c", config={}))["trips"]) == 1
        assert "weather_get" in tools and "web_search" not in tools

        forged = await load_tools(settings.model_copy(update={"auth_secret": ""}), user_id=1, timezone_offset=3)
        with pytest.raises(Exception, match="signature"):
            await call_tool(forged["trip_list"], {}, call_id="c", config={})

        gateway = FakeGateway({
            "classifier": [ClassifierOutput(tasks=[Task(text="x", intent="travel_advice")])],
            "subagent:advisor": [tool_call("weather_get", city="Сочи", date_from=start.isoformat()), "Тепло."],
        }, {"guard": InjectionVerdict(label="SAFE"), "aggregator": "Будет тепло."})
        app = create_ml(settings, gateway)
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://ml"
        ) as client:
            assert (await client.get("/api/v1/history", params={"user_id": 1})).status_code == 401
            client.headers["Authorization"] = f"Bearer {auth.issue_token('sec', 1)}"
            assert (await client.get("/api/v1/history", params={"user_id": 2})).status_code == 403

            body = {"user_id": 1, "trip_id": trip["id"], "revision": 1}
            pv = (await client.post("/api/v1/action", json=body | {"message_id": "a", "action": "cheaper"})).json()
            preview_id = pv["widgets"][0]["preview"]["id"]
            done = (await client.post("/api/v1/action", json=body | {
                "message_id": "b", "action": "apply", "preview_id": preview_id})).json()
            assert done["widgets"][0]["trip"]["revision"] == 2
            stale = (await client.post("/api/v1/action", json=body | {"message_id": "c", "action": "rollback"})).json()
            assert "уже изменился" in stale["text"]

            fast = (await client.post("/api/v1/chat", json={"user_id": 1, "message_id": "d", "text": "Верни как было"}))
            assert fast.json()["widgets"][0]["trip"]["revision"] == 1
            assert not gateway.calls

            ics = await client.get(f"/api/v1/trips/{trip['id']}/calendar.ics", params={"user_id": 1})
            assert ics.text.startswith("BEGIN:VCALENDAR")

            await client.post("/api/v1/chat", json={"user_id": 1, "message_id": "e", "text": "Какая погода в Сочи?"})
            assert "Open-Meteo" in gateway.calls["aggregator"][0]["messages"][1].content
    finally:
        for server, task, _ in (core, research):
            server.should_exit = True
            await task


async def test_eval_runner_with_fake_llm():
    from ml_service.graph.nodes.classifier import ClassifierOutput, Task
    from ml_service.graph.nodes.preference_review import ReviewOutput

    cases = load_cases()
    assert 40 <= len(cases) <= 60 and len({c["id"] for c in cases}) == len(cases)
    case = next(c for c in cases if c["id"] == "upd_cheap")

    class Counting(CountingGateway):
        def __init__(self):
            super().__init__(Settings(_env_file=None))
            self.fake = FakeGateway({
                "classifier": [ClassifierOutput(tasks=[Task(text="x", intent="trip_update")])],
                "subagent:planner": [tool_call("trip_plan_update", priority="cheap"), "Готово."],
            }, {"reviewer": ReviewOutput(checks=[])})

        def for_role(self, role):
            return self.fake.for_role(role)

    report = await run([case], Settings(_env_file=None), Counting())
    assert report[0]["ok"], report[0]["problems"]
    assert summary(report)["pass_rate"] == 1 and report[0]["llm_calls"] >= 3
    assert evaluate(case, {"intents": []}, None, None, 3)

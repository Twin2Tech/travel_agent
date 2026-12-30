"""Агрегатор: собирает факты субагентов в один ответ. Здесь же обрабатывается small talk."""
from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ml_service.core.logging import get_logger
from ml_service.graph.nodes.preference_review import actual_context, changed_trip
from ml_service.graph.prompting import format_context, format_history, today_line
from ml_service.graph.render import DOMAIN_RU, render_output, ru_date, rub
from ml_service.graph.state import GraphState, SubAgentOutput
from ml_service.llm.gateway import LLMGateway
from ml_service.tools.domains import WRITE_TOOLS

log = get_logger("aggregator")

_PROMPT = """Ты — ассистент, который помогает планировать путешествия. Собери из фактов внутренних агентов один
связный ответ на <latest_message>. Пиши по-русски, дружелюбно и коротко, на «вы».

Правила:
1. Цены, даты, рейсы, отели и рейтинги бери только из <facts> и переписывай без изменений: не округляй,
   не складывай и не вычисляй новые суммы и разницы. Денег, которых нет в фактах, не называй.
   Билеты, поезда, отели и план, которых нет в <facts> или <current_trip>, не описывай даже в общих чертах. Если просьба
   осталась без фактов, честно скажи, что она пока не выполнена, и попроси повторить её отдельным сообщением.
2. Статус блока решает, что можно утверждать: «сохранено» — можно сказать, что сделано; «только чтение» — ничего не
   сохранялось; «отказ» и «ошибка» — прямо скажи, что не получилось, и передай причину и подсказки;
   если в отказе назван самый дешёвый вариант, обязательно приведи его сумму;
   «нужно уточнение» — задай вопрос из блока и не говори, что что-то сделано.
3. План в <facts> — действующий, уже после изменения; в <dialogue_history> планы могут быть устаревшими, не бери их.
   План поездки показывай списком: туда, обратно, отель, итого и остаток бюджета. Если план изменился, начни с того,
   что поменялось и как изменилась стоимость. Затем предложи до двух альтернатив, если они есть.
4. Результаты поиска показывай нумерованным списком в том же порядке, что в фактах.
   Предпросмотр подавай как возможный вариант: прямо скажи, что план пока не изменён, и предложи применить вариант.
   У туров поставщика сохраняй статус цены, пометки «не проверено» и ссылки. У справочных данных называй источник.
5. Замечания из <review> обязательно передай. Не утверждай сам, что предпочтение соблюдено, если факты этого не показывают
   (например, что в отеле нет аллергенов).
6. Ты подбираешь и сохраняешь план, но ничего не бронируешь и не покупаешь. Не утверждай обратного,
   не пиши «забронирован» и не предлагай забронировать.
   Связаться с отелем или перевозчиком ты тоже не можешь: не пиши «я уточнил», «уточню»,
   «проверю у отеля» — попроси уточнить самого пользователя.
7. Не показывай id, JSON, названия инструментов и внутренних агентов.
8. Фактов нет — это разговор: ответь по-человечески и подскажи, чем можешь помочь: собрать группу и её предпочтения,
   подобрать билеты, отель или тур под бюджет, изменить план. Запрос не о путешествиях вежливо отклони.
Разметка — простой Markdown: списки и жирный текст, без таблиц и заголовков."""

_REASONS_RU = {
    "empty": "ответ пустой",
    "internal_leak": "в ответе есть служебные данные: id, JSON или названия инструментов",
    "unsupported_price": "в ответе есть суммы, которых нет в фактах",
    "unsupported_date": "в ответе есть даты, которых нет в фактах; даты бери из <facts>, изменение к ним уже применено",
    "false_write_claim": "сказано, что данные сохранены или изменены, хотя этого не было",
    "false_booking_claim": "сказано о бронировании или покупке, а этого не происходит",
    "false_contact_claim": "сказано, что ты связался или свяжешься с отелем либо перевозчиком, а ты этого не можешь",
    "stale_plan": "нет новой итоговой суммы: показан не действующий план из фактов",
    "missing_refusal": "не сказано, что операция не выполнена",
    "missing_minimum": "не названа сумма самого дешёвого возможного варианта из фактов",
}


def make_aggregator_node(gateway: LLMGateway):
    async def aggregator(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        facts = facts_block(state)
        notes = "\n".join(f"- {note}" for note in state.get("review_notes") or []) or "нет"
        request = (
            f"{today_line(config)}\n\n{format_context(actual_context(state))}\n\n"
            f"<dialogue_history read_only=\"true\">\n{format_history(state.get('history') or [])}\n"
            f"</dialogue_history>\n\n<facts>\n{facts or 'нет'}\n</facts>\n\n<review>\n{notes}\n</review>\n\n"
            f"<latest_message>\n{state['user_text']}\n</latest_message>{_outcome(state)}"
        )
        reasons = state.get("validation_reasons") or []
        if reasons:
            request += (
                f"\n\nПрошлая версия ответа отклонена: {'; '.join(_REASONS_RU[r] for r in reasons)}. "
                f"Перепиши без этой ошибки.\n<rejected>\n{state.get('answer')}\n</rejected>"
            )
        try:
            reply = await gateway.invoke(
                gateway.for_role("aggregator"), [SystemMessage(_PROMPT), HumanMessage(request)], config
            )
            answer = reply.text.strip()
        except Exception as exc:
            if not facts:
                raise
            # Работа уже сделана — отдаём факты как есть, а не ошибку.
            log.exception("aggregator_llm_failed", error_type=type(exc).__name__)
            answer = plain_answer(state)
        return {"answer": answer, "regen_attempted": bool(reasons)}

    return aggregator


def _outcome(state: GraphState) -> str:
    """Итог хода рядом с просьбой: иначе модель применяет «сдвинь на неделю» к уже сдвинутым датам ещё раз."""
    trip = changed_trip(state)
    if trip is None:
        return ""
    plan = trip["plan"]
    return (
        f"\n\nЭту просьбу ты выполнил только что, результат — в <facts>. Начни с того, что сделано и что изменилось (отель, "
        f"билеты, на сколько дешевле или дороже), и не пиши, что так «уже» было. Действующий план: "
        f"{ru_date(plan['date_from'])} — {ru_date(plan['date_to'])}, итого {rub(plan['total'])}: назови эти даты и сумму, "
        f"ничего не сдвигай и не пересчитывай."
    )


def status_of(output: SubAgentOutput) -> str:
    results = output.get("results") or []
    if output.get("needs_clarification"):
        return "нужно уточнение"
    if any(r["ok"] and r["op"] in WRITE_TOOLS for r in results):
        return "сохранено" if output.get("ok") else "сохранено частично"
    if output.get("error"):
        return "ошибка"
    if not output.get("ok"):
        return "отказ"
    return "только чтение"


def facts_block(state: GraphState) -> str:
    blocks = []
    for domain, output in (state.get("subagent_outputs") or {}).items():
        parts = [f"## {DOMAIN_RU[domain]} — статус: {status_of(output)}", render_output(output)]
        if output.get("summary_ru"):
            parts.append(f"Комментарий агента: {output['summary_ru']}")
        blocks.append("\n".join(part for part in parts if part))
    return "\n\n".join(blocks)


def plain_answer(state: GraphState) -> str:
    """Ответ без LLM: только проверенные факты бэкенда."""
    blocks = []
    for domain, output in (state.get("subagent_outputs") or {}).items():
        body = render_output(output)
        if not body:
            use_summary = output.get("needs_clarification") or domain == "advisor"
            body = (use_summary and output.get("summary_ru")) or "Не получилось выполнить, попробуйте ещё раз."
        blocks.append(f"**{DOMAIN_RU[domain]}**\n{body}")
    if notes := state.get("review_notes"):
        blocks.append("**Обратите внимание**\n" + "\n".join(f"- {note}" for note in notes))
    return "\n\n".join(blocks) or "Расскажите, куда и когда хотите поехать, — подберу билеты и отель под ваш бюджет."

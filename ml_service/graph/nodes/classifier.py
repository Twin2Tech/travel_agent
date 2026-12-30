"""Классификатор интентов: один вызов LLM со строгой схемой."""
from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from ml_service.core.logging import get_logger
from ml_service.graph.prompting import format_history
from ml_service.graph.requirements import is_hypothetical, required_params
from ml_service.graph.state import GraphState, Intent, intents_to_routes
from ml_service.llm.gateway import LLMGateway

log = get_logger("classifier")

_PROMPT = """# Роль
Ты — классификатор интентов ассистента, который планирует путешествия.

# Контракт
Классифицируй только текст внутри <latest_message>. <dialogue_history> — справка: по ней понимай ссылки
(«этот отель», «второй вариант», «верни как было») и ответы на вопросы ассистента, но не создавай задач
из уже обсуждённого. Разбей сообщение на части и для каждой отдельной просьбы или факта добавь запись в tasks со своим
интентом. Пройди сообщение до последнего слова: ни одну часть не теряй и не объединяй разные интенты.

# Интенты
- travelers_update: добавить, изменить или удалить путешественника; сообщить устойчивое предпочтение или
  ограничение человека либо группы («жена не переносит ночные рейсы», «у сына аллергия», «мы любим море»).
- travelers_query: вопрос о сохранённых путешественниках и их предпочтениях.
- trip_create: спланировать НОВУЮ поездку, подобрать билеты и отель вместе, уложиться в бюджет;
  а также ответ на уточняющий вопрос ассистента при планировании новой поездки.
- trip_update: изменить уже спланированную поездку: даты, бюджет, состав, направление, требования к билетам
  или отелю, «подешевле», «покомфортнее», «возьми второй отель», «верни как было».
- trip_preview: гипотетический вопрос об изменении готовой поездки без просьбы менять её («а если…»,
  «что будет, если…», «покажи, но не меняй»).
- trip_query: показать сохранённый план или список поездок, вопрос по его содержанию.
- trip_delete: удалить сохранённую поездку.
- ticket_search: только найти билеты или узнать их цены, без планирования.
- hotel_search: только найти отели или узнать цены.
- tour_search: найти готовые туры (пакеты) или экскурсии.
- travel_advice: общий совет: что посмотреть, когда ехать, что взять, документы, климат.
- small_talk: приветствие, благодарность, болтовня.
- unknown: запрос не о путешествиях.

# Приоритеты
- Если план уже есть и человек меняет условия — trip_update, а не trip_create. Новое направление вместе со
  словами «ещё одна поездка», «новая поездка» — trip_create.
- Разовое условие поездки («на этот раз без Миши», «хочу отель с бассейном в этой поездке») — trip_update или
  trip_create, без travelers_update. Постоянное свойство человека — travelers_update.
- Если устойчивое предпочтение названо вместе с просьбой о плане, верни обе задачи.
- Поиск без просьбы изменить план — ticket_search / hotel_search / tour_search.
- Если есть содержательная задача, не добавляй small_talk и unknown.

# Примеры
- «Хотим в Сочи с 10 по 17 июня, бюджет 150 тысяч» -> trip_create
- «Добавь мою маму, ей 62, не любит самолёты» -> travelers_update
- «Со мной едет мама, она не ест мясо. Спланируй Казань на выходные» -> travelers_update, trip_create
- «А если бюджет 100 тысяч?» при готовом плане -> trip_preview
- «Давай, применяй этот вариант» после предпросмотра -> trip_update
- «Сдвинь на неделю и убери пересадки» -> trip_update
- «Верни предыдущий вариант» -> trip_update
- «Мы поедем на поезде» при готовом плане -> trip_update, даже если в плане уже поезд
- «Сколько стоят билеты в Стамбул 5 мая?» -> ticket_search
- «Я Пётр, не ем мясо. Подбери поездку в Казань с 3 по 5 мая» -> travelers_update, trip_create
- «Какие экскурсии есть в Калининграде и что взять с собой?» -> tour_search, travel_advice
- «Что у нас по плану?» -> trip_query
- «Из Москвы» в ответ на «Откуда вы поедете?» -> trip_create"""


class Task(BaseModel):
    text: str = Field(description="Часть сообщения с одной просьбой или фактом")
    intent: Intent = Field(description="Интент этой части")


class ClassifierOutput(BaseModel):
    """Последнее сообщение пользователя, разобранное на задачи."""

    tasks: list[Task] = Field(min_length=1, description="Все просьбы и факты сообщения, каждая отдельной записью")

    @property
    def intents(self) -> list[Intent]:
        return [task.intent for task in self.tasks]


def make_classifier_node(gateway: LLMGateway):
    async def classifier(state: GraphState, config: RunnableConfig) -> dict[str, Any]:
        trip = "есть" if (state.get("context") or {}).get("trip") else "нет"
        envelope = (
            f"Сохранённый план поездки: {trip}.\n\n"
            f"<dialogue_history read_only=\"true\">\n{format_history(state.get('history') or [])}\n"
            f"</dialogue_history>\n\n<latest_message>\n{state['user_text']}\n</latest_message>"
        )
        parsed = await gateway.structured(
            "classifier", ClassifierOutput, [SystemMessage(_PROMPT), HumanMessage(envelope)], config
        )
        # Менять нечего, если поездки нет: «из Москвы, с 5 по 7» — это ещё сбор данных для нового плана.
        found = parsed.intents if trip == "есть" else [
            "trip_create" if intent in ("trip_update", "trip_preview") else intent for intent in parsed.intents
        ]
        # «Мы поедем на поезде» при плане с поездом модель принимает за вопрос, и условие не сохраняется.
        if trip == "есть" and "trip_query" in found and required_params(state, {}, update=True):
            found = ["trip_update" if intent == "trip_query" else intent for intent in found]
        if trip == "есть" and is_hypothetical(state["user_text"]):
            found = ["trip_preview" if intent in ("trip_update", "trip_query") else intent for intent in found]
        intents = list(dict.fromkeys(found))
        routes = intents_to_routes(intents)
        log.info("classifier_resolved", intents=intents, routes=routes)
        return {"intents": intents, "routes": routes}

    return classifier

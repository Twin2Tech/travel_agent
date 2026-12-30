"""MCP-сервер: инструменты агента поверх доменных сервисов.

`user_id` приходит в query-строке подключения, а не аргументом тула: модель не может
ни назвать, ни подменить чужого пользователя. Пишущие тулы возвращают
{"applied": bool, "notices": [{severity, code, message}], ...}.
"""
from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Any, Literal

from mcp.server.fastmcp import Context, FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import Field
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from core_service import auth
from core_service.db import Sessions, WriteReceipt, utcnow
from core_service.schemas import (
    Amenity,
    BusinessError,
    ItemKind,
    Meal,
    Priority,
    Transport,
    TripParams,
    notice,
)
from core_service.services import catalog, travelers, trips
from core_service.services.offers import OfferService

Call = tuple[str, dict[str, Any]]
_CALL: ContextVar[Call | None] = ContextVar("mcp_call", default=None)

Op = Callable[[AsyncSession, int, date], Awaitable[dict[str, Any]]]

TravelerIds = Annotated[
    list[int] | None, Field(description="id путешественников, которые едут. Не указывай, если едет вся группа")
]
Adults = Annotated[int | None, Field(description="Число взрослых — только если едут люди без сохранённых профилей")]
Children = Annotated[int | None, Field(description="Число детей 2–11 лет — только вместе с adults")]
Budget = Annotated[int | None, Field(description="Общий бюджет на всю группу в рублях, целое число")]
DateFrom = Annotated[date, Field(description="Дата начала поездки, ГГГГ-ММ-ДД")]
DateTo = Annotated[date, Field(description="Дата возвращения, ГГГГ-ММ-ДД")]
PriorityArg = Annotated[
    Priority | None, Field(description="cheap — подешевле, balanced — цена/качество, comfort — покомфортнее")
]
Flex = Annotated[int | None, Field(description="На сколько дней можно сдвинуть даты, от 0 до 3")]
TransportArg = Annotated[Transport | None, Field(description="avia — самолёт, train — поезд, any — любой")]
Direct = Annotated[bool | None, Field(description="true — только без пересадок")]
NoNight = Annotated[
    bool | None, Field(description="true — без отправления и прибытия с 00:00 до 06:00 и без перелётов через ночь")
]
Baggage = Annotated[bool | None, Field(description="true — багаж должен входить в цену")]
Stars = Annotated[int | None, Field(description="Минимум звёзд отеля, 1–5; 0 снимает ограничение")]
Rating = Annotated[float | None, Field(description="Минимальный рейтинг отеля, 0–10; 0 снимает ограничение")]
CenterKm = Annotated[float | None, Field(description="Максимум километров до центра; 0 снимает ограничение")]
MealArg = Annotated[
    Meal | None,
    Field(description="Минимальное питание: none, breakfast (завтрак), half_board (полупансион), all_inclusive"),
]
Amenities = Annotated[
    list[Amenity] | None,
    Field(description="Обязательные удобства отеля. При изменении передавай полный новый список, [] снимает требование"),
]
Preferred = Annotated[
    list[Amenity] | None,
    Field(description="Желательные, но необязательные удобства отеля: дают бонус, но не отсекают варианты"),
]
Revision = Annotated[int | None, Field(description="Служебное поле: не указывай")]
TripId = Annotated[int | None, Field(description="id поездки. Не указывай для текущей (последней) поездки")]


def build_mcp(
    get_sessions: Callable[[], Sessions], get_offers: Callable[[], OfferService] | None = None, secret: str = "",
) -> FastMCP:
    mcp = FastMCP(
        "travel-core",
        stateless_http=True,
        json_response=True,
        streamable_http_path="/",
        # Сервис внутренний, к нему ходят и по имени контейнера — список Host не ограничиваем.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    async def read(ctx: Context, op: Op) -> dict[str, Any]:
        user_id, today = _request_context(ctx, secret)
        async with get_sessions()() as db:
            try:
                return await op(db, user_id, today)
            except BusinessError as exc:
                return {"notices": [notice("error", exc.code, exc.message)], **exc.extra}

    async def write(ctx: Context, op: Op) -> dict[str, Any]:
        user_id, today = _request_context(ctx, secret)
        key = _receipt_key(ctx, user_id)
        try:
            async with get_sessions().begin() as db:  # при отказе транзакция откатывается
                if key and (done := await db.get(WriteReceipt, key)):
                    return done.response
                result = await op(db, user_id, today)
                response = {"applied": True, "notices": [], **result}
                if key:
                    await db.execute(delete(WriteReceipt).where(WriteReceipt.created_at < utcnow() - timedelta(days=1)))
                    db.add(WriteReceipt(key=key, user_id=user_id, response=response))
        except BusinessError as exc:
            return {"applied": False, "notices": [notice("error", exc.code, exc.message)], **exc.extra}
        return response

    async def external(ctx: Context, op: Callable[[OfferService, int, date], Awaitable[dict[str, Any]]]) -> dict[str, Any]:
        """Операции с внешним поставщиком сами управляют короткими сессиями БД."""
        user_id, today = _request_context(ctx, secret)
        try:
            if get_offers is None:
                raise BusinessError("SOURCE_DISABLED", "Поставщик предложений не настроен.")
            return await op(get_offers(), user_id, today)
        except BusinessError as exc:
            return {"notices": [notice("error", exc.code, exc.message)], **exc.extra}

    # --- Путешественники ---

    @mcp.tool()
    async def traveler_list(ctx: Context) -> dict[str, Any]:
        """Группа пользователя: путешественники, возраст и комментарии-предпочтения с их id."""
        return await read(ctx, travelers.list_group)

    @mcp.tool()
    async def traveler_create(
        ctx: Context,
        name: Annotated[str, Field(description="Имя; если не названо — кем приходится, например «Мама»")],
        relation: Annotated[str, Field(description="Кем приходится пользователю: я, жена, сын, друг")] = "",
        birth_date: Annotated[date | None, Field(description="Дата рождения, ГГГГ-ММ-ДД, если известна")] = None,
        age: Annotated[int | None, Field(description="Возраст полных лет, если дата рождения не названа")] = None,
        comments: Annotated[
            list[str] | None, Field(description="Предпочтения и ограничения этого человека, по одному на строку")
        ] = None,
    ) -> dict[str, Any]:
        """Добавить путешественника в группу вместе с его предпочтениями."""

        async def op(db: AsyncSession, user_id: int, today: date) -> dict[str, Any]:
            created = await travelers.create(
                db, user_id, name=name, relation=relation, birth_date=birth_date or _birth_from_age(age, today),
                comments=comments or [], today=today,
            )
            return {"traveler": {"id": created.id, "name": created.name}, "comments": comments or []}

        return await write(ctx, op)

    @mcp.tool()
    async def traveler_update(
        ctx: Context,
        traveler_id: Annotated[int, Field(description="id путешественника из контекста группы")],
        name: Annotated[str | None, Field(description="Новое имя")] = None,
        relation: Annotated[str | None, Field(description="Кем приходится пользователю")] = None,
        birth_date: Annotated[date | None, Field(description="Дата рождения, ГГГГ-ММ-ДД")] = None,
        age: Annotated[int | None, Field(description="Возраст полных лет, если дата рождения не названа")] = None,
    ) -> dict[str, Any]:
        """Исправить имя, родство или возраст путешественника. Предпочтения меняются отдельными тулами."""

        async def op(db: AsyncSession, user_id: int, today: date) -> dict[str, Any]:
            updated = await travelers.update(
                db, user_id, traveler_id, name=name, relation=relation,
                birth_date=birth_date or _birth_from_age(age, today), today=today,
            )
            return {"traveler": {"id": updated.id, "name": updated.name}}

        return await write(ctx, op)

    @mcp.tool()
    async def traveler_delete(
        ctx: Context, traveler_id: Annotated[int, Field(description="id путешественника из контекста группы")]
    ) -> dict[str, Any]:
        """Удалить путешественника из группы насовсем. Чтобы не брать его в одну поездку, меняй поездку."""

        async def op(db: AsyncSession, user_id: int, _: date) -> dict[str, Any]:
            return {"deleted": await travelers.delete(db, user_id, traveler_id)}

        return await write(ctx, op)

    @mcp.tool()
    async def preference_add(
        ctx: Context,
        text: Annotated[str, Field(description="Предпочтение или ограничение словами пользователя")],
        traveler_id: Annotated[
            int | None, Field(description="id путешественника; не указывай, если относится ко всей группе")
        ] = None,
    ) -> dict[str, Any]:
        """Записать устойчивое предпочтение или ограничение комментарием."""

        async def op(db: AsyncSession, user_id: int, _: date) -> dict[str, Any]:
            comment = await travelers.add_comment(db, user_id, text=text, traveler_id=traveler_id)
            return {"comment": {"id": comment.id, "text": comment.text}}

        return await write(ctx, op)

    @mcp.tool()
    async def preference_delete(
        ctx: Context, comment_id: Annotated[int, Field(description="id комментария из контекста группы")]
    ) -> dict[str, Any]:
        """Удалить устаревшее предпочтение. Чтобы заменить — удали старое и добавь новое."""

        async def op(db: AsyncSession, user_id: int, _: date) -> dict[str, Any]:
            return {"deleted": await travelers.delete_comment(db, user_id, comment_id)}

        return await write(ctx, op)

    # --- Поиск ---

    @mcp.tool()
    async def ticket_search(
        ctx: Context,
        origin: Annotated[str, Field(description="Город отправления")],
        destination: Annotated[str, Field(description="Город прибытия")],
        date: Annotated[date, Field(description="Дата отправления, ГГГГ-ММ-ДД")],
        flex_days: Flex = None,
        transport: TransportArg = None,
        direct_only: Direct = None,
        no_night: NoNight = None,
        baggage: Baggage = None,
        max_price: Annotated[int | None, Field(description="Максимум рублей за всю группу")] = None,
        sort: Annotated[Literal["price", "duration", "depart"], Field(description="Сортировка")] = "price",
        traveler_ids: TravelerIds = None,
        adults: Adults = None,
        children: Children = None,
    ) -> dict[str, Any]:
        """Найти билеты в одну сторону с ценой на всю группу. Для дороги обратно вызови ещё раз с обменом городов."""

        async def op(db: AsyncSession, user_id: int, today: date) -> dict[str, Any]:
            a, b = catalog.require_city(origin), catalog.require_city(destination)
            party, _ = await travelers.resolve_party(
                db, user_id, traveler_ids=traveler_ids or [], adults=adults or 0, children=children or 0, on=date
            )
            params = _filters(
                date, flex_days=min(max(flex_days or 0, 0), 3), transport=transport, direct_only=direct_only,
                no_night=no_night, baggage=baggage,
            )
            return await catalog.search_tickets(
                db, origin=a, destination=b, day=date, params=params, party=party, max_price=max_price or 0,
                sort=sort, today=today,
            )

        return await read(ctx, op)

    @mcp.tool()
    async def hotel_search(
        ctx: Context,
        city: Annotated[str, Field(description="Город")],
        date_from: Annotated[date, Field(description="Заезд, ГГГГ-ММ-ДД")],
        date_to: Annotated[date, Field(description="Выезд, ГГГГ-ММ-ДД")],
        hotel_min_stars: Stars = None,
        hotel_min_rating: Rating = None,
        hotel_max_center_km: CenterKm = None,
        meal: MealArg = None,
        amenities: Amenities = None,
        max_total: Annotated[int | None, Field(description="Максимум рублей за всё проживание группы")] = None,
        sort: Annotated[Literal["price", "rating", "center"], Field(description="Сортировка")] = "price",
        traveler_ids: TravelerIds = None,
        adults: Adults = None,
        children: Children = None,
    ) -> dict[str, Any]:
        """Найти отели в городе с ценой за всё проживание группы."""

        async def op(db: AsyncSession, user_id: int, _: date) -> dict[str, Any]:
            nights = (date_to - date_from).days
            if not 1 <= nights <= trips.MAX_NIGHTS:
                raise BusinessError("BAD_DURATION", f"Проживание должно длиться от 1 до {trips.MAX_NIGHTS} ночей.")
            party, _ids = await travelers.resolve_party(
                db, user_id, traveler_ids=traveler_ids or [], adults=adults or 0, children=children or 0, on=date_from
            )
            params = _filters(
                date_from, hotel_min_stars=hotel_min_stars, hotel_min_rating=hotel_min_rating,
                hotel_max_center_km=hotel_max_center_km, meal=meal, amenities=amenities,
            )
            return await catalog.search_hotels(
                db, city=catalog.require_city(city), nights=nights, params=params, party=party,
                max_total=max_total or 0, sort=sort,
            )

        return await read(ctx, op)

    @mcp.tool()
    async def tour_search(
        ctx: Context,
        kind: Annotated[
            Literal["package", "excursion"],
            Field(description="package — тур с перелётом и отелем, excursion — экскурсия на месте"),
        ],
        destination: Annotated[str | None, Field(description="Город; не указывай, если пользователь выбирает куда")] = None,
        origin: Annotated[str | None, Field(description="Город вылета, только для package")] = None,
        start_from: Annotated[date | None, Field(description="Самая ранняя дата вылета, ГГГГ-ММ-ДД")] = None,
        start_to: Annotated[date | None, Field(description="Самая поздняя дата вылета, ГГГГ-ММ-ДД")] = None,
        nights: Annotated[int | None, Field(description="Число ночей: пакеты бывают на 5, 7 и 10")] = None,
        max_total: Annotated[int | None, Field(description="Максимум рублей за всю группу")] = None,
        traveler_ids: TravelerIds = None,
        adults: Adults = None,
        children: Children = None,
    ) -> dict[str, Any]:
        """Найти пакетные туры или экскурсии с ценой на всю группу."""

        async def op(db: AsyncSession, user_id: int, today: date) -> dict[str, Any]:
            party, _ = await travelers.resolve_party(
                db, user_id, traveler_ids=traveler_ids or [], adults=adults or 0, children=children or 0,
                on=start_from or today,
            )
            return await catalog.search_tours(
                db, kind=kind, destination=catalog.require_city(destination) if destination else None,
                origin=catalog.require_city(origin) if origin else None, start=start_from, end=start_to,
                nights=nights or 0, max_total=max_total or 0, party=party, today=today,
            )

        return await read(ctx, op)

    # --- Поездка ---

    @mcp.tool()
    async def trip_plan_options(
        ctx: Context,
        origin: Annotated[str, Field(description="Город отправления")],
        destination: Annotated[str, Field(description="Куда едут")],
        date_from: DateFrom,
        date_to: DateTo,
        budget: Budget = None,
        priority: PriorityArg = None,
        flex_days: Flex = None,
        transport: TransportArg = None,
        direct_only: Direct = None,
        no_night: NoNight = None,
        baggage: Baggage = None,
        hotel_min_stars: Stars = None,
        hotel_min_rating: Rating = None,
        hotel_max_center_km: CenterKm = None,
        meal: MealArg = None,
        amenities: Amenities = None,
        preferred_amenities: Preferred = None,
        traveler_ids: TravelerIds = None,
        adults: Adults = None,
        children: Children = None,
    ) -> dict[str, Any]:
        """Прикинуть до 3 оптимальных вариантов «билеты + отель» или пакет, НЕ сохраняя поездку."""
        raw = _given(locals())
        return await read(ctx, lambda db, user_id, today: trips.options(db, user_id, raw, today))

    @mcp.tool()
    async def trip_plan_create(
        ctx: Context,
        origin: Annotated[str, Field(description="Город отправления")],
        destination: Annotated[str, Field(description="Куда едут")],
        date_from: DateFrom,
        date_to: DateTo,
        budget: Budget = None,
        priority: PriorityArg = None,
        flex_days: Flex = None,
        transport: TransportArg = None,
        direct_only: Direct = None,
        no_night: NoNight = None,
        baggage: Baggage = None,
        hotel_min_stars: Stars = None,
        hotel_min_rating: Rating = None,
        hotel_max_center_km: CenterKm = None,
        meal: MealArg = None,
        amenities: Amenities = None,
        preferred_amenities: Preferred = None,
        traveler_ids: TravelerIds = None,
        adults: Adults = None,
        children: Children = None,
    ) -> dict[str, Any]:
        """Подобрать оптимальный план поездки под бюджет и требования и сохранить его."""
        raw = _given(locals())
        return await write(ctx, lambda db, user_id, today: trips.create(db, user_id, raw, today))

    @mcp.tool()
    async def trip_plan_update(
        ctx: Context,
        trip_id: TripId = None,
        origin: Annotated[str | None, Field(description="Новый город отправления")] = None,
        destination: Annotated[str | None, Field(description="Новое направление")] = None,
        date_from: Annotated[
            date | None, Field(description="Новая дата начала; без date_to длительность сохраняется")
        ] = None,
        date_to: Annotated[date | None, Field(description="Новая дата возвращения")] = None,
        budget: Budget = None,
        remove_budget: Annotated[bool, Field(description="true — снять ограничение бюджета")] = False,
        priority: PriorityArg = None,
        flex_days: Flex = None,
        transport: TransportArg = None,
        direct_only: Direct = None,
        no_night: NoNight = None,
        baggage: Baggage = None,
        hotel_min_stars: Stars = None,
        hotel_min_rating: Rating = None,
        hotel_max_center_km: CenterKm = None,
        meal: MealArg = None,
        amenities: Amenities = None,
        preferred_amenities: Preferred = None,
        traveler_ids: Annotated[
            list[int] | None, Field(description="Полный новый состав поездки: id всех, кто едет")
        ] = None,
        adults: Adults = None,
        children: Children = None,
        keep: Annotated[
            list[ItemKind] | None,
            Field(description="Что пользователь просит не менять: outbound — билет туда, return — обратно, hotel — отель. "
                              "Закрепление запоминается и действует при следующих изменениях"),
        ] = None,
        release: Annotated[
            list[ItemKind] | None, Field(description="Что из закреплённого пользователь снова разрешил менять")
        ] = None,
        expected_revision: Revision = None,
    ) -> dict[str, Any]:
        """Изменить условия поездки и перепланировать её. Передавай только то, что меняется."""
        patch = _given(locals(), skip={"trip_id", "keep", "release", "remove_budget"})
        if remove_budget:
            patch["budget"] = None
        return await write(ctx, lambda db, user_id, today: trips.update(
            db, user_id, trip_id, patch, keep or [], today, release or [], expected_revision
        ))

    @mcp.tool()
    async def trip_preview(
        ctx: Context,
        trip_id: TripId = None,
        origin: Annotated[str | None, Field(description="Новый город отправления")] = None,
        destination: Annotated[str | None, Field(description="Новое направление")] = None,
        date_from: Annotated[date | None, Field(description="Новая дата начала, длительность сохраняется")] = None,
        date_to: Annotated[date | None, Field(description="Новая дата окончания")] = None,
        budget: Budget = None,
        remove_budget: Annotated[bool, Field(description="true — снять ограничение бюджета")] = False,
        priority: PriorityArg = None,
        flex_days: Flex = None,
        transport: TransportArg = None,
        direct_only: Direct = None,
        no_night: NoNight = None,
        baggage: Baggage = None,
        hotel_min_stars: Stars = None,
        hotel_min_rating: Rating = None,
        hotel_max_center_km: CenterKm = None,
        meal: MealArg = None,
        amenities: Amenities = None,
        preferred_amenities: Preferred = None,
        traveler_ids: Annotated[list[int] | None, Field(description="Полный новый состав поездки")] = None,
        adults: Adults = None,
        children: Children = None,
        keep: Annotated[list[ItemKind] | None, Field(description="Что не менять: outbound, return, hotel")] = None,
        release: Annotated[list[ItemKind] | None, Field(description="Что из закреплённого можно менять")] = None,
    ) -> dict[str, Any]:
        """Показать, как изменится поездка при новых условиях, НЕ меняя сохранённый план. Для вопросов «а если…»."""
        patch = _given(locals(), skip={"trip_id", "keep", "release", "remove_budget"})
        if remove_budget:
            patch["budget"] = None
        user_id, today = _request_context(ctx, secret)
        try:
            async with get_sessions().begin() as db:
                return await trips.preview(db, user_id, trip_id, patch, keep or [], today, release or [])
        except BusinessError as exc:
            return {"notices": [notice("error", exc.code, exc.message)], **exc.extra}

    @mcp.tool()
    async def trip_preview_apply(
        ctx: Context,
        preview_id: Annotated[int, Field(description="id предпросмотра из истории")],
        option: Annotated[int, Field(description="Номер выбранного варианта, начиная с 1")] = 1,
    ) -> dict[str, Any]:
        """Применить к поездке вариант из предпросмотра, который выбрал пользователь."""
        return await write(ctx, lambda db, user_id, today: trips.apply_preview(db, user_id, preview_id, option, today))

    @mcp.tool()
    async def trip_item_replace(
        ctx: Context,
        kind: Annotated[
            ItemKind, Field(description="Что заменить: outbound — билет туда, return — билет обратно, hotel — отель")
        ],
        ref_id: Annotated[int, Field(description="id выбранного билета или отеля из результатов поиска")],
        trip_id: TripId = None,
        expected_revision: Revision = None,
    ) -> dict[str, Any]:
        """Поставить в план конкретный билет или отель, который выбрал пользователь."""
        return await write(
            ctx, lambda db, user_id, today: trips.replace_item(db, user_id, trip_id, kind, ref_id, today, expected_revision)
        )

    @mcp.tool()
    async def trip_rollback(ctx: Context, trip_id: TripId = None, expected_revision: Revision = None) -> dict[str, Any]:
        """Отменить последнее изменение поездки и вернуть предыдущую версию плана."""
        return await write(ctx, lambda db, user_id, _: trips.rollback(db, user_id, trip_id, expected_revision))

    @mcp.tool()
    async def trip_get(ctx: Context, trip_id: TripId = None) -> dict[str, Any]:
        """Показать сохранённый план поездки."""

        async def op(db: AsyncSession, user_id: int, _: date) -> dict[str, Any]:
            return {"trip": await trips.view(db, await trips.get(db, user_id, trip_id))}

        return await read(ctx, op)

    @mcp.tool()
    async def trip_list(ctx: Context) -> dict[str, Any]:
        """Список сохранённых поездок пользователя; первая — текущая."""

        async def op(db: AsyncSession, user_id: int, _: date) -> dict[str, Any]:
            return {"trips": await trips.list_trips(db, user_id)}

        return await read(ctx, op)

    @mcp.tool()
    async def trip_delete(
        ctx: Context, trip_id: Annotated[int, Field(description="id поездки, которую удалить")]
    ) -> dict[str, Any]:
        """Удалить сохранённую поездку."""

        async def op(db: AsyncSession, user_id: int, _: date) -> dict[str, Any]:
            return {"deleted": await trips.delete(db, user_id, trip_id)}

        return await write(ctx, op)

    # --- Предложения поставщиков ---

    @mcp.tool()
    async def offer_search(
        ctx: Context,
        origin: Annotated[str, Field(description="Город вылета")],
        destination: Annotated[str, Field(description="Курорт, город или страна отдыха")],
        date_from: Annotated[date, Field(description="Самая ранняя дата вылета, ГГГГ-ММ-ДД")],
        date_to: Annotated[date | None, Field(description="Самая поздняя дата вылета, до 14 дней после date_from")] = None,
        nights: Annotated[int, Field(description="Число ночей")] = 7,
        budget: Budget = None,
        hotel_min_stars: Stars = None,
        meal: MealArg = None,
        no_night: NoNight = None,
        baggage: Baggage = None,
        traveler_ids: TravelerIds = None,
        adults: Adults = None,
        children: Children = None,
    ) -> dict[str, Any]:
        """Найти пакетные туры у поставщика с ценой на группу и проверкой обязательных условий."""
        return await external(ctx, lambda svc, user_id, today: svc.search(
            user_id, today, origin=origin, destination=destination, date_from=date_from, date_to=date_to or date_from,
            nights=nights, traveler_ids=traveler_ids or [], adults=adults or 0, children=children or 0,
            budget=budget or None, min_stars=hotel_min_stars or 0, meal=meal or "none", no_night=bool(no_night),
            baggage=bool(baggage),
        ))

    @mcp.tool()
    async def offer_recheck(
        ctx: Context, offer_id: Annotated[int, Field(description="id предложения из результатов поиска туров у поставщика")]
    ) -> dict[str, Any]:
        """Перепроверить у поставщика цену и условия выбранного тура и получить ссылку на него."""
        return await external(ctx, lambda svc, user_id, _: svc.recheck(user_id, offer_id))

    @mcp.tool()
    async def flight_price_hints(
        ctx: Context,
        origin: Annotated[str, Field(description="Город вылета")],
        destination: Annotated[str, Field(description="Город прилёта")],
        month: Annotated[date, Field(description="Любая дата нужного месяца, ГГГГ-ММ-ДД")],
    ) -> dict[str, Any]:
        """Ориентировочные рыночные цены авиабилетов на месяц по данным прошлых поисков."""
        return await external(ctx, lambda svc, *_: svc.flight_prices(origin, destination, month))

    for tool in mcp._tool_manager.list_tools():
        tool.parameters = simplify_schema(tool.parameters)
        tool.fn = _tracked(tool.name, tool.fn)
    return mcp


def _tracked(name: str, fn: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    @functools.wraps(fn)
    async def wrapper(**kwargs: Any) -> Any:
        args = {k: v for k, v in kwargs.items() if k != "ctx" and v is not None}
        token = _CALL.set((name, args))
        try:
            return await fn(**kwargs)
        finally:
            _CALL.reset(token)

    return wrapper


def _receipt_key(ctx: Context, user_id: int) -> str | None:
    request = ctx.request_context.request
    request_id = request.query_params.get("request_id") if request is not None else None
    call = _CALL.get()
    if not request_id or call is None:
        return None
    raw = json.dumps([user_id, request_id, *call], ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def simplify_schema(node: Any) -> Any:
    """Убрать `anyOf: [T, null]` и служебные title/default: GigaChat не понимает union-типы.

    Меняется только объявление тула; валидация аргументов остаётся за pydantic.
    """
    if isinstance(node, list):
        return [simplify_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    result = {}
    for key, value in node.items():
        if key == "properties":
            result[key] = {name: simplify_schema(prop) for name, prop in value.items()}
        elif key == "anyOf":
            options = [option for option in value if option.get("type") != "null"]
            if len(options) != 1:
                raise ValueError(f"union type is not supported in tool schema: {value}")
            result.update(simplify_schema(options[0]))
        elif key not in ("title", "default"):
            result[key] = simplify_schema(value)
    return result


def _request_context(ctx: Context, secret: str = "") -> tuple[int, date]:
    request = ctx.request_context.request
    query = request.query_params if request is not None else {}
    try:
        user_id = int(query["user_id"])
        offset = int(query.get("timezone_offset", 3))
    except (KeyError, ValueError) as exc:
        raise ValueError("user_id query parameter is required") from exc
    if secret and not auth.verify(secret, "mcp", user_id, query.get("sig", "")):
        raise ValueError("invalid MCP signature")
    return user_id, (datetime.now(UTC) + timedelta(hours=offset)).date()


def _given(values: dict[str, Any], skip: set[str] | None = None) -> dict[str, Any]:
    """Только явно переданные параметры поездки: None означает «не указано»."""
    return {
        k: v for k, v in values.items() if k in TripParams.model_fields and v is not None and k not in (skip or set())
    }


def _filters(day: date, **values: Any) -> TripParams:
    """Фильтры поиска в том же типе, что и у планировщика, — правила отбора общие."""
    given = {k: v for k, v in values.items() if v is not None}
    return TripParams(origin="", destination="", date_from=day, date_to=day, **given)


def _birth_from_age(age: int | None, today: date) -> date | None:
    if age is None:
        return None
    if not 0 <= age <= 119:
        raise BusinessError("BAD_AGE", "Возраст должен быть от 0 до 119 лет.")
    # 1 января: точная дата неизвестна, но возраст на сегодня получается верным.
    return date(today.year - age, 1, 1)

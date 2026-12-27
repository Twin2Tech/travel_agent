"""Путешественники и их предпочтения-комментарии."""
from __future__ import annotations

from datetime import date
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core_service.db import PreferenceComment, Traveler
from core_service.schemas import BusinessError, Party

MAX_TRAVELERS = 20
MAX_COMMENT_LENGTH = 500


def age_on(birth: date, day: date) -> int:
    return day.year - birth.year - ((day.month, day.day) < (birth.month, birth.day))


async def list_group(db: AsyncSession, user_id: int, today: date) -> dict[str, Any]:
    travelers = await db.scalars(select(Traveler).where(Traveler.user_id == user_id).order_by(Traveler.id))
    comments = list(await db.scalars(
        select(PreferenceComment).where(PreferenceComment.user_id == user_id).order_by(PreferenceComment.id)
    ))

    def of(traveler_id: int | None) -> list[dict[str, Any]]:
        return [{"id": c.id, "text": c.text} for c in comments if c.traveler_id == traveler_id]

    return {
        "travelers": [
            {
                "id": t.id, "name": t.name, "relation": t.relation,
                "birth_date": t.birth_date.isoformat() if t.birth_date else None,
                "age": age_on(t.birth_date, today) if t.birth_date else None,
                "comments": of(t.id),
            }
            for t in travelers
        ],
        "group_comments": of(None),
    }


async def get_traveler(db: AsyncSession, user_id: int, traveler_id: int) -> Traveler:
    traveler = await db.scalar(select(Traveler).where(Traveler.id == traveler_id, Traveler.user_id == user_id))
    if traveler is None:
        raise BusinessError("TRAVELER_NOT_FOUND", f"Путешественник с id {traveler_id} не найден.")
    return traveler


async def create(
    db: AsyncSession, user_id: int, *, name: str, relation: str, birth_date: date | None,
    comments: list[str], today: date,
) -> Traveler:
    name = name.strip()
    if not name:
        raise BusinessError("NAME_REQUIRED", "Нужно имя путешественника.")
    _check_birth_date(birth_date, today)
    existing = list(await db.scalars(select(Traveler).where(Traveler.user_id == user_id)))
    if any(t.name.casefold() == name.casefold() for t in existing):
        raise BusinessError("TRAVELER_EXISTS", f"Путешественник {name} уже есть в группе.")
    if len(existing) >= MAX_TRAVELERS:
        raise BusinessError("GROUP_LIMIT", f"В группе может быть не больше {MAX_TRAVELERS} человек.")
    traveler = Traveler(user_id=user_id, name=name[:100], relation=relation.strip()[:50], birth_date=birth_date)
    db.add(traveler)
    await db.flush()
    for text in comments:
        await add_comment(db, user_id, text=text, traveler_id=traveler.id)
    return traveler


async def update(
    db: AsyncSession, user_id: int, traveler_id: int, *, name: str | None, relation: str | None,
    birth_date: date | None, today: date,
) -> Traveler:
    traveler = await get_traveler(db, user_id, traveler_id)
    _check_birth_date(birth_date, today)
    if name and name.strip():
        traveler.name = name.strip()[:100]
    if relation is not None:
        traveler.relation = relation.strip()[:50]
    if birth_date:
        traveler.birth_date = birth_date
    return traveler


async def delete(db: AsyncSession, user_id: int, traveler_id: int) -> str:
    traveler = await get_traveler(db, user_id, traveler_id)
    await db.delete(traveler)
    return traveler.name


async def add_comment(db: AsyncSession, user_id: int, *, text: str, traveler_id: int | None) -> PreferenceComment:
    text = " ".join(text.split())
    if not text:
        raise BusinessError("COMMENT_REQUIRED", "Текст предпочтения пустой.")
    if len(text) > MAX_COMMENT_LENGTH:
        raise BusinessError("COMMENT_TOO_LONG", f"Предпочтение длиннее {MAX_COMMENT_LENGTH} символов.")
    if traveler_id is not None:
        await get_traveler(db, user_id, traveler_id)
    same = await db.scalar(select(PreferenceComment).where(
        PreferenceComment.user_id == user_id,
        PreferenceComment.traveler_id.is_(None) if traveler_id is None
        else PreferenceComment.traveler_id == traveler_id,
        PreferenceComment.text == text,
    ))
    if same is not None:  # повтор той же фразы не плодит дубли
        return same
    comment = PreferenceComment(user_id=user_id, traveler_id=traveler_id, text=text)
    db.add(comment)
    await db.flush()
    return comment


async def delete_comment(db: AsyncSession, user_id: int, comment_id: int) -> str:
    comment = await db.scalar(
        select(PreferenceComment).where(PreferenceComment.id == comment_id, PreferenceComment.user_id == user_id)
    )
    if comment is None:
        raise BusinessError("COMMENT_NOT_FOUND", f"Предпочтение с id {comment_id} не найдено.")
    await db.delete(comment)
    return comment.text


async def resolve_party(
    db: AsyncSession, user_id: int, *, traveler_ids: list[int], adults: int, children: int, on: date,
) -> tuple[Party, list[int]]:
    """Состав группы на дату поездки. Без явного состава едет вся сохранённая группа."""
    if not traveler_ids and (adults or children):
        if adults < 1:
            raise BusinessError("ADULT_REQUIRED", "В поездке должен быть хотя бы один взрослый.")
        return Party(adults=adults, children=children), []
    query = select(Traveler).where(Traveler.user_id == user_id)
    if traveler_ids:
        query = query.where(Traveler.id.in_(traveler_ids))
    travelers = list(await db.scalars(query.order_by(Traveler.id)))
    missing = set(traveler_ids) - {t.id for t in travelers}
    if missing:
        raise BusinessError("TRAVELER_NOT_FOUND", f"Не найдены путешественники с id: {sorted(missing)}.")
    if not travelers:
        return Party(), []
    ages = [age_on(t.birth_date, on) if t.birth_date else 30 for t in travelers]
    party = Party(
        adults=sum(a >= 12 for a in ages), children=sum(2 <= a < 12 for a in ages), infants=sum(a < 2 for a in ages)
    )
    if party.adults < 1:
        raise BusinessError("ADULT_REQUIRED", "В поездке должен быть хотя бы один взрослый.")
    return party, [t.id for t in travelers]


async def names(db: AsyncSession, ids: list[int]) -> list[str]:
    return list(await db.scalars(select(Traveler.name).where(Traveler.id.in_(ids)).order_by(Traveler.id)))


def _check_birth_date(birth_date: date | None, today: date) -> None:
    if birth_date and not (today.replace(year=today.year - 120, day=1) <= birth_date <= today):
        raise BusinessError("BAD_BIRTH_DATE", "Дата рождения не может быть в будущем или старше 120 лет.")

"""Модели и сессии БД. Локально — SQLite, в docker-compose — Postgres."""
from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import JSON, Date, DateTime, ForeignKey, Index, String, Text, event
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


# --- Путешественники -------------------------------------------------------


class Traveler(Base):
    __tablename__ = "travelers"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(index=True)
    name: Mapped[str] = mapped_column(String(100))
    relation: Mapped[str] = mapped_column(String(50), default="")
    birth_date: Mapped[date | None] = mapped_column(Date)


class PreferenceComment(Base):
    """Предпочтение свободным текстом; traveler_id = NULL — относится ко всей группе."""

    __tablename__ = "preference_comments"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(index=True)
    traveler_id: Mapped[int | None] = mapped_column(ForeignKey("travelers.id", ondelete="CASCADE"))
    text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# --- Каталог ---------------------------------------------------------------


class Ticket(Base):
    """Билет в одну сторону. Время отправления и прибытия — местное для своего города."""

    __tablename__ = "tickets"
    __table_args__ = (Index("tickets_route_idx", "origin", "destination", "depart_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    transport: Mapped[str] = mapped_column(String(10))  # avia | train
    carrier: Mapped[str] = mapped_column(String(80))
    number: Mapped[str] = mapped_column(String(20))
    origin: Mapped[str] = mapped_column(String(80))
    destination: Mapped[str] = mapped_column(String(80))
    depart_at: Mapped[datetime] = mapped_column(DateTime)
    arrive_at: Mapped[datetime] = mapped_column(DateTime)
    duration_min: Mapped[int]
    transfers: Mapped[int]
    baggage: Mapped[bool]
    price: Mapped[int]  # рубли за взрослого
    seats_left: Mapped[int]


class Hotel(Base):
    __tablename__ = "hotels"

    id: Mapped[int] = mapped_column(primary_key=True)
    city: Mapped[str] = mapped_column(String(80), index=True)
    name: Mapped[str] = mapped_column(String(120))
    stars: Mapped[int]
    rating: Mapped[float]
    price_per_night: Mapped[int]  # рубли за номер
    room_capacity: Mapped[int]
    rooms_left: Mapped[int]
    meal: Mapped[str] = mapped_column(String(20))
    center_km: Mapped[float]
    amenities: Mapped[list[str]] = mapped_column(JSON)


class Tour(Base):
    """package — перелёт туда-обратно + отель; excursion — экскурсия на месте (без даты)."""

    __tablename__ = "tours"
    __table_args__ = (Index("tours_search_idx", "kind", "destination", "start_date"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    kind: Mapped[str] = mapped_column(String(10))
    title: Mapped[str] = mapped_column(String(200))
    origin: Mapped[str | None] = mapped_column(String(80))
    destination: Mapped[str] = mapped_column(String(80))
    start_date: Mapped[date | None] = mapped_column(Date)
    nights: Mapped[int] = mapped_column(default=0)
    hotel_id: Mapped[int | None] = mapped_column(ForeignKey("hotels.id"))
    night_flight: Mapped[bool] = mapped_column(default=False)
    price_adult: Mapped[int]
    price_child: Mapped[int]
    seats_left: Mapped[int]


# --- Поездки ---------------------------------------------------------------


class Trip(Base):
    __tablename__ = "trips"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(index=True)
    title: Mapped[str] = mapped_column(String(200))
    revision: Mapped[int] = mapped_column(default=1)
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    plan: Mapped[dict[str, Any]] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class TripRevision(Base):
    """Снимок поездки ДО изменения — для сравнения и отката."""

    __tablename__ = "trip_revisions"

    id: Mapped[int] = mapped_column(primary_key=True)
    trip_id: Mapped[int] = mapped_column(ForeignKey("trips.id", ondelete="CASCADE"), index=True)
    revision: Mapped[int]
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    plan: Mapped[dict[str, Any]] = mapped_column(JSON)


class TripPreview(Base):
    """Предпросмотр изменения: варианты, которые можно применить только к той же ревизии поездки."""

    __tablename__ = "trip_previews"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(index=True)
    trip_id: Mapped[int] = mapped_column(ForeignKey("trips.id", ondelete="CASCADE"), index=True)
    base_revision: Mapped[int]
    base_updated_at: Mapped[str] = mapped_column(String(40))
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    options: Mapped[list[dict[str, Any]]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class WriteReceipt(Base):
    """Результат записи в рамках одного запроса пользователя: повтор после сбоя не пишет второй раз."""

    __tablename__ = "write_receipts"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(index=True)
    response: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Offer(Base):
    """Снимок предложения поставщика, показанный конкретному пользователю."""

    __tablename__ = "offers"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(index=True)
    provider: Mapped[str] = mapped_column(String(30))
    external_id: Mapped[str] = mapped_column(String(80))
    query: Mapped[dict[str, Any]] = mapped_column(JSON)
    data: Mapped[dict[str, Any]] = mapped_column(JSON)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


Sessions = async_sessionmaker[AsyncSession]


def make_engine(url: str) -> AsyncEngine:
    parsed = make_url(url)
    is_sqlite = parsed.get_backend_name() == "sqlite"
    if is_sqlite and parsed.database and parsed.database != ":memory:":
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(url)
    if is_sqlite:

        @event.listens_for(engine.sync_engine, "connect")
        def _enable_foreign_keys(connection: Any, _: Any) -> None:
            connection.execute("PRAGMA foreign_keys=ON")

    return engine


async def init_db(engine: AsyncEngine) -> Sessions:
    from core_service.migrations import migrate

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(migrate)
    return async_sessionmaker(engine, expire_on_commit=False)

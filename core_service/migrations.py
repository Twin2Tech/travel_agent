"""Версионные миграции схемы.

`create_all` создаёт недостающие таблицы, а изменения уже существующих описываются здесь
по порядку. Каждая миграция применяется один раз; номер последней хранится в `schema_version`.
"""
from __future__ import annotations

from collections.abc import Callable

from sqlalchemy import Connection, inspect, text


def _baseline(_: Connection) -> None:
    """Исходная схема: путешественники, каталог, поездки и ревизии."""


def _previews_receipts_offers(conn: Connection) -> None:
    """Таблицы предпросмотров, квитанций записи и предложений поставщиков."""
    from core_service.db import Offer, TripPreview, WriteReceipt

    for model in (TripPreview, WriteReceipt, Offer):
        model.__table__.create(conn, checkfirst=True)


def _receipt_cleanup_index(conn: Connection) -> None:
    conn.execute(text("CREATE INDEX IF NOT EXISTS write_receipts_created_idx ON write_receipts (created_at)"))
    conn.execute(text("CREATE INDEX IF NOT EXISTS offers_observed_idx ON offers (observed_at)"))


MIGRATIONS: tuple[tuple[int, Callable[[Connection], None]], ...] = (
    (1, _baseline),
    (2, _previews_receipts_offers),
    (3, _receipt_cleanup_index),
)


def current_version(conn: Connection) -> int:
    if not inspect(conn).has_table("schema_version"):
        return 0
    return conn.execute(text("SELECT COALESCE(MAX(version), 0) FROM schema_version")).scalar_one()


def migrate(conn: Connection) -> int:
    conn.execute(text("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, name VARCHAR(100))"))
    version = current_version(conn)
    for number, step in MIGRATIONS:
        if number <= version:
            continue
        step(conn)
        conn.execute(
            text("INSERT INTO schema_version (version, name) VALUES (:v, :n)"), {"v": number, "n": step.__name__}
        )
        version = number
    return version

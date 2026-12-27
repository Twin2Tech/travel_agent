"""Локальная история диалога."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy import JSON, BigInteger, DateTime, Integer, String, Text, select
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True)
    message_id: Mapped[str] = mapped_column(String(100), unique=True)
    user_id: Mapped[int] = mapped_column(index=True)
    role: Mapped[str] = mapped_column(String(10))
    content: Mapped[str] = mapped_column(Text)
    widgets: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    refs: Mapped[str] = mapped_column(Text, default="")  # id показанных вариантов, пользователю не видны
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))


class HistoryRepository:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._sessions = async_sessionmaker(engine, expire_on_commit=False)

    @classmethod
    async def create(cls, url: str) -> HistoryRepository:
        parsed = make_url(url)
        if parsed.get_backend_name() == "sqlite" and parsed.database and parsed.database != ":memory:":
            Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
        engine = create_async_engine(url)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        return cls(engine)

    async def close(self) -> None:
        await self._engine.dispose()

    async def get(self, message_id: str) -> ChatMessage | None:
        async with self._sessions() as db:
            return await db.scalar(select(ChatMessage).where(ChatMessage.message_id == message_id))

    async def append(
        self, *, user_id: int, message_id: str, role: str, content: str,
        widgets: list[dict[str, Any]] | None = None, refs: str = "",
    ) -> None:
        """Повтор того же message_id (ретрай клиента) игнорируется."""
        async with self._sessions.begin() as db:
            if await db.scalar(select(ChatMessage.id).where(ChatMessage.message_id == message_id)):
                return
            db.add(ChatMessage(
                user_id=user_id, message_id=message_id, role=role, content=content, widgets=widgets or [], refs=refs
            ))

    async def recent(self, user_id: int, limit: int, exclude: str = "") -> list[ChatMessage]:
        query = (
            select(ChatMessage).where(ChatMessage.user_id == user_id, ChatMessage.message_id != exclude)
            .order_by(ChatMessage.id.desc()).limit(limit)
        )
        async with self._sessions() as db:
            return list(await db.scalars(query))[::-1]


def to_langchain(messages: list[ChatMessage]) -> list[BaseMessage]:
    return [
        AIMessage(m.content + (f"\n[Показанные варианты: {m.refs}]" if m.refs else ""))
        if m.role == "assistant" else HumanMessage(m.content)
        for m in messages
    ]

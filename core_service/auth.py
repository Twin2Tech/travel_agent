"""Подписанные токены пользователей.

Если задан AUTH_SECRET, ML-сервис принимает только токен вида `<user_id>.<подпись>`,
а core-сервис проверяет подпись user_id в адресе MCP-подключения.
Выдать токен: `uv run python -m core_service.auth 1`.
"""
from __future__ import annotations

import hashlib
import hmac
import sys


def sign(secret: str, purpose: str, user_id: int) -> str:
    return hmac.new(secret.encode(), f"{purpose}:{user_id}".encode(), hashlib.sha256).hexdigest()


def verify(secret: str, purpose: str, user_id: int, signature: str) -> bool:
    return hmac.compare_digest(sign(secret, purpose, user_id), signature or "")


def issue_token(secret: str, user_id: int) -> str:
    return f"{user_id}.{sign(secret, 'user', user_id)}"


def read_token(secret: str, token: str) -> int | None:
    raw, _, signature = token.partition(".")
    if not raw.isdigit() or int(raw) <= 0:
        return None
    user_id = int(raw)
    return user_id if verify(secret, "user", user_id, signature) else None


if __name__ == "__main__":
    from core_service.config import get_settings

    secret = get_settings().auth_secret
    if not secret:
        sys.exit("Задайте AUTH_SECRET в .env")
    print(issue_token(secret, int(sys.argv[1])))

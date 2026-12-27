from __future__ import annotations

from datetime import date, timedelta

import pytest

from core_service.db import init_db, make_engine
from core_service.seed import ensure_catalog, ensure_demo_travelers

TODAY = date(2026, 3, 2)
START = TODAY + timedelta(days=20)


@pytest.fixture(scope="session")
def catalog_template(tmp_path_factory):
    """Каталог генерируется один раз, тесты работают с копиями файла."""
    import asyncio

    path = tmp_path_factory.mktemp("db") / "template.db"

    async def build() -> None:
        engine = make_engine(f"sqlite+aiosqlite:///{path.as_posix()}")
        sessions = await init_db(engine)
        await ensure_catalog(sessions, today=TODAY, horizon=40)
        await ensure_demo_travelers(sessions)
        await engine.dispose()

    asyncio.run(build())
    return path


@pytest.fixture
async def sessions(catalog_template, tmp_path):
    path = tmp_path / "core.db"
    path.write_bytes(catalog_template.read_bytes())
    engine = make_engine(f"sqlite+aiosqlite:///{path.as_posix()}")
    yield await init_db(engine)
    await engine.dispose()

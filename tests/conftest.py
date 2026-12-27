"""Pytest fixtures using isolated temporary SQLite file databases (WAL-enabled)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import (
    BLACKLISTED_ACCOUNT_ID,
    DEFAULT_FDS_CONFIG,
    SYSTEM_FUNDING_ACCOUNT_ID,
    SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID,
)
from app.database import create_db_engine, create_session_factory, init_db
from app.fds.engine import HybridFdsEngine
from app.ledger.locking import AccountLockManager
from app.main import create_app
from app.models import Account, FdsConfig, utc_now


@pytest.fixture()
def isolated_env(tmp_path: Path):
    """Provide an isolated SQLite file DB engine, session factory, FDS engine, and lock manager."""
    db_file = tmp_path / "test_ledger.db"
    eng = create_db_engine(f"sqlite:///{db_file}")
    init_db(eng)
    session_factory = create_session_factory(eng)
    fds_engine = HybridFdsEngine()
    lock_manager = AccountLockManager()

    with session_factory() as db:
        now = utc_now()
        db.add(FdsConfig(id=1, updated_at=now, **DEFAULT_FDS_CONFIG))
        db.add_all(
            [
                Account(
                    id=SYSTEM_FUNDING_ACCOUNT_ID,
                    owner_name="시스템 자금원",
                    account_type="SYSTEM_FUNDING",
                    balance_minor=0,
                    created_at=now,
                ),
                Account(
                    id=SYSTEM_SUSPENSE_HOLD_ACCOUNT_ID,
                    owner_name="보류 에스크로",
                    account_type="SUSPENSE_HOLD",
                    balance_minor=0,
                    created_at=now,
                ),
                Account(id="ACC-A", owner_name="철수", account_type="USER", balance_minor=0, created_at=now),
                Account(id="ACC-B", owner_name="영희", account_type="USER", balance_minor=0, created_at=now),
                Account(id="ACC-C", owner_name="민수", account_type="USER", balance_minor=0, created_at=now),
                Account(
                    id=BLACKLISTED_ACCOUNT_ID,
                    owner_name="블랙리스트",
                    account_type="USER",
                    balance_minor=0,
                    is_blacklisted=True,
                    created_at=now,
                ),
            ]
        )
        db.commit()

    yield {
        "engine": eng,
        "session_factory": session_factory,
        "fds_engine": fds_engine,
        "lock_manager": lock_manager,
    }
    eng.dispose()


@pytest.fixture()
def api_client(tmp_path: Path):
    """Provide a FastAPI TestClient backed by a seeded temporary SQLite file DB."""
    db_file = tmp_path / "test_api.db"
    app = create_app(
        database_url=f"sqlite:///{db_file}",
        seed_on_startup=True,
        dist_dir=tmp_path / "no_dist",
    )
    with TestClient(app) as client:
        yield client

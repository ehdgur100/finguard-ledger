"""FastAPI application factory serving FinGuard Ledger API and React SPA."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Engine

from app.api.routes import router as api_router
from app.config import FRONTEND_DIST_DIR
from app.database import create_db_engine, create_session_factory, init_db
from app.events import EventBroker
from app.fds.engine import HybridFdsEngine
from app.simulator.engine import TrafficSimulator
from app.simulator.seed import seed_database


def create_app(
    *,
    database_url: str | None = None,
    seed_on_startup: bool = True,
    dist_dir: Path | None = None,
) -> FastAPI:
    """Create a configured FinGuard Ledger FastAPI instance."""
    eng: Engine = create_db_engine(database_url)
    session_factory = create_session_factory(eng)
    fds_engine = HybridFdsEngine()
    broker = EventBroker()
    simulator = TrafficSimulator(session_factory=session_factory, fds_engine=fds_engine, broker=broker)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        broker.attach_loop(asyncio.get_running_loop())
        init_db(eng)
        if seed_on_startup:
            with session_factory() as db:
                seed_database(db, fds_engine)
        yield
        simulator.stop()
        eng.dispose()

    app = FastAPI(
        title="FinGuard Ledger API",
        description="복식부기 원장(Double-Entry Ledger) & 실시간 이상거래 탐지(FDS) 플랫폼",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.engine = eng
    app.state.session_factory = session_factory
    app.state.fds_engine = fds_engine
    app.state.event_broker = broker
    app.state.traffic_simulator = simulator

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # API router MUST be registered before SPA fallback
    app.include_router(api_router)

    static_root = dist_dir or FRONTEND_DIST_DIR
    assets_dir = static_root / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    index_file = static_root / "index.html"

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="API endpoint not found")
        if static_root.exists():
            candidate = (static_root / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and static_root.resolve() in candidate.parents
            ):
                return FileResponse(candidate)
            if index_file.is_file():
                return FileResponse(index_file)
        return {
            "service": "finguard-ledger",
            "message": "Backend running. Build frontend/dist to view the dashboard.",
        }

    return app


app = create_app()

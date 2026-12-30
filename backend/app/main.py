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
from app.config import (
    FRONTEND_DIST_DIR,
    KAFKA_BOOTSTRAP,
    KAFKA_TRANSFER_TOPIC,
    REDIS_URL,
    resolve_default_onnx_path,
)
from app.database import create_db_engine, create_session_factory, init_db
from app.events import EventBroker
from app.fds.engine import HybridFdsEngine
from app.simulator.engine import TrafficSimulator
from app.simulator.seed import seed_database


def _build_optional_feature_store(redis_url: str):
    if not redis_url:
        return None
    try:
        from app.fds.feature_store import RedisFeatureStore

        store = RedisFeatureStore(redis_url)
        return store if store.ping() else None
    except Exception:
        return None


def _build_optional_onnx_scorer(onnx_path: str):
    if not onnx_path:
        return None
    path = Path(onnx_path)
    if not path.exists():
        return None
    try:
        from app.fds.onnx_scorer import OnnxRiskScorer

        return OnnxRiskScorer(path)
    except Exception:
        return None


def _build_optional_producer(bootstrap: str, topic: str):
    if not bootstrap:
        return None
    try:
        from app.streaming.producer import TransferEventProducer

        return TransferEventProducer(bootstrap, topic=topic)
    except Exception:
        return None


def create_app(
    *,
    database_url: str | None = None,
    seed_on_startup: bool = True,
    dist_dir: Path | None = None,
    redis_url: str | None = None,
    kafka_bootstrap: str | None = None,
    onnx_model_path: str | None = None,
) -> FastAPI:
    """Create a configured FinGuard Ledger FastAPI instance."""
    eng: Engine = create_db_engine(database_url)
    session_factory = create_session_factory(eng)
    feature_store = _build_optional_feature_store(REDIS_URL if redis_url is None else redis_url)
    resolved_onnx = resolve_default_onnx_path() if onnx_model_path is None else onnx_model_path
    onnx_scorer = _build_optional_onnx_scorer(resolved_onnx)
    kafka_producer = _build_optional_producer(
        KAFKA_BOOTSTRAP if kafka_bootstrap is None else kafka_bootstrap,
        KAFKA_TRANSFER_TOPIC,
    )
    fds_engine = HybridFdsEngine(feature_store=feature_store, onnx_scorer=onnx_scorer)
    from app.fds.ieee_scorer import IeeeCisScorer

    ieee_scorer = IeeeCisScorer()
    broker = EventBroker()
    simulator = TrafficSimulator(session_factory=session_factory, fds_engine=fds_engine, broker=broker)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        broker.attach_loop(asyncio.get_running_loop())
        init_db(eng)
        if seed_on_startup:
            with session_factory() as db:
                seed_database(db, fds_engine)
        if feature_store is not None:
            try:
                if not feature_store.is_hydrated():
                    with session_factory() as db:
                        feature_store.sync_from_db(db)
            except Exception:
                pass
        yield
        await simulator.stop_async()
        if kafka_producer is not None:
            kafka_producer.flush(2.0)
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
    app.state.feature_store = feature_store
    app.state.onnx_scorer = onnx_scorer
    app.state.ieee_scorer = ieee_scorer
    app.state.kafka_producer = kafka_producer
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

from contextlib import asynccontextmanager
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import Engine, text
from sqlalchemy.exc import SQLAlchemyError

from proteinlab.backend.config import Settings
from proteinlab.backend.database import make_engine

ROOT = Path(__file__).resolve().parents[3]


def migration_head() -> str:
    config = Config(str(ROOT / "alembic.ini"))
    return ScriptDirectory.from_config(config).get_current_head()


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.db = engine or make_engine(settings or Settings())
        yield
        if engine is None:
            app.state.db.dispose()

    app = FastAPI(title="ProteinLab", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        try:
            with app.state.db.connect() as connection:
                connection.execute(text("SELECT 1"))
                revision = connection.execute(
                    text("SELECT version_num FROM alembic_version")
                ).scalar()
            if revision == migration_head():
                return {"status": "ready"}
        except SQLAlchemyError:
            pass
        return JSONResponse(status_code=503, content={"status": "unavailable"})

    return app

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.db.session import get_engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_engine()  # create tables + seed farms
    yield


app = FastAPI(
    title="Satellite Oil Storage Intelligence",
    description="Agentic monitoring of crude storage farms from Sentinel-2 imagery",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/health")
def health() -> dict:
    from app.cv.detector import detector_available

    return {"ok": True, "detector_model": detector_available()}

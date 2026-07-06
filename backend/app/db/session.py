from contextlib import contextmanager
from typing import Iterator

from sqlmodel import Session, SQLModel, create_engine, select

from app.config import get_settings
from app.db.models import Farm

_engine = None

# Two farms keep the demo focused; AOIs are hand-drawn boxes around the main
# tank clusters. Cushing is the one with EIA ground truth.
SEED_FARMS = [
    Farm(
        id="cushing",
        name="Cushing, Oklahoma",
        country="US",
        lon_min=-96.815,
        lat_min=35.920,
        lon_max=-96.720,
        lat_max=36.010,
        shell_height_m=12.0,
    ),
    Farm(
        id="jurong",
        name="Jurong Island, Singapore",
        country="SG",
        lon_min=103.650,
        lat_min=1.250,
        lon_max=103.720,
        lat_max=1.295,
        shell_height_m=14.0,
    ),
]


# Columns added after the first release. create_all() never ALTERs an existing
# table, so databases created before these columns exist get them here. All
# additions must be nullable (SQLite ADD COLUMN cannot backfill).
_MIGRATIONS = [
    ("measurement", "fullness_sigma", "REAL"),
    ("scene", "index_skip_reason", "TEXT"),
    ("run", "cross_verdict", "TEXT"),
]


def _migrate(engine) -> None:
    from sqlalchemy import text

    with engine.connect() as conn:
        for table, column, ddl in _MIGRATIONS:
            cols = {r[1] for r in conn.execute(text(f"PRAGMA table_info({table})"))}
            if cols and column not in cols:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
        conn.commit()


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(
            f"sqlite:///{settings.db_path}",
            connect_args={"check_same_thread": False},
        )
        SQLModel.metadata.create_all(_engine)
        _migrate(_engine)
        _seed(_engine)
    return _engine


def _seed(engine) -> None:
    with Session(engine) as s:
        if s.exec(select(Farm)).first() is None:
            for farm in SEED_FARMS:
                s.add(farm)
            s.commit()


@contextmanager
def session() -> Iterator[Session]:
    with Session(get_engine()) as s:
        yield s

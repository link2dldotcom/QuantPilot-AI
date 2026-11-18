from pathlib import Path
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from app.config import settings


class Base(DeclarativeBase):
    pass


if settings.database_url.startswith("sqlite:///"):
    db_path = settings.database_url.replace("sqlite:///", "", 1)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if settings.database_url.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db():
    from app import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    columns = {column["name"] for column in inspect(engine).get_columns("scan_results")}
    with engine.begin() as connection:
        for column in ("chip_concentration_score", "main_fund_flow_score"):
            if column not in columns:
                connection.execute(
                    text(f"ALTER TABLE scan_results ADD COLUMN {column} FLOAT")
                )


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

import sqlite3
from pathlib import Path
from typing import Optional
from sqlalchemy import create_engine, event
from sqlalchemy.orm import declarative_base, sessionmaker
from backend.app.config import get_settings

settings = get_settings()
connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args, future=True)

if settings.database_url.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def resolve_sqlite_path(database_url: Optional[str] = None) -> Path:
    url = database_url or get_settings().database_url
    if not url.startswith("sqlite:///"):
        raise ValueError(f"Backup utility currently supports sqlite:/// URLs, got: {url}")
    raw = url[len("sqlite:///"):]
    return Path(raw).resolve()


def backup_sqlite_db(destination_path: str, source_path: Optional[str] = None) -> Path:
    src = Path(source_path).resolve() if source_path else resolve_sqlite_path()
    dst = Path(destination_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(src)) as src_conn:
        with sqlite3.connect(str(dst)) as dst_conn:
            src_conn.backup(dst_conn)
    return dst


def restore_sqlite_db(backup_path: str, target_path: Optional[str] = None) -> Path:
    src = Path(backup_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Backup file not found: {src}")
    dst = Path(target_path).resolve() if target_path else resolve_sqlite_path()
    dst.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(src)) as src_conn:
        with sqlite3.connect(str(dst)) as dst_conn:
            src_conn.backup(dst_conn)
    return dst


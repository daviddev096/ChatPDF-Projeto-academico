"""Conexão com o PostgreSQL (SQLAlchemy 2.0)."""

import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://chatpdf:chatpdf@localhost:5432/chatpdf",
)

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    """Uma sessão por requisição, fechada no final."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

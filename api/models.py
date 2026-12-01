"""Tabelas do banco: documentos, chunks (com embeddings), conversas e mensagens."""

from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Index, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base

# Dimensão do text-embedding-3-small. Se trocar OPENAI_EMBEDDING_MODEL por um
# modelo com outra dimensão, ajuste aqui e recrie a tabela `chunk`.
EMBEDDING_DIM = 1536


def agora() -> datetime:
    return datetime.now(timezone.utc)


class Documento(Base):
    __tablename__ = "documento"

    id: Mapped[int] = mapped_column(primary_key=True)
    nome_arquivo: Mapped[str] = mapped_column(String(255))
    total_paginas: Mapped[int]
    total_chunks: Mapped[int]
    criado_em: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=agora)

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="documento",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Chunk(Base):
    __tablename__ = "chunk"

    id: Mapped[int] = mapped_column(primary_key=True)
    documento_id: Mapped[int] = mapped_column(
        ForeignKey("documento.id", ondelete="CASCADE"), index=True
    )
    pagina: Mapped[int]  # começa em 1 (como o leitor de PDF mostra)
    conteudo: Mapped[str] = mapped_column(Text)
    embedding = mapped_column(Vector(EMBEDDING_DIM))

    documento: Mapped["Documento"] = relationship(back_populates="chunks")

    __table_args__ = (
        # Índice HNSW para busca aproximada por similaridade de cosseno.
        Index(
            "ix_chunk_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )


class Conversa(Base):
    __tablename__ = "conversa"

    id: Mapped[int] = mapped_column(primary_key=True)
    titulo: Mapped[str] = mapped_column(String(200))
    criado_em: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=agora)

    mensagens: Mapped[list["Mensagem"]] = relationship(
        back_populates="conversa",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Mensagem.id",
    )


class Mensagem(Base):
    __tablename__ = "mensagem"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversa_id: Mapped[int] = mapped_column(
        ForeignKey("conversa.id", ondelete="CASCADE"), index=True
    )
    papel: Mapped[str] = mapped_column(String(10))  # "human" ou "ai"
    conteudo: Mapped[str] = mapped_column(Text)
    fontes: Mapped[list] = mapped_column(JSONB, default=list)
    criado_em: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=agora)

    conversa: Mapped["Conversa"] = relationship(back_populates="mensagens")

"""Formato dos dados que entram e saem da API (Pydantic)."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DocumentoOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    nome_arquivo: str
    total_paginas: int
    total_chunks: int
    criado_em: datetime


class ConversaCreate(BaseModel):
    titulo: str = Field(default="Nova conversa", min_length=1, max_length=200)


class ConversaOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    titulo: str
    criado_em: datetime


class FonteOut(BaseModel):
    arquivo: str
    pagina: int


class MensagemCreate(BaseModel):
    pergunta: str = Field(min_length=1, max_length=4000)
    # None = pergunta sobre todos os documentos indexados.
    documento_ids: list[int] | None = None


class MensagemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    papel: str
    conteudo: str
    fontes: list[FonteOut]
    criado_em: datetime

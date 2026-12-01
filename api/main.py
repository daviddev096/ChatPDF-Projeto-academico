"""API REST do ChatPDF (FastAPI).

Rodar:  uvicorn api.main:app --reload
Docs:   http://localhost:8000/docs
"""

import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAIError
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from . import servicos
from .database import Base, engine, get_db
from .models import Conversa, Documento
from .schemas import (
    ConversaCreate,
    ConversaOut,
    DocumentoOut,
    MensagemCreate,
    MensagemOut,
)

MAX_UPLOAD_MB = 20


@asynccontextmanager
async def lifespan(app: FastAPI):
    # A extensão pgvector precisa existir antes de criar a tabela `chunk`.
    with engine.begin() as conexao:
        conexao.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    yield


app = FastAPI(title="ChatPDF API", version="0.1.0", lifespan=lifespan)

# Origens liberadas: Angular (4200) e Streamlit (8501) por padrão.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ORIGINS", "http://localhost:4200,http://localhost:8501"
    ).split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


def exigir_chave_openai() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "OPENAI_API_KEY não configurada no servidor.",
        )


def obter_conversa(db: Session, conversa_id: int) -> Conversa:
    conversa = db.get(Conversa, conversa_id)
    if conversa is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversa não encontrada.")
    return conversa


@app.get("/health")
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------- documentos


@app.post(
    "/documentos",
    response_model=DocumentoOut,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(exigir_chave_openai)],
)
def enviar_documento(arquivo: UploadFile = File(...), db: Session = Depends(get_db)):
    """Recebe um PDF, extrai o texto, gera os embeddings e salva no Postgres."""
    nome = arquivo.filename or "documento.pdf"
    conteudo = arquivo.file.read()

    if not nome.lower().endswith(".pdf") or not conteudo.startswith(b"%PDF"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Envie um arquivo PDF.")
    if len(conteudo) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"O PDF excede o limite de {MAX_UPLOAD_MB} MB.",
        )

    try:
        return servicos.indexar_pdf(db, nome, conteudo)
    except servicos.PDFInvalidoError as erro:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(erro))
    except OpenAIError as erro:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Falha na OpenAI: {erro}")


@app.get("/documentos", response_model=list[DocumentoOut])
def listar_documentos(db: Session = Depends(get_db)):
    return db.scalars(select(Documento).order_by(Documento.id)).all()


@app.delete("/documentos/{documento_id}", status_code=status.HTTP_204_NO_CONTENT)
def apagar_documento(documento_id: int, db: Session = Depends(get_db)):
    documento = db.get(Documento, documento_id)
    if documento is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Documento não encontrado.")
    db.delete(documento)  # os chunks saem junto (ON DELETE CASCADE)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ----------------------------------------------------------------- conversas


@app.post("/conversas", response_model=ConversaOut, status_code=status.HTTP_201_CREATED)
def criar_conversa(dados: ConversaCreate, db: Session = Depends(get_db)):
    conversa = Conversa(titulo=dados.titulo)
    db.add(conversa)
    db.commit()
    db.refresh(conversa)
    return conversa


@app.get("/conversas", response_model=list[ConversaOut])
def listar_conversas(db: Session = Depends(get_db)):
    return db.scalars(select(Conversa).order_by(Conversa.id.desc())).all()


@app.get("/conversas/{conversa_id}/mensagens", response_model=list[MensagemOut])
def listar_mensagens(conversa_id: int, db: Session = Depends(get_db)):
    return obter_conversa(db, conversa_id).mensagens


@app.post(
    "/conversas/{conversa_id}/mensagens",
    response_model=MensagemOut,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(exigir_chave_openai)],
)
def perguntar(conversa_id: int, dados: MensagemCreate, db: Session = Depends(get_db)):
    """Responde a pergunta com RAG e devolve a mensagem da IA (com as fontes)."""
    conversa = obter_conversa(db, conversa_id)

    todos = list(db.scalars(select(Documento.id)).all())
    if dados.documento_ids is None:
        documento_ids = todos
    else:
        desconhecidos = set(dados.documento_ids) - set(todos)
        if desconhecidos:
            raise HTTPException(
                status.HTTP_404_NOT_FOUND,
                f"Documento(s) não encontrado(s): {sorted(desconhecidos)}",
            )
        documento_ids = dados.documento_ids

    if not documento_ids:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Envie ao menos um PDF antes de perguntar."
        )

    try:
        return servicos.responder(db, conversa, dados.pergunta, documento_ids)
    except OpenAIError as erro:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Falha na OpenAI: {erro}")

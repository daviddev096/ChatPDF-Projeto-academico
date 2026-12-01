"""Regras de negócio: indexar PDFs no Postgres e responder perguntas (RAG)."""

import tempfile
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pypdf.errors import PyPdfError
from sqlalchemy import select
from sqlalchemy.orm import Session

from rag import (
    TOP_K,
    ChatPDFRAG,
    carregar_pdf,
    criar_embeddings,
    dividir_documentos,
)

from .models import Chunk, Conversa, Documento, Mensagem


class PDFInvalidoError(ValueError):
    """O arquivo não é um PDF legível ou não tem texto extraível."""


def indexar_pdf(db: Session, nome: str, conteudo: bytes) -> Documento:
    """PDF -> páginas -> chunks -> embeddings -> linhas nas tabelas."""
    # PyPDFLoader precisa de um caminho em disco; a pasta temporária some sozinha.
    with tempfile.TemporaryDirectory() as pasta:
        caminho = Path(pasta) / "upload.pdf"
        caminho.write_bytes(conteudo)
        try:
            paginas = carregar_pdf(caminho, nome=nome)
        except PyPdfError as erro:
            raise PDFInvalidoError(f"Não foi possível ler o PDF: {erro}") from erro

    chunks = dividir_documentos(paginas)
    if not chunks:
        raise PDFInvalidoError(
            "Não foi possível extrair texto do PDF. Se for um documento "
            "escaneado (imagens), é preciso aplicar OCR antes."
        )

    vetores = criar_embeddings().embed_documents([c.page_content for c in chunks])

    documento = Documento(
        nome_arquivo=nome,
        total_paginas=len(paginas),
        total_chunks=len(chunks),
    )
    documento.chunks = [
        Chunk(
            pagina=chunk.metadata.get("page", 0) + 1,  # PyPDFLoader conta de 0
            conteudo=chunk.page_content,
            embedding=vetor,
        )
        for chunk, vetor in zip(chunks, vetores)
    ]
    db.add(documento)
    db.commit()
    db.refresh(documento)
    return documento


def buscar_chunks(db: Session, pergunta: str, documento_ids: list[int]) -> list[Document]:
    """Os TOP_K trechos mais parecidos com a pergunta (distância de cosseno)."""
    vetor = criar_embeddings().embed_query(pergunta)
    consulta = (
        select(Chunk, Documento.nome_arquivo)
        .join(Documento, Documento.id == Chunk.documento_id)
        .where(Chunk.documento_id.in_(documento_ids))
        .order_by(Chunk.embedding.cosine_distance(vetor))
        .limit(TOP_K)
    )
    # Mesmo formato de metadados do rag.py (page começa em 0), para reaproveitar
    # formatar_contexto e extrair_fontes sem mudanças.
    return [
        Document(
            page_content=chunk.conteudo,
            metadata={"arquivo": nome, "page": chunk.pagina - 1},
        )
        for chunk, nome in db.execute(consulta).all()
    ]


def _historico(conversa: Conversa) -> list[BaseMessage]:
    return [
        HumanMessage(content=m.conteudo) if m.papel == "human" else AIMessage(content=m.conteudo)
        for m in conversa.mensagens
    ]


def responder(
    db: Session, conversa: Conversa, pergunta: str, documento_ids: list[int]
) -> Mensagem:
    """Roda o RAG e grava a pergunta e a resposta. Devolve a mensagem da IA."""
    rag = ChatPDFRAG(lambda texto: buscar_chunks(db, texto, documento_ids))
    resposta, fontes = rag.responder(pergunta, _historico(conversa))

    # Só grava depois que a resposta deu certo, para não deixar pergunta órfã.
    db.add(Mensagem(conversa_id=conversa.id, papel="human", conteudo=pergunta))
    db.flush()
    mensagem_ia = Mensagem(
        conversa_id=conversa.id, papel="ai", conteudo=resposta, fontes=fontes
    )
    db.add(mensagem_ia)
    db.commit()
    db.refresh(mensagem_ia)
    return mensagem_ia

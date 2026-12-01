"""Pipeline RAG do ChatPDF.

Fluxo:
    PDFs -> texto (PyPDFLoader) -> chunks (RecursiveCharacterTextSplitter)
         -> embeddings (OpenAI) -> índice vetorial (FAISS)

    Pergunta -> (reescrita com o histórico) -> busca dos chunks mais
    parecidos -> LLM responde usando só esses chunks -> resposta + fontes
"""

from __future__ import annotations

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configurações (podem ser trocadas pelo .env)
MODELO_CHAT = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
MODELO_EMBEDDING = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
MAX_MENSAGENS_HISTORICO = 6


PROMPT_CONDENSAR = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Dada a conversa abaixo e a última pergunta do usuário, reescreva a "
            "pergunta como uma pergunta independente, que faça sentido sem o "
            "histórico, em português. NÃO responda a pergunta. Se ela já for "
            "independente, devolva-a exatamente como está.",
        ),
        MessagesPlaceholder("historico"),
        ("human", "{pergunta}"),
    ]
)

PROMPT_RESPOSTA = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Você é o PDFBot, um assistente que responde perguntas sobre "
            "documentos PDF. Responda em português usando SOMENTE o contexto "
            "abaixo. Se a resposta não estiver no contexto, diga claramente que "
            "não encontrou essa informação nos documentos; não invente.\n\n"
            "Contexto:\n{contexto}",
        ),
        MessagesPlaceholder("historico"),
        ("human", "{pergunta}"),
    ]
)


def carregar_pdfs(pasta: Path) -> list[Document]:
    """Lê todos os PDFs da pasta. Cada página vira um Document."""
    documentos: list[Document] = []
    for caminho in sorted(pasta.glob("*.pdf")):
        paginas = PyPDFLoader(str(caminho)).load()
        for pagina in paginas:
            pagina.metadata["arquivo"] = caminho.name
        documentos.extend(paginas)
    return documentos


def dividir_documentos(documentos: list[Document]) -> list[Document]:
    """Quebra o texto em chunks com sobreposição para não cortar ideias."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documentos)
    # Chunks vazios (páginas só com imagem) só atrapalham a busca.
    return [c for c in chunks if c.page_content.strip()]


def criar_vectorstore(chunks: list[Document]) -> FAISS:
    """Gera os embeddings dos chunks e monta o índice FAISS em memória."""
    embeddings = OpenAIEmbeddings(model=MODELO_EMBEDDING)
    return FAISS.from_documents(chunks, embeddings)


def formatar_contexto(docs: list[Document]) -> str:
    """Junta os chunks recuperados indicando de onde cada um veio."""
    partes = []
    for doc in docs:
        arquivo = doc.metadata.get("arquivo", "documento")
        pagina = doc.metadata.get("page", 0) + 1  # PyPDFLoader conta de 0
        partes.append(f"[{arquivo} - página {pagina}]\n{doc.page_content}")
    return "\n\n---\n\n".join(partes)


def extrair_fontes(docs: list[Document]) -> list[dict]:
    """Lista única de (arquivo, página) usados na resposta."""
    vistas = {
        (d.metadata.get("arquivo", "documento"), d.metadata.get("page", 0) + 1)
        for d in docs
    }
    return [{"arquivo": a, "pagina": p} for a, p in sorted(vistas)]


class ChatPDFRAG:
    """Responde perguntas buscando trechos relevantes nos PDFs indexados."""

    def __init__(self, vectorstore: FAISS, k: int = TOP_K):
        self.retriever = vectorstore.as_retriever(search_kwargs={"k": k})
        llm = ChatOpenAI(model=MODELO_CHAT, temperature=0)
        self._condensar = PROMPT_CONDENSAR | llm | StrOutputParser()
        self._responder = PROMPT_RESPOSTA | llm | StrOutputParser()

    @classmethod
    def from_pasta(cls, pasta: Path) -> "ChatPDFRAG":
        """Atalho: PDFs da pasta -> chunks -> índice -> pronto para perguntar."""
        documentos = carregar_pdfs(pasta)
        chunks = dividir_documentos(documentos)
        if not chunks:
            raise ValueError(
                "Não foi possível extrair texto dos PDFs. Se forem documentos "
                "escaneados (imagens), é preciso aplicar OCR antes."
            )
        return cls(criar_vectorstore(chunks))

    def responder(
        self, pergunta: str, historico: list[BaseMessage]
    ) -> tuple[str, list[dict]]:
        """Devolve (resposta, fontes). `historico` não inclui a pergunta atual."""
        historico = historico[-MAX_MENSAGENS_HISTORICO:]

        # Perguntas como "e no segundo capítulo?" só fazem sentido com o
        # histórico; reescrevemos antes de buscar no índice.
        busca = pergunta
        if historico:
            busca = self._condensar.invoke(
                {"historico": historico, "pergunta": pergunta}
            )

        docs = self.retriever.invoke(busca)
        resposta = self._responder.invoke(
            {
                "contexto": formatar_contexto(docs),
                "historico": historico,
                "pergunta": pergunta,
            }
        )
        return resposta, extrair_fontes(docs)

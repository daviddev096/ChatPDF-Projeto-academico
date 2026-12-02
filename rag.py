"""Pipeline RAG do ChatPDF.

Fluxo:
    PDFs -> texto (PyPDFLoader) -> chunks (RecursiveCharacterTextSplitter)
         -> embeddings (Gemini ou OpenAI) -> índice vetorial (FAISS)

    Pergunta -> (reescrita com o histórico) -> busca dos chunks mais
    parecidos -> LLM responde usando só esses chunks -> resposta + fontes

O provedor de IA é escolhido pela variável LLM_PROVIDER do .env
("gemini", o padrão, ou "openai"). As variáveis são lidas na hora do uso
(e não ao importar o módulo) para respeitar o .env carregado pelo app.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
MAX_MENSAGENS_HISTORICO = 6

# Tamanho dos vetores. Os dois provedores geram 1536 dimensões (o Gemini
# permite escolher). Precisa bater com a coluna `chunk.embedding` do Postgres.
EMBEDDING_DIM = 1536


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


# ------------------------------------------------------------------ provedor


class ErroProvedorIA(RuntimeError):
    """Falha ao falar com o provedor de IA (chave, cota, rede, modelo...)."""


def _chamar(funcao: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return funcao(*args, **kwargs)
    except Exception as erro:
        raise ErroProvedorIA(f"{type(erro).__name__}: {erro}") from erro


def provedor() -> str:
    nome = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if nome not in ("gemini", "openai"):
        raise ValueError(
            f"LLM_PROVIDER inválido: '{nome}'. Use 'gemini' ou 'openai'."
        )
    return nome


def _valor_chave() -> str | None:
    """A chave do provedor atual, ou None se faltar ou for o texto de exemplo."""
    if provedor() == "gemini":
        valor = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    else:
        valor = os.getenv("OPENAI_API_KEY")
    if not valor or valor.strip().startswith("sua_chave"):
        return None
    valor = valor.strip()
    # Chaves da OpenAI sempre começam com "sk-". Valores como "key_..." são o
    # ID da chave no painel, e não a chave secreta.
    if provedor() == "openai" and not valor.startswith("sk-"):
        return None
    return valor


def chave_configurada() -> bool:
    return _valor_chave() is not None


def mensagem_chave_ausente() -> str:
    if provedor() == "gemini":
        return "Defina GOOGLE_API_KEY com uma chave válida no arquivo .env para usar o chat."
    return (
        "Defina OPENAI_API_KEY no arquivo .env com a chave secreta da OpenAI "
        "(ela começa com sk-) para usar o chat."
    )


def criar_embeddings() -> Any:
    """Modelo de embeddings usado tanto na indexação quanto na busca."""
    chave = _valor_chave()
    if provedor() == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        os.environ.setdefault("GOOGLE_API_KEY", chave or "")
        return GoogleGenerativeAIEmbeddings(
            model=os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2"),
            output_dimensionality=EMBEDDING_DIM,
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )


def criar_llm() -> Any:
    """Modelo de chat que escreve a resposta."""
    chave = _valor_chave()
    if provedor() == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        os.environ.setdefault("GOOGLE_API_KEY", chave or "")
        # Sem `temperature` de propósito: nos modelos Gemini 3 o padrão (1.0) é
        # o recomendado, e valores menores podem piorar o raciocínio.
        def modelo(nome: str) -> Any:
            # Sem limite de tempo, uma demora ou limite de cota deixa o app
            # girando para sempre; assim o erro aparece na tela.
            return ChatGoogleGenerativeAI(model=nome, timeout=60, max_retries=1)

        principal = modelo(os.getenv("GEMINI_CHAT_MODEL", "gemini-3.8-flash"))
        # Se o modelo principal estiver sobrecarregado (503) ou sem cota,
        # tenta automaticamente um modelo mais leve.
        reserva = modelo(
            os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
        )
        return principal.with_fallbacks([reserva])

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"), temperature=0
    )


def embeddings_de_textos(textos: list[str]) -> list[list[float]]:
    """Embeddings dos chunks (indexação)."""
    return _chamar(criar_embeddings().embed_documents, textos)


def embedding_de_pergunta(pergunta: str) -> list[float]:
    """Embedding da pergunta (busca)."""
    return _chamar(criar_embeddings().embed_query, pergunta)


# ----------------------------------------------------------------------- PDF


def carregar_pdf(caminho: Path, nome: str | None = None) -> list[Document]:
    """Lê um PDF. Cada página vira um Document (page começa em 0)."""
    paginas = PyPDFLoader(str(caminho)).load()
    for pagina in paginas:
        pagina.metadata["arquivo"] = nome or caminho.name
    return paginas


def carregar_pdfs(pasta: Path) -> list[Document]:
    """Lê todos os PDFs da pasta."""
    documentos: list[Document] = []
    for caminho in sorted(pasta.glob("*.pdf")):
        documentos.extend(carregar_pdf(caminho))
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
    # normalize_L2: vetores do Gemini com 1536 dimensões não vêm normalizados,
    # e sem isso o FAISS (distância euclidiana) ranquearia pior que o cosseno.
    return _chamar(
        FAISS.from_documents, chunks, criar_embeddings(), normalize_L2=True
    )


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


# ----------------------------------------------------------------------- RAG


class ChatPDFRAG:
    """Responde perguntas buscando trechos relevantes nos PDFs indexados.

    `buscar` é qualquer função que recebe a pergunta e devolve os chunks mais
    parecidos. Assim o mesmo RAG funciona com FAISS (Streamlit) ou com
    pgvector (API).
    """

    def __init__(self, buscar: Callable[[str], list[Document]]):
        self._buscar = buscar
        llm = criar_llm()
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
        retriever = criar_vectorstore(chunks).as_retriever(
            search_kwargs={"k": TOP_K}
        )
        return cls(retriever.invoke)

    def responder(
        self, pergunta: str, historico: list[BaseMessage]
    ) -> tuple[str, list[dict]]:
        """Devolve (resposta, fontes). `historico` não inclui a pergunta atual."""
        historico = historico[-MAX_MENSAGENS_HISTORICO:]

        # Perguntas como "e no segundo capítulo?" só fazem sentido com o
        # histórico; reescrevemos antes de buscar no índice.
        busca = pergunta
        if historico:
            busca = _chamar(
                self._condensar.invoke,
                {"historico": historico, "pergunta": pergunta},
            )

        docs = self._buscar(busca)
        resposta = _chamar(
            self._responder.invoke,
            {
                "contexto": formatar_contexto(docs),
                "historico": historico,
                "pergunta": pergunta,
            },
        )
        return resposta, extrair_fontes(docs)

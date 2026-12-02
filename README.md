# 🤖 ChatPDF - Assistente de Documentos com RAG & LangChain

Projeto acadêmico desenvolvido para a disciplina de **Paradigmas de Linguagem Python e Inteligência Artificial**.

O **ChatPDF** permite fazer upload de documentos PDF e conversar com o conteúdo deles usando **RAG (Retrieval-Augmented Generation)**. Cada resposta mostra as **fontes** (arquivo e página) de onde a informação veio. O projeto tem duas formas de uso:

- **App Streamlit** (`01-app.py`): interface web simples, com índice vetorial em memória.
- **API REST em FastAPI** (`api/`): guarda documentos, embeddings, conversas e mensagens no **PostgreSQL com pgvector**, pronta para ser consumida por um frontend.

---

## 📌 Status do Projeto

- [x] **Interface gráfica**: Streamlit com upload de múltiplos PDFs e chat.
- [x] **Memória da conversa**: histórico de mensagens com `ConversationBufferMemory`.
- [x] **Pipeline RAG** (`rag.py`):
  - Extração de texto com `PyPDFLoader`.
  - Divisão em chunks com `RecursiveCharacterTextSplitter` (1000 caracteres, sobreposição de 200).
  - Embeddings do Gemini (ou da OpenAI), escolhidos no `.env`.
  - Busca por similaridade com FAISS (Streamlit) ou pgvector (API).
  - Reescrita da pergunta com o histórico e resposta apenas com base nos trechos encontrados.
  - Modelo de reserva automático se o principal estiver sobrecarregado.
- [x] **API REST** (FastAPI): documentos, conversas e mensagens com RAG.
- [x] **Banco vetorial**: embeddings no PostgreSQL com **pgvector** (índice HNSW, distância de cosseno).
- [ ] **Próximo passo**: frontend em Angular consumindo a API.

---

## 🛠️ Tecnologias Utilizadas

- **[Python 3.10+](https://www.python.org/)**: linguagem principal.
- **[Streamlit](https://streamlit.io/)**: interface web interativa.
- **[LangChain](https://www.langchain.com/)**: orquestração do LLM, memória da conversa, divisão de texto e busca vetorial.
- **[Gemini API](https://ai.google.dev/)** (padrão) ou **[OpenAI API](https://openai.com/)**: modelo de linguagem e embeddings, escolhidos com `LLM_PROVIDER` no `.env`.
- **[FAISS](https://github.com/facebookresearch/faiss)**: índice vetorial em memória usado pelo app Streamlit.
- **[FastAPI](https://fastapi.tiangolo.com/)** e **[Pydantic](https://docs.pydantic.dev/)**: API REST e validação dos dados.
- **[PostgreSQL](https://www.postgresql.org/)** com **[pgvector](https://github.com/pgvector/pgvector)**: persistência e busca vetorial.
- **[SQLAlchemy 2.0](https://www.sqlalchemy.org/)**: acesso ao banco.
- **[Docker Compose](https://docs.docker.com/compose/)**: sobe o PostgreSQL localmente.

---

## 💡 Como Funciona

```text
PDF ─► texto ─► chunks ─► embeddings ─► índice vetorial (FAISS ou pgvector)

Pergunta ─► reescrita com o histórico ─► busca dos trechos mais parecidos
         ─► LLM responde só com esses trechos ─► resposta + fontes
```

1. **Upload**: você envia um ou mais PDFs.
2. **Indexação**: o texto é dividido em chunks e cada chunk vira um vetor (embedding).
3. **Pergunta**: a pergunta também vira um vetor, e os 4 trechos mais parecidos são recuperados.
4. **Resposta**: o modelo responde em português usando somente esses trechos. Se a resposta não estiver nos documentos, ele diz isso em vez de inventar.

---

## 📁 Estrutura do Projeto

```text
ChatPDF/
├── 01-app.py            # App Streamlit
├── rag.py               # Pipeline RAG (provedor de IA, chunks, embeddings, FAISS, resposta)
├── api/
│   ├── main.py          # Rotas e configuração do FastAPI
│   ├── servicos.py      # Indexar PDF, buscar chunks, responder (RAG)
│   ├── models.py        # Tabelas: documento, chunk (vector), conversa, mensagem
│   ├── schemas.py       # Formato de entrada e saída (Pydantic)
│   └── database.py      # Conexão SQLAlchemy com o PostgreSQL
├── files/               # PDFs enviados pelo app Streamlit
├── docker-compose.yml   # PostgreSQL com pgvector
├── requirements.txt     # Dependências
├── .env.example         # Modelo do arquivo de variáveis de ambiente
└── README.md
```

---

## 🚀 Como Executar

### 1. Pré-requisitos

- Python 3.10 ou superior.
- [Docker](https://www.docker.com/) (somente para a API com PostgreSQL).

### 2. Ambiente virtual e dependências

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# Linux/macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Variáveis de ambiente

Copie `.env.example` para `.env` e preencha a chave. Com o Gemini (padrão), crie a chave em https://aistudio.google.com/apikey:

```text
LLM_PROVIDER=gemini
GOOGLE_API_KEY=cole_sua_chave_aqui
```

Para usar a OpenAI no lugar: `LLM_PROVIDER=openai` e `OPENAI_API_KEY` (a chave secreta começa com `sk-`).

Variáveis opcionais: `GEMINI_CHAT_MODEL`, `GEMINI_FALLBACK_MODEL`, `GEMINI_EMBEDDING_MODEL`, `OPENAI_CHAT_MODEL`, `OPENAI_EMBEDDING_MODEL`, `DATABASE_URL` e `CORS_ORIGINS` (valores padrão em `.env.example`).

> ⚠️ **Segurança**: o `.env` está no `.gitignore` e nunca deve ir para o GitHub. Coloque a chave **somente** no `.env`, nunca no `.env.example` (esse arquivo é publicado). Se uma chave vazar, revogue-a e crie outra.
>
> ⚠️ **Privacidade**: no plano gratuito do Gemini, o conteúdo enviado pode ser usado pelo Google para melhorar seus produtos. Evite enviar documentos sensíveis.

### 4a. Rodar o app Streamlit

```powershell
python -m streamlit run 01-app.py
```

Abra http://localhost:8501, envie um PDF na barra lateral, clique em **Inicializar chat** e faça perguntas.

### 4b. Rodar a API (FastAPI + PostgreSQL)

```powershell
docker compose up -d
uvicorn api.main:app --reload
```

A documentação interativa fica em http://localhost:8000/docs. As tabelas e a extensão `vector` são criadas automaticamente na primeira execução.

---

## 🌐 API REST

| Método | Rota | O que faz |
|---|---|---|
| GET | `/health` | Verifica se a API está no ar |
| POST | `/documentos` | Envia um PDF, gera os embeddings e salva |
| GET | `/documentos` | Lista os documentos indexados |
| DELETE | `/documentos/{id}` | Apaga o documento e seus chunks |
| POST | `/conversas` | Cria uma conversa |
| GET | `/conversas` | Lista as conversas |
| GET | `/conversas/{id}/mensagens` | Histórico da conversa |
| POST | `/conversas/{id}/mensagens` | Pergunta com RAG; devolve a resposta e as fontes |

Exemplo (PowerShell):

```powershell
curl.exe -F "arquivo=@files/seu_arquivo.pdf" http://localhost:8000/documentos
curl.exe -X POST -H "Content-Type: application/json" -d '{\"titulo\":\"Teste\"}' http://localhost:8000/conversas
curl.exe -X POST -H "Content-Type: application/json" -d '{\"pergunta\":\"Qual o assunto do documento?\"}' http://localhost:8000/conversas/1/mensagens
```

---

## 🩺 Problemas Comuns

| Mensagem | Causa e solução |
|---|---|
| `No module named '...'` | Dependências não instaladas. Com o `.venv` ativo, rode `python -m pip install -r requirements.txt`. |
| `API key not valid` / `401` | A chave está errada, foi revogada ou foi colada no lugar errado. Gemini: crie outra no AI Studio. OpenAI: use a chave secreta (`sk-...`), e não o ID da chave. |
| `429` ou `insufficient_quota` | OpenAI: conta sem saldo. Gemini: limite de uso do plano gratuito; espere um pouco ou use `GEMINI_CHAT_MODEL=gemini-3.5-flash-lite`. |
| `503 UNAVAILABLE` | Modelo sobrecarregado pelo Google. O app tenta o modelo de reserva sozinho; se persistir, tente mais tarde. |
| Spinner "Gerando resposta" não termina | A chamada ao modelo tem limite de 60 s e depois mostra o erro na tela. |
| "Não foi possível extrair texto" | O PDF é composto por imagens (escaneado). É preciso aplicar OCR antes. |
| `.env` alterado e nada muda | Salve o arquivo (`Ctrl+S`) e clique em **Inicializar chat** de novo; se persistir, reinicie o Streamlit. |

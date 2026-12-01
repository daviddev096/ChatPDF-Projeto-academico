# 🤖 ChatPDF - Assistente de Documentos com RAG & LangChain

Projeto acadêmico desenvolvido para a disciplina de **Paradigmas de Linguagem Python e Inteligência Artificial**.

O **ChatPDF** é uma aplicação web interativa que permite aos usuários fazerem upload de documentos em formato PDF e conversarem diretamente com o conteúdo desses arquivos utilizando técnicas de **RAG (Retrieval-Augmented Generation)**, **LangChain** e **Streamlit**.

---

## 📌 Status do Projeto

- [x] **Interface Gráfica**: Layout interativo com Streamlit e área de upload de múltiplos PDFs.
- [x] **Gerenciamento de Arquivos**: Persistência local de documentos PDF carregados na pasta `files/`.
- [x] **Gerenciamento de Memória**: Estruturação do histórico de mensagens com `ConversationBufferMemory`.
- [x] **RAG Pipeline** (`rag.py`):
  - Extração de texto dos PDFs com `PyPDFLoader`.
  - Divisão de texto em chunks (`RecursiveCharacterTextSplitter`).
  - Vetorização com Embeddings da OpenAI (`OpenAIEmbeddings`).
  - Armazenamento em Vector Database (FAISS, em memória).
  - Reescrita da pergunta com o histórico, busca dos trechos relevantes e resposta com fontes (arquivo e página).
- [ ] **Próximo Passo**: API Spring Boot (Java) com PostgreSQL.

---

## 🛠️ Tecnologias Utilizadas

- **[Python 3.10+](https://www.python.org/)**: Linguagem de programação principal.
- **[Streamlit](https://streamlit.io/)**: Framework para criação da interface web interativa.
- **[LangChain](https://www.langchain.com/)**: Framework para orquestração de LLMs, memória da conversa e busca vetorial.
- **[OpenAI API](https://openai.com/)**: Provedor do modelo de linguagem (GPT) e embeddings.
- **Pathlib**: Manipulação e persistência de diretórios e arquivos locais.

---
💡 Como Funciona (Fluxo da Aplicação)

    Upload de PDFs: Faça o upload de um ou mais documentos PDF através da barra lateral.

    Inicialização do Chat: Clique no botão "Inicializar chat" para salvar os arquivos e configurar a sessão.

    Conversa: Digite perguntas no campo de chat para consultar o conteúdo dos PDFs carregados.

## 📁 Estrutura do Projeto

```text
chatpdf-project/
├── files/               # Diretório onde os arquivos PDF enviados são salvos
├── 01-app.py            # Código principal da aplicação Streamlit
├── rag.py               # Pipeline RAG (chunks, embeddings, FAISS, resposta)
├── requirements.txt     # Dependências do projeto
├── .env                 # Variáveis de ambiente (Chave da API da OpenAI)
└── README.md            # Documentação do projeto

---

🚀 Como Executar o Projeto
1. Pré-requisitos

Certifique-se de ter o Python 3.10 ou superior instalado.
2. Criar e Ativar o Ambiente Virtual
Bash

# Linux/macOS
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate

3. Instalar as Dependências
Bash

pip install -r requirements.txt

4. Configurar as Variáveis de Ambiente

Crie um arquivo .env na raiz do projeto e insira sua chave da API da OpenAI:
Snippet de código

OPENAI_API_KEY=sua_chave_openai_aqui

5. Executar a Aplicação
Bash

streamlit run 01-app.py


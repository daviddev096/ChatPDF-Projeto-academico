# 🤖 ChatPDF - Assistente de Documentos com RAG & LangChain

Projeto acadêmico desenvolvido para a disciplina de **Paradigmas de Linguagem Python e Inteligência Artificial**.

O **ChatPDF** é uma aplicação web interativa que permite aos usuários fazerem upload de documentos em formato PDF e conversarem diretamente com o conteúdo desses arquivos utilizando técnicas de **RAG (Retrieval-Augmented Generation)**, **LangChain** e **Streamlit**.

---

## 📌 Status do Projeto

- [x] **Interface Gráfica**: Layout interativo com Streamlit e área de upload de múltiplos PDFs.
- [x] **Gerenciamento de Arquivos**: Persistência local de documentos PDF carregados na pasta `files/`.
- [x] **Gerenciamento de Memória**: Estruturação do histórico de mensagens com `ConversationBufferMemory`.
- [ ] **Próximo Passo (RAG Pipeline)**:
  - Extração de texto dos PDFs com `PyPDFLoader` / `PyPDFDirectoryLoader`.
  - Divisão de texto em chunks (`RecursiveCharacterTextSplitter`).
  - Vetorização com Embeddings da OpenAI (`OpenAIEmbeddings`).
  - Armazenamento em Vector Database (FAISS / Chroma).
  - Integração com `ConversationalRetrievalChain`.

---

## 🛠️ Tecnologias Utilizadas

- **[Python 3.10+](https://www.python.org/)**: Linguagem de programação principal.
- **[Streamlit](https://streamlit.io/)**: Framework para criação da interface web interativa.
- **[LangChain](https://www.langchain.com/)**: Framework para orquestração de LLMs, memória da conversa e busca vetorial.
- **[OpenAI API](https://openai.com/)**: Provedor do modelo de linguagem (GPT) e embeddings.
- **Pathlib**: Manipulação e persistência de diretórios e arquivos locais.

---

## 📁 Estrutura do Projeto

```text
chatpdf-project/
├── files/               # Diretório onde os arquivos PDF enviados são salvos
├── app.py               # Código principal da aplicação Streamlit
├── requirements.txt     # Dependências do projeto
├── .env                 # Variáveis de ambiente (Chave da API da OpenAI)
└── README.md            # Documentação do projeto

# Local ReAct Agent Demo

[中文](#中文) | [English](#english)

## 中文

這是一個最小型 AI Agent 教學專案。LLM 透過 Ollama 在遠端 server 執行，
orchestrator、工具、embedding model 與向量資料庫則在本機執行。

### 專案內容

- `ask_cuba_llm.sh`：透過 SSH tunnel 直接詢問遠端 Qwen。
- `simple_agent.py`：只有 calculator 工具的 single orchestrator。
- `react_agent.py`：包含 ReAct、tool calling 與兩輪 context management。
- `build_index.py`：將示範文件轉成 embeddings 並存入 Chroma。
- `rag_agent.py`：結合遠端 LLM 與本機向量搜尋的 Agentic RAG。
- `langchain_build_index.py`：使用 LangChain 建立獨立的 Chroma 索引。
- `langchain_rag_agent.py`：使用 LangChain `create_agent` 的框架版 Agentic RAG。
- `knowledge_base/`：合成的病人資料與內部研究文件。
- `Chatbots_Lab_Course_Record.md`：後續 RAG 學習路線參考。
- `OWKIN_Senior_AI_Scientist_Interview_Prep.md`：職缺準備筆記。

### 前置需求

- 本機已安裝 Python 3、SSH、curl 與 Ollama CLI。
- 遠端 server 的 Ollama API 在 `127.0.0.1:11434` 執行。
- 遠端已有 `qwen2.5:7b` 與 `qwen3:8b` 模型。
- 本機可以使用 SSH 登入遠端 server。

設定遠端 SSH target：

```bash
export CUBA_SSH_TARGET="user@server.example.com"
```

### 基礎 Agent 範例

直接詢問 LLM，並在需要時建立 SSH tunnel：

```bash
./ask_cuba_llm.sh "What is tool calling?"
```

執行最小 tool-calling agent：

```bash
python3 simple_agent.py "What is 17 * 23 + 5?"
```

啟動具有兩輪短期記憶的 ReAct agent：

```bash
python3 react_agent.py
```

### Agentic RAG

建立獨立環境、安裝套件並建立向量索引：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rag.txt
.venv/bin/python build_index.py
```

第一次執行會下載 embedding model。模型已有本機快取且需要離線執行時，可在
指令前加上 `HF_HUB_OFFLINE=1`。

執行 RAG Agent：

```bash
.venv/bin/python rag_agent.py
```

也可以指定問題：

```bash
.venv/bin/python rag_agent.py \
  "Based on the patient findings and internal studies, which gene should be prioritized?"
```

修改 `knowledge_base/` 的文件後，請重新執行 `build_index.py`。

### LangChain 版本

安裝 LangChain 整合套件並建立獨立索引：

```bash
.venv/bin/python -m pip install -r requirements-langchain.txt
.venv/bin/python langchain_build_index.py
```

執行 LangChain Agent：

```bash
.venv/bin/python langchain_rag_agent.py
```

兩版程式的逐行比較與安裝細節位於 `reports/`。

> `react_agent.py` 與 `knowledge_base/` 使用合成教學資料，不可用於科學或臨床判斷。

## English

This is a minimal educational AI agent project. The LLM runs remotely through
Ollama, while the orchestrator, tools, embedding model, and vector database run
locally.

### Project Contents

- `ask_cuba_llm.sh`: Query remote Qwen through an SSH tunnel.
- `simple_agent.py`: A single orchestrator with a calculator tool.
- `react_agent.py`: A ReAct agent with tool calling and a two-turn context limit.
- `build_index.py`: Embed the demo documents and store them in Chroma.
- `rag_agent.py`: Agentic RAG using a remote LLM and local vector retrieval.
- `langchain_build_index.py`: Build a separate Chroma index through LangChain.
- `langchain_rag_agent.py`: Agentic RAG using LangChain `create_agent`.
- `knowledge_base/`: Synthetic patient and internal study documents.
- `Chatbots_Lab_Course_Record.md`: Reference roadmap for further RAG study.
- `OWKIN_Senior_AI_Scientist_Interview_Prep.md`: Interview preparation notes.

### Prerequisites

- Python 3, SSH, curl, and the Ollama CLI installed locally.
- Ollama serving its API at `127.0.0.1:11434` on the remote server.
- The remote Ollama installation has `qwen2.5:7b` and `qwen3:8b`.
- SSH access from the local machine to the remote server.

Configure the remote SSH target:

```bash
export CUBA_SSH_TARGET="user@server.example.com"
```

### Basic Agent Examples

Query the LLM directly and open the SSH tunnel when needed:

```bash
./ask_cuba_llm.sh "What is tool calling?"
```

Run the minimal tool-calling agent:

```bash
python3 simple_agent.py "What is 17 * 23 + 5?"
```

Start the ReAct agent with a two-turn context limit:

```bash
python3 react_agent.py
```

### Agentic RAG

Create an isolated environment, install dependencies, and build the vector index:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rag.txt
.venv/bin/python build_index.py
```

The first run downloads the embedding model. If the model is already cached and
you need offline execution, prefix the command with `HF_HUB_OFFLINE=1`.

Run the RAG agent:

```bash
.venv/bin/python rag_agent.py
```

You can also provide a question:

```bash
.venv/bin/python rag_agent.py \
  "Based on the patient findings and internal studies, which gene should be prioritized?"
```

Run `build_index.py` again after changing documents in `knowledge_base/`.

### LangChain Version

Install the LangChain integrations and build its separate index:

```bash
.venv/bin/python -m pip install -r requirements-langchain.txt
.venv/bin/python langchain_build_index.py
```

Run the LangChain agent:

```bash
.venv/bin/python langchain_rag_agent.py
```

See `reports/` for line-by-line comparison and installation details.

> `react_agent.py` and `knowledge_base/` contain synthetic educational data and must not be used for scientific or clinical decisions.

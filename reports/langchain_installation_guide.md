# LangChain Installation Guide / LangChain 安裝指南

**Date / 日期:** 2026-08-23
**Project / 專案:** local-react-agent-demo
**Scope / 範圍:** Reproducible installation and execution of the project's LangChain Agentic RAG on macOS. / 在 macOS 可重現地安裝並執行本專案 LangChain Agentic RAG。

## Questions addressed / 回答問題

1. How is LangChain installed without changing the Conda base environment? / 如何不影響 Conda base 安裝 LangChain？
2. Which package provides each RAG component? / 每個 RAG 元件由哪個套件提供？
3. How are the index, SSH tunnel, and agent executed and checked? / 如何建立索引、SSH tunnel、執行並檢查 Agent？

## Executive summary / 摘要

- Install into the project `.venv` with `requirements-langchain.txt`; do not install into the global or Conda base Python. / 使用 `requirements-langchain.txt` 安裝至專案 `.venv`，不要安裝到全域或 Conda base。
- The first index build may download the multilingual embedding model. Later runs can use `HF_HUB_OFFLINE=1`. / 第一次建索引可能下載多語 embedding model，之後可用離線模式。
- LangChain connects to the existing Ollama API through the same local SSH tunnel at `127.0.0.1:11435`; no LangSmith account or API key is required. / LangChain 沿用本機 11435 SSH tunnel，不需要 LangSmith 帳號或 API key。

## 1. Environment preparation / 環境準備

### Source and method / 來源與方法

Commands are based on `requirements-langchain.txt` and the successful project installation on Python 3.12.0, x86_64 macOS. / 指令依據需求檔及本專案在 Python 3.12.0、x86_64 macOS 的成功安裝結果。

### Results / 操作

From the repository root / 在專案根目錄執行：

```bash
cd /Volumes/Fish/Jobs_prepare/OWKIN
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-langchain.txt
```

Confirm that dependency resolution is healthy / 確認相依套件完整：

```bash
.venv/bin/python -m pip check
```

Expected output / 預期輸出：

```text
No broken requirements found.
```

**Assessment / 評估:** `.venv` isolates LangChain and its dependencies from Conda base and unrelated projects. / `.venv` 將 LangChain 與 Conda base、其他專案隔離。

## 2. Package roles / 套件角色

### Source and method / 來源與方法

The package names follow the current split integrations documented by LangChain: [ChatOllama](https://docs.langchain.com/oss/python/integrations/chat/ollama), [Chroma](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma), and [Hugging Face embeddings](https://docs.langchain.com/oss/python/integrations/vectorstores). / 套件名稱依 LangChain 官方目前的拆分式整合。

### Results / 結果

| Package / 套件 | Role / 用途 | Verified version / 實測版本 |
|---|---|---:|
| `langchain` | `create_agent` API | 1.3.16 |
| `langchain-core` | Messages, tools, documents / 訊息、工具、文件介面 | 1.6.0 |
| `langchain-ollama` | `ChatOllama` client | 1.1.0 |
| `langchain-huggingface` | `HuggingFaceEmbeddings` | 1.2.2 |
| `langchain-chroma` | LangChain Chroma vector store | 1.1.0 |
| `langchain-text-splitters` | `RecursiveCharacterTextSplitter` | 1.1.2 |
| `langgraph` | Runtime used by `create_agent` / Agent 執行引擎 | 1.2.11 |

`requirements-langchain.txt` references `requirements-rag.txt`, so Chroma, SentenceTransformers, NumPy, PyTorch, and Transformers are installed in the same environment. / LangChain 需求檔會引用原本 RAG 需求檔，因此底層套件安裝於同一環境。

**Assessment / 評估:** Using provider-specific integration packages avoids deprecated monolithic imports and keeps ownership clear. / 使用供應商專屬整合套件可避免淘汰中的大型整合入口，責任也更清楚。

## 3. Build the LangChain index / 建立 LangChain 索引

### Source and method / 來源與方法

`langchain_build_index.py` reads `knowledge_base/*.txt`, creates LangChain `Document` objects, splits them with `RecursiveCharacterTextSplitter`, embeds them, and writes `langchain_vector_db/`. / 索引程式讀取文字檔、建立 `Document`、切段、embedding，最後寫入獨立資料庫。

### Results / 操作

First run with network access / 第一次且可連網：

```bash
.venv/bin/python langchain_build_index.py
```

The first run downloads `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` if it is not already cached. / 若本機沒有快取，第一次會下載 embedding model。

Offline run after the model is cached / 模型已有快取後離線執行：

```bash
HF_HUB_OFFLINE=1 .venv/bin/python langchain_build_index.py
```

Verified output / 實測輸出：

```text
[index] Loaded and split 3 chunks
[index] Embedding model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
[index] Stored 3 chunks in .../langchain_vector_db
```

These lines are printed by `langchain_build_index.py:61`, `:68`, and `:89`. / 三行分別由索引程式第 61、68、89 行印出。

**Assessment / 評估:** The LangChain database is separate from the manual `vector_db/`, allowing independent rebuilding and comparison. / LangChain 資料庫與手寫版分離，可獨立重建與比較。

## 4. Configure the remote LLM / 設定遠端 LLM

### Source and method / 來源與方法

The program reuses `ensure_tunnel()` from `react_agent.py`. The local URL is `http://127.0.0.1:11435`; SSH forwards it to Ollama at remote `127.0.0.1:11434`. / 程式重用 SSH tunnel helper，將本機 11435 轉送至遠端 Ollama 11434。

### Results / 操作

Set the SSH destination without storing it in Git / 設定 SSH 目的地但不要寫入 Git：

```bash
export CUBA_SSH_TARGET="user@server.example.com"
```

Run the agent / 執行 Agent：

```bash
.venv/bin/python langchain_rag_agent.py
```

Run with a custom question / 自訂問題：

```bash
.venv/bin/python langchain_rag_agent.py \
  "Based on the patient findings and internal studies, which gene should be prioritized?"
```

No LangSmith key is required. LangSmith tracing is optional and is not enabled by this project. / 不需要 LangSmith key；本專案沒有啟用選用的 tracing。

**Assessment / 評估:** LangChain changes the Python client and orchestration layer, not the existing network topology or Ollama server. / LangChain 改變的是 Python client 與協調層，不改變既有網路與 Ollama server。

## 5. Verification and troubleshooting / 驗證與排錯

### Source and method / 來源與方法

The project includes a deterministic integration test that exercises LangChain orchestration and the real local retriever without requiring the private LLM server. / 專案提供可預測的整合測試，不需私人 LLM server 也能驗證 LangChain 與真實本機 retriever。

### Results / 操作

Run the local integration test / 執行本機整合測試：

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m unittest \
  tests/test_langchain_rag_agent.py -v
```

Verified result / 實測結果：

```text
Ran 1 test
OK
```

Common failures / 常見錯誤：

| Error / 錯誤 | Cause / 原因 | Action / 處理 |
|---|---|---|
| `LangChain index missing` | Index not built / 尚未建索引 | Run `langchain_build_index.py` |
| Hugging Face connection error | Model absent or network unavailable / 無模型快取或網路 | Connect once without `HF_HUB_OFFLINE=1` |
| SSH port 22 timeout | VPN, route, or server unavailable / VPN、路由或 server 問題 | Restore connectivity, then retry |
| Cannot reach Ollama | Tunnel or remote Ollama unavailable / tunnel 或 Ollama 未啟動 | Verify SSH and remote Ollama |
| `pip check` failure | Incompatible environment / 套件衝突 | Recreate `.venv`, reinstall requirements |

**Assessment / 評估:** A successful local test proves the LangChain loop and retrieval path; only a live run can verify current remote Qwen availability and answer quality. / 本機測試可證明 LangChain loop 與檢索；只有 live run 能驗證當下遠端 Qwen 與回答品質。

## Overall assessment / 整體評估

The recommended installation is reproducible and keeps the manual and LangChain implementations side by side. A new user needs network access only for package and model downloads; afterward, embedding and vector retrieval can run locally, while final Agent answers still require access to the remote Ollama server. / 建議安裝方式可重現，並保留兩版對照。新環境只在下載套件與模型時需要網路；之後 embedding 與檢索可在本機執行，但最終 Agent 回答仍需遠端 Ollama。

## Limitations / 限制

- Package versions are bounded by requirement ranges; a future install may resolve newer compatible patch versions. / 需求檔使用版本範圍，未來可能解析到較新的相容版本。
- The documented server address is a placeholder by design; private connection details must remain outside Git. / 文件刻意使用 placeholder，私人連線資訊不得進 Git。
- The report covers macOS execution; other operating systems use different virtual-environment paths. / 本報告以 macOS 為主，其他系統的虛擬環境路徑不同。

## Files used / 使用檔案

Paths are relative to the project root. / 路徑相對於專案根目錄。

- **Requirements / 需求:** `requirements-langchain.txt`, `requirements-rag.txt`
- **Index builder / 索引:** `langchain_build_index.py`
- **Agent / Agent 程式:** `langchain_rag_agent.py`
- **Connectivity helper / 連線 helper:** `react_agent.py`
- **Test / 測試:** `tests/test_langchain_rag_agent.py`
- **User instructions / 使用說明:** `README.md`

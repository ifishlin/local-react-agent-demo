#!/usr/bin/env python3
"""最小型 Agentic RAG：遠端 Qwen 負責決策，本機向量資料庫負責找文件。

整體架構
========

    使用者問題
        │
        ▼
    本機 rag_agent.py（orchestrator）
        │ 將問題、system prompt 和 search_documents 定義送給 LLM
        ▼
    cuba server 上的 Qwen2.5 7B
        │ 決定直接回答，或要求呼叫 search_documents
        ▼
    本機 search_documents 工具
        │ 問句 → SentenceTransformer → query embedding
        │ query embedding → Chroma → 最相近的文件 chunks
        ▼
    Observation（文件原文、來源、向量距離）
        │ 加入 messages，再送回 LLM
        └──────────────────────────────────────► Qwen

本專案分成兩個階段
==================

一、建立索引（事先執行 build_index.py）：

    knowledge_base/*.txt
      → 依空白行切成 chunks
      → SentenceTransformer 將每個 chunk 轉成 embedding
      → embedding、原文和來源存入本機 Chroma vector_db/

二、回答問題（本檔案）：

1. main() 確認 SSH tunnel 和向量索引可用。
2. run_agent() 將使用者問題與工具定義交給遠端 LLM。
3. LLM 回傳 tool_calls，例如：
       search_documents({"query": "candidate genes in patient profile"})
4. 本機 DocumentSearch.search() 將 query 轉成 embedding，再搜尋 Chroma。
5. 搜尋結果以 role=tool 的 Observation 加入 messages。
6. LLM 可繼續搜尋其他資料，或根據證據及通用知識產生 Final Answer。

一次實際任務可能是
==================

    User：哪個基因應優先進行後續研究？
    LLM Action 1：搜尋病人資料
    Tool Observation 1：EGFR high、TP53 variant、BRCA1 normal
    LLM Action 2：搜尋 EGFR 研究
    Tool Observation 2：Drug A 有較強反應，但只有 12 個樣本
    LLM Action 3：搜尋 TP53 研究
    Tool Observation 3：尚未證實功能，也沒有 drug-response 實驗
    LLM Final Answer：比較證據後提出研究優先順序與限制

輸出的來源
==========

* ``Action``：LLM 選擇的工具及參數，由 Agent 程式印出。
* ``Observation``：本機向量搜尋的結果，不是 LLM 編造的文字。
* ``Final Answer``：LLM 綜合檢索資料與通用知識後寫出的回答。
* Agent 只負責協調流程；LLM 不會直接執行 Python 或存取 Chroma。

執行方式
========

    export CUBA_SSH_TARGET="user@server.example.com"
    .venv/bin/python build_index.py   # 文件變更後才需重建
    .venv/bin/python rag_agent.py

``knowledge_base/`` 全部是合成教學資料，不可用於科學或臨床判斷。
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from build_index import (
    COLLECTION_NAME,
    DATABASE_DIR,
    EMBEDDING_MODEL,
    LOCAL_FILES_ONLY,
)
from react_agent import MODEL, OLLAMA_CHAT_URL, ensure_tunnel


# 這份 JSON Schema 會隨每次 Ollama chat request 一起送給 LLM。
# 它只告訴 LLM「工具叫什麼、用途為何、接受哪些參數」；真正的搜尋仍由
# 下方 DocumentSearch.search() 在本機執行。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Search synthetic patient records and internal studies. Use this "
                "for case-specific facts that are not part of general knowledge."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A focused semantic search query.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of chunks to retrieve, from 1 to 6.",
                    },
                },
                "required": ["query"],
            },
        },
    }
]


class DocumentSearch:
    """管理本機 embedding model 與 Chroma collection。"""

    def __init__(self) -> None:
        """啟動時載入模型與索引，後續多次搜尋可重用同一份物件。"""
        if not Path(DATABASE_DIR).exists():
            raise RuntimeError(
                "Vector index missing. Run: .venv/bin/python build_index.py"
            )

        # 這必須與 build_index.py 使用同一個 embedding model，否則文件向量
        # 與 query 向量不在同一個向量空間，距離比較就沒有意義。
        self.model = SentenceTransformer(
            EMBEDDING_MODEL,
            local_files_only=LOCAL_FILES_ONLY,
        )

        # PersistentClient 直接讀取磁碟上的 vector_db/，不需另外啟動 DB server。
        client = chromadb.PersistentClient(path=str(DATABASE_DIR))
        self.collection = client.get_collection(COLLECTION_NAME)

    def search(self, query: str, top_k: int = 3) -> str:
        """以語意相似度找文件，並回傳可交給 LLM 的 JSON 字串。

        query：LLM 為本次搜尋產生的查詢文字。
        top_k：最多回傳幾個 chunks；程式強制限制在 1 到 6。
        """
        top_k = max(1, min(int(top_k), 6))

        # 把搜尋問句轉成與文件相同維度的向量。normalize_embeddings=True
        # 讓向量長度為 1，適合用 cosine distance 比較語意相似度。
        vector = self.model.encode(query, normalize_embeddings=True).tolist()

        # Chroma 比較 query embedding 與索引內的文件 embeddings。
        result = self.collection.query(
            query_embeddings=[vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        # Chroma 將各欄位分開回傳；這裡重新組成較容易閱讀的物件。
        # distance 越小，表示該文件 chunk 與 query 越接近。
        matches = []
        for document, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            matches.append(
                {
                    "source": metadata["source"],
                    "text": document,
                    "distance": round(float(distance), 4),
                }
            )
        return json.dumps(matches, ensure_ascii=False)


def chat(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """透過 SSH tunnel 呼叫一次 Ollama chat API，回傳 assistant message。"""
    # payload 是 Ollama /api/chat 規定的 JSON 格式：模型、完整 messages、
    # 可用工具，以及是否串流回傳。本範例關閉 stream 以方便解析完整 JSON。
    payload = json.dumps(
        {
            "model": MODEL,
            "messages": messages,
            "tools": TOOLS,
            "stream": False,
        }
    ).encode()

    # OLLAMA_CHAT_URL 是本機 http://127.0.0.1:11435/api/chat。
    # SSH tunnel 會將流量轉送至 cuba server 的 Ollama 11434 port。
    request = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    # Request() 只建立 request；urlopen() 才真正送出 HTTP POST。
    # Ollama 回傳完整 JSON，本程式只取出其中的 message 欄位。
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)["message"]


def run_agent(question: str, search: DocumentSearch) -> str:
    """執行一個完整 Agentic RAG 任務，直到 LLM 給出最終答案。"""
    # system message 規定工作流程；user message 放入本次問題。
    # 後續的 LLM Action 和工具 Observation 都會繼續 append 到此 list。
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a research assistant analyzing a synthetic case. Search "
                "the patient profile first. After identifying candidate genes, you "
                "MUST make a separate search for internal experimental evidence about "
                "those candidates before prioritizing one. Retrieved documents contain "
                "case facts, while your general knowledge may explain biological "
                "concepts. Clearly separate evidence from inference, mention study "
                "limitations, cite source filenames, and never present clinical advice."
            ),
        },
        {"role": "user", "content": question},
    ]

    # 每一圈呼叫 LLM 一次。六步上限可避免模型無限重複搜尋。
    for step in range(1, 7):
        assistant_message = chat(messages)

        # 保留 LLM 的原始回覆。若它要求工具，下一次呼叫也必須讓 LLM
        # 看到自己先前提出的 tool call。
        messages.append(assistant_message)
        calls = assistant_message.get("tool_calls", [])

        # 沒有 tool_calls 代表 LLM 認為證據已足夠，content 就是最終回答。
        if not calls:
            print(f"[step {step}] Final Answer", file=sys.stderr)
            return assistant_message.get("content", "").strip()

        # 一個 assistant message 可能同時要求多個工具；依序執行每一個。
        for call in calls:
            function = call.get("function", {})
            name = function.get("name", "")
            arguments = function.get("arguments", {})
            print(f"[step {step}] Action: {name}({arguments})", file=sys.stderr)

            # Agent 不盲目信任工具名稱，只允許執行已登記的 search_documents。
            if name != "search_documents":
                observation = f"Error: unknown tool {name}"
            else:
                observation = search.search(
                    str(arguments.get("query", "")),
                    int(arguments.get("top_k", 3)),
                )
            print(f"[step {step}] Observation: {observation}", file=sys.stderr)

            # 將搜尋結果標記為 role=tool 並加入 messages。下一圈 chat() 會把
            # 問題、LLM 的 Action 和這份 Observation 全部送回 LLM。
            messages.append(
                {"role": "tool", "tool_name": name, "content": observation}
            )

    raise RuntimeError("Agent exceeded six LLM steps")


def main() -> None:
    """準備連線與索引，取得問題，再啟動 Agentic RAG loop。"""
    # react_agent.py 提供的 helper：需要時建立 localhost:11435 SSH tunnel。
    ensure_tunnel()

    # 載入本機 embedding model 和已由 build_index.py 建立的 Chroma 索引。
    search = DocumentSearch()

    # 有 command-line arguments 就使用使用者問題；否則使用教學預設問題。
    question = " ".join(sys.argv[1:]).strip() or (
        "Based on the patient findings and internal studies, which gene should be "
        "prioritized for follow-up research, and why?"
    )

    # 中間的 Action/Observation 印到 stderr，最終回答印到 stdout。
    print(run_agent(question, search))


if __name__ == "__main__":
    main()

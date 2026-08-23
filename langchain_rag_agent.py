#!/usr/bin/env python3
"""Agentic RAG implemented with LangChain while keeping each step observable.

Comparison / 對照：

    Manual rag_agent.py                 LangChain implementation
    -------------------                 ------------------------
    urllib HTTP request          ->     ChatOllama
    hand-written tool JSON       ->     @tool schema
    messages.append() loop       ->     create_agent / LangGraph runtime
    direct Chroma query          ->     VectorStoreRetriever

The remote Qwen model still decides when and what to retrieve. LangChain
orchestrates tool calls; it does not replace the LLM or the vector database.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import chromadb
from langchain.agents import create_agent
from langchain_chroma import Chroma
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from build_index import EMBEDDING_MODEL, LOCAL_FILES_ONLY
from langchain_build_index import COLLECTION_NAME, DATABASE_DIR
from react_agent import MODEL, OLLAMA_BASE_URL, ensure_tunnel


SYSTEM_PROMPT = (
    "You are a research assistant analyzing a synthetic case. Search the patient "
    "profile first. After identifying candidate genes, make separate searches for "
    "internal experimental evidence about those candidates before prioritizing one. "
    "Retrieved documents contain case facts; general knowledge may explain biological "
    "concepts. Separate evidence from inference, state limitations, cite source "
    "filenames, and never present clinical advice."
)


def create_search_tool(retriever):
    """Wrap a LangChain retriever as a tool that the LLM can choose to call."""

    @tool
    def search_documents(query: str) -> str:
        """Search synthetic patient records and internal experimental studies."""
        print(f"[retriever] Query: {query}", file=sys.stderr)
        documents = retriever.invoke(query)
        matches = []
        for document in documents:
            source = str(document.metadata.get("source", "unknown"))
            start = int(document.metadata.get("start_index", 0))
            print(
                f"[retriever] Retrieved: {source} (start={start})",
                file=sys.stderr,
            )
            matches.append(
                {
                    "source": source,
                    "start_index": start,
                    "text": document.page_content,
                }
            )
        return json.dumps(matches, ensure_ascii=False)

    return search_documents


def message_text(content: Any) -> str:
    """Normalize string or content-block responses into displayable text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            str(block.get("text", "")) if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return str(content).strip()


def run_agent(question: str, llm: Any | None = None) -> str:
    """Create the LangChain components and stream one complete agent task."""
    if not Path(DATABASE_DIR).exists():
        raise RuntimeError(
            "LangChain index missing. Run: "
            ".venv/bin/python langchain_build_index.py"
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"local_files_only": LOCAL_FILES_ONLY},
        encode_kwargs={"normalize_embeddings": True},
    )
    client = chromadb.PersistentClient(path=str(DATABASE_DIR))
    vector_store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 3, "fetch_k": 6},
    )
    search_tool = create_search_tool(retriever)

    if llm is None:
        llm = ChatOllama(
            model=MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0,
        )
    agent = create_agent(
        model=llm,
        tools=[search_tool],
        system_prompt=SYSTEM_PROMPT,
    )

    final_answer = ""
    for update in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        stream_mode="updates",
    ):
        for node_data in update.values():
            for message in node_data.get("messages", []):
                if isinstance(message, AIMessage) and message.tool_calls:
                    for call in message.tool_calls:
                        print(
                            f"[agent] Action: {call['name']}({call['args']})",
                            file=sys.stderr,
                        )
                elif isinstance(message, ToolMessage):
                    print(
                        f"[agent] Observation: {message_text(message.content)}",
                        file=sys.stderr,
                    )
                elif isinstance(message, AIMessage):
                    text = message_text(message.content)
                    if text:
                        final_answer = text

    if not final_answer:
        raise RuntimeError("LangChain agent finished without a final answer")
    print("[agent] Final Answer", file=sys.stderr)
    return final_answer


def main() -> None:
    """Open the SSH tunnel, accept a question, and run the LangChain agent."""
    ensure_tunnel()
    question = " ".join(sys.argv[1:]).strip() or (
        "Based on the patient findings and internal studies, which gene should be "
        "prioritized for follow-up research, and why?"
    )
    print(run_agent(question))


if __name__ == "__main__":
    main()

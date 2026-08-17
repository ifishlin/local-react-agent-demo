#!/usr/bin/env python3
"""最小型 ReAct Agent：遠端 LLM 負責決策，本機 Python 負責執行工具。

整體架構
========

    使用者
      │ 提出問題
      ▼
    本機 react_agent.py（single orchestrator）
      │ 將 system prompt、對話歷史、問題與工具定義送給 LLM
      ▼
    cuba001 上的 Qwen2.5 7B
      │ 回傳最終答案，或要求呼叫某個工具
      ▼
    本機工具 lookup_gene / calculator
      │ 回傳 observation
      └──────────────► 再交給 LLM 決定下一步

一次 ReAct 任務的典型流程
========================

1. User 問：「查 EGFR 分數，再換算成百分比。」
2. LLM 回傳 Action：lookup_gene({"gene": "EGFR"})。
3. Python 執行工具並回傳 Observation：evidence_score = 0.87。
4. 程式把原始問題、第一次 tool call 與 observation 全部再次送給 LLM。
5. LLM 回傳 Action：calculator({"expression": "0.87 * 100"})。
6. Python 回傳 Observation：87.0。
7. 程式再把完整的當輪 messages 送給 LLM，LLM 產生 Final Answer。

重要觀念
========

* LLM 不會直接執行 Python。它只回傳「想呼叫哪個工具及參數」。
* orchestrator（本檔案）驗證工具名稱、執行函式，再把結果送回 LLM。
* LLM 本身沒有記憶。每次呼叫時，程式都要重新傳送所需的 messages。
* Context management 只保留最近兩輪完成的 User/Assistant 對話。
* 當輪的 tool calls 與 observations 會保留到任務結束，之後不寫入長期歷史。
* GENE_DATABASE 是教學用假資料，不能用來做科學或臨床判斷。

執行方式
========

互動模式（可觀察兩輪 context 上限）：

    ./react_agent.py

單次問題：

    ./react_agent.py "Look up EGFR and convert its score to a percentage."
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import urllib.request
from typing import Any

# 重用 simple_agent.py 的安全算術解析器。它只允許數字與基本運算子，
# 不會像 eval() 一樣執行任意 Python 程式碼。
from simple_agent import evaluate_expression


# 本機 11435 是 SSH tunnel 的入口；真正的 Ollama API 位於 cuba001:11434。
OLLAMA_BASE_URL = "http://127.0.0.1:11435"
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"

# 7B 非 thinking 模型在這台 CPU server 上，比 Qwen3 thinking 模型更適合
# 擔任需要快速、多次呼叫的 Agent controller。
MODEL = "qwen2.5:7b"
SSH_TARGET = os.environ.get("CUBA_SSH_TARGET", "")

# Context management 的刻意小上限：只保存最近兩輪完成的對話。
# 一輪包含一個 user message 和一個 assistant final answer。
MAX_CONVERSATION_TURNS = 2

# 教學用的「本機資料庫」。真實系統可替換成 SQL、REST API 或生物資料庫。
GENE_DATABASE = {
    "EGFR": {
        "gene": "EGFR",
        "evidence_score": 0.87,
        "note": "Demo record only; not a clinical conclusion.",
    },
    "BRCA1": {
        "gene": "BRCA1",
        "evidence_score": 0.93,
        "note": "Demo record only; not a clinical conclusion.",
    },
}

# 這份 JSON Schema 會隨每次 chat request 一起送給 LLM。
# 它只是在「告訴 LLM 有哪些工具與參數」，並不會自行執行工具。
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_gene",
            "description": "Look up a gene in the local demo database.",
            "parameters": {
                "type": "object",
                "properties": {
                    "gene": {
                        "type": "string",
                        "description": "HGNC gene symbol, for example EGFR",
                    }
                },
                "required": ["gene"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression accurately.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"}
                },
                "required": ["expression"],
            },
        },
    },
]


def ollama_is_available() -> bool:
    """確認本機 SSH tunnel 的 11435 TCP port 是否可連線。

    這裡只檢查通道，不呼叫模型。模型可能正在載入並暫時回應較慢，若用
    HTTP timeout 判斷，容易把「模型忙碌」誤認成「SSH tunnel 不存在」。
    """
    try:
        with socket.create_connection(("127.0.0.1", 11435), timeout=2):
            pass
        return True
    except OSError:
        return False


def ensure_tunnel() -> None:
    """需要時建立本機到 cuba001 Ollama API 的背景 SSH tunnel。

    -f -N：SSH 在背景執行，而且不開啟遠端 shell。
    -L：把本機 11435 轉送至遠端主機自己的 127.0.0.1:11434。
    Ollama 不必暴露在公開網路，本機程式也只需連 localhost。
    """
    if ollama_is_available():
        return
    if not SSH_TARGET:
        raise RuntimeError(
            "Set CUBA_SSH_TARGET first (for example: user@server.example.com)."
        )
    print("[setup] Opening SSH tunnel...", file=sys.stderr)
    subprocess.run(
        [
            "ssh",
            "-f",
            "-N",
            "-L",
            "11435:127.0.0.1:11434",
            "-o",
            "ExitOnForwardFailure=yes",
            SSH_TARGET,
        ],
        check=True,
    )
    if not ollama_is_available():
        raise RuntimeError("SSH tunnel opened, but Ollama is unavailable")


def chat(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """呼叫一次遠端 LLM，回傳 Ollama response 裡的 assistant message。

    每次 request 都包含：
    1. model：使用哪個 LLM。
    2. messages：system、歷史、目前問題、tool calls 與 observations。
    3. tools：LLM 本輪可以選擇的工具定義。

    stream=False 代表等待完整結果後一次回傳，讓範例較容易閱讀。
    """
    # urllib 只負責 HTTP；模型運算仍發生在 cuba001。
    request = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(
            {
                "model": MODEL,
                "messages": messages,
                "tools": TOOLS,
                "stream": False,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.load(response)["message"]


def run_tool(name: str, arguments: dict[str, Any]) -> str:
    """根據 LLM 指定的名稱與參數，執行真正的本機工具。

    這是安全邊界：LLM 不能直接指定任意 Python 函式，只能進入以下明確
    allowlist。未知工具與錯誤參數都會變成 observation，交回 LLM 處理。
    """
    if name == "lookup_gene":
        # 統一轉成大寫，讓 egfr 與 EGFR 都能查到同一筆資料。
        gene = str(arguments.get("gene", "")).upper()
        record = GENE_DATABASE.get(gene)
        return json.dumps(record or {"error": f"Unknown gene: {gene}"})
    if name == "calculator":
        try:
            # 工具結果一律轉成文字，符合 Ollama tool message 的 content 格式。
            return str(evaluate_expression(str(arguments["expression"])))
        except (KeyError, SyntaxError, TypeError, ValueError, ZeroDivisionError) as error:
            return f"Error: {error}"
    return f"Error: unknown tool {name}"


def trim_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """只保留最近完成的 User/Assistant 對話，避免 context 無限成長。

    history 只包含完成後的 user question 和 final answer，不包含中間 tool
    calls。每輪兩個 messages，因此兩輪上限等於四個 messages。
    """
    max_messages = MAX_CONVERSATION_TURNS * 2
    if len(history) <= max_messages:
        return history
    removed = len(history) - max_messages
    print(f"[context] Removed {removed} old message(s).", file=sys.stderr)
    return history[-max_messages:]


def run_react(
    question: str, history: list[dict[str, Any]] | None = None
) -> tuple[str, list[dict[str, Any]]]:
    """執行一個完整ReAct任務，回傳最終答案與裁切後的對話歷史。

    ReAct loop每一圈都呼叫一次LLM：
    - 有 tool_calls：執行Action、加入Observation，然後進入下一圈。
    - 沒有 tool_calls：視為Final Answer，結束這一輪。
    """
    # 複製再裁切，避免直接修改呼叫端持有的history物件。
    retained_history = trim_history(list(history or []))

    # system prompt定義Agent行為；retained_history提供跨輪短期記憶；
    # 最後才放入本輪的新問題。
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a ReAct-style agent. Use tools one step at a time, observe "
                "each result, and then choose the next action. Never invent tool data. "
                "Use calculator for arithmetic. Give a concise final answer."
            ),
        },
        *retained_history,
        {"role": "user", "content": question},
    ]

    # 最多允許五次LLM決策，防止模型無限呼叫工具。
    for step in range(1, 6):
        # 第一次只包含問題；後續呼叫還會包含先前的Action與Observation。
        assistant_message = chat(messages)
        messages.append(assistant_message)
        calls = assistant_message.get("tool_calls", [])

        # 沒有要求工具，表示LLM認為資料已足夠並給出了Final Answer。
        if not calls:
            print(f"[step {step}] Final Answer", file=sys.stderr)
            answer = assistant_message.get("content", "").strip()

            # Context management的第二層：任務完成後只保存問題與最終答案，
            # 不保存可能很長的tool calls與observations。
            updated_history = trim_history(
                retained_history
                + [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            )
            print(
                f"[context] Retaining {len(updated_history) // 2}/"
                f"{MAX_CONVERSATION_TURNS} turn(s).",
                file=sys.stderr,
            )
            return answer, updated_history

        # 一次assistant message理論上可能包含多個tool calls；逐一執行。
        for call in calls:
            function = call.get("function", {})
            name = str(function.get("name", ""))
            arguments = function.get("arguments", {})
            print(f"[step {step}] Action: {name}({arguments})", file=sys.stderr)

            # Python真正執行工具；LLM只負責選擇工具和產生參數。
            observation = run_tool(name, arguments)
            print(f"[step {step}] Observation: {observation}", file=sys.stderr)

            # observation以role=tool加入messages。下一次chat()會把它連同
            # 原始問題和先前tool call一起送回LLM。
            messages.append(
                {"role": "tool", "tool_name": name, "content": observation}
            )

    raise RuntimeError("ReAct agent exceeded five steps")


def main() -> None:
    """處理命令列單次模式或可持續多輪的互動模式。"""
    default_question = (
        "Look up EGFR's evidence score in the demo database, convert it to a "
        "percentage using the calculator, and report the result."
    )
    # 無論使用哪種模式，都先確保本機可以連到遠端LLM。
    ensure_tunnel()

    # 命令列有參數時只跑一次，因此程式結束後history也隨之消失。
    if len(sys.argv) > 1:
        answer, _ = run_react(" ".join(sys.argv[1:]))
        print(answer)
        return

    # 互動模式才會在同一個Python process內跨問題保存history。
    history: list[dict[str, Any]] = []
    print(
        f"Interactive ReAct demo (keeps only {MAX_CONVERSATION_TURNS} turns). "
        "Type quit to exit."
    )
    print(f"Example: {default_question}")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue

        # 每輪都接回run_react裁切後的history，作為下一輪的短期記憶。
        answer, history = run_react(question, history)
        print(f"Agent: {answer}")


if __name__ == "__main__":
    # 只有直接執行./react_agent.py時才進入main；被import時不會自動運行。
    main()

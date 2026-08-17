# Local ReAct Agent Demo

這是一個最小型 AI Agent 教學專案：LLM 在遠端 Ollama server 執行，
orchestrator 與工具則在本機執行。

## 包含內容

- `ask_cuba_llm.sh`：透過 SSH tunnel 直接詢問遠端 Qwen。
- `simple_agent.py`：只有 calculator 的單一 orchestrator 範例。
- `react_agent.py`：包含 ReAct、tool calling 與兩輪 context management。
- `OWKIN_Senior_AI_Scientist_Interview_Prep.md`：職缺準備筆記。

## 前置需求

- 本機已安裝 Python 3、SSH、curl 與 Ollama CLI。
- 遠端 server 已啟動 Ollama，並在 `127.0.0.1:11434` 提供 API。
- 遠端已有 `qwen2.5:7b` 與 `qwen3:8b` 模型。

設定遠端 SSH target：

```bash
export CUBA_SSH_TARGET="user@server.example.com"
```

## 執行

直接詢問 LLM：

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

`react_agent.py` 內的 gene database 是教學假資料，不可用於科學或臨床判斷。

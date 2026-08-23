# Chatbots Lab 課程紀錄

> 本課程作為 `local-react-agent-demo` 的學習路線參考。後續學習與實作會
> 對照此課綱安排，但仍以理解 Agent、RAG 與各元件的實際運作為主。

- 課程頁面：[Chatbots Lab](https://hackmd.io/@arthurzllu/Sky6Fqrckg)
- 講師：盧政良（Arthur）
- 地點：德田館 223A
- 時間：星期一、星期四 19:00-21:00
- 紀錄日期：2026-08-18

## 課程目標

- 理解大型語言模型（LLM）與 Retrieval-Augmented Generation（RAG）的基礎。
- 建立能根據專門知識庫回答問題的 RAG chatbot。
- 為 chatbot 建立簡單 Web UI，並部署至 GCP 等雲端環境。
- 建立評估方法，衡量 chatbot 表現並改善回答。

## 使用技術

- Python、Google Colab
- LLM API
- ChromaDB 向量資料庫
- LangChain RetrievalQA
- Gradio、Streamlit 或 Flask
- LangSmith、RAGAS
- GCP、Docker、LLMOps

## 課程進度

### Day 0：LLM 與 RAG 入門

- LLM 的基本概念與運作方式
- RAG 的 Retrieval 與 Generation
- QA chatbot 的使用情境
- 設定 Colab 與本機 Python 環境
- 將 PDF 等知識來源轉成文字
- 使用預訓練 LLM 產生文字

### Day 1：建立 RAG 系統

- 使用 embedding model 將文字轉成向量
- 使用 ChromaDB 建立向量資料庫
- 根據問題檢索相關文件
- 將檢索文件與 LLM 結合成 RAG pipeline

### Day 2：評估與最佳化

- 使用 BLEU、ROUGE、Precision、Recall 等自動評估指標
- 以 accuracy、fluency、relevance 建立人工評分標準
- 使用測試資料評估 chatbot
- 調整 embedding model、retrieval 與 prompt

### Day 3：部署至雲端

- 建立 GCP project、VM 與 firewall rule
- 使用 SSH 與基本 Bash 指令操作 server
- 使用 Dockerfile 建立 image 並執行 container
- 部署並測試 chatbot

### Day 4：成果展示

- 學員 chatbot workshop
- 討論後續改善方向

## 與目前專案的對應

目前 `local-react-agent-demo` 已涵蓋：

- 遠端 Ollama 與 Qwen LLM
- Tool calling 與 ReAct loop
- SentenceTransformer embedding
- ChromaDB 向量檢索
- Agentic RAG

尚可依課程方向補充：

- PDF 文件解析
- RAG 測試資料與量化評估
- Web UI
- Docker
- 正式雲端部署與 LLMOps

## 備註

本檔案是依課程公開頁面整理的摘要；詳細內容、投影片及最新異動以原始課程頁面為準。

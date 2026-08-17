# Owkin Senior AI Scientist 應試準備

## 1. 職缺真正要找的人

這不是傳統的單任務 ML Scientist。Owkin 要找的是能把研究概念快速做成可用系統、又能與生物學家及產品團隊共同定義問題的 senior individual contributor / scientific lead。

面試官最可能評估五個面向：

1. **Agentic AI 深度**：能否具體說明 multi-step reasoning、tool use、memory/context、self-correction 與 evaluation，而不只停留在 prompt engineering。
2. **建造能力**：能否以 Python、API、資料庫及模組化架構，把論文概念做成可靠原型，再推向 production。
3. **科學閉環**：能否讓 agent 從文獻與資料形成假說、選擇實驗、吸收實驗結果並更新下一步決策。
4. **跨域翻譯**：能否向 ML 專家說清技術取捨，也向生物學家說清假說、證據與限制。
5. **研究領導力**：能否提出方向、處理模糊問題、快速迭代、帶動合作，並產出論文、工具或專利等外部成果。

## 2. 你的核心敘事

準備一段 90 秒英文自我介紹，結構如下：

> I am a [current role/background] working at the intersection of [AI/ML specialty] and [biology/chemistry/domain]. My strongest contribution has been [one concrete system or research outcome], where I [your ownership] and achieved [measurable result or scientific impact]. What attracts me to Owkin is the shift from single-task models to an AI scientist that can formulate hypotheses, use tools, and close the loop with experiments. I would bring [two strongest matching capabilities], while my first priority would be to deepen [honest gap] in the context of Owkin's platform and biological programs.

這段話必須包含：一個「做出來」的證據、一個科學影響、一個與 Owkin 使命的連結，以及一個誠實但可控的缺口。

## 3. 必備案例庫

每個案例準備 2 分鐘版與 5 分鐘版；採 Context → Decision → Implementation → Evidence → Reflection。

| 案例 | 面試官要聽到的證據 |
|---|---|
| Agent / LLM system | agent loop、工具 schema、狀態管理、失敗模式、評估集、成本與 latency |
| 從論文到工具 | 你做了哪些取捨、多久做出第一版、誰實際使用、如何進 production |
| 模糊研究問題 | 如何拆假說、定義可證偽條件、選資料與實驗、何時停止 |
| 跨域合作 | 如何與生物／化學／產品夥伴建立共同語言並處理意見衝突 |
| 失敗或錯誤 | 如何偵測、根因、修正，以及如何讓系統之後更不容易重犯 |
| Scientific leadership | 你如何設定方向、影響他人、提高團隊產出，而非只完成自己的分析 |

## 4. 高機率技術題

### Agentic system design

- Design an AI scientist that proposes drug-target hypotheses from literature and omics data.
- How would you decide between a fixed workflow, a planner-executor architecture, and a multi-agent system?
- How do you evaluate an agent when the final scientific answer may not yet be known?
- How would you prevent hallucinated evidence, tool misuse, infinite loops, and premature conclusions?
- What belongs in long-term memory versus the current context window?
- When should the system ask a human scientist for help?

理想回答必須涵蓋：明確 state、typed tools、provenance、retrieval、execution sandbox、budget/termination、step-level observability、offline benchmark、expert review，以及 deployment 後監控。

### Closed-loop discovery

- How would an agent choose the next wet-lab experiment?
- Compare active learning, Bayesian optimization, and optimal experimental design.
- How would you handle expensive, noisy, delayed experimental feedback?
- How do you separate correlation from a plausible causal mechanism?

理想回答先定義 objective 與 uncertainty，再談 acquisition function、constraints、batch selection、replicates、negative controls，以及如何更新 posterior 或模型。

### Biology / multimodal reasoning

- Walk us from raw sequencing data to a defensible target hypothesis.
- How would you integrate transcriptomics, genetics, perturbation data, literature, and protein structure?
- What evidence would convince you that a target is causal, tractable, and clinically relevant?
- How do batch effects, confounding, tissue composition, and leakage distort conclusions?

若這是你的弱項，至少熟練：central dogma、bulk/single-cell/spatial transcriptomics、GWAS/eQTL、perturbation screens、target validation、protein structure與 druggability 的基本鏈條。

### Python / production engineering

- Design clean interfaces for tools used by an agent.
- How would you make an experimental agent run reproducible and auditable?
- How do you test stochastic LLM components?
- Describe an API/database integration that failed under real usage.

準備談：Pydantic/typed contracts、idempotency、retry、caching、async execution、versioned prompts/models/data、tracing、unit/integration/e2e tests、secrets與權限邊界。

## 5. System design 白板題答題骨架

題目：設計一個可提出並排序新藥靶點的 AI Scientist。

1. **Clarify objective**：疾病、決策使用者、輸出格式、可用資料、濕實驗能力與時間成本。
2. **Define success**：已知靶點回溯、novelty、evidence quality、expert acceptance、實驗 hit rate、time-to-hypothesis。
3. **Inputs**：文獻、omics、genetics、perturbation、clinical/EHR、structure；逐項標示 provenance 與版本。
4. **Architecture**：planner → evidence retrieval → domain tools → hypothesis synthesis → critic/verifier → experiment designer → human approval。
5. **Tools**：文獻搜尋、資料庫查詢、統計/causal analysis、pathway/network、結構預測、實驗登錄。
6. **Safety and rigor**：引用可追溯、證據與推論分離、negative evidence、權限控制、停止條件。
7. **Evaluation**：歷史盲測、counterfactual tests、tool-call correctness、專家評分、前瞻 wet-lab validation。
8. **Iteration**：先做單病種、少量高可信工具的窄 MVP，再依錯誤分析擴充。

關鍵判斷：不要因為職缺寫了 multi-agent 就預設多 agent 一定較好。先說明單一 orchestrator + deterministic tools 的可控性，再指出何時專業化 agent 的分工效益足以抵銷協調與評估成本。

## 6. Behavioral 題目

- Tell me about a time you moved quickly without the perfect dataset.
- Tell me about a research direction you stopped and why.
- Describe a disagreement with a domain expert.
- How have you influenced a roadmap without formal authority?
- What is the most useful scientific tool you built for someone else?
- How do you balance publication novelty with production reliability?

每題至少準備一個有數字的結果，例如使用者數、分析時間下降、準確度、實驗節省量、處理資料規模、部署頻率或論文／專利成果。

## 7. 對 Owkin 的提問

優先問能顯示 senior judgment 的問題：

1. What scientific decisions can K Pro make today, and which decisions still require substantial human orchestration?
2. How do Platform Biology, Product, and AI for Biology divide ownership of agent architecture, scientific validation, and user experience?
3. What would be the most important evidence of success for this hire after six and twelve months?
4. How are agent evaluations connected to prospective wet-lab outcomes rather than only offline benchmarks?
5. Where has the current system failed most often: scientific grounding, tool reliability, planning, or researcher adoption?
6. How do you decide when a capability should be a deterministic workflow, an LLM tool, or an autonomous agent?

## 8. 七天準備順序

**Day 1**：完成英文 90 秒自介，整理六個案例；每個案例補上數字與你的個人 ownership。

**Day 2**：畫出 AI Scientist system design，口頭講兩次；刻意加入 evaluation、failure modes、human-in-the-loop。

**Day 3**：複習 ReAct、tool use、context/memory、agent evaluation；準備你實際做過與只理解概念的清楚邊界。

**Day 4**：複習 active learning、Bayesian optimization、experimental design 與 causal inference。

**Day 5**：補 central dogma、omics、target discovery/validation 知識；練習向生物學家解釋模型限制。

**Day 6**：做一場 45 分鐘 mock interview：10 分鐘經歷、20 分鐘 system design、10 分鐘 behavioral、5 分鐘反問。

**Day 7**：精簡回答，研究面試官背景，確認英文 CV 每一條都能被追問五分鐘。

## 9. 履歷調整清單

- 使用英文履歷。
- 首頁前半直接出現 `agentic AI / LLM systems`、`Python`、`scientific discovery`、`production tool` 的證據。
- 每個重點 bullet 採「做了什麼 + 規模/方法 + 結果/使用者」。
- 將論文、GitHub、專利、部署工具視為同一類 impact evidence，選最強者突出。
- 若具 computational biology / chemistry 經驗，明確列資料模態、疾病領域與你做出的科學決策。
- 不要把單次 prompt demo 包裝成 agentic system；面試官會追問 state、tools、evaluation 與 reliability。

## 10. 待個人化資訊

目前資料夾中沒有履歷。收到英文 CV 後，下一輪應完成：

1. 逐條 JD-to-CV match matrix。
2. 判斷強項、可補救缺口與不宜過度承諾處。
3. 重寫 90 秒自介與六個案例。
4. 依真實經歷產出 15 題英文 mock interview 與示範答題要點。

## 來源

- Owkin Senior AI Scientist 官方職缺：https://jobs.ashbyhq.com/owkin/ca1a3d15-8e59-4a6d-8256-20a01c6ec715
- Owkin About：https://www.owkin.com/about-us
- Owkin Careers：https://www.owkin.com/careers

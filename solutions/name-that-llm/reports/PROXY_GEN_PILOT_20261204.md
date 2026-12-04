# Kaggle Benchmarks Model Proxy 生成试点报告

日期：2026-12-04。任务 `ibillxia/ntl-proxy-gen-pilot`（私有，v2）。产物在 `r2proxy/`。
结论先行：**机制完全走通**，504 次调用回收 499 条可用（99.0%），计量 $6.89（当日额度 $10 用掉 $6.91，含本地冒烟 $0.02）；**扩量的真约束是月额度 $100，不是日额度**。

## 1. 机制核实（全部实测）

- CLI：本机 kaggle 2.2.5 有完整 benchmarks 子命令：`tasks {push,run,list,status,download,log,models,delete,publish}`、`quota`、`auth`、`init`（prvsiyan 时代 2.2.3/2.2.4 没有 `quota` 命令，现已实装）。
- 额度（2026-12-04 03:03 UTC 查，`kaggle benchmarks quota`）：**Daily $0.00/$10.00、Monthly $0.00/$100.00**，试点前全额未用；refillAt：日额度 2026-12-05T03:03 UTC、月额度 2027-01-03T03:03 UTC。
- 调用形态：`tasks push <name> -f <task.py>` 上传 kaggle_benchmarks SDK 任务 → **`tasks run <name> -m <CLI slug>` 在 Kaggle 基础设施上按模型各跑一次** → 任务内用环境变量 `MODEL_PROXY_URL`/`MODEL_PROXY_API_KEY` 自建 HTTP 客户端直连 proxy 的 OpenAI 兼容端点（prvsiyan 同款路线；不用 `llm.prompt()`，因为它默认带 seed 且要逐 slug 控制）→ 任务写到工作目录的 CSV 可用 `tasks download -m <slug>` 回收（实测可下载，连同 run/task json）。
- 两个实测坑（已修并固化在 `r2proxy/gen_task.py`）：
  1. **hosted 环境的 `MODEL_PROXY_URL` 已带 `/openapi` 后缀**（`https://mp-staging.kaggle.net/models/openapi`），本地 auth 的没有（`.../models`）。拼 URL 前必须先剥 `/openapi|/genai` 后缀再拼 `/openapi/chat/completions`，否则全数 405（v1 即栽于此，42 次调用全灭、$0 计量）。
  2. **每次 push 都会自动对 gemini-3.8-flash 跑一次完整验证 run**——它会真实执行整个任务。本试点的 gemini-3.8-flash 42 行就是验证 run 产出的（v2，03:05–03:10 UTC）；含义：**重推一次 = 多花一份 gemini-3.8 的钱（约 $0.55）**，无必要不要 re-push。
- 计量口径：每次响应 `usage.cost` 给 `input/output_tokens_cost_nanodollars`，求和/1e9 即该次美元计量。任务侧自算总和 $6.889 vs 额度表终值 $6.91（含冒烟 $0.02），两口径吻合。单次延迟：12 个 run 各 0.8–5 分钟（42 次调用、4 并发），12 个 run 可并行发起、互不排队；**与 batch GPU 会话上限无关**（benchmarks 是独立基础设施，本轮与成员缓存 kernel 无任何干扰）。
- 本地路线（仅冒烟用）：`kaggle benchmarks auth` 的本地 token 只通 claude-sonnet-5 与 gemini-3.6-flash 两模型（与 prvsiyan 记录一致），且本地跑 SDK 要绕开本机 `no_proxy` 的 IPv6 条目（httpx 解析报错，hosted 环境无此问题）。
- 请求设置：单条 user 消息、无 system prompt、不发 temperature/top_p/seed/reasoning（服务方默认），`max_tokens=8000`；文本清理 = 首尾裁剪 + 空白折叠（与 prvsiyan/dophuchung 公开口径一致）。

## 2. 模型 id 映射（12/12 对上，三方实锤）

`tasks models` 当前目录共 41 个模型；12 个可达标签逐个对齐（CLI slug 来自 `tasks models` 实查，proxy slug 与 returned model 来自 prvsiyan calls_v1.jsonl 台账 + 本轮实测 returned model）：

| label | CLI slug（-m） | proxy slug（请求/返回） | 本轮 42 次成本 |
|---|---|---|---|
| gpt-5.5 | gpt-5.5-2026-04-23 | openai/gpt-5.5-2026-04-23 | $0.607 |
| gpt-5.6-luna | gpt-5.6-luna | openai/gpt-5.6-luna | $0.038 |
| gpt-5.6-sol | gpt-5.6-sol | openai/gpt-5.6-sol | $0.556 |
| gpt-5.6-terra | gpt-5.6-terra | openai/gpt-5.6-terra | $0.327 |
| gpt-6-astra | gpt-6-astra | openai/gpt-6-astra | $0.844 |
| gemini-3.1-pro-preview | gemini-3.1-pro-preview | google/gemini-3.1-pro-preview | $2.124 |
| gemini-3.6-flash | gemini-3.6-flash | google/gemini-3.6-flash | $0.591 |
| gemini-3.8-flash | gemini-3.8-flash | google/gemini-3.8-flash | $0.555 |
| claude-opus-4-6 | claude-opus-4-6-default | anthropic/claude-opus-4-6@default | $0.165 |
| claude-opus-4-8 | claude-opus-4-8-default | anthropic/claude-opus-4-8@default | $0.265 |
| claude-opus-5 | claude-opus-5-default | anthropic/claude-opus-5@default | $0.705 |
| claude-sonnet-5 | claude-sonnet-5-default | anthropic/claude-sonnet-5@default | $0.113 |

不可达 6 个在当前目录中确认缺席：fable-5（目录有 opus/sonnet/haiku 各代，无 fable）、gemini-3.7-flash（只有 3.6/3.8）、qwen3.8-max（无任何 qwen）、glm-5.3/5.3-flash（无任何 glm/zai）、kimi-k3（只有 kimi-k3.1-pro——**不是同一标签，禁用**）。邻近新版（opus-5.5、sonnet-5.5、gpt-6-luna/sol、gpt-6.1-sol、gemini-4 系）都在目录里但不是比赛标签，一律不用。

## 3. 选材设计

- 来源：`ext2/.../panel_gaps.csv`（175,651 缺格）∩ 12 可达标签 = 103,115 格、14,449 个 prompt；prompt 正文取 `prompts.parquet`，按 r2 协议剥尾部「Write…」指令句，剥不干净（含内嵌词数指令）的整批排除，剩 12,429 个干净 prompt。
- 排序：已有标签数（panel_labels）降序、其次可达缺格数降序——优先补近完整面板。
- **train_sup**：384 格 = 32/标签 × 12，来自 356 个 prompt（取每 prompt 的全部可达缺格、每标签封顶 32）。
- **eval（合成测试集）**：120 格 = 10/标签 × 12，来自 111 个 prompt；**与 train_sup 按 prompt 零重叠，且整批排除了 r2 已用过的 3,732 个 prompt**（r2 的行是训练-bound，eval prompt 必须对所有训练补充都留出）。留出清单单独落盘 `r2proxy/split_prompts.json`，扩量时必须继续排除这两个清单（eval 清单绝对排除；train_sup 清单可继续作训练选材）。
- 目标词数：按 md5(prompt|label) 种子从官方 train 该标签的实际词数分布逐格抽（r2 同法）；message = 正文 + 空行 + `Write a single paragraph of about N words, with no title or headings.`。
- 选材全量清单：`r2proxy/cells_pilot.csv`（504 格）。

## 4. 试点批次账

- 调用 504 次（12 run × 42），**可用 499 条（99.0%）**：train_sup 381/384、eval 118/120。合并产物 `r2proxy/pilot_generations.csv`，列与 r2 回传格式对齐（run_id, prompt_canon, label, target_words, text, served_model, reasoning, notes）+ split/slug/finish_reason/cost_usd。
- **served_model 一致性：499 条全部与请求 slug 一致，0 条串版**（冒充型错标在这条通道上未出现）。
- 失败 5 条：403 瞬时错误 3 条（opus-4-6/4-8/opus-5 各 1，疑似并发瞬时限流，可在扩量时对失败格单独补跑）；content_filter 空回 2 条（同一 prompt `p41bb7643115a`，sonnet-5 本地冒烟与 opus-4-8 hosted 各触发一次——该 prompt 本身易触发过滤，扩量选材可预筛或接受损耗）；另 1 条 gemini-3.6 finish_reason=length（文本完整可用，计数在 499 内）。
- 长度对照（`r2proxy/pilot_length_compare.csv`）：生成词数均值 117.1 vs 目标 117.0，**词数/目标中位比 1.00**，长度协议成立。逐标签大体贴合 train，两个偏差：gemini-3.8-flash 偏长（中位 110.5 vs train 84）、gpt-5.6-luna 偏短（中位 85 vs train 104.5）。
- 已知保真瑕疵（与全部公开 proxy 数据集同病，非本轮独有）：**Gemini 三标签 em-dash 占比 9.5%/16.7%/11.9%，而官方 train 为 0%**——proxy 默认 thinking 设置的签名差异（dophuchung 台账同述）。这批行进训练池前要过 R1 标尺保真门；是否对 Gemini 行做 em-dash 过滤，留到增益门阶段按实测决定，不要先验一刀切（R1 已证剔除式清洗为负）。
- 计量：总 $6.889，均价 **$0.0137/次**；gemini-3.1-pro-preview 独占 31%（$0.0506/次），gpt-5.6-luna 最便宜（$0.0009/次），差 56 倍。
- 今日额度终态：已用 $6.91 / $10（余 $3.09，明日 03:03 UTC 刷新）；月额度已用 $6.91 / $100。

## 5. 扩量计划（按本轮计量推算）

- 日产能：日额度 $10 ÷ $0.0137 ≈ **730 次/日**（同标签配比下）；但月额度先触顶。
- **月额度是真约束**：$100 ÷ $0.0137 ≈ **7,300 次/月**。攒 2 万行 ≈ 2.7 个月、5 万行 ≈ 6.8 个月——单账号 proxy-only 到不了 R2 全量目标（3–6 万行），只能是拼图的一块。
- 降本选项（量级测算）：gemini-3.1-pro 若只保留 eval + 部分 train（如降到 1/3 量），均价降至约 $0.010/次 → 月产能约 10,000 次；或 pro 只进 eval 集（评测面完整、训练面缺 pro 一格，用池内既有 pro 行补）。
- 节奏建议：每天一轮约 700 次（12 run 并行发起、约 5 分钟跑完，运维成本极低），选材继续按 panel 缺格推进、eval 留出清单永久排除；失败格（403 类）次日顺手补跑。按此节奏第一个月约 +7,000 行 12 标签面板行。
- 进池前两道门沿用 r2 口径：保真门（R1 标尺逐标签 ratio）+ 增益门（并入 ext2 后同装置 GroupKFold-5 对比基线 0.4071）；eval 集不进任何训练、只作带标签评测面（stacking/rehearsal 的 train 外验证）。

## 6. 与 R2 线的拼图

- 本线覆盖 12 标签（GPT 5 + Gemini 3 + Claude 4），R2 覆盖 proxy 到不了的 6 个中的 5 个（glm 双、kimi-k3 走 biubiu 本地 WorkBuddy+Magpie；qwen3.8-max、gemini-3.7-flash 等 OpenRouter key）。两线 prompt 选材同源（panel_gaps），合并后即 17–18 标签的 matched panel；fable-5 仍只有 Anthropic 官方 API 一条路（seyit 先例），不在两线之内。
- 本轮 eval 留出清单已把 r2 prompt 全数排除，两线在评测口径上不互相污染。

## 7. 合规提醒（规则 2.6）

本试点数据目前仅本地审计/评测使用。**一旦决定让 proxy 生成行进入提交管线，必须先把生成结果发布为公开 Kaggle 数据集**（CC BY 4.0，prvsiyan/lucasboesen/dophuchung 均如此），再引用进 kernel；eval 集同理，若用于提交版 rehearsal 的模型选择环节，稳妥起见一并发布。

## 8. 产物清单

- `r2proxy/gen_task.py` — 任务源文件（v2，含端点归一化与 cost 捕获；504 格内嵌）
- `r2proxy/cells_pilot.csv` / `cells_embed.json` — 选材清单；`split_prompts.json` — train/eval prompt 留出清单
- `r2proxy/pilot_generations.csv` — 504 行合并产物（499 可用）；`pilot_audit.json`、`pilot_length_compare.csv` — 质检
- `r2proxy/dl/` — 12 个 run 的原始下载（含 run/task json）；`gen_pilot_<label>.csv` ×12 — 单标签原始产出
- `r2proxy/smoke/` — 本地冒烟（sonnet/gemini-3.6 各 2 格，含 1 条 content_filter 空回样本）
- 备注：为装 kaggle_benchmarks SDK 冒烟，向 kaggle-qcc 的 venv 追加了 kaggle-benchmarks 0.6.3 及其依赖（kaggle CLI 功能已复验正常：quota/status/download 均可用）。

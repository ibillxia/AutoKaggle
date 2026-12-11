# FORK733 报告：sanpier《0.733》fork + 提交

日期：2026-12-12（CST）。用户 2026-12-12 00:01 CST 指示「公开有到0.733的，赶紧fork提交下」。队内最好现为 0.730（kozy 0.731exp 重抽 ref 59640023，2026-12-10 出分）。

## 1. 源与同一性核验

- 源：Saner Turhaner（sanpier）《🏆 0.733 | GLM Ramp + Class-Tagged GPT Sibling LM》（`sanpier/0-733-glm-ramp-class-tagged-gpt-sibling-lm`，2026-12-11 11:20 UTC 最后运行，48 票，宣称 Public LB 0.733）。另有 k3rn3l 的同题 fork（`k3rn3l/ntl-0733-class-lm-gpt-sibling-fork`，已 COMPLETE），本 fork 取原作者版。
- ipynb sha256：`92e28f65705b6e2eccf934cb0e479750c51b04b239bf4d05351cddffe69e2d02`；build 副本逐字节一致，代码零改动。
- 与现任构型（kozy 0.731exp，fork731exp）逐单元比对：39 单元中 21 个与旧本同哈希，真实差异为新增机制，不是改名换挂：
  - **class-tagged LM 成员**（cell 34–35，`clm_member.py`）：Qwen3-4B-Base + LoRA r16（资产 `sanpier/ntl-classlm-gpt4`），四 GPT 类（gpt-5.5 / gpt-5.6-luna / gpt-5.6-sol / gpt-5.6-terra）各以 `Model: <class>` 标签读同一文本，54 个标签差特征过 head 后以权重 0.5 并入 post-GLM-stage log-prob，在四类内重选；带时间守卫（CLM_MIN_LEFT_S=20min、改动上限 25%）。
  - **exact group rule**（作者自述两项新增之一）及 APEX sibling residual / typographic invariants 段（cell 33）；infer.py / comp_stack.py / prefix_variant_stage.py 均有改动。
  - sibling odds 保留门回到 mathleteutd 基线 0.8（kozy 变体为 0.6）。
- 数据集挂载：GLM 分段为 tbn12321 镜像三件套（`glm53-iq3xxs-segs-a-mirror2` / `-b-mirror2` / `glm53-flash-iq3xxs-segs-mirror2`），无 jamesliebel；新增 `sanpier/ntl-classlm-gpt4`。preflight（fork684/preflight.py 口径）：**47/47、missing 0**（28 数据集 + 10 kernel 源 + 9 模型源）。

## 2. 备置与镜像修复

- 私有 kernel：**`ibillxia/ntl-0-733-sanpier-fork-check`**。metadata 改 id/title/is_private=true、删 id_no；另有一处必要修复：
  - v1（2026-12-11 16:02 UTC push）**ERROR**：作者 metadata 的 docker_image 为 `gcr.io/kaggle-images/python@sha256:81b1e7c4…`（CPU 镜像），class-LM commit smoke test 在 `load_model` 处报 `AssertionError: Torch not compiled with CUDA enabled`（挂载检查本身已过：`inputs checked: 36 absent: [] | models missing: []`）。
  - 修复：docker_image 换为 `gcr.io/kaggle-private-byod/python@sha256:2757e0c7…`（k3rn3l 同题 fork 以此镜像 COMPLETE；其代码与原版仅差 CLM 时间守卫两处放宽，20min→8min、0.6→0.32 s/text，本 fork 保留作者原值）。代码仍零改动。
  - v2（2026-12-11 16:04 UTC push）**16:08 UTC COMPLETE**。

## 3. 运行日志核验（v2）

- 日志 Traceback 0；挂载行 `inputs checked: 36 absent: [] | models missing: []`。
- CLM smoke：`smoke_ok`，torch 2.11.0+cu128、Tesla T4、argmax_equal 8/8。
- CLM rehearsal：`applied`，双读者 exit_codes [0,0]，16 路由行改判 8 行（排练形态）。
- variant-proof.json：rows=3、visible_preview=true；submission.parquet 3 行 × (id, model)，FAST_COMMIT 冒烟形态，属本谱系预期（评分 rerun 才跑全量）。

## 4. 提交

- 提交前回查：今日（2026-12-11 UTC 日）此前 0 笔。
- **ref 59709390，2026-12-11 16:08:21 UTC**，描述 "sanpier-0733 fork 2026-12-12"；提交后回查 submissions 列表确认 **PENDING**。今日已交 1 笔、剩余 4 次。
- 出分监听：cron `ntl-sanpier-59709390-score-watch`（goal name-that-llm-model-attribution，每 30 分钟一轮，首轮约 2026-12-12 00:29 CST）；PENDING 静默，终态后回报本侧边聊天并把结果补写进本报告，然后自停。

## 5. 出分结果

- 待出分。口径：作者单发宣称 0.733，我方落点大概率 0.730–0.733，仍在 0.012 噪声带内；即便刷新队内最好 0.730，也不构成代际突破的实证。

## 出分结果（2026-12-12 07:59 CST 监听核查）
- ref 59709390：SubmissionStatus.COMPLETE，publicScore **0.732**
- 刷新队内最好：此前 0.730（ref 59640023）→ 0.732（+0.002）
- 名次：235 / 9,113（全量榜 name-that-llm-publicleaderboard-2026-12-11T23:59:47.csv，存 ~/workspace/goals/name-that-llm-model-attribution/hidden_files/name-that-llm.zip；榜首 0.835，0.732 簇 21 队）
- 口径：作者单发宣称 0.733，我方落点 0.732；+0.002 在 0.012 噪声带内，不构成代际突破的实证。
- 监听任务 ntl-sanpier-59709390-score-watch 已停用。

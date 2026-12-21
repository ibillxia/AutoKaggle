# fork756tb rehearsal 报告（2026-12-21）

## 结论先行

aik tie-break 已成功移植进 fork756 并全管线 rehearsal 跑通（kernel `ibillxia/ntl-0-756-tiebreak-check` v1 COMPLETE），但**在 eval 1,949 行上 tie-break 本体改判 0 行**，house-first 改判 4 行且全为错→错（BA11 不变 0.6978）。机制接线成立、运行时安全，但可测增益为零——比探索报告预估的 +0.002~+0.003 还要弱。**不建议提交**；若 biubiu 仍想买这张抽奖票，提交版 build 需去掉 fake-test 注入与 manifest 单元、摘掉 eval 数据集挂载后再备置。

## 移植 diff（相对 fork756 build）

- fork756 49 个单元全部逐字节保留；新增 12 个单元：
  - rehearsal 注入单元（fake test = 私有数据集 `ibillxia/ntl-eval744-fake-test` 的 1,949 行 eval，FAST_COMMIT=False 全管线；提交版须移除）；
  - aik merged 数据集合并单元（part-01/02 符号链接树）；
  - `cl6_worker.py` / `cl1_load.py` / `cl5_infer_worker.py` 三个 worker writefile（原样取自 fork744）；
  - tie-break part 1（资产定位、CL6_MODELS 权重 olmo2_7b 0.4/gemma3_4b 0.4/llama32_3b 0.2、cl5 m01/m02/m04/m05、W_CL6/W_CL5=0.3/0.7、CL6_M=0.2、CL6_C=0.7、HOUSE_ZERO='stack'、CL6_LIMIT_MIN=30、HOUSES 定义、`_cl6_start`）；
  - `_SUB_STYLE` 快照单元（插在 sibling/typography 步之后、Kimi 之前，与 fork744 同位置语义）；
  - part 2 启动单元（ATLAS/cross-review 之后，限时 min(30min, 9h−15min 剩余)，剩余 <10min 不启动）；
  - part 2 等待单元（到限 kill 进程组、已完成 folds 照用、清盘）；
  - 基座快照单元（rehearsal 记账，提交版可移除）；
  - part 3 单元（house-first + tie-break 改判，保护 GLM/V1 与 Kimi/class-LM/ATLAS 改过的行）；
  - manifest 单元（rehearsal 记账，提交版须移除）。
- metadata：id/title 改为 `ibillxia/ntl-0-756-tiebreak-check`、私有、删 id_no；dataset_sources = fork756 的 19 个 + `aikhmelnytskyy/name-that-llm-merged-part-01/02` + eval fake-test（提交版摘掉）；20 models 不变；docker 保留 fork756 已出分镜像 `2757e0c7…`（byod GPU，tie-break worker 只依赖 numpy/transformers，实测兼容）；无 jamesliebel。
- preflight：22 datasets 逐个 API 核存在（preflight.txt ALL_OK），全部代码单元语法编译通过。

## rehearsal 结果（eval 1,949 行 fake test，全管线）

- kernel 2026-12-21 07:37 UTC push，13:22 UTC 前 COMPLETE；日志内 elapsed 337.2 min（5h37m，NB_T0 起算）。
- 基座管线（GLM/Kimi/class-LM/ATLAS/cross-review）约 309 min 完成，tie-break 启动时距 9h−15min 还剩 215.7 min。
- tie-break 作业 27.9 min 全部完成（exit codes [0,0]，未触发 30min kill）：LoRA24 三模型各 5/5 folds、cl5 四模型全有输出——比 eval744（olmo 4/5）更完整。
- 改判统计：protected 862 行；sibling ties（top-2 同族且 gap<0.2）33 行；**tie-break 改判 0 行**（无一行同时满足我方 argmax=top2 且概率 ≥0.7）；house-first 改判 4 行（kimi-k3 → claude-opus-4-6 ×2、→ claude-opus-4-8 ×2），真标签全为 gemini 系，错→错。
- 我方模型 argmax 与 stack 一致率 0.750。
- 格式：submission.parquet 1,949 行、id 唯一且与 fake test 对齐、无 NaN、列 [id, model]。
- eval 口径分数（proxy 标签，11 类 BA，不可与榜面比）：基座 0.6978 → 移植后 0.6978，Δ=0.0000。

## 运行时与隐藏集超时风险

- 隐藏集约 4,000 行约为 rehearsal 的 2 倍。基座本身已在隐藏集出分 0.756（fork756 实证），新增段被三重护栏封顶：限时 min(30min, 9h−15min 剩余)、剩余 <10min 不启动、到限 kill 且已完成 folds 照用、part 3 异常保留基座提交。最坏情形是 tie-break 被截断/跳过，不拖垮基座。
- 按行数线性外推，tie-break 作业在 4,000 行约需 57 min > 30min 上限，预计被 kill 后用部分 folds（eval744 前例 olmo 4/5 folds 仍可改判）；改判行数本就为 0 量级，截断对结果影响可忽略。
- 结论：超时风险低且有兜底，不是拒绝提交的理由；拒绝理由是增益为零。

## 预期落点与建议

- 探索报告口径：可辩护增益 +0.002~+0.003（0.012 噪声带内）。本次 rehearsal 实测改判 0 行 + house-first 4 行中性，实际预期应下修到 ≈0，house-first 在隐藏集的方向未知（eval 上 4 行全错→错，无正证据）。
- **建议不提交。** 这张票的期望增益约等于零，下行风险来自 house-first 的未知改判。若仍要提交，先备置提交版 build（去注入/manifest 单元、摘 eval 数据集），并考虑 HOUSE_ZERO='off' 只留 tie-break 本体——但那是未经 rehearsal 的新构型，需再跑一轮约 5.5h rehearsal 验证接线。
- 未提交比赛；候选 kernel 仅作 rehearsal 验证件保留。

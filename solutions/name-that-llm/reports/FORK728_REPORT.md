# FORK728 报告：areebbb 0.728 原构型零改动 fork + 提交（用户拍板）

日期：2026-11-26（提交 2026-11-26 16:09 UTC）。用户在 0.73 波核实回报后点选「先 fork areeb 0.728 原构型抽一发」。
归因与机制核实见 `work/LATEST_PUBLIC_20261126_730.md`：公开可归因最高 = areebbb《0.728 | The Model Lineup》（作者队 TryingToNameDatLLM 恰 0.728）；0.730+ 全为私线、无公开本。名义增益（对队内最好 0.721 为 +0.007）在 0.012 噪声带内，未达 ≥0.734 自行跟进线，故等用户拍板后执行。

---

## 1. 源核验（与核实报告一致）

- 源 kernel：`areebbb/0-728-the-model-lineup`。本轮重新从远端拉取（`fork728/pull_remote/`），与上一轮存档 `work/check20261126_730/pull/areeb728/` **逐字节相同**：ipynb sha256 `440f0d7f1fbb6c7c…`（959,479 B），远端版本未再变动。
- 结构：32 个顶层单元；第 29 单元（code）把 V52 的 **37 个 scored 单元**以 JSON 字符串打包、逐个 exec 重放。
- 解包逐单元哈希比对 fork724：**30/37 逐字节相同**；其余 7 个（下标 2、21、24、28、30、32、36）与核实报告 §3 的定位一致——挂载断言单元、infer 权重单元（gsq）、V1 目录单元、ll_model.json 单元、v1_stage.py（无 legacy 合并）、stage 调用单元、variant-proof 单元。
- 四项 delta 在代码中坐实（调用实参各出现 1 次）：`'--hybrid-alpha', '0.35'`、`'--max-cover', '0.40'`、`'--gsq_share', '0.035'`；全文 `logaddexp(` 出现 **0 次** → legacy 75/25 合并确已去掉。areeb 受控消融（同基座单变量对）：仅覆盖 0.40 = 0.724（Δ0）；覆盖 + alpha 0.35 = 0.728——活性成分是 hybrid-alpha。

## 2. Fork 备置

- 私有 kernel **`ibillxia/ntl-0-728-fork-flow-check` v1**（kernelId **147641349**），zero-change fork：build ipynb 与源逐字节一致（sha256 `440f0d7f…`）；metadata 以 areeb 原版为底，只改 id / title / is_private=true、**删 id_no**（源核验：27 数据集 + 10 kernel 源 + 9 模型源，与 fork724 完全相同）。
- preflight **46/46、missing 0**。push 回执 invalid 源全空；2026-11-26 约 16:04 UTC push，**16:08:52 UTC COMPLETE**（轮询实测：16:05:51 RUNNING → 16:08:52 COMPLETE）。
- 日志/产物核验（`fork728/output/`）：Traceback **0**；日志 78 行（areebbb 大构建版式 JSON 流），含 `MOUNTS VERIFIED 36 9`（36 数据集 slug + 9 模型挂载断言通过）、`SOURCE CELL 01`→`37` 全部重放、`SUBMISSION VERIFIED ... 3 preview`；`final_verification.json` 3 行 id/model 齐全、sha256 `ef94c766…`（与本谱系 FAST_COMMIT 规范冒烟哈希一致）；`variant-proof.json` variant='A'；`submission.parquet` 存在（3 行冒烟产物，FAST_COMMIT preview 形态，符合 flow-check 口径）。

## 3. 提交记录（2026-11-26，用户拍板）

- 提交前核验：kernel v1 终态 **COMPLETE**（16:08:52 UTC）；今日（UTC 日）此前已交 **1 笔**（PB320 ref 58925780，COMPLETE 0.721）；队内最好 **0.721**。
- **提交 ref：58955727**，提交时间 **2026-11-26 16:09:24 UTC**，描述 "0.728 lineup fork (areebbb scored-ver)"；提交后回查状态 **PENDING**。
- 提交后今日剩余次数：**3 次**（今日共交 2 笔）。

## 4. 预期口径

- 作者锚点 **0.728**（areeb 队出分）；同构型在我方重抽的中枢约 **0.727**，诚实区间 **0.724–0.730**（我方同谱系历史有低抽 −0.003 先例：fork724 锚点 0.724 → 落点 0.721）。
- 相对队内最好 0.721 的名义增益 +0.006~+0.007，仍在 **0.012 噪声带**内——属有正期望的小步抽奖，不是代际跳升；出分后按官方 submissions 列表口径记录，不以离线数替代。

## 5. 出分结果（2026-11-27 07:59 CST 监听确认，COMPLETE）

- **ref 58955727，publicScore 0.725，COMPLETE。**
- 榜快照 `work/check_sub728/name-that-llm-publicleaderboard-2026-11-26T23:59:33.csv`（7,196 队）：**Bill Xia（ibillxia）第 286 名 / 7,196 队，0.725**，LastSubmissionDate 2026-11-26 16:09:24（与本提交对齐）。
- **刷新队内最好分**：0.721 → **0.725（+0.004）**；名次由 PB320 出分时的 568 名升至 286 名。0.725 簇共 127 队（265–391 名），我方居簇中部。
- 与作者锚点比较：areebbb 队（TryingToNameDatLLM）仍 0.728、第 96 名；**我方低作者 0.003**——与 fork724 的低抽 −0.003 先例完全一致（锚点 0.724 → 落点 0.721），同谱系重抽系统性低 −0.003 再次出现，落在本报告 §4 诚实区间 0.724–0.730 下沿附近。
- 结论：小步正向抽奖兑现，+0.004 在噪声带内、非代际跳升；下一跳仍须 PB320 真测或 0.73+ 新公开代际。出分监听任务 ntl-728fork-sub-watch 已自停。

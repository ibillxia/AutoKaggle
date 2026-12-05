# FORK730 报告：mathleteutd「GLM Queue Ramp from Alpha 0.50」零改动 fork + 提交

日期：2026-11-28（UTC）。执行口径：用户拍板「提交一版确定能到 0.73 的」；本报告把「确定」的证据强度如实分级——见第 3 节。

## 1. 榜面（快照 2026-11-28 01:36 UTC，存档 work/check20261128_730s/，7,288 队）

- ≥0.730 共 **176 队**；其中恰 0.730 共 **95 队**，且 90 队的最后提交日在 2026-11-27——一夜之间同分爆发，是单一公开构型被大规模复制的典型形态。
- 0.731 共 8 队、0.732 共 2 队、0.733 共 1 队（kwa/ikaroskaggle）；这些队均无可归因的公开 kernel（见第 2 节末），不可 fork。
- 我方 Bill Xia 第 627 名、0.725（提交前队内最好，ref 58955727）。

## 2. 归因证据链（选定构型 = mathleteutd 队列斜坡）

源 kernel：`mathleteutd/name-that-llm-glm-queue-ramp-from-alpha-0-50`《Name That LLM | GLM Queue Ramp from Alpha 0.50》。

1. **作者本队落点**：mathleteutd 的队「Rohan」LB 0.730，最后提交 2026-11-26 19:40:55 UTC；该 kernel lastRun = 2026-11-26 19:38:43 UTC，**早于提交约 2 分钟且此后再未变动**——当前公开字节即出分版本字节，无出分后改版漂移。
2. **第二支独立队伍同构型落点**：alexchilton 的公开本《Name That LLM 0.730 | What Moved the Board》卷首自述逐字写明：本本运行 mathleteutd 的该管线、**每一单元未改**，其私有副本以 ref 58979099（2026-11-27）出分 **0.730**；alexchilton 队 LB 恰 0.730（最后提交 2026-11-27 03:18:44 UTC）。
3. **字节级互证**：本轮拉取的 mathleteutd 原版 ipynb（36 单元）全部 **34 个代码单元与 alexchilton 公开本的代码单元逐哈希一致（34/34）**，alexchilton 仅多 2 个分析单元。两份独立公开副本管线字节相同，与各自 0.730 落点互洽。
4. **大规模复制落点**：95 队恰 0.730（第 1 节），为该构型家族的众数落点。
5. **机制（vs 我方 fork728 的 areeb 0.728 构型）**：底座同谱系（dennis6886 GLM 队列校准 + PB115 + Sibling Odds，46 个源与 fork728 同族）；活性差异 = 三路 GLM log-odds 份额改为**随队列位置斜坡**：队列前 30% 份额 0.50，30%–40% 段线性 +0.10 至 0.60（代码实锤：`ramp = clip((fraction − .30)/.10, 0, 1)`、`delta += .10·ramp·evidence_delta`，调用点 `--hybrid-alpha '0.50'`）；areeb 构型为全程平坦 alpha 0.35（0.45 版锚点 0.729）。作者自述同代码运行噪声约 ±0.001–0.003。

**落选候选**：ozertuu《0.730+ | Residual Sibling Gating + PB115 Hybrid》——与选定构型代码单元零重合的另一套重写实现，仅其本队（llmcini）一支 0.730 落点，且当前字节已漂移（卷首标题已改称 0.731+、lastRun 2026-11-28 01:09 晚于其出分提交），证据等级低于选定构型；areebbb 0.729（alpha 0.45）锚点更低；0.731–0.733 各队无公开本。

## 3. 落点把握（诚实口径）

- 锚点：作者 0.730 + alexchilton 逐字副本 0.730 + 约 90 队同日 0.730 簇。
- 我方历史 fork 偏移 −0.003（724→0.721、728→0.725）出现在 areeb/lightning 谱系的抽样落点上；本构型的落点在近百支独立队伍上**精确集中于 0.730**，集中度为本赛迄今所见最高。
- 预期落点中枢 **0.730**，现实区间 0.728–0.731；「≥0.730」是任何公开构型所能给出的最高把握，但同代码噪声 ±0.001–0.003 决定了它不是数学保证——0.728/0.729 的低抽仍有可能。

## 4. 备置核验

- 私有 kernel **`ibillxia/ntl-0-730-fork-flow-check` v1**（kernelId 147963608）。
- ipynb 零改动：sha256 `9f87e0a9461d73292b7f9ab77c53d5636723fda00fbe6973ab3202888c1a0ac3`，与源拉取件逐字节一致；metadata 仅改 id/title/私有、删 id_no。
- preflight **46/46、missing 0**（27 数据集 + 10 kernel 源 + 9 模型源）。
- push 后 2026-11-28 01:45:27 UTC **COMPLETE**；日志 Traceback 0，submission.parquet 与 variant-proof.json 齐全（FAST_COMMIT 冒烟形态，与本谱系历次 fork 同；variant-proof 的 `calibration` 为本本固有变体命名）。

## 5. 提交记录

- 提交前回查：今日（2026-11-28 UTC 日）此前 0 笔，队内最好 0.725。
- **ref 59029126，2026-11-28 01:47:35 UTC 提交，回查 PENDING；今日已交 1 笔、剩余 4 次。**
- **出分（2026-11-28 17:59 CST 轮次核查）：COMPLETE，publicScore 0.729。** 全量榜快照（2026-11-28 09:59 UTC，存档 work/check_sub730/，7,316 队）：Bill Xia **第 394 名、0.729**（LastSubmissionDate 2026-11-28 01:47:35，与本提交一致），刷新队内最好分（原 0.725，ref 58955727，+0.004，噪声带内）。落点略低于中枢 0.730（预期区间 0.728–0.731 之内，低抽一档）；0.729 带共 187 队（名次 227–413），我方处带尾——同分按提交时间排序，提交较晚故带内名次靠后。0.730 簇已扩至 140 队（名次 87–226），≥0.730 共 226 队。监听任务 ntl-730fork-sub-watch 已自停。

## 6. 重抽提交 ref 59392988 与出分

- **背景**：fork730 原构型（mathleteutd 队列斜坡）首抽 ref 59029126 落点 0.729，低于中枢 0.730 一档；biubiu 2026-12-05 点选「原构型再抽一发碰 0.730（纯抽奖）」。
- **提交**：kernel `ibillxia/ntl-0-730-fork-flow-check` v1 同字节重交，**ref 59392988，2026-12-05 13:30:19 UTC** 提交（当日第 1 笔、余 4 次），描述 "fork730 redraw lottery"。
- **出分（2026-12-06 05:29 CST 轮次核查）：COMPLETE，publicScore 0.729。** 与首抽 ref 59029126 完全相同，未刷新队内最好分 0.729；重抽未抽中 0.730，纯抽奖落空。
- **全量榜快照**（2026-12-05T21:29:31，存档 `~/workspace/kaggle-ntl/work/check_sub730redraw/leaderboard_20261206_0529.csv`，8,244 队）：Bill Xia **第 837 名、0.729**（LastSubmissionDate 2026-12-05 13:30:19，与本提交一致）；0.730 簇已扩至 **560 队**（名次 124–683），0.729 簇 **484 队**（名次 684–1167），我方处 0.729 簇中段；榜首仍 0.825（NguyenThanhNhan，私线）。
- 监听任务 ntl-730redraw-sub-watch 已自停。

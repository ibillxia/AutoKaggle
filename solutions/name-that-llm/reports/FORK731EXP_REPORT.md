# FORK731EXP 报告：kozykappa《0.731exp》变体 fork + 提交

日期：2026-12-06。用户 2026-12-06 17:18 CST 点选批准（核验+备置+提交全链，仅限这一本）。诚实口径：纯抽奖，预期落点 0.727–0.731、中枢 0.729–0.730（依据 work/SOLID730_20261206.md 的落点分布核查）。

## 1. 源与同一性核验

- 源：kozykappa《0.731exp | GLM Queue Ramp | Tuning Runs》（`kozykappa/0-731exp-glm-queue-ramp-tuning-runs`，2026-12-05 新出）。
- **远端漂移注记**：本轮重新 pull 时 GetKernel 返回 403，该 kernel 已从作者公开列表消失（判断为作者转私有或删除）。故逐字节比对改为对今晨 SOLID730 核查时的存档拉取件（`work/check20261206_solid/pulls/kozy731/`，拉取于 2026-12-06 08:14 UTC、在作者提交之后），本 fork 即以该存档字节为源；远端现状无法再验，此点如实记录。
- 存档 ipynb sha256：`70ccaa76f7c3a1df4da3ff4fcd5d7db454f03292eb9e1f6de24b590eb64b9e37`；build 副本 sha 与之逐字节一致。
- 关键差异点复验（在存档字节上）：
  - sibling odds 保留门 0.6 在位：cell 30 `keep = (family[win]==family[other]) & ((top[:,-1]-top[:,-2])<.6)`；cell 32 variant-proof 自报 `variant='v64-sibling-margin-06'`。与 fork730 的唯一真实差异即此门 0.8→0.6（SOLID730 已逐单元比对：27/34 单元同哈希）。
  - 数据集挂载为 jinghengwu 三件套（`jinghengwu/ntl-flash-iq3xxs-segs`、`jinghengwu/ntl-glm53-iq3xxs-segs-a`、`jinghengwu/ntl-glm53-iq3xxs-segs-b`），metadata dataset_sources 无 jamesliebel。ipynb 正文中的 jamesliebel 字样仅出现在 glob 排序优先级映射表（旧镜像路径作排序键、挂载不存在时不命中）与一处 markdown 致谢，不构成挂载引用，与作者出分版原样保留（零改动原则）。

## 2. 备置

- 私有 kernel：**`ibillxia/ntl-0-731exp-kozy-fork-check` v1**（kernelId 149989218）。
- ipynb 零改动；kernel-metadata.json 只改 id/title/is_private=true、已删 id_no。
- preflight（fork684/preflight.py 口径）：**46/46、missing 0**（27 数据集 + 10 kernel 源 + 9 模型源）。
- push：2026-12-06 约 09:19 UTC；轮询：09:20:21 RUNNING → **09:23:27 UTC COMPLETE**。

## 3. 运行日志核验

- 状态 COMPLETE；已下载日志中 Traceback 0。
- 挂载行在位：`47 Kaggle sources mounted | GLM segments 6 + 19 | PB115 files present`（inputs 全过）。
- 15 个读者模块全部落盘（adapter/atlas_infer/comp_stack/gsq_*/infer/native_q8 等，与本谱系一致）。
- variant-proof.json：`variant='v64-sibling-margin-06'`（0.6 门变体确被执行）、visible_preview=true、rows=3、sha256 `8ec476c3…`。
- submission.parquet 存在：3 行 × (id, model)，FAST_COMMIT 冒烟形态，属本谱系预期。
- 注记：本谱系日志无 lumibee 线的 final_verification 文本行，核验以产物 + variant-proof + 挂载行为准（与 fork730 口径一致）。

## 4. 提交

- 提交前回查：今日（2026-12-06 UTC 日）此前 0 笔；队内最好仍 0.729（ref 59029126）。
- **ref 59433853，2026-12-06 09:24:32 UTC**，描述 "kozy 0.731exp fork lottery"；提交后回查 submissions 列表确认 **PENDING**。今日已交 1 笔、剩余 4 次。
- 出分监听：cron `ntl-731exp-sub-watch`（goal 拥有，每 30 分钟一轮，首轮约 2026-12-06 17:29 CST）；终态后回报本侧边聊天并把结果补写进本报告，然后自停。

## 5. 出分结果

- **ref 59433853，COMPLETE，publicScore 0.729**（2026-12-06 09:24:32 UTC 提交；监听轮 2026-12-07 00:59 CST 确认终态）。
- **未刷新队内最好**：与此前最好 0.729（ref 59029126，2026-11-28）持平，纯抽奖如预期落点中枢 0.729–0.730 的下沿。
- 榜单快照（2026-12-06 16:59 UTC 拉取，全量 8,364 队，存档 `~/workspace/kaggle-ntl/work/check_sub731exp/name-that-llm-publicleaderboard-2026-12-06T16:59:30.csv`）：
  - 我方（Bill Xia，ibillxia）**第 882 名 / 8,364 队**，分 0.729，LastSubmissionDate 2026-12-06 09:24:32。
  - 恰 0.730 簇 **600 队**（名次 126–725）；恰 0.729 簇 **501 队**（名次 726–1,226）。
  - 对比 2026-12-05 21:29 UTC 快照（8,244 队、我方第 837 名、0.730 簇 560 队、0.729 簇 484 队）：分未掉，名次下滑 45 位纯属簇膨胀（0.730 簇 +40、0.729 簇 +17、总队数 +120）。
  - 榜首仍 0.827（UC Berkeley），0.731+ 共 125 队。
- 监听 cron `ntl-731exp-sub-watch` 已自停（enabled=false）。

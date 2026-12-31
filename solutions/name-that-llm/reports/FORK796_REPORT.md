# FORK796 报告 — areebbb《0.796 | Six Replies, Four Readers》

用户 biubiu 2026-12-31 11:10 原文：「公开有到0.796的，fork并核实提交下」。

## 核实
- 源：areebbb/0-796-six-replies-four-readers，run 2026-12-30 20:04 UTC，160 votes。两页 page-size 100 扫描内唯一 0.796 宣称本。
- 作者榜面已证：全量榜快照 2026-12-31 03:10 UTC（lb_20261231_1110/，12,343 队），areebbb 队 TryingToNameDatLLM rank 140、Score 0.796、LastSubmissionDate 2026-12-30 20:09 UTC（紧跟 kernel 运行后 5 分钟，时序可归因）。0.796 簇 7 队，≥0.796 共 142 队，榜首 0.893。我方 ibillxia rank 362、0.785。
- 相对队内最好 0.785（dennis fork ref 60664505）+0.011，噪声带 0.012 内偏上沿。

## 真实差异（逐单元哈希比对 fork785 build）
- 796：87 cells / 67 code，最大 code 单元 39,034 字符，无内嵌 base64 归档 payload。785：58 cells / 55 code。共同 code 哈希 52 个。
- 新增机制：末尾 writer model 阶段（writer_lm.py + ntl_stage_54.py）——Qwen3-14B-Base NF4（chesteryuan/qwen3-14b-base-nf4-prequant，新挂载）+ Chelsea Thong class-tagged LoRA（chelseathng/ntl-clm14-c1，18 作者 writer adapter）；按不确定性从高到低读 passage、deadline 前 4 分钟停、checkpoint 09_writer、改判后重施 Sinkhorn 均衡。stage_worker/stage_22/supervisor 单元相应修改（writer checkpoint 与保全，525 分钟预算）。其余新增单元为 FAST_COMMIT 预览审计图，不进打分路径。
- 底座不变：Sinkhorn sinkhorn0.75/target_mix1.0 + 等权四 reader + paired Kimi review（probe 0.08、ATLAS 0.30）。
- 镜像/挂载：byod 2757e0c7 T4 与 785 相同；jinghengwu GLM 三件套在位，无 jamesliebel。

## 挂载修复（等价未证，须明说）
- 原 adapter 数据集 chelseathng/ntl-clm14-c1 不在公开挂载清单（metadata 中为空字符串占位）；补入 dataset_sources 后 push 返回 invalid dataset source——私有或已撤，无法原样 fork。
- v1（无 adapter）已 push 并运行，writer 阶段会跳过，绝不提交 v1。
- v2 改挂公开镜像 kaijunlin404/ntl-clm14-c1-by-chelseathng-mirror（2026-12-31 02:34 UTC 发布；adapter_c1.safetensors 256,963,040 B + adapter_c1.json 930 B，与 azzamradman 镜像同尺寸），ipynb 仅改 3 处 wr_dir owner/slug 指向镜像，其余零改动（原版 md5 c2930fdcf0b7723cf7b7099c61a36e98）。镜像与作者原 adapter 字节等价未证——这是本发主要风险，下行可回落到 0.785 底座水平甚至更低。
- kernel ibillxia/ntl-0-796-areebbb-fork-check v2 私有已 push，QUEUED（2026-12-31 11:15 CST 查）。提交监听 cron ntl-areebbb796-submit-watch（15 分钟）已挂：COMPLETE 后核额度/防重复提交 v2 并转分数监听。UTC Dec31 额度已用 0/5，无 PENDING。

## 迟报核算（巡查漏检）
- 该本 run 2026-12-30 20:04 UTC（北京时间 12-31 04:04），作者 20:09 UTC 提交上榜 0.796。用户 12-31 11:10 CST 指认时已迟约 7.1 小时，期间巡查 04:43/06:43/08:43/10:43 CST 共 4 轮未跟进。
- 原因：首轮（04:43 CST）见到时 slug/标题仍为 areebbb/0-785-six-replies-four-readers、宣称等于队内最好，榜面快照中作者仍 0.785 且末次提交早于运行，按「无增益」记 seen；作者随后改名 0-796 但未重跑（lastRunTime 不变），后续轮次以 slug+运行时间判重/标题宣称归类时未把改名本当新代复核榜面，10:43 轮记为「宣称 >0.785 均为已见未证」。改名不重跑 + 快照时滞是漏检链，slug 身份须含标题/榜面复核。

## 预期
- 中心约 0.796（作者已证），+0.011 在噪声带内；镜像等价未证与 writer 阶段 runtime（deadline 保全设计）为主要下行。

## 提交（2026-12-31 11:19 CST 监听轮）
- kernel v2 COMPLETE 核实（`kernels status .../2` COMPLETE；v1 为 ERROR，未提交）；无既有 areebbb-0.796 提交，UTC 当日额度 0/5。
- 已提交：ref **60750102**，2026-12-31 03:19 UTC，description `areebbb-0.796 fork 20261231`，状态 PENDING；提交后剩余额度 4（UTC 日）。
- 预期约 0.796（+0.011 vs 队内最好 0.785，噪声带 0.012 内）；镜像 adapter 字节等价未证，下行可回落到 0.785 底座水平甚至更低。
- 分数监听 cron `ntl-areebbb796-60750102-score-watch`（30 分钟）已挂；提交监听自停。

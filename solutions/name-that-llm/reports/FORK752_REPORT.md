# fork752 巡查报告（2026-12-18 08:43 CST）

## 背景
- 队内最好 0.744（ref 59942286 COMPLETE，榜面 rank 508/10,140），无 PENDING；本 UTC 日提交 0 次、巡查提交 0/2，额度充足。

## 本轮发现（上一轮 06:43 CST 之后）
- cosmorin 0.746 lab/guide 系列（约 50 本，2026-12-17 23:49 UTC 起）：作者队榜面已升至 0.746 rank 174。机制为 dennis6886 V42 0.744 基座 + Stage 7 ATLAS 8B/14B 族内 GPT/Claude 融合精修（作者自述公开栈 +0.002）。
- sanpier《Qwen3.8-27B Reader, Weight 3.0》揭示更高代际：paysis/ntl-743-pub27lp20 实为**公开 0.752 管线**（标题仍 743）；kirilltym、banany338、aikhmelnytskyy 新版均在正文确认该本 scored 0.752，paysis/vesilehan 队榜面 0.752 rank 111 吻合。sanpier 本人只把其中 27B reader 权重 2.0→3.0，未出分（榜面仍 0.744）。
- aikhmelnytskyy 同 slug 新版为 tie-break 叠加在 0.752 管线之上（62 代码单元，含 paysis 全部 51 单元），未出分（榜面仍 0.744）；banany338 为 0.752 port（50/51 单元同 paysis）。

## 逐单元比对（vs 现任 aik 0.744，61 代码单元）
- paysis pub27lp20：51 代码单元，47 单元与 aik 哈希相同；差异为真实机制：新增 Qwen3.8-27B NF4 reader stage（r27_stage.py，nischaydnk e162 adapter，log-prob 权重 2.0 进入 reader blend，1.15h 时限）及配套 infer/模型表改动，ATLAS blend 权重 .44。判定：真实机制差异，非改名/近重复，作者已榜面出分 0.752。
- sanpier w3：与 paysis 50/51 单元相同，唯一差异 r27 权重 2.0→3.0，近重复参数微调、未证，不 fork。
- cosmorin 0.746：54 单元、45 与 aik 相同，Stage 7 为真实差异但落点低于 0.752 代，本轮不 fork（同轮至多一本，取已证最高代）。

## 动作
- fork752/build：paysis ipynb 零改动（md5 与原版一致），metadata 仅改 id/title/私有、删 id_no、清 keywords，保留作者 byod docker 2757e0c7…；19 datasets preflight 全 OK（含 jinghengwu GLM 三件套、sanpier/ntl-classlm-gpt4、nischaydnk 27B 四分片，无 jamesliebel），见 fork752/preflight.txt。
- push kernel ibillxia/ntl-0-752-paysis-fork-check v1，约 1 分钟 COMPLETE。
- 已提交 ref **60035256**（2026-12-18 00:49 UTC，PENDING），当日剩余额度 4 次；本 UTC 日巡查提交 1/2。
- 已挂分数监听 cron ntl-paysis-60035256-score-watch（30 分钟，PENDING 静默，出分汇报并自停）。

## 预期落点
- 作者榜面 0.752，相对队内最好 +0.008，在 0.012 噪声带内但为已证同字节代际；主要风险为隐藏集运行时（27B stage 有 1.15h 硬限，作者同镜像已出分）。
- 全量榜快照 leaderboard_20261218_0843.zip：榜首 0.842，≥0.745:212、≥0.746:176、≥0.744:1,158；本轮新晋 ≥0.745 仅 cosmorin 0.746。

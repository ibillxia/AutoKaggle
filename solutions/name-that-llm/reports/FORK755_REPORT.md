# fork755 巡查报告（2026-12-20 20:43 CST）

## 背景
- 队内最好 0.754（ref 60057724 kozy754 与 ref 60098683 vkmxoa cluster 均 COMPLETE 0.754），无 PENDING，榜面 rank 211/10,559。
- 本 UTC 日提交前 0 次，巡查 0/2，额度 5。

## 本轮发现（18:43 CST 上轮之后）
- wellkilo《[LB 0.755] Name That LLM | Cross-Family ATLAS》2026-12-20 11:40 UTC 运行；作者 ssskilo 榜面 0.755 rank 129、末次提交 01:52 UTC；notebook 自述 V2 0.754 → V3 0.755、基于 kozykappa 0.754、same inference code as V3。
- bigbag1983/ntl-0755-fork 与 wellkilo ipynb 逐字节相同（md5 d1af549f…）；其 0755 a42/pos128/mm100/w40 变体系列作者榜面仍 0.754（末次提交 00:10 UTC，早于该系列），未证，不 fork。
- hhhhhhyc 0756 系列作者榜面仍 0.754，未证；lightningv08 0.753、cosmorin 0.754 flood、ghazaros/sameershaikh 作者 0.754、mohitsagar99 0.752，均不高于队内最好。voteCount 交叉核对无 >0.754 新宣称。

## 逐单元比对
- wellkilo 41 代码单元（合并打包，13 单元与 kozy754 哈希相同，其余为合并/改写）；真实机制差异明确：kozy754 管线之上加一遍 extra ATLAS pass，覆盖 close Claude–GLM pairs 与 GPT/Kimi/Qwen cross-family pairs，自述至多改变 1% 预测；r27 weight 2.2、ATLAS WEIGHT 0.44 等原参数保留。
- metadata 与 kozy754 一致：byod docker 2757e0c7、19 datasets（jinghengwu GLM 三件套、sanpier/ntl-classlm-gpt4、nischaydnk 27B 四分片，无 jamesliebel），preflight 全 OK（fork755/preflight.txt）。

## 动作
- fork755/build：ipynb 零改动（md5 d1af549f… 与原版一致），metadata 仅改 id/title/私有、删 id_no、清 keywords。
- push kernel ibillxia/ntl-0-755-wellkilo-fork-check v1，QUEUED 约 13 分钟后 COMPLETE；提交 ref **60167353**（2026-12-20 13:00 UTC，PENDING），当日剩余额度 4 次，巡查提交 1/2。
- 已挂分数监听 cron ntl-wellkilo-60167353-score-watch（30 分钟，PENDING 静默，出分汇报并自停）。

## 预期落点
- 作者榜面已证 0.755，相对队内最好 +0.001，在 0.012 噪声带内——增益量级是噪声级，但机制差异真实且同字节已榜面出分，按巡查规则跟进；落点大概率 0.754–0.755，主要风险仍为隐藏集运行时。
- 全量榜 leaderboard_20261220_2043.zip：榜首 0.844，≥0.789:40、≥0.770:67、≥0.757:119、≥0.755:144、≥0.754:870。≥0.757 的 119 队仍无对应公开本（私线），只记录不打扰。

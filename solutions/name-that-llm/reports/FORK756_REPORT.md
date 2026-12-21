# fork756 巡查报告（2026-12-21 04:43 CST）

## 背景
- 队内最好 0.754（ref 60057724 / 60098683 均 COMPLETE 0.754），wellkilo 0.755 fork ref 60167353 仍 PENDING，榜面 rank 246/10,619（簇膨胀）。
- 本 UTC 日（2026-12-20）提交前 1 次（wellkilo），巡查 1/2，额度剩 4。

## 本轮发现
- **lightningv08《0.756 | Qwen3.8-27B + Kimi + Cross-Family ATLAS》** 2026-12-20 12:48 UTC 运行，作者榜面 **0.756 rank 134**、末次提交 12:25 UTC——此前几轮被 cosmorin 0.754 flood 挤出 kernels 首屏漏检（本轮 page-size 100 扫到），是高于 PENDING 0.755 的已证新代际。
- maratsaratov《0.756 line + Flash Morphology Gate》20:22 UTC：自述 lightning 0.756 原版 + evereschen Flash Morphology Gate 候选，作者榜面仍 0.754（末次提交 09:09 UTC，早于运行），未证，不 fork；作者榜面 ≥0.757 再议。
- 其余新本：zehaozhao v59 softpost（无宣称，作者 0.754）、pedrowesterhout bigbag-mb15、akibshaikh07 v11、fhjzwh/cosmorin 0.754 lab，均不高于队内最好。

## 逐单元比对
- lightning 46 代码单元，33/51 与 kozy754 哈希相同；真实机制差异明确：wellkilo V3 cross-family ATLAS 之上，Claude/GLM challenger 若仅在 GLM 步后才成为 runner-up 则 final likelihood vote 权重 0.20、已有 base/refined 支持则 0.30，并加 shared ATLAS reads + second eligibility check。r27 weight 2.20、ATLAS WEIGHT 0.44 保留。
- marat 47 代码单元，45/46 与 lightning 相同（多 1 个 Flash gate 单元），证实其自述。
- metadata 与 kozy754/wellkilo 一致：byod docker 2757e0c7、19 datasets（jinghengwu GLM 三件套、sanpier/ntl-classlm-gpt4、nischaydnk 27B 四分片，无 jamesliebel），preflight 全 OK（fork756/preflight.txt）。

## 动作
- fork756/build：ipynb 零改动（md5 ce324794… 与原版一致），metadata 仅改 id/title/私有、删 id_no、清 keywords。
- push kernel ibillxia/ntl-0-756-lightning-fork-check v1，约 1 分钟 COMPLETE；提交 ref **60183394**（2026-12-20 20:48 UTC，PENDING），当日剩余额度 3 次，巡查提交 2/2。
- 已挂分数监听 cron ntl-lightningv08-60183394-score-watch（30 分钟，PENDING 静默，出分汇报并自停）。

## 预期落点
- 作者榜面已证 0.756，相对队内最好 +0.002、相对 PENDING wellkilo +0.001，均在 0.012 噪声带内——增益量级是噪声级，但机制差异真实且同字节已榜面出分，按巡查规则跟进；落点大概率 0.754–0.756，主要风险仍为隐藏集运行时。
- 全量榜 leaderboard_20261221_0443.zip：榜首 0.844，≥0.789:41、≥0.770:69、≥0.757:127、≥0.756:134、≥0.755:176、≥0.754:974。≥0.757 的 127 队仍无对应公开本（私线），只记录不打扰。

## 出分结果（2026-12-21 12:30 CST）

- ref **60183394** COMPLETE，publicScore **0.756**，与作者宣称逐位一致，刷新队内最好（0.754 → 0.756，+0.002）。
- 口径不变：+0.002 在 0.012 噪声带内，是名义新高、不是机制代差；wellkilo 原版跨族 ATLAS 出分 0.746，lightning 的 challenger 条件权重版落点与宣称一致，但单次落点不足以证明跨族校准线成立。

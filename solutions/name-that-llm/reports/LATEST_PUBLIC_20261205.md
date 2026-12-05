# LATEST PUBLIC 2026-12-05：公开前沿复查（基线 = 2026-12-02 复查）

纪律口径：本地/离线数与官方 LB 严格分开；同代码多抽噪声带 0.012；本轮未提交、未 push 任何 kernel。Kaggle API 全程无 429。

---

## 0. 结论摘要

- **分档结论落 (b) 的下限：有新版本，但全部停在恰 0.730，无 ≥0.741 可归因新代际，自行跟进规则未触发；噪声带内新本逐个看完，没有一本值得单独抽。**
- 14 位重点作者队分清一色恰 **0.730**（仅 omerfarukmerey 0.729）。三天里新出的版本全是 0.730 构型（队列斜坡谱系）的重组/重跑：
  - **kozykappa《0.730 | GLM Queue Ramp + Curly-Free GLM Queue》**（2026-12-03）：与 fork730 逐单元比对 27/34 同哈希，真实差异只有挂载换 jinghengwu 三件套 + 报告日志字段 + 标题话术（curly 掩码逻辑与基座逐行相同）；无 54 维仲裁票、无邻居碰撞。提交于 lastRun 后 1 分钟，队分恰 0.730。
  - **ozertuu《0.730+ | Residual Sibling Gating + PB115 Hybrid》**（2026-12-04，自有格式重写）：真实内容 = 0.730 骨架 + PB115 校准改参（C=0.020、LGB5、alpha 0.45→0.60 斜坡）+ Dennis6886 Sibling Gating + mass-preserving sibling residual，全是已知件重组、无新信号源。提交于 lastRun 后 8 分钟，队分恰 0.730，标题「0.731+」无队分支持（标题党）。
  - **areebbb《0.730 | The Model Lineup》已换构型**：当前公开字节首单元自述「Baseline control | 0.730 GLM Queue Ramp, inputs swapped」——他放弃了 V52 谱系、直接改用队列斜坡构型，2026-12-02 提交出分恰 0.730。
  - **dennis6886 guarded-fable-return 2026-12-05 重跑版为「Mod-3」**（Lightning v22 谱系 + bounded sibling odds），卷首自述上游结果即 0.730、改动为兼容性重托管；其队最后提交（2026-12-03）早于本次重跑，Mod-3 本身尚未出分。
- 0.731–0.740 带涨到 52 队（12-02 时 42 队），但逐个查过带内新队（kichico 0.740、qingpengcao 队 0.740、tonylica 队 0.739、tryh4rd26、zhenlanwang、cpluscc、takasuh168、maximesg、yoshiakikadono、himako、hztheanswer、paradite、kevinarvai 等）：**无一有公开 NTL kernel**，全是私线或同构型高抽，无可 fork 对象。榜首三线（0.825 / 0.818 / 0.813）同样无公开件。

---

## 1. 榜面（快照 `work/check20261205/name-that-llm-publicleaderboard-2026-12-05T08:47:47.csv`）

| 项 | 2026-12-02 | 2026-12-05 |
|---|---|---|
| 总队数 | 7,688 | **8,160** |
| 榜首 | 0.820 | **0.825**（NguyenThanhNhan，2026-12-02 23:11 提交，无公开 kernel；第 2 名 UC Berkeley 0.818、第 3 名 YK 0.813 亦无公开件） |
| ≥0.730 | 496 | **662** |
| ≥0.735 | 83 | **89** |
| ≥0.741 | 66 | **70** |
| 恰 0.730 簇 | 388 | **540** |
| 恰 0.729 簇 | 355 | **460** |
| 0.731–0.740 带 | 42 | **52**（带内新队全部无公开本，见 §0） |
| 我方 Bill Xia | 第 632 名 / 0.729 | **第 811 名 / 0.729**（最后提交仍为 2026-12-02 的邻居碰撞 fork；名次下滑纯因上方簇继续膨胀） |

0.730 构型的复制潮还在加速（恰 0.730 三天 +152 队），但落点分布没有上移：≥0.735 仅 +6 队、≥0.741 仅 +4 队，且增量全部来自无公开件的队伍。

---

## 2. 待盯清单逐项答复

| # | 待盯项 | 答复 |
|---|---|---|
| 1 | 队列斜坡谱系新变体 | **有，且密集**：kozykappa curly-free 版、ozertuu residual sibling gating 版、dennis6886 Mod-3 版（均见 §0/§3），另有 hhhhhhyc 的 a55 / fc15 / nogsq / gs60 参数探针组、huanansu 的 a50 / m12 / nomask / nores 探针组、jessiemccree 与 zangty 的 724a alpha50/65、twin55、pb115-lgb20 探针组——全部是同一构型的标量探针，相关队伍队分 0.728–0.730，**无一越过 0.730** |
| 2 | k3rn3l 一致性阻尼斜坡出分与否 | **仍未出分（无独立证据）**。k3rn3l 自 2026-12-02 01:19 后无新 kernel；阻尼斜坡本（0731 ramp agreement damped）lastRun 仍停在 2026-12-01 17:55。其队分已升至恰 0.730（最后提交 2026-12-01 23:51，与当晚的碰撞/堆叠变体同窗），无法归因到阻尼斜坡本身 |
| 3 | kozykappa 单变量版（仅 54 维仲裁票，自定判读线 ≥0.732） | **该本未出现**。他 2026-12-03 发的是 curly-free 斜坡重跑版（代码级核验：无 54 维仲裁票、无邻居碰撞），出分恰 0.730，**未达其自定 ≥0.732 判读线** |
| 4 | ozertuu v102 当前版出分与否 | **已出分 = 恰 0.730**。其后继版《Residual Sibling Gating + PB115 Hybrid》2026-12-04 21:39 跑完、21:47 提交，队分恰 0.730；v102 的 stylometry 成员是否保留在后继版内无法从标题确认，但整本落点与基座同分，无增益证据 |
| 5 | mathleteutd《Qwen3-8B Token Statistics》有无长成管线 | **没有**。该本 lastRun 仍为 2026-12-01、无新版本，mathleteutd 12-02 后只有 CASMI26 的本；其队分仍为 2026-11-29 的 0.730。种子未长成管线 |
| 6 | lumibee / lightningv08 的 PB115 谱系新版 | **均无**。lumibee 无新本（v69 仍停在 2026-11-25），队分 0.730 不变。lightningv08 的 PB115 本（2026-12-01）未再更新；其 2026-12-04 新本《0.354 | Qwen3.8-Flash-Next Writes Game Controllers》经拉取核验是 **GGA 游戏 agent 的本**（Qwen3.8-Flash-Next 玩游戏），与 NTL 无关，排除。其队 2026-12-04 03:22 有一次提交仍出 0.730，对应无公开件的私有变体 |
| 7 | areebbb 是否再动参数 | **动了构型、没动出新东西**：lineup 本已整体换成队列斜坡构型（自述 baseline control、inputs swapped），2026-12-02 出分恰 0.730。V52/alpha 谱系就此被作者本人弃用 |
| 8 | estopadilla 716 后续版 | **无**。无新 kernel，队分 0.730 自 2026-11-28 未变 |
| 9 | dennis6886 / ranjeet258 的 Sibling Odds 谱系新版 | dennis 有 Mod-3 重托管版（见 §0，尚未出分、自述上游 0.730）；ranjeet258 无新 NTL 本（只有 QCC 的本），其队 2026-12-04 提交仍 0.730、对应无公开件 |
| 10 | 榜首私线有无公开件 | **无**。榜首 NguyenThanhNhan（成员 andy2709）只有 2025 年的 vLLM installer；第 2 名 UC Berkeley 两成员、第 3 名 YK 均无公开 NTL kernel |

---

## 3. 新版本逐个裁决（为什么都不值得抽）

| 版本 | 真实差异（代码级） | 已知落点 | 预期落点（我方 fork） | 裁决 |
|---|---|---|---|---|
| kozykappa curly-free 斜坡版 | 挂载换 jinghengwu + 日志字段；机制与 fork730 相同 | 作者队恰 0.730 | 0.727–0.731（与已持有 fork730 同分布） | **不抽**：与已交过的 fork730 是同一抽奖池，再抽一发只是重掷 |
| ozertuu residual sibling gating 版 | PB115 校准改参（C 0.020 / LGB5 / alpha 斜坡 0.45→0.60）+ sibling gating + mass-preserving residual，均为已判读过的件重组（alpha 水位、sibling odds 家族） | 作者队恰 0.730 | 0.727–0.731 | **不抽**：作者本人整本落点与基座同分，机制无一新信号源；其标题 0.731+ 按标题党处理 |
| areebbb 斜坡版 lineup | = 队列斜坡构型本体（inputs swapped） | 作者队恰 0.730 | 与 fork730 相同 | **不抽**：就是我们已提交过的构型 |
| dennis6886 Mod-3 | Lightning v22 谱系重托管 + bounded sibling odds | 未出分（自述上游 0.730） | 0.727–0.731 | **不抽**：未出分且自述落点即 0.730 |
| hhhhhhyc / huanansu / jessiemccree 等参数探针组 | alpha / GSQ 份额 / mask 开关的标量探针 | 相关队 0.728–0.730 | 同分布 | **不抽**：标量饱和区内的探针，作者群自己都没越过 0.730 |

---

## 4. 结论

**没有新的改进版本（在「能提升分数」的意义上）。** 三天内公开侧的全部动作 = 0.730 构型的继续复制与标量探针，14 位重点作者无一越过恰 0.730；0.731–0.740 带的增量全是无公开件的私线/高抽。按分档：(a) 未触发；(b) 项下逐个裁决均为不抽。本轮未提交、未 push。

下一轮值得继续盯的仍是同一批信号：kozykappa 的 54 维单变量版若真出现且 ≥0.732、k3rn3l 阻尼斜坡若有可归因出分、mathleteutd token 统计若长成全覆盖管线、以及 ≥0.741 带出现首个公开件。

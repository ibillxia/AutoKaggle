# fork741 — kozykappa Matched Family Calibration 跟进（2026-12-15 巡查）

## 发现
- 巡查时（2026-12-15 08:43 CST）队内最好 0.737（ref 59840531 COMPLETE，无 PENDING）。
- dateRun 前 100 与 0.739/0739/0.740/0740/0.741/0741 标题检索无 ≥0.739 宣称本；但新出现 alaricer/ntl-fork-champ741（00:43 UTC），且全量榜核查发现作者榜面已跳升：kozykappa 0.741（rank 134，末次提交 2026-12-14 13:29 UTC）、banany338 0.740（rank 152）。榜面 9,575 队，榜首 0.842 私线，≥0.741 共 137 队、≥0.738 共 306 队、≥0.737 共 697 队。
- 源头核实：banany338《Name That LLM 0.738: small experiments explained》最新版首单元明言 V5/V6 代码为 kozykappa《Name That LLM | 5 Post-Processing Experiments》（V55，public 0.741）逐单元照搬；alaricer champ741 与 kozykappa 原版 72/72 单元哈希全同（纯 fork 改名）。

## 比对结论（真实机制差异）
- kozykappa 原版 72 单元 vs 现任 fork737 build 94 单元：共同哈希 50。
- 构型 = banany 0.738 基座（kirilltym exact prompt matching + Kimi + ATLAS + MIX_FROM 10→6）+ 新增 matched family calibration 后处理（sibling_variant.py）：ATLAS close calls（|margin|≤0.35）中同族对重判——Gemini 对用同 prompt 配对样本拟合正则化 LDA（特征：长度缩放似然差、平均似然、log 长度；协方差 55/45 向对角收缩），Claude 对 ATLAS 票权阻尼至 0.20，其余不变；duel_apply 带安全网（翻转 ≤1% 行、不碰 locked 行等）。
- 同轮其他候选：alexchilton 0.738（banany V4 照搬，作者榜面 0.738）、areebbb 0.738（榜面 0.738），均为 +0.001 噪声带内同簇，不另跟进。

## Fork 与提交
- ipynb 零改动（md5 与原版一致），metadata 只改 id/title/私有、删 id_no；byod GPU 镜像、jinghengwu GLM 分段、sanpier/ntl-classlm-gpt4 均按原版。
- preflight 34/34 全过（13 datasets + 1 kernel + 20 models，missing=0）。
- kernel ibillxia/ntl-0-741-kozykappa-fork-check v1 push 后 COMPLETE。
- 提交 ref 59894549（2026-12-15 00:49 UTC，PENDING），当日剩余额度 4；巡查触发提交本 UTC 日第 1 次（上限 2）。

## 预期落点口径
- 作者宣称/榜面 0.741，名义 +0.004，仍在 0.012 噪声带内；同字节落点预计 0.738–0.741 区间，出分后以实际为准。分数监听 cron ntl-kozykappa-59894549-score-watch 已挂（30 分钟间隔）。

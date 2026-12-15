# fork743 — lightningv08 Paired ATLAS 跟进（2026-12-15 16:43 CST 巡查）

## 发现
- 巡查时队内最好 0.737（ref 59840531 COMPLETE）；kozykappa 0.741 fork ref 59894549 已出分 COMPLETE 0.736，未刷新队内最好，无 PENDING。
- dateRun 前 100 发现未记录宣称本 lightningv08《0.743 | Qwen3.8-27B + Kimi + Paired ATLAS》（lastRun 2026-12-15 00:03 UTC，前几轮巡查未记录、本轮补跟）。标题检索 0.742–0.745 无更高宣称本。
- 全量榜（2026-12-15 08:44 UTC 快照，9,628 队）：榜首 0.842 私线，≥0.743 共 132 队、≥0.741 共 195 队、≥0.738 共 498 队；lightningv08 榜面 0.743、rank 127、末次提交 2026-12-15 00:03:34 UTC 与 kernel 运行时间一致；kozykappa 0.741 rank 153，banany338 0.740 rank 215，我方 0.737 rank 544。
- 同轮其他新本：dennis6886 GLM Review（无宣称、榜面 0.738）、dushiqi2026 0.741 Claude-Damp fork（同代、榜面 0.729）、piloli synth/postproc fork、yyyyyxingggg 0730 系列、suyuchuan CPU baseline，均无 >0.743 宣称，不另跟进。

## 比对结论（真实机制差异）
- 候选 53 单元 vs fork737 build 94 单元共同哈希 24、vs fork741 build 72 单元共同哈希 25、vs fork734 38 单元共同哈希 1，非改名/近重复。
- 构型 = kozykappa V51 0.741 双族 matched calibration 基座 + lightningv08 自有 Qwen3.8-27B GSQ3 reader 与缓存特征（lightningv08/ntl-olmo2-native24-final-inference-assets）+ Kaliden Kimi margin handoff：复用已有 Kimi probe 更新 top-2 margin 并带入 ATLAS 终判（仅 ID/类序/先前赢家与当前选择一致的双作者比较、反转须与当前预测一致、不重开 protected/GPT/GLM/Kimi 对），0.35 family window 使用该 margin，无额外 LM 调用。

## Fork 与提交
- ipynb 零改动（md5 34c6dbb2e0efb255c12eca4a1642ff3f 与原版一致），metadata 只改 id/title/私有、删 id_no；byod GPU 镜像、jinghengwu GLM 分段、sanpier/ntl-classlm-gpt4 均按原版。
- preflight：13 datasets 全 OK、kernel 源 estopadilla/ntl-glm-prefix-ab COMPLETE、6 个 distinct models 全 OK（20 个 variation 与 fork741 当日已过 preflight 的挂载一致）。
- kernel ibillxia/ntl-0-743-lightningv08-fork-check v1 push 后 COMPLETE。
- 提交 ref 59911006（2026-12-15 08:49 UTC，PENDING），提交后剩余额度 3；巡查触发提交本 UTC 日第 2 次（上限 2，已用满）。

## 预期落点口径
- 作者宣称/榜面 0.743，名义 +0.006，仍在 0.012 噪声带内；参照 0.741 fork 落点 0.736（−0.005），同字节落点预计约 0.738–0.743 区间，出分后以实际为准。分数监听 cron ntl-lightningv08-59911006-score-watch 已挂（30 分钟间隔）。

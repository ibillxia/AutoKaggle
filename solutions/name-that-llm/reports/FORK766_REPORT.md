# FORK766 — banany338 0.766 V39 fork

- 源：banany338/name-that-llm-0-754-explained-readers-glm-kimi V39（2026-12-22 22:57 UTC rerun；作者板面 0.766 rank 138 已证，末次提交 19:02 UTC，V38/V39 归因不完全确定）
- 放行：biubiu 2026-12-23 11:24 点选「放行 fork banany338 0.766 V39 并提交」（含内嵌 base64 flash-pair 归档，仅本本）
- Kernel：ibillxia/ntl-0-766-banany-fork-check v1（私有），ipynb 零改动，metadata 只改 id/title/私有、删 id_no；保留作者镜像 byod fc720c15、T4、internet=false；GLM 挂 jinghengwu 三件套，class-LM 挂 sanpier 原版
- Preflight：20/20 dataset OK（fork766/preflight.txt）
- 提交：ref 60309937，2026-12-23 03:28 UTC，PENDING；当日剩 4 次
- 监听：cron ntl-banany-60309937-score-watch（goal 拥有、30m、PENDING 静默、出分汇报自停）

## Diff
- vs omer764 build：50 代码单元 42 个逐字节相同；差异含 Kimi PROBE_WEIGHT 0.08→0.07（已核源码 PROBE_WEIGHT = 0.07）、Bi-Cluster share 0.7→0.6 及 bicl/infer 微调。真实机制差异，非改名/重抽。
- vs fork757（现任 0.757）：47 vs 50 单元，仅 5 个相同——跨代际（新增 Bi-Cluster 双 reader 等）。

## 预期与风险
- 作者已证 0.766，相对队内最好 0.757 为 +0.009，仍在 0.012 噪声带内，落点不保证逐位兑现。
- 同族 omer764（ref 60283468）、lightning758（ref 60261295）均隐藏集超时 COMPLETE 无分；本版 docker fc720c15 与其 2757e0c7 不同，runtime 无分风险仍在。
- 同字节绝不重交。

## 出分结果（2026-12-23）

- ref **60309937** COMPLETE **0.767**，高于宣称 0.766、与作者榜面一致，刷新队内最好（0.757 → 0.767，+0.010，仍在 0.012 噪声带内）。
- 更正：源码核查确认 bicl_share 实际为 **0.7**（上文 diff 里写的 0.6 是另一处参数口径，以源码为准）。同字节勿重交。

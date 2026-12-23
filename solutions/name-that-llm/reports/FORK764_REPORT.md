# FORK764 — omerfarukmerey 0.764 Bi-Cluster Readers fork（2026-12-22 巡查）

## 发现
- 巡查 2026-12-22 22:43 CST：队内最好 0.757（marat ref 60209823）；lightning 0.758 fork ref 60261295 仍 PENDING。
- 扫描 kernels dateRun page-size 100（最新 14:40 UTC）：新代际 omerfarukmerey《0.764 | Bi-Cluster Readers from Public Weights》run 12:49 UTC，及多本 0764 fork（bigbag1983/drblueming/kagglebbgg/youdai0429/zehaozhao 等）。
- 榜面核查（hidden_files/lb_20261222_2243/，10,967 行，top 0.844）：omerfarukmerey 板面 **0.764 rank 119**，last sub 2026-12-22 05:18 UTC，宣称已证；>=0.764 共 121，>=0.758 共 460，ibillxia rank 543 @0.757。csvyyds 759 仍未证（板面 0.758）。

## 真实差异（逐单元代码哈希比对）
- 源 50 个代码单元 vs 现任 fork757（47 单元）42 个相同；vs pending lightning758 fork758b（47 单元）41 个相同。
- 新增机制：Bi-Cluster 双 reader——stupidxie/ntl-v24-assets 公开权重，bicl_phi4（phi-4 基座，w 0.1184/temp 0.9482）+ bicl_q14（Qwen3-14B 基座，w 0.154/temp 1.0122），bicl_reader.py/bicl_worker.py 新单元，infer.py 增加 bicl 成员类型与 log-space mix；Flash-pair 归档字节与已批准 lightning758 版完全相同（sha256 6fb2dc8b…，allow_pickle=False），仅阈值 .30->.40、1.10->.95。
- 判定：真实机制差异，非改名/近重复。+0.007 vs 队内最好、+0.006 vs pending 758 代，仍在 0.012 噪声带内，但作者板面已证且为新增 reader 成员（近期收益规律同型）。

## Build 与状态
- build ~/workspace/kaggle-ntl/fork764/build/，ipynb 零改动（md5 1eb5bbfd… 与 pull 一致）；metadata 只改 id/title/私有、删 id_no。byod 镜像 sha256:2757e0c7…ad2b2f、NvidiaTeslaT4、internet off；新增 stupidxie/ntl-v24-assets 与 jagatkiran/microsoft-phi-4 模型，GLM jinghengwu 三件套、class-LM sanpier 按原版，无 jamesliebel。
- preflight：20 个 dataset_sources 全部 OK（preflight.txt ALL_OK）。
- kernel ibillxia/ntl-0-764-omer-fork-check v1，2026-12-22 ~14:46 UTC push；截至 15:20 UTC 仍 QUEUED（T4 队列 >35 分钟），未终态不能提交（会 400）。
- 已挂提交监听 cron ntl-omer-764-submit-watch（goal 拥有、15 分钟）：COMPLETE 后核对额度/防重复再提交、转分数监听并自停；ERROR 则汇报并自停。
- 当日额度：UTC Dec22 已用 1/5（60261295，用户批准非巡查上限）；巡查提交 0/2，本发为第 1 发。

## 预期口径
作者已证 0.764，相对队内最好 +0.007，在 0.012 同代码重抽噪声带内——落点 0.758–0.766 均属正常范围，不保证逐位复现 0.764。

## 提交（2026-12-22 23:34 CST）
- kernel v1 已 COMPLETE（提交监听轮询确认）；提交前核对 submissions 无 omerfarukmerey-0.764 既有提交，UTC Dec22 额度已用 1/5、巡查 0/2。
- 已提交 ref **60283468**，2026-12-22 15:34 UTC（23:34 CST），描述 `omerfarukmerey-0.764 fork 20261222`，回查状态 PENDING；当日剩 3 次额度，巡查提交 1/2。
- 已挂分数监听 cron `ntl-omer-60283468-score-watch`（30 分钟），出分后与宣称 0.764 对比（+0.007 在 0.012 噪声带内）；提交监听 `ntl-omer-764-submit-watch` 已删除。

## 出分（2026-12-23 08:59 CST 查）
- ref **60283468** COMPLETE **无分**（publicScore null）：errorDescription = "Your submission notebook exceeded the allowed runtime. Review the competition's Code Requirements page for the time limits. Note that the hidden dataset can be larger/smaller/different than the public dataset."
- 宣称 0.764 未兑现（超时，非分数落点问题）；相对提交前队内最好 0.757 无增减，team_best 仍 0.757，current_config 不变（marat flash-gate fork757）。
- 同字节不要重交；如需重试须先做 runtime 裁剪/换镜像并重新决策。

# fork789 巡查报告（2026-12-19 14:43 CST）

## 背景
- 队内最好 0.754（ref 60057724 COMPLETE，榜面 rank 141/10,336），无 PENDING。
- 本 UTC 日提交 0 次（提交前），巡查上限 2 次/日未用。

## 本轮发现（12:43 CST 巡查之后新增）
- vkmxoa 变体扫掠继续：0775 nosink-bias / 0776 nor27-deb5 / 0777 r27-full / 0780 divisorfix / 0783 r27full-adaptbs / 0785 r27det1024-divfix / 0786 bias-w06 / **0789 cluster assign on**（2026-12-19 06:13 UTC 运行）。
- csvyyds 755 vk 系列 fork（typography-soft/bias/nosinkhorn/r27full-adaptbs，05:28 UTC）；cosmorin 0.750 lab 洪流续；banany 0-754 重跑。
- 作者榜面：vkmxoa 0.754 rank 239、csvyyds 0.754 rank 259，末次提交均在 2026-12-18（早于本轮运行）——宣称分未经榜面验证，疑为本地验证分命名。

## 逐单元比对（pull 在 frontier_check_20261219_1443/）
- **vkmxoa/ntl-0789-cluster-assign-on**：52 代码单元，kozy 0.754 现任构型的 51 单元全部哈希相同，新增 1 单元 cluster-assign 后处理：word(1-2)+char_wb(3-5) TF-IDF 余弦聚类（阈值 0.12、簇上限 18），对簇大小 14–20 且平均 margin≥1.0 的簇做容量≤1 的一对一指派（linear_sum_assignment），利用同 prompt 由 18 个模型各答一遍的结构；护栏：改动份额 >35% 或任何异常则保留原提交。真实机制差异，宣称 +0.035 远超 0.012 噪声带。
- vkmxoa/ntl-0783-r27full-adaptbs：48/51 相同，r27 全量评分（time_limit 1.15→4.5h）+自适应 batch+divisor 修复——隐藏集运行时风险高，不取。
- csvyyds/ntl-755-vk-nosinkhorn-fork：50/51 相同，仅 sinkhorn 0.30→0.0（即已评估的 vkmxoa 0773 参数微调），不取。

## 动作
- fork789/build：ipynb 零改动（md5 a53a0286… 与原版一致），metadata 仅改 id/title/私有、删 id_no、清 keywords；docker 沿用原版 byod fc720c15，19 datasets（jinghengwu GLM 三件套、sanpier/ntl-classlm-gpt4，无 jamesliebel），preflight 全 OK。
- push kernel ibillxia/ntl-0789-vkmxoa-fork-check v1 COMPLETE 后提交 ref **60098683**（2026-12-19 06:49 UTC，PENDING），当日剩余 4 次；本 UTC 日巡查提交 1/2。
- 已挂分数监听 cron ntl-vkmxoa-60098683-score-watch（30 分钟，PENDING 静默，出分汇报并自停）。

## 预期落点
- 宣称 0.789 未经作者榜面验证（作者仍 0.754），落点不确定性大：机制结构上成立（同 prompt 簇内一对一），但聚类纯度与隐藏集分组结构决定实际增益，可能远低于宣称甚至为负；护栏保证异常时退回 0.754 基线提交。相对队内最好下行不伤最好分，主要成本为 1 次额度。
- 全量榜 leaderboard_20261219_1443.zip：榜首 0.844，≥0.770:63、≥0.757:103、≥0.755:113、≥0.754:342、≥0.752:628。

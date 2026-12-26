# Fork posuto 0770 prequant 报告（2026-12-24）

## 放行与并行说明
- 用户 biubiu 2026-12-24 22:51 点选放行，原文：「fork posuto prequant 版提交」。
- 本发为并行第二发：用户一分钟前（22:50）另行放行 posuto 0772，另一执行方正在 fork 提交 0772；本任务未动 0772 的 build/kernel/提交，未换源。本发提交时 0772 kernel 仍 RUNNING、尚未提交。

## 源本与核对
- 源：`posuto/ntllm-0770-bicl769-prequant`（宣称 0.770；omer769 三 reader 机制、仅 Mistral prequant 路径不同，正文仍写 0.769；作者榜面 0.768、0.770 未证，含内嵌 base64 归档）。
- fresh pull 与巡查拉取（`hidden_files/patrol_20261224_1443/pull_posuto0770/`）ipynb md5 一致：`04a419a00fae86c39df6de0b6af6591e`；metadata 仅 model_sources 排序不同，版本未变。
- 巡查比对结论（沿用）：50/51 代码单元与 omer769 相同，唯一差异 Mistral prequant 路径（chesteryuan 数据集）。

## Build 与 preflight
- build：`~/workspace/kaggle-ntl/fork770prequant/build/`；ipynb 零改动；metadata 只改 id/title/私有、删 id_no、keywords 清空。
- kernel：`ibillxia/ntl-0-770-posuto-prequant-fork-check` v1（私有）；保留作者 docker 镜像 `2757e0c7…`（byod）、T4、internet=false；GLM 挂 jinghengwu 三件套、class-LM 挂 sanpier 原版、Mistral NF4 挂 chesteryuan 数据集；无 jamesliebel。
- preflight：21/21 dataset 全过，kernel_source `estopadilla/ntl-glm-prefix-ab` COMPLETE（`preflight.txt`）。
- 并发：push 前 0772 kernel QUEUED 占 1 槽，本发占第 2 槽，未超 batch GPU 上限 2。

## 提交
- kernel v1 push 后 QUEUED→RUNNING→COMPLETE（约 22 分钟，`poll_submit.log`）。
- 提交：ref **60399957**，2026-12-24 15:14 UTC，message `posuto-0.770-prequant fork 20261224`，状态 **PENDING**（回查 submissions 已确认）。
- 额度：提交后剩 **3/5**（今日 UTC 已用 banany V16 + 本发共 2 次；0772 尚未提交，其提交后将剩 2/5）。

## 预期与风险
- 预期约 0.769–0.770，相对队内最好 0.767（ref 60309937）为 +0.002~+0.003，在 0.012 噪声带内，不保证刷新；作者榜面 0.768、宣称未证。
- 无 supervisor（区别于出分 0.740 的 banany V16 0.769gen，疑 supervisor 截断/降级），Mistral 预量化理论上更快；但多一个 Mistral 24B reader，隐藏集 runtime/超时风险仍在，公开 run COMPLETE 不等于隐藏集必出分。

## 监听与状态
- 分数监听 cron：`ntl-posuto-prequant-60399957-score-watch`（goal name-that-llm-model-attribution 拥有、30 分钟、PENDING 静默、出分向侧边聊天汇报并自停、更新状态文件 team_best 只升不降）。
- 状态文件 `frontier_watch_state.json` 已追加本发 pending/watch_submissions/seen 结果（读-改-写，未覆盖 0772 并发更新）；观察记入 `~/memory/2026-12-24.md`，未改 MEMORY.md。

## 出分结果（2026-12-25）

- ref **60399957** COMPLETE **0.768**，名义刷新队内最好（0.767 → 0.768，+0.001，0.012 噪声带内）。同字节勿重交。

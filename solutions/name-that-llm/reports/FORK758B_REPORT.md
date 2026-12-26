# FORK758B — lightningv08 0.758 Flash Pairs fork（2026-12-22）

## 授权
巡查 2026-12-22 12:43 CST 发现该本作者榜 0.758 已证（rank198，提交时刻 2026-12-21 18:46 UTC 与运行吻合），但内嵌 base64 Flash-pair 归档单元触发执行风险检查而停手。biubiu 2026-12-22 14:36 点选放行：「放行 fork lightningv08 0.758 并提交」。批准仅限本本子 fork+提交。

## 源与比对
- 源：lightningv08/0-758-qwen3-8-27b-kimi-atlas-flash-pairs，fresh pull 与巡查 pull（frontier_check_20261222_1043/pull_lightning758）md5 一致（f00be165…），版本未变。
- 与现任 fork757（maratsaratov 0.757，ref 60209823）逐单元代码哈希比对：47 个代码单元，44 个逐字节相同；3 个不同：
  - cell 22（kimi_plan.py）：`PROBE_WEIGHT 0.10 → 0.07`（唯一参数差异）。
  - cell 43（481KB）：Flash-pair 内嵌归档 payload 不同（长度差 −6 字节）。
  - cell 46（audit）：新增 variant-proof.json 写出（variant='range'），无评分影响。
- 真实机制差异确认，非改名/重抽。wellkilo 同代 0.758 fork（ref 60236279）已出分 0.757 未刷新，本本是同代另一构型（probe 0.07 + flash pairs vs wellkilo kimi 0.08/cross 0.32）。

## Build 与提交
- build：~/workspace/kaggle-ntl/fork758b/build/，ipynb 零改动；metadata 只改 id/title/私有、删 id_no。保留作者已出分环境：byod 镜像 sha256:2757e0c7…ad2b2f、NvidiaTeslaT4、enable_internet=false；GLM 分段 jinghengwu 三件套、class-LM sanpier/ntl-classlm-gpt4 按原版挂载，无 jamesliebel。
- preflight：19 个 dataset_sources 全部存在（preflight.txt ALL_OK）。
- kernel：ibillxia/ntl-0-758-lightning-fork-check v1，2026-12-22 06:37 UTC push，06:47 UTC COMPLETE（fast-commit 预览，与此前 fork 同模式）。
- 提交：ref **60261295**，2026-12-22 06:47:49 UTC，PENDING；当日额度剩 4 次。绝不重交同字节。
- 分数监听 cron：ntl-lightning-60261295-score-watch（goal 拥有、30 分钟、PENDING 静默、出分汇报并自停）。

## 预期口径
作者已证 0.758，相对队内最好 0.757 为 +0.001，远在 0.012 同代码重抽噪声带内——名义小步，落点 0.756–0.759 均属正常抽奖范围，不构成代际跳升证据。

## 出分结果（2026-12-23 核查）

- ref **60261295** COMPLETE **无分**（隐藏集 runtime 超时）。队内最好未刷新；同字节勿重交。

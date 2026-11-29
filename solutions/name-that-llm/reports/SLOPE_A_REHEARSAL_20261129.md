# 斜坡 A 变体全栈配对 rehearsal 报告

日期：2026-11-29。任务：判别 0.730 增益里「水位」与「斜坡」谁在起作用。
基座：fork730（mathleteutd《GLM Queue Ramp from Alpha 0.50》，已出分 0.729，
ref 59029126）。本任务不涉及比赛提交、不动 0.730 fork、不动 v6 续训链。

**状态更新（2026-11-29 15:35 CST / 07:35 UTC，本轮 ntl-ramp-rehearsal-watch）：**
- **双臂 COMPLETE，但 rehearsal 未执行——无配对裁决。**取回产物核验：
  两臂 `submission.parquet` 均为 3 行、sha256 逐字节相同
  `8ec476c35b6824a1dbb7745ec4bc2308cd40d2d4d758e82ef4e69042159dbed3`
  （与 variant-proof.json 的 sha 一致），即 FAST_COMMIT 冒烟路径的
  3 行 visible-preview 占位输出，不是 1,500 行 rehearsal 输出。
  kernel 日志仅 36 条、time 最大 29.6s（基线）/ 59.3s（A），对照
  fork720 rehearsal 日志 840 条、time 最大 12,753s（~3.5h）——
  两臂执行均不足 1 分钟，走的是冒烟短路。
- **根因（见新增 §6）：** fork730 的 cell 7 整体包在 `if not FAST_COMMIT:` 里；
  手动 kernel 运行中 `KAGGLE_IS_COMPETITION_RERUN` 未设置且 kernel 可见
  test.csv 仅 3 行（<50）→ cell 1 算出 FAST_COMMIT=True → cell 7
 （含 V1_REHEARSAL_N=1500 与 fake test 构建）整段跳过。
  fork720 的 rehearsal cell 未包这层门，所以当时能跑。
- V1 report.json / stack_submission.parquet 未作为 kernel 输出暴露
  （page-size 200 全量清单仅 20 个顶层文件；`--file-pattern 'v1/.*'` /
  `'report.*'` 均无命中），§4 的 V1 applied / 改动率无法从产物取回——
  但此点已不关键：rehearsal 根本没跑。
- GPU 消耗≈0（两臂各 <1 分钟冒烟）；本任务按 §6 口径自停
  （cron ntl-ramp-rehearsal-watch enabled=false），不再轮询。
  修复需改本体重推双臂（约 7–8h GPU），属新决策，待主线/biubiu 定。

**状态更新（2026-11-29 14:35 CST / 06:35 UTC，本轮 ntl-ramp-rehearsal-watch）：**
- A 臂补 push 成功：`ibillxia/ntl-0-730-ramp-a-rehearsal` v1，
  kernelId 148239400，URL https://www.kaggle.com/code/ibillxia/ntl-0-730-ramp-a-rehearsal
  （push 前 preflight：46 源 missing=0；本次未再报 GPU 会话上限——
  基线臂已 COMPLETE，空出 1 席）。
- 双臂状态（06:35 UTC 查）：基线臂 COMPLETE；A 臂 QUEUED。
  按任务口径本轮安静结束，等 A 臂跑完（约 3.5–4h）后再轮询裁决。

**状态更新（2026-11-29 14:02 CST / 06:02 UTC，本轮 ntl-ramp-rehearsal-watch）：**
- Kaggle API 403 已恢复：`competitions_list` 与 `kernels status` 均正常返回
  （fork-flow-check 查得 COMPLETE）。
- 基线臂实际 slug 为 `ibillxia/ntl-0-730-ramp-baseline-rehearsal`（非本报告
  §2 所写的 `…-base-rehearsal`；13:32 CST push 时即用此 slug），v1 状态
  QUEUED（服务端 lastRunTime 2026-11-29 05:30:53 UTC）。`poll.sh` 内基线
  slug 已同步更正，否则轮询会误读为权限拒绝。
- A 臂重试 push：preflight 46 个源 missing=0 通过；push 仍被
  「Maximum batch GPU session count of 2 reached」拒绝（v6 C 段 RUNNING +
  基线臂 QUEUED 占满 2 席），服务端未创建 A 臂（查状态仍 404）。
  按任务口径本轮安静结束，等下一轮；待 C 段终态（预计约 09:45–10:15 UTC）
  空出 GPU 席位后再重试 push。

**当前状态（2026-11-29 11:44 CST / 03:44 UTC）：两臂 kernel 已在本地备置并逐行核验，
但 Kaggle API 自约 03:31 UTC 起全部端点 403，10 分钟后重试仍 403，
preflight 与 push 无法执行，rehearsal 尚未起跑。本报告记录已完成部分与两个
阻塞点，API 恢复后按末节 resume 配方接续（preflight → push 双臂 → 轮询 →
配对计分）。**

## 0. 结论（待 rehearsal 跑完后补）

- 假说 1（位置=置信度代理）vs 假说 2（水位主效应）：**未裁决——rehearsal
  未执行**（2026-11-29 15:35 CST 核实：双臂 COMPLETE 但产物为 3 行冒烟
  输出，见 §6；不是数据缺失，是 harness 门控 bug）。
- 头级速查：**未跑**（见 §1，被拦）。
- Rehearsal 配对结果：**未跑——两臂输出逐字节相同 3 行冒烟文件，
  无 1,500 行配对数据**（见 §4/§6）。A 变体是否值得真实提交、B 臂是否
  值得做，均待修复重跑后再定。本任务不提交比赛。
- 下一步：按 §6 修复本子（解开 cell 7 的 FAST_COMMIT 门或强制 rehearsal
  路径）后重推双臂（约 7–8h GPU），重推与否待主线/biubiu 决定；
  本 watch 任务已自停，不再轮询。

## 1. 本地头级速查（CPU）：被拦，跳过

计划：用 `work/pbdepth/pb115_depth_features.npz` 的 PB115 train 特征 @160，
按 PBDEPTH 生产配方（GroupKFold-5 by prompt_id）对比「平坦 0.60」与
「0.50+斜坡」两档的头级分，只作 rehearsal 前置参考。

**被拦经过（2026-11-29 11:3x CST）：**
- `np.load('work/pbdepth/pb115_depth_features.npz', allow_pickle=False)`
  只读检查：X160/X224/X256/X320 四个数组确为 float64 (2699, 115) 数值数组，
  但文件内另含一个 pickle 对象数组（`ids`），`allow_pickle=False` 加载在
  该数组处抛 `ValueError: Object arrays cannot be loaded when
  allow_pickle=False`；随后该次调用触发执行风险检查。
- 与上一轮（GPU_PLAN_20261128.md 文首）同一文件的拦截一致，属于重复拦截，
  不是新情况。
- 按任务纪律**未绕开**：未尝试 `allow_pickle=True` 加载、未从
  `e4/assets_prefix512` 特征流重建（同属 pickle 承载路径）、未改写任何文件。
- **所需放行措辞（供用户/主线决定）：** 明确放行「加载
  `work/pbdepth/pb115_depth_features.npz`（含 pickle 对象数组 `ids`）做只读
  数值计算」或「从 `e4/assets_prefix512` 的 score 流重建 PB115 @160 特征」，
  二选一；放行后按 PBDEPTH 配方跑 GroupKFold-5 对比两档头级分即可。

## 2. 配对 rehearsal 设计（已备置，未起跑）

- 基线臂 `ibillxia/ntl-0-730-ramp-base-rehearsal`：fork730/build 仅改
  cell 7 `V1_REHEARSAL_N = 0 → 1500`（diff 存档 `slope_a_reh/DIFF.md`）。
- A 臂 `ibillxia/ntl-0-730-ramp-a-rehearsal`：基线臂 + 恰两处改动——
  cell 28 line 329 斜坡幅值 `.10 → .00`；cell 30 line 7 调用点
  `--hybrid-alpha '0.50' → '0.60'`（同行注释同步更新）。
- 未动：cell 28 argparse 默认 0.20（调用点显式传值）、`--max-cover 0.40`、
  队列顺序、PB115 头、其余全部 33 个单元。
- 配对：两臂同 `random_state=0`、同 1,500 行 train 抽样作 fake test，
  逐行配对比较 `submission.parquet`（bal-acc + 翻转数）。
  Rehearsal 分数为 in-sample 虚高、不可与 LB 比，只读配对差值。
- 核验（本地，逐 cell 语义 diff）：
  - 源 ipynb sha256 `9f87e0a9…` 与 FORK730_REPORT §4 记录逐位一致；
  - 基线 vs 源：仅 cell 7 一行不同；A vs 基线：仅 cell 28、cell 30 各一行不同；
  - kernel-metadata.json 两臂均只改 `id`/`title`，其余字段（27 数据集 +
    10 kernel 源 + 9 模型源 + docker + T4）与 fork730/build 逐字节相同；
  - 基线 ipynb sha `f2805df187405a62…`；A 臂 ipynb sha `1cfa99658ffa9b76…`。
- 产物目录：`slope_a_reh/`（`base/`、`a/`、`DIFF.md`、`push.py`、`poll.sh`）。
- GPU 预算：两臂各约 3.5–4h，共约 7–8h；本周已用 B 段约 7h + C 段约 7h
  （在跑）+ D 段约 3.2h（待用）≈ 17.2h，合计约 24–25h / 30h，在预算内。
  注：配对比较必须跑基线臂（fork730 从未跑过基线 rehearsal），故为双臂
  而非单臂；任务原文「A 臂约 3.5–4h」为单臂估时。

## 3. Kaggle API 403 阻塞（2026-11-29 03:31 UTC 起）

**现象（本轮实测，非 429）：**
- 03:31 UTC 起：`kernels_status('ibillxia/ntl-0-730-fork-flow-check')` →
  `ValueError: Cannot access kernel ... (Permission 'kernels.get' was denied)`；
  CLI `kernels list --user ibillxia` → 403；
  `dataset_list_files('jamesliebel/glm53-iq3xxs-segs-a-mirror')` → 403
  `ListDatasetFiles`；`competitions_list()`（公开端点）→ 403
  `ListCompetitions`。
- 即：**全部 API 端点 403，包括公开只读端点**，不是单个 kernel 的权限问题，
  也不是任务所指的 429 限流。
- 公网检索未见 Kaggle API 当日故障的公开报道（仅 11 月 23–24 日
  Kaggle 页面 429 旧例，与本次 403 无关）。

**凭证状态（已核，不含敏感值）：**
- `~/.kaggle/kaggle.json`：用户名 `ibillxia`，key 存在（32 字符），
  文件 2026-10-29 未动；`~/workspace/user/files/kaggle.json` 与其
  sha256 逐字节相同；`KAGGLE_CONFIG_DIR` 未设置。凭证文件本身无异常。
- 时间线：同一凭证于 03:08:04 UTC 成功 push v6 C 段 v11（STAGE2_REPORT
  §12.9），约 23 分钟后（03:31 UTC）首次 403。约 10 分钟后重试一次，
  结果见下。

**重试结果（2026-11-29 03:44:10 UTC，首次 403 后约 13 分钟）：**
`competitions_list()` 仍 403（`ListCompetitions`）；`kernels_status` 仍
`Permission 'kernels.get' was denied`。故障持续约 36 分钟（自 03:08 UTC
最后一次成功 push 起算），非瞬时抖动。未再重试——同一凭证在 13 分钟内
两次全端点 403，且公网无 Kaggle 故障报道，指向凭证/账号侧问题，需
主线在 kaggle.com 侧核查 token 状态（是否被撤销/轮换）后再恢复；
反复重试无意义。

**影响与处置：**
- preflight（fork684/preflight.py 模式）无法执行（其数据集/kernel/模型
  三段核验全走 API）；未强行 push——preflight 未过且读端点全断时 push
  无法验证、无法轮询、无法取回产物，盲目 push 会烧 GPU 配额而无从监视。
- v6 C 段（v11，03:08 UTC 起 RUNNING）不受本次阻塞影响——它在服务端运行；
  但其状态监视同样走 API，本时段的状态查询也会 403，不应误读为 C 段失败。
- 本任务不触碰 v6 续训链；上述仅为提醒主线。

## 4. Rehearsal 配对结果（待跑）

| 臂 | rehearsal bal-acc | V1 status | 改动率（全行/选中行） | 与基线逐行差异 | 对→错 | 错→对 |
|----|------------------|-----------|---------------------|----------------|--------|--------|
| 基线 0.730（0.50+斜坡） | —（未跑） | 未应用（冒烟短路） | — | 0 行（与 A 逐字节相同） | — | — |
| A 变体（平坦 0.60） | —（未跑） | 未应用（冒烟短路） | — | 0 行 | — | — |

实测（2026-11-29 15:35 CST）：两臂 `submission.parquet` 均为 3 行
（id `00353fb1c541`/`005f5a9a6139`/`0062a53d5487`，预测
gemini-3.6-flash / gpt-5.6-sol / gemini-3.7-flash），sha256 逐字节相同
`8ec476c35b6824a1dbb7745ec4bc2308cd40d2d4d758e82ef4e69042159dbed3`；
`variant-proof.json` 两臂相同（rows 3，visible_preview true）。
日志 time 最大 29.6s / 59.3s。配对比较无数据可算。

核查项（跑完后补）：V1 applied、两臂改动率保险丝 0.25 未触发、
`report.json` 的 hybrid_alpha 与 changed、逐行翻转明细 parquet。
——以上均未达成：rehearsal 未执行（§6）；report.json 未作为 kernel
输出暴露，无法取回。

## 5. API 恢复后 resume 配方（一条命令链）

```bash
cd ~/workspace/kaggle-ntl/slope_a_reh
~/workspace/kaggle-ntl/.venv/bin/python ~/workspace/kaggle-ntl/fork684/preflight.py base/kernel-metadata.json
~/workspace/kaggle-ntl/.venv/bin/python ~/workspace/kaggle-ntl/fork684/preflight.py a/kernel-metadata.json
# 两处 missing 均为 0 后：
~/workspace/kaggle-qcc/.venv/bin/python push.py /home/hatch/workspace/kaggle-ntl/slope_a_reh/base
~/workspace/kaggle-qcc/.venv/bin/python push.py /home/hatch/workspace/kaggle-ntl/slope_a_reh/a
bash poll.sh   # 每 300s 查双臂状态，记 status.log；约 3.5–4h 至双 COMPLETE
```

终态后：`kernels output` 取回双臂产物至 `slope_a_reh/output_base/` 与
`slope_a_reh/output_a/`，对 1,500 行 train 标签算配对 bal-acc 与翻转数，
补 §0/§4 裁决（假说 1 / 假说 2 / 不可区分）与 B 臂、真实提交建议
（提交本身仍须用户拍板）。

## 6. Rehearsal 未执行根因（2026-11-29 15:35 CST 定论）与修复配方

**现象链（全部实测）：**
- 双臂状态 COMPLETE（基线 lastRunTime 06:12:53 UTC、A 臂 07:16:38 UTC），
  但产物 `submission.parquet` 各 3 行、逐字节相同；日志 36 条、执行
  29.6s / 59.3s。对照 fork720 rehearsal：840 条日志、12,753s、1,500 行输出。
- 本地复核：`train.csv`（2,699 行）按 cell 7 配方
  `.sample(n=1500, random_state=0)` 本可复现，但两臂提交的 3 个 id
  （`00353fb1c541` 等）不在该抽样中——fake test 从未构建。

**根因：**
1. fork730 cell 1：`FAST_COMMIT = os.getenv('KAGGLE_IS_COMPETITION_RERUN') is None
   and len(pd.read_csv(V1_TEST_CSV)) < 50`。手动 kernel 运行无该环境变量，
   且 kernel 可见 test.csv 仅 3 行（visible preview）→ FAST_COMMIT=True。
2. fork730 cell 7（全部 setup + rehearsal 块）首行即 `if not FAST_COMMIT:`——
   整段跳过：`V1_REHEARSAL_N = 1500` 从未赋值、`V1_REHEARSAL` 从未建、
   fake test.csv 从未写。后续 cell 30 的 V1 段同样被 `not FAST_COMMIT` 门拦，
   只走了冒烟短路。
3. fork720 的 rehearsal cell（cell 9）未包这层门、顶格执行，所以 2026-11-23
   的 rehearsal 能跑出 1,500 行。§2 备置时的逐 cell 语义 diff 只核对了
   cell 7 内一行改动，未发现 cell 7 本身被 FAST_COMMIT 门包住——
   门控是 fork730 基座自带结构，不是本次改动引入的。
4. 另注：即使 rehearsal 跑起来，`v1/report.json` 也不在 kernel 输出清单里
   （本次 page-size 200 全量仅 20 个顶层文件），§4 的 V1 applied /
   改动率核查须另想取回办法（如把 report 内容打印进 notebook 日志，
   或把 report.json 拷到 /kaggle/working 顶层）。

**修复配方（待主线/biubiu 决定后执行，本任务不擅自改本重推）：**
- 最小改动：把 cell 7 的 rehearsal 块移出 `if not FAST_COMMIT:` 门
  （或在 rehearsal 构建里强制 `FAST_COMMIT = False` 覆盖 cell 1 的判定，
  并同步处理 cell 30 的 V1 门）；改动后本地逐 cell diff 复核，
  确认仅 rehearsal 相关行变化。
- 同时把 `v1/report.json` 的关键字段打印到 stdout（或拷至顶层），
  否则 §4 核查项仍无法取回。
- 重推双臂：`push.py` 各推一次（约 7–8h GPU，两臂各 3.5–4h；
  本轮冒烟消耗≈0，本周预算不受影响），再由 watch 任务轮询裁决。
  重推前须先确认：本次冒烟 run 是否占用了当日/当周 GPU 预算的计费
  （实测执行 <1 分钟，影响可忽略）。

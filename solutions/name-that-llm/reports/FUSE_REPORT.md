# FUSE 融合版报告（PB320 + 0.728 四 delta）

日期：2026-11-27（提交）；构型依据：`work/LATEST_PUBLIC_20261126_730.md`

## 1. 构型

FUSE = fork724 基座（lightningv08 PB115 + Sibling Odds 谱系，V52 构型）+ 两组已验证增量：

- **PB320**：PB115 似然头提取深度 160→320（train 侧特征集 `ibillxia/ntl-pb115-train-320`，头级 GroupKFold-5 CV +0.0245，5/5 折正；见 `work/PBDEPTH_RESULTS_20261125.md`）。
- **areeb 0.728 四项 delta**（相对 fork724 的全部真实差异，代码级坐实）：gsq_share 0.030→0.035、去掉 legacy 75/25 合并、hybrid-alpha 0.25→0.35、max-cover 0.30→0.40。其中 areeb 受控消融实证活性成分是 hybrid-alpha（仅覆盖 Δ0，覆盖+alpha 得 0.728）。

与 fork724 相比仅 cell 22/31/33 不同；Sibling Odds 块逐字节相同、无冲突。

## 2. 备置核验（2026-11-27 复核）

- 本地 build：`fork728fuse/build/`，ipynb sha256 `a029409be849b5319019f33293ab64bf914000b0693a34f334e4729a38a757e6`，与上一轮备置记录一致。
- kernel-metadata.json：id 由备置时的 `ibillxia/ntl-0-728f-pb320-v52a-check` 改为 **`ibillxia/ntl-0-728-fuse-check`**，title 改为「NTL 0.728 Fuse Check」；is_private=true；无 id_no 字段。
- preflight（fork684/preflight.py）：**46/46、missing 0**。

## 3. Push 与 flow-check

- push：2026-11-27 约 02:48 UTC，kernelId **147737061**，v1，invalid 源全空。
- 状态：02:50 UTC RUNNING → **02:53:13 UTC COMPLETE**。
- 日志核验（`fork728fuse/output/`）：Traceback **0**；final_verification 齐全（3 行冒烟，sha `ef94c766…`，与本谱系历次冒烟哈希一致）；variant-proof variant='A'；submission.parquet 存在。日志为 FAST_COMMIT 冒烟形态，属本谱系预期（同流程的 728 原构型 fork 已正常出分 0.725）。

## 4. 提交记录

- 提交前回查：今日（2026-11-27 UTC 日）此前 0 笔；队内最好 0.725（ref 58955727，areeb 原构型 fork）。
- **ref 58978160，2026-11-27 02:53:38 UTC，状态 PENDING**（回查确认）。
- 描述：`FUSE PB320+0.728 deltas`；kernel `ibillxia/ntl-0-728-fuse-check` v1。
- 今日已交 1 笔，**剩余 4 次**。

## 5. 预期口径与风险

- 预期中枢 **约 0.727–0.729**，诚实区间 **0.721–0.733**（同代码多抽噪声极差 0.012；基线锚点：areeb 原构型我方实测 0.725、作者 0.728）。
- 风险项：
  1. **时长余量薄**：@320 × cover 0.40 投影总时长约 515 min，距 8.8h 截止余约 12 min；选行门有 shrink 兜底，最坏情况覆盖率向 ~0.35 滑落而非整段回退。
  2. **PB320 的 LB 效力未经独立真测**：其唯一一次提交（ref 58925780）得分文件与基座逐字节相同、未真测，头级 +0.0245 既未证实也未证伪；本发是它在 0.728 构型上的首次真实检验。
  3. 名义增益整体在 0.012 噪声带内，单发落点含抽奖成分。

## 6. 出分结果（2026-11-27 18:29 CST / 10:29 UTC 回查）

- **ref 58978160 COMPLETE，官方 publicScore 0.722**（submissions 列表实测）。
- 与队内此前最好 **0.725（ref 58955727）比较：−0.003，未刷新最好分**；亦低于预期中枢 0.727–0.729，落在诚实区间下沿附近（0.721–0.733）。
- 全量榜快照（`work/check_subfuse/name-that-llm-publicleaderboard-2026-11-27T10:30:00.csv`，7,237 队）：**我方 Bill Xia 仍显示 0.725、第 418 名**（榜单取队内最好分，故 FUSE 的 0.722 不改变展示分）；0.722 分数带共 56 队、名次 716–771 位——即 FUSE 单发若为队内最好，将落在约第 716–771 名区间。
- 结论：**FUSE 判负**——PB320 + 0.728 四 delta 叠加未兑现预期增益，PB320 头级 +0.0245 的 LB 效力仍未得到正证据（与 0.725 的差距在 0.012 噪声带内，单发不能定论，但方向为负）；监听任务 ntl-fuse-sub-watch 已自停。

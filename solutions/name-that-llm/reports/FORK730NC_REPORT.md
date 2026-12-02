# FORK730NC 报告：lightningv08 邻居碰撞版零改动 fork + 提交

日期：2026-12-02（UTC）。执行口径：用户 2026-12-02 09:58 CST 点选批准「fork lightning 邻居碰撞版抽一发（新维度首选）」——核验、备置、提交全链授权，仅覆盖这一本。源本归因与机制分析见 `work/LATEST_PUBLIC_20261202.md` §2/§3.1/§3.4。

## 1. 源本与同一性核验

- 源 kernel：`lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote`《0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote》（37 单元；作者队 Vladislav Lavrentev LB 恰 0.730，最后提交 2026-12-01 18:08:26 UTC 与 kernel lastRun 同秒）。
- 本轮重新 pull 的 ipynb sha256 = `79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999`，与前沿复查存档 pull（`work/check20261202/pulls/`）**逐字节一致**——当前公开字节即复查分析过的字节，无漂移。metadata 与存档仅 model_sources 排序差异（无关）。
- 与 fork730 存档源件（mathleteutd 斜坡本）逐单元哈希比对：代码单元 35 vs 34，**共有哈希 23 个**，与复查报告「23/36 同」一致；lightning 独有单元为其自有谱系重写（infer.py / comp_stack.py / prefix_variant_stage.py / family_update.py 等）。
- 两个真实 delta 逐处坐实：
  1. **GPT 邻居碰撞校正**（cell 32 `family_update.py`）：`blind_neighbors` = TF-IDF 词 1–2 gram ×0.65 + char_wb 4–5 gram ×0.35、互为 top-4（`[:, :4]`、双向链接、链接阈 0.08）；`collision(prob, base, gpt_classes={11,12,13,14,15}, links, 0.12, 0.5)`——只作用于 GPT 五类、cut 0.12、冻结投票。**Qwen3.8-27B 门控通道在位**：cell 22（infer.py）产出 `/kaggle/temp/ntl-gpt-approved-q27.npz`，cell 33 以 `read_confirmation(...)` 读入作 family_channels。
  2. **54 维 GLM 兄弟仲裁票**（cell 28 prefix_variant_stage.py）：`conditional_glm_vote(reader, post, auxiliary, labels)`（注释原文「Temper disputed sibling flips while conserving both GLMs' combined probability」），在 `zl_post[sel] = conditional_glm_vote(...)` 处应用于 V1 选中行。
- 底座同族证据：cell 30 调用 `--hybrid-alpha '0.50'`（队列斜坡谱系水位），sibling 相关代码在位。

## 2. 数据集换挂处理（报告 §4 前置项）

- **源本 metadata 的 dataset_sources 已直接指向 jinghengwu 三件套**（`jinghengwu/ntl-flash-iq3xxs-segs`、`jinghengwu/ntl-glm53-iq3xxs-segs-a`、`jinghengwu/ntl-glm53-iq3xxs-segs-b`），无任何 jamesliebel 条目——**无需换挂**。
- 代码侧核验：ipynb 全文 `jamesliebel` 出现 0 次；cell 2 输入检查的 `_SLUGS` 名单为不带 owner 的数据集名（`ntl-glm53-iq3xxs-segs-a/b`、`ntl-flash-iq3xxs-segs` 等），与 jinghengwu 挂载名一致。
- 结论：本 fork 为**真零改动**（ipynb 逐字节未动；metadata 仅改 id/title/is_private、删 id_no）。

## 3. 备置核验

- 私有 kernel **`ibillxia/ntl-0-730-nc-fork-flow-check` v1**（kernelId 148964986）。
- build ipynb sha256 `79bd0c33…` 与源拉取件逐字节一致。
- preflight **46/46、missing 0**（27 数据集 + 10 kernel 源 + 9 模型源）。
- push 后 2026-12-02 **02:03:17 UTC COMPLETE**（无 invalid sources；未遇 batch GPU 会话上限）。
- 日志核验：Traceback **0**、error/exception/failed 计数 0；输入检查行 `inputs checked: 36 absent: [] | models missing: []`——36 项输入全在位（jinghengwu 分段集挂载成功）；全部 writefile 单元执行，**`family_update.py` 已落盘且含完整 blind_neighbors + collision 实现（gpt_classes、cut/weight 0.12/0.5、read_confirmation 均在）**；variant-proof.json = `{"variant": "gpt-confirmed", "visible_preview": true, "rows": 3, "sha256": "8ec476c3…"}`，submission.parquet 存在（3 行 FAST_COMMIT 冒烟形态，与本谱系历次 fork 同；碰撞校正与各重阶段在 FAST_COMMIT 下按本谱系惯例门控、评分重跑时全量执行——flow-check 无报错、无静默跳过迹象、挂载未失败）。

## 4. 提交记录

- 提交前回查：今日（2026-12-02 UTC 日）此前 **0 笔**，队内最好 0.729（ref 59029126）。
- **ref 59232384，2026-12-02 02:03:52 UTC 提交，回查 PENDING；今日已交 1 笔、剩余 4 次。**
- 预期口径（沿用复查报告）：源构型整本 LB 锚点 0.730 = 与队内最好基座同分，碰撞的增益在作者面板为行级净 +6/+3、LB 不可辨——本发属新维度抽奖，现实落点区间约 0.727–0.731，抽中 ≥0.730 即刷新队内最好。出分待监听回报后补记。

## 5. 出分结果（2026-12-02 17:59 CST 监听轮）

- **ref 59232384 COMPLETE，publicScore 0.728**（2026-12-02 02:03:52 UTC 提交；监听轮 17:59 CST 确认终态）。
- **未刷新队内最好**：队内最好仍为 0.729（ref 59029126，mathleteutd 斜坡 fork）。落点 0.728 在预期区间 0.727–0.731 内，居区间下沿。
- 快照核查（`work/check_sub730nc/name-that-llm-publicleaderboard-2026-12-02T09:59:28.csv`，全量 7,740 队）：Bill Xia 队以最好分 0.729 列 **rank 649**；0.729 簇 359 队、名次区间 514–872；0.728 簇 137 队、名次区间 873–1009（本发若单独计分落于该簇）。前 20 线 0.773；榜首 0.820（NguyenThanhNhan，2026-11-29）——榜首区已高于 12-02 前沿复查时的 0.741 叙述，属快照事实，供前沿复查另行归因，本报告不展开。
- 结论：邻居碰撞新维度**无 LB 增益证据**（与 k3rn3l 一致性阻尼斜坡同判），本线抽奖落空；监听任务随本轮自停。

# 生产级成员 Stacking — 阶段一（本地 CPU）报告 + 阶段二状态

日期：2026-12-04。承接 `work/SPARRING_20261203.md` §5（左右互搏试点：分歧仲裁 GO）。本轮由用户 2026-12-04 批准继续。阶段一全程本地 CPU、未调用 Kaggle API、未 push、未提交。脚本 `work/stacking/stage1_run.py`，结果 `work/stacking/results.json`，成员 OOF `work/stacking/oof_members.npz`，融合 OOF `work/stacking/oof_fusions.npz`，冻结 stacker `work/stacking/stacker_frozen.json`。

## 0. 结论先行

**阶段一：GO（且量级远超试点）。** 四个生产级成员的 OOF 之上，嵌套 cross-fit 的 LR stacker 达 BA **0.5075**，相对最强几何融合对照（内层选权的加权几何融合，0.4675）**Δ +0.0401**，bootstrap 95% CI **[+0.0213, +0.0581]**（P(>0)=1.0），24 种子协议 Δ 均值 **+0.0337**（22/24 正）——预注册 GO 门三条件全过且余量大。

**阶段二：停在阶段一，不组装（成员对不齐，触发任务书的停手条款）。** fork730 生产管线不落盘任何成员级概率流，阶段一 stacker 的四个成员在生产管线里没有可对应的同语义输出（逐项见 §4）；把冻结系数套到语义不同的流上不构成可信验证，属硬凑。 credible 的下一步需要先为生产成员生成 train OOF 缓存（正是被 Kaggle 429 长期卡住的离线缓存问题），须另行立项报用户。

**口径红线（与 GO 同等重要）**：+0.0401 是在弱成员集合（最强单成员仅 0.4008）+ train 口径上测得的；生产管线成员强得多、相关性高得多，**生产 LB 预期仍按试点口径打折到 +0.000–0.005**，本报告的 Δ 不可外推为 LB 增益。

## 1. 成员（全部诚实 OOF / train 全留出，2,699 行）

| 成员 | 单分 BA | 来源与口径 | 校验 |
|---|---|---|---|
| pool_text | **0.4008** | ext2 新池 238,750 行（去重 + 与 train 精确文本重叠剔除后仍 238,750，池内无重复、与 train 零重叠，与 R1 台账一致）**仅池训练**：HashingVectorizer char_wb 3–6 / 2^15 bins、子线性 TF-IDF（IDF 只用池文档频率）、SGDClassifier(log_loss, α=1e-5) 3 epochs、20k 分块、种子 0 全局打散。train 任何一行都没进训练 | 落在 R1 装置 0.40 带内（见口径差注） |
| pb115 | **0.2301** | 复用 sparring 左手 OOF（`work/sparring/oof_probs.npz` 的 pL，PB115 @160 生产配方 GroupKFold-5） | 与已发布锚点 0.2301 逐位一致 |
| legacy54 | **0.2031** | `pb115_depth_features.npz` 的 X160 前 54 列（pbdepth 源码确认 X = [X54 | X61] 拼接，前 54 列即原始 54 维），LR C=0.05 + StandardScaler，GroupKFold-5 OOF（pbdepth 交叉校验配方） | 与 E4/pbdepth 锚点 @160 0.2031 逐位一致 |
| emb | **0.1982** | 两候选取高者：proba_base（池训 LR 于冻结 Qwen3-Emb-8B 嵌入，train 全留出）0.1982 **胜出**；train-frame 版（emb_all[:2699] 上 LR C=1.0 balanced cross-fit）0.1707 落选，仅报告交代、不进 stacker | 两候选均与阶段 1 / sparring 已发布值逐位一致 |

口径差注（pool_text vs R1）：R1 的 B 臂 0.4071 是 GroupKFold 装置——每折训练侧 = 池 + 官方 train 的训练折、IDF 逐折重估；本成员是池-only 训练、整表预测 train（train 全留出更严格），估量对象不同。0.4008 vs 0.4071 的 −0.006 在该装置折间噪声（σ≈0.01–0.03）内，量级互证成立。

**GSQ 成员：明确排除。** 其 train 概率本地无缓存（离线缓存回收被 Kaggle ListKernelSessionOutput 429 卡住，见 offline/INTERIM_STATUS.md），不以任何 in-sample 数字替代。

## 2. 融合对照与 stacker（嵌套 cross-fit）

协议（动手前预注册，与试点同构）：stacker = StandardScaler + LR 吃四成员 log 概率拼接（72 维），C ∈ {0.05, 0.1, 0.5} 只在内层折选；外层 GroupKFold-5（by prompt_id）出 stacker 的诚实分数。加权几何融合对照同理嵌套：权重在 0.25 步长单纯形网格（35 点）内只在内层折选。等权几何融合是固定规则、无选择、直接全表计分。

| 方法 | BA（pooled OOF） | 备注 |
|---|---|---|
| 最强单成员 pool_text | 0.4008 | |
| 等权几何融合 | 0.4242 | 固定规则 |
| 加权几何融合（嵌套选权） | 0.4675 | 五个外层折选权高度一致：(pool .50, pb115 .25, legacy 0, emb .25)×4、(.75, .25, 0, 0)×1 |
| **LR stacker（嵌套）** | **0.5075** | 外层折 BA 0.494/0.502/0.504/0.480/0.558；选 C：0.05/0.1/0.05/0.1/0.05 |

判据（vs 最强几何对照 = 加权嵌套版）：
- Δ = **+0.0401**（≥ +0.005 ✓）
- 配对 bootstrap（按行 2,000 次）：均值 +0.0396，95% CI **[+0.0213, +0.0581]**，不跨零 ✓（P(>0) = 1.0）
- 每 prompt 2 条 × 24 种子：Δ 均值 **+0.0337**（sd 0.026，22/24 正）✓
- 附带：vs 等权几何 Δ +0.0834，CI [+0.0650, +0.1020]，24 种子全正。

冻结 stacker（供阶段二注入的导出件）：在全部 2,699 行成员 OOF 上以众数 C=0.05 拟合，scaler 均值/尺度 + LR 系数/截距存 `work/stacking/stacker_frozen.json`（成员序 pool_text, pb115, legacy54, emb）。它只是导出工件、不是评估证据。

## 3. 口径限定（必读）

1. **嵌套评 stacker 仍有轻微乐观偏差**（试点 §4 同款）：成员 OOF 本身已是折外概率，但 stacker 的外层折与成员 OOF 的折分共用同一 GroupKFold-5 划分（pb115/legacy54 两成员），且 pool_text 成员对 train 是池外推而非折外——这是 stacking 评估的标准形态，偏差方向为正、量级未知。对照组（加权几何）用同一嵌套口径，Δ 的相对结论受此影响小于绝对值。
2. **成员强度差**：本地四成员（0.20–0.40）远弱于生产成员（native/GSQ/comp 等在 train 上更强且彼此相关更高）；stacker 的增益来自成员间互补与逐类再标定，生产成员的可仲裁存量比例未知。
3. 与旧自研栈 logit stacking 先例（+0.0044 采用 / +0.0026 判负）相比，本轮 Δ 大一个量级，主因是本成员集合里 pool_text（0.40）与其余三个 GLM/嵌入视角成员（0.20–0.23）的互补结构更强；仍属同一机制家族，不是新信号源。

## 4. 阶段二状态：未组装（成员对不齐，逐项列明）

对 fork730 build（36 单元）做了代码级盘点，结论是生产管线**不暴露成员级概率流**：

- S10 栈在子进程 `run_pipeline.py / comp_stack.py` 内部把各成员 log 概率 blend 成一份融合 logits，只落盘 `final-logits.npz`（实测既有 rehearsal 产物：仅 ids/labels/logits 三键，(1500,18)）；
- V1 阶段（cell 30）把 PB115/legacy 的 GLM 似然增量混进融合 logits 后只落盘 post-GLM 的 `prefix-votes.npz` 与最终 submission；PB115 头与 legacy 头的**独立**测试概率从不单独落盘；
- apex（cell 32）只消费融合后的 base_lp 与 post logits。

逐项映射裁决：

| 阶段一成员 | 生产管线对应物 | 裁决 |
|---|---|---|
| pool_text（池-only SGD hashing，train 全留出） | S10 内的 prefit 池 SVC 成员（nuridudak prefit 包，训练构成与本成员不同、train 口径不明） | 语义不同源，系数不可迁移 |
| pb115（@160 头 OOF） | V1 阶段内部的 PB115 头（同配方，但其测试侧概率不落盘、且只以增量形式混入） | 流不可得 |
| legacy54 | V1 阶段内部 legacy 头（同上） | 流不可得 |
| emb（proba_base，池训嵌入 LR） | native 成员（Qwen3-Emb-8B + 不同训练口径的强成员，已融合在 S10 内） | 不同成员、且流不可得 |

因此：冻结 stacker 的系数是对「这四个特定成员的 log 概率」拟合的，套到生产融合 logits / post logits 上既无定义也无证据；若强行组装，rehearsal 测到的将是一个未经阶段一验证的新对象。按任务书停手条款，**阶段二停在阶段一结论，不 push 任何 kernel**（GPU 预检随之不适用：本轮未消耗 Kaggle GPU）。

**可信的下一步（须用户另行批准）**：先解生产成员 OOF 缓存——要么等离线缓存 429 缓解后回收 684/683 缓存，要么新立一个「生产成员 train OOF 缓存」kernel（成员在 train 上 GroupKFold 逐折出概率并落盘小 .npy，参照 684 缓存 kernel 的教训修正其 --gsq_work 改向问题）；拿到生产成员 OOF 后在本报告同一协议下重训 stacker 并嵌套裁决，GO 才组 rehearsal 变体。预计 GPU 量级与试点 §5 估计同级（成员 OOF 生成 + 一轮配对 rehearsal ≈ 4–8h，须在周配额内另行预检）。

## 5. 产物清单

- 本报告：`work/STACKING_STAGE1_20261204.md`
- 脚本与日志：`work/stacking/stage1_run.py`、`work/stacking/stage1_run.log`（全程约 22 分钟）
- 成员 OOF：`work/stacking/oof_members.npz`（p_pool_text / p_pb115 / p_legacy54 / p_emb + y + groups）
- 融合 OOF：`work/stacking/oof_fusions.npz`（等权 / 加权嵌套 / stacker 嵌套）
- 数值结果：`work/stacking/results.json`；冻结 stacker：`work/stacking/stacker_frozen.json`
- 红线遵守：未提交比赛、未调用 Kaggle API、未用 in-sample 概率作证据、已判负方向（喂招 / 派生量仲裁 / pair-gate / prefix-320 / PB320 / 平坦 alpha）均未重试。

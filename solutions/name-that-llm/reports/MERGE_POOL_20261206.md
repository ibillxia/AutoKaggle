# Name That LLM — 并池（ext2 → ext3）执行 + pool_text CV 验证报告

- 日期：2026-12-06（用户 2026-12-06 18:00 点选批准执行）
- 依据：`work/PUBLIC_DATASETS_AUDIT_20261206.md` 四档裁决与 §5 并池方案，严格按其规格执行。
- 边界遵守：合并池仅本地训练/评测用；未发布公开数据集、未 push kernel、未提交比赛。本机 CPU 争用严重且中途经历两次服务重启（日志改存 workspace 磁盘后完成），不影响结果完整性。
- 产物：合并池 `ext3/ext3_pool.parquet`、台账 `ext3/merge_ledger.csv`；脚本 `work/merge_build.py`、`work/merge_cv.py`、`work/merge_stack.py`；数值 `work/merge_build_summary.json`、`work/merge_cv_results.json`、`work/merge_stack_results.json`、概率 `work/merge_cv_probs.npz`；日志 `work/merge_logs/`。

## 0. 结论先行

**整体增益：不成立。** 同装置下 ext3 的 pool_text 成员 BA **0.3960**，相对 ext2 基线（同装置复跑 **0.4008**，与阶段一锚点逐位一致）**Δ = −0.0048**，配对 bootstrap 95% CI **[−0.0147, +0.0052]**，P(Δ>0)=0.17。落在审计预告的「0 ~ +0.005、噪声带」区间下沿之外一点，点估计为负——并池没有给这个成员带来可测增益。

**3.7 定性修复：未达成（argmax 口径），但概率层面有实质移动。** gemini-3.7-flash recall 仍为 **0.000**（150 条真 3.7 行中 134 条仍被判 3.8，全 train 无一行被判 3.7）；但真 3.7 行上的平均 P(3.7) 从 0.058 升至 **0.109**（近翻倍），P(3.8) 从 0.460 降至 0.423。核查级新行确实把成员往 3.7 方向推了，但线性 hashing 成员跨不过 3.8 的 argmax 优势——与审计「词面标尺对 3.7/3.8 无裁决力」互证：这一对兄弟在该成员类下不可分，补体积解决不了。

**局部真实改善与回落相抵。** glm-5.3 recall **0.200 → 0.400**（翻倍，过门增补方向被验证）；但 glm-5.3-flash 0.267 → 0.160、kimi-k3 0.093 → 0.047、claude-opus-4-8 0.427 → 0.280 的回落把净效应吃掉——本轮并池对该成员是**再分配，不是增益**。

**次级 stacking 证据：方向不一致。** 替换 pool_text 后几何融合 0.4675 → 0.4753（+0.0078），但 LR stacker 0.5075 → 0.5023（−0.0052），stacker 相对几何的 Δ 从 +0.0401 缩到 +0.0271。不支持「同向改善」。

## 1. 并池台账摘要

构建顺序 = 基底 → enaimaan → alt 过门单元 → prvsiyan ext，全程按规范化文本（小写+空白折叠）MD5 去重、keep-first；逐行保留 provenance 列（`source`、`source_dataset`、`src_internal`、`gen_served_model`、`gen_route`、`model_version`、`clean_pair`、`fidelity_flag`、`prompt_ref`）。

| 步 | 来源 | 候选行 | 实际新增 | 说明 |
|---|---|---|---|---|
| 1 | crt open pool **v18**（基底） | 245,586 | **245,586** | 相对 ext2 +6,836（c0nn1e 配对集）；c0nn1e 的 model_version/clean_pair 按文本哈希 join 回 6,836 行，provenance 未丢 |
| 2 | enaimaan GPT 集 | 9,719 | **9,719** | luna 2,341 / sol 2,338（打 `low_ratio_0.598` 标记）/ terra 2,336 / astra 2,704，与 ext3 其余部分零重叠 |
| 3 | alt 池单元增补（过门） | 15,950 | **11,171** | 逐单元门见下表；nlm glm-5.3 的 2,308 候选中有 1,759 行与 mathlete 增补文本重复、去重后计 549 |
| 4 | prvsiyan extended 高保真标签 | 1,394 | **1,025** | glm-5.3 仅 15/253 新增（其余文本已在前序来源中）；gpt-5.5 253、3.1-pro 258、opus-5 253、glm-flash 246 |
| — | **ext3 合计** | — | **267,501** | 落在审计预估 263–270k 区间内 |

alt 单元门（门槛 = 单元 ratio ≥ ext2 同标签 ratio × 0.9 且 n ≥ 300，R1 标尺本轮实测，与审计抽查值逐位一致）：

| 单元 | n | ratio | 门槛 | 结果 |
|---|---|---|---|---|
| mathlete glm-5.3 | 4,555 | 0.664 | 0.646 | ✅ 入 4,555 |
| mathlete glm-5.3-flash | 2,983 | 0.872 | 0.870 | ✅ 入 2,983（余量仅 +0.002，贴线过门） |
| mathlete claude-sonnet-5 | 3,084 | 0.623 | 0.537 | ✅ 入 3,084 |
| nlm glm-5.3 | 2,308 | 0.820 | 0.646 | ✅ 入（去重后 549） |
| nlm glm-5.3-flash | 3,228 | 0.816 | 0.870 | ❌ 排除 3,228 |
| nlm claude-sonnet-5 | 763 | 0.315 | 0.537 | ❌ 排除 763 |

按审计红线执行到位的排除：alt 池全部 3.7 行（≈4,441 格增量）一律未入；mathlete qwen 单元未入；kimi/fable 同档低保真单元未入；隔离批 unverified 3.7（11,001 行）未入。

**官方 train 重叠断言：通过。** 规范化哈希口径下 ext3 与官方 train 的文本交集 = **0**（构建中未发现任何违规行需剔除，终检交集为 0、池内哈希唯一）。

最终逐标签行数（主要变化项）：gemini-3.7-flash 3,541 → **6,959**；glm-5.3 12,450 → **17,569**；glm-5.3-flash 12,745 → **15,974**；claude-sonnet-5 15,594 → **18,678**；gpt-5.6-luna → 21,313、gpt-5.6-terra → 18,127、gpt-5.6-sol → 17,120、gpt-6-astra → 14,623（enaimaan 增补）；qwen3.8-max 4,566、kimi-k3 10,516 不变（无合格公开增量，与审计一致）。全表见 `ext3/merge_ledger.csv` 的 `final_label_counts` 段。

注：6,959 条 3.7 行中 3,418 条带 c0nn1e 逐行 model_version（本轮新增的核查级行）；其余 3,541 条为 ext2 时代已核查行，其 provenance 在 `source_dataset` / `gen_served_model` 列中（crt 路线核查口径）。

## 2. CV 主结果（pool_text，阶段一装置逐字同口径）

装置：HashingVectorizer char_wb 3–6 / 2^15 bins、子线性 TF-IDF（IDF 只用池文档频率）、SGDClassifier(log_loss, α=1e-5) 3 epochs、仅池训练，官方 train 2,699 行全留出整表评测。**先同装置复跑 ext2 基线：BA = 0.4008，与阶段一发布锚点逐位一致，装置无漂移**，ext3 的 Δ 因此可信。

| | BA | 逐折 BA | 错误数 | 家族内混淆率 |
|---|---|---|---|---|
| ext2（复跑） | 0.4008 | 0.380 / 0.378 / 0.398 / 0.422 / 0.426 | 1,617 | 0.5436 |
| ext3 | 0.3960 | 0.383 / 0.387 / 0.402 / 0.404 / 0.404 | 1,630 | 0.5337 |
| **Δ** | **−0.0048** | — | +13 | −0.0099 |

配对 bootstrap（按行 2,000 次，与阶段一同法）：均值 −0.0049，95% CI **[−0.0147, +0.0052]**，P(Δ>0) = 0.1715。附带观察：ext3 逐折 BA 极差（0.021）小于 ext2（0.048），折间更稳，但 pooled 水平更低。

### 逐标签 recall（重点与主要变动）

| 标签 | ext2 | ext3 | Δ | 读法 |
|---|---|---|---|---|
| **gemini-3.7-flash** | **0.0000** | **0.0000** | 0 | **未修复**（概率层面见 §0：P(3.7) 0.058→0.109，argmax 仍全军覆没于 3.8） |
| **glm-5.3** | 0.2000 | **0.4000** | **+0.200** | 过门增补（+5,104 行、ratio 高于池内）方向被验证 |
| glm-5.3-flash | 0.2667 | 0.1600 | −0.107 | 回落：增补以 5.3 为主、flash 仅 mathlete 2,983 入池，兄弟间被 5.3 吸走 |
| **qwen3.8-max** | 0.0667 | 0.0667 | 0 | 无增补、无变化（公开侧无货，与审计一致） |
| **kimi-k3** | 0.0933 | 0.0467 | −0.047 | 无增补且池内相对份额被稀释，recall 减半 |
| claude-opus-4-8 | 0.4267 | 0.2800 | −0.147 | 最大单项回落，无直接增补、属再分配噪声/挤压 |
| claude-fable-5 | 0.1074 | 0.0738 | −0.034 | 回落 |
| gpt-5.6-sol | 0.1800 | 0.2533 | +0.073 | enaimaan sol 行虽低保真标记、仍有正贡献 |
| gpt-5.5 | 0.4933 | 0.5467 | +0.053 | prvsiyan ext + 池结构改善 |
| gemini-3.8-flash | 0.8867 | 0.8533 | −0.033 | 略降（3.7 概率上升的另一面） |

全 18 标签表见 `work/merge_cv_results.json`。

## 3. 次级证据（阶段一 stacking 装置替换 pool_text）

其余三成员（pb115 / legacy54 / emb）复用 `work/stacking/oof_members.npz`，嵌套 GroupKFold-5 协议与阶段一逐字相同。对照臂用同代码重跑、精确复现阶段一锚点（几何 0.4675 / stacker 0.5075），装置可信。

| 臂 | 加权几何融合 | LR stacker | stacker − 几何 |
|---|---|---|---|
| 对照（ext2 pool_text） | 0.4675 | 0.5075 | +0.0401 |
| ext3 pool_text | 0.4753（+0.0078） | 0.5023（−0.0052） | +0.0271 |

几何融合权重选择两臂几乎相同（pool 0.50 / pb115 0.25 / emb 0.25 为主）。读法：ext3 的 pool_text 概率与其它成员做简单几何平均时略好，但作为 stacker 输入时略差——**方向不一致，按次级证据口径不支持「同向改善」**，且两处变动都在该装置的噪声量级内（次级臂未另做 bootstrap）。

## 4. 裁决

1. **增益成立与否：不成立。** 主指标 Δ = −0.0048（CI 跨零、点估计为负）。以 pool_text 这一成员 + 当前装置衡量，ext3 不优于 ext2；审计的事前预期（0 ~ +0.005、噪声带）方向正确、实际落在下沿之外。
2. **3.7 是否修复：否（recall 口径）。** 训练行近翻倍且全为核查/配对验证行后，recall 仍为 0.000；概率质量确实向 3.7 移动（P(3.7) 近翻倍），说明数据本身有效、瓶颈在成员类——线性词面成员分不开 3.7/3.8 这对兄弟（与 R1 标尺、审计标尺的无裁决力三方互证）。要真正修复 3.7，需要能利用配对结构的成员（如同 prompt 3.7-vs-3.8 对比判别），不是继续补同类体积。
3. **glm-5.3 是本轮唯一被验证的正向单元**（recall 翻倍），证明「按单元过保真门增补」的机制本身有效；失败的是总量与挤压——增补集中在少数标签时，其余标签被相对稀释（kimi、opus-4-8、glm-flash）。
4. **ext3 的保留价值在结构不在本轮分数**：provenance 完整、3.7/glm 结构补齐、GPT 独立路由增补都在池内；若后续上更强的池成员（非线性/配对型），ext3 是比 ext2 更好的底盘。但按本轮证据，**不建议仅凭本轮结果把生产/后续实验的默认池从 ext2 换成 ext3 并宣称增益**；换与不换对当前成员无显著差异（偏负）。

## 5. 产物清单

- 合并池：`ext3/ext3_pool.parquet`（267,501 行 × 含 provenance 12 列）
- 台账：`ext3/merge_ledger.csv`（source_summary / source_by_label / gate_units / assertion / final_label_counts 五段）
- 脚本：`work/merge_build.py`、`work/merge_cv.py`、`work/merge_stack.py`
- 数值：`work/merge_build_summary.json`、`work/merge_cv_results.json`、`work/merge_stack_results.json`、`work/merge_cv_probs.npz`
- 日志：`work/merge_logs/`（注：首轮 CV 日志曾因服务重启丢失 /tmp 副本，已改存 workspace 并重跑完成；构建与最终 CV/stacking 日志完整）

# Proxy Eval 集评测面 · 生产 Stacking 裁决（2026-12-05）

批准依据：biubiu 2026-12-05 21:29 CST 点选「走 eval 集评测面裁决生产 stacking（现在就开跑，eval 边攒边用）」。前置背景：阶段一弱成员 stacking GO（Δ+0.0401）；生产成员缓存（`work/MEMBER_STACKING_20261204.md`）证明 prefit 成员对官方 train 全 in-sample、描述性裁决 NO-GO 且不可认证；真 OOF 5 折重拟合约 35h GPU 未被选中，本轮走 eval 评测面。

## 0. 结论先行

- **形式分档：证据不足（预注册三档之③），但方向强负**——四组裁决的 Δ 点估计全部为负（−0.046 ～ −0.057），bootstrap P(Δ>0) 仅 0.048–0.123；主组 CI [−0.1236, +0.0100] 仅以 +0.010 的上界擦过零线，未满足「CI 整体 <0」的硬 NO-GO 条款，故按预注册不硬判 NO-GO。但即便取 CI 最乐观端，Δ 也至多 +0.010–0.028，且四组无一接近 GO 门（Δ≥+0.005 且 CI 下界 >0）。
- **读法**：在第一个对生产成员诚实的评测面上，LR stacker（17–18 个成员 × 12 类 log 概率、每外层折仅约 224 行训练）明显跑输等权几何融合（子集 BA 0.7543 vs stacker 0.6978）。阶段一在弱成员上测得的 +0.0401 机制增益**没有**在这个生产成员 + 诚实评测面的组合上复现；样本量下 stacker 的方差/过拟合代价压倒了权重学习的收益（内层选出的 C 全在 0.02–0.05 的强正则端，仍不够）。
- **复跑触发点（预注册不变）**：eval 累计 600 行中期复跑、1,200 行定案复跑。预期：若点估计仍在 −0.05 附近，600 行时 CI（半宽 ≈±0.045）大概率将整体落到零下、转为可认证 NO-GO；转为 GO 的先验已很低。复跑前不组装 rehearsal、不做任何生产注入。
- 本轮未提交比赛、未发布数据集。

## 1. Eval 集盘点（2026-12-05 21:30 CST 时点）

来源：`r2proxy/all_generations.csv` 中 `split=eval` 且 `ok=True` 的行；留出清单 `r2proxy/split_prompts.json`（eval_prompts 378 个，本轮用到其中 272 个）。落盘：`work/eval_stacking/eval_rows.csv`（本地全量映射，含标签）、`work/eval_stacking/eval_inventory.json`。

- **可用行数 280**（CSV 共 282 行 eval，2 行 ok=False 剔除：空文本，分别属 claude-opus-4-8 与 claude-sonnet-5 各 1 行）；served_ok 280/280，标签由 proxy 返回模型核验、无串版。
- **标签分布（12/18 标签）**：claude-opus-4-6 / opus-5 / gemini-3.1-pro-preview / gemini-3.6-flash / gemini-3.8-flash 各 37；claude-opus-4-8 36；gpt-5.5 / gpt-5.6-luna / sol / terra / gpt-6-astra 各 10（仅试点批，2026-12-05 起 GPT 五标签因 proxy 目录下架在后续批次缺失）；claude-sonnet-5 9（仅试点批，其后因保真异常暂停生成）。批次：试点 118 行 + 2026-12-05 日批 162 行。
- **Prompt 结构**：272 个不同 prompt；264 个 prompt 仅 1 行、8 个 prompt 2 行（panel 式多标签同 prompt 在本 eval 里极少）。
- **与官方 train 重叠**：文本精确重叠 0 行；eval prompt_canon 与官方 train 的 prompt_id 属不同命名空间（train 为 p001–p150 短号），文本层已验 0 重叠。
- **与外部池（ext2，238,750 行）重叠**：eval 文本精确重叠 0 行；但 **272/272 个 eval prompt 全部在池的 prompt panel 内**，池中平均每个 eval prompt 有 14.35 个标签、15.91 篇其他标签的 passage。

### 部分诚实口径（本报告全程适用）

1. 生产管线成员未在 eval 行上训练（eval 文本不在 train、不在池中，0 精确重叠）；但**池训练成员见过相同 prompt 的其他标签行**（平均约 14 个标签/prompt），prompt 级信息泄漏无法排除——本评测面是「部分诚实」。
2. eval 只覆盖 12/18 标签，缺失的恰是最弱的 6 个（fable-5、gemini-3.7-flash、glm-5.3、glm-5.3-flash、kimi-k3、qwen3.8-max），**子集 BA 必然偏乐观，只能作子集指标，不可与全 18 类 LB/离线分直接比**。
3. claude-sonnet-5 保真 ratio 0.122（`work/PROXY_FIDELITY_20261204.md`），低代表性：主裁决含它、另做不含 sonnet-5 的敏感性版，两版并列。
4. GPT 五标签与 sonnet-5 每类仅 9–10 行，单类 recall 步长 0.10–0.11，该 6 类的 BA 贡献噪声大。

## 2. 预注册裁决协议（kernel push 前写定，跑后不改）

镜像 `work/stacking_prod/prod_run.py` 的协议函数（geo_oof / stacker_oof / paired_boot / seed24 / GO 门），仅按下述 eval 适配改动：

- **成员流**：由 eval 成员捕获 kernel（fork730 基座、fake test = 280 行 eval 文本，kernel 侧只喂 id+text，标签只存本地）在成员边界捕获，清单与 member-cache 同口径（LP 组件、blend、GSQ、native folds、s10 final、V1 头 logp、v1_post 前后、apex refined/final、post_glm_stage、final logits）。
- **裁决成员组**（与生产缓存裁决同构）：主组 = 16 个 S10 LP 组件 + gsq；附带组 = 主组 + v1_post。native_mean、pb115/legacy54（选中行）只报单分、不进裁决组（同先例）。
- **子集口径（主口径）**：每个成员的 18 类概率先按行重归一化到 eval 出现的 12 类子集上，再取 log（clip EPS=1e-4，同 prod_run）；对照与 stacker 都在 12 类单纯形内运算，指标 = 12 类 balanced accuracy。敏感性：附带组另跑一版 stacker 特征用全 18 类 log 概率（目标仍 12 类）。
- **对照**：加权几何融合，权重在每个外层训练部内以 400 个 Dirichlet 候选 + 等权 + 单成员候选按训练部 BA 选优（即 prod_run 的 geo_oof(weighted=True)；等权版同时算、对照取两者强者）——选「内层折选」口径并在此声明（阶段一冻结权重对应本地弱成员、无生产对应物，不适用）。
- **实验**：LR stacker 吃成员 log 概率拼接，C ∈ {0.02, 0.05, 0.1, 0.3} 由内层 GroupKFold-5 选；外层 GroupKFold-5 by prompt_canon 嵌套评测（与 prod_run 同构）。
- **统计**：配对 bootstrap 2,000 次（行重采样、逐类 recall 差，即 prod_run 的 paired_boot）；每 prompt 2 条 × 24 种子（prod_run 的 seed24）。**已知退化**：eval 的 prompt 264/272 为单行，seed24 每种子几乎取全 280 行、Δ 近恒定，该协议在本 eval 上无判别力——照跑照报，但统计权重以 bootstrap CI 为准，此点在结论中明示。
- **GO 门（沿用）**：Δ ≥ +0.005 且 bootstrap 95% CI 不跨零（下界 > 0）且 24 种子均值 > 0（正种子 ≥ 13/24）。
- **三档结论（预注册）**：① GO 门全过 → **GO**（只报不组装 rehearsal，组装另等用户决定）；② CI 整体 < 0（上界 < 0）→ **NO-GO**；③ 其余（CI 跨零）→ **证据不足**，不硬判，待 eval 攒量后复跑。
- **功效声明**：n=280、12 类。参照阶段一 n=2,699 时配对 CI 半宽 ≈0.018，按 √(2699/280)≈3.1 缩放，本轮 CI 半宽预期 ≈±0.05 量级，即**可分辨的最小 Δ 约 0.05**；Δ 落在 ±0.05 内且 CI 跨零属不可分辨区，按三档③处理。**实测回填：主组 CI [−0.1236, +0.0100]，半宽 ≈±0.067（比缩放预期更宽），本轮最小可分辨 Δ ≈0.067。**
- **复跑触发点（预注册）**：eval 累计到 600 行（CI 半宽预期 ≈±0.038）做中期复跑、1,200 行（≈±0.027）做定案复跑；复跑只需重跑捕获 kernel（fake test 换新 eval 全量）+ 本地裁决脚本，协议不变。每日 cron `ntl-proxy-daily-gen` 仍在攒量，触发点以 `r2proxy/all_generations.csv` 的 eval ok 行数计。

## 3. 捕获 kernel

- slug：`ibillxia/ntl-eval-member-cache`（私有，kernelId 149799820），**v1 COMPLETE**。基座 = fork730 源 ipynb；与 `ntl-0-730-member-cache` v2 同一套捕获 patch（逐 patch 锚点断言通过、metadata 数据源与 member-cache build 逐项相同，27 个数据集源含 jinghengwu 三件套、无 jamesliebel 数据集源；preflight 46 源 missing 0）。
- 与 member-cache 的唯一差异：fake test = 280 行 eval 文本（id+text 以 gzip+base64 内嵌于 notebook 的 blob cell，标签只存本地 `work/eval_stacking/eval_rows.csv`）；cell 1 强制 FAST_COMMIT=False（v1 空跑教训）；manifest 断言改为 280 行 / ids == eval ids。
- 时间线（UTC）：2026-12-05 13:31 push → QUEUED 约 7h54m → 21:25 RUNNING → **22:49 COMPLETE**，实际运行约 **1h24m**（280 行 vs train 版 2,699 行的 7h12m，符合预期）。日志 Traceback 0；`EVAL FAKE TEST READY 280`、全部 MEMBER CACHE 保存标记、MANIFEST DONE 齐全。
- 捕获清单（`work/eval_cache/`，与 member-cache 同 10 文件）：lp_members（16 个 LP 组件概率 + active 标记）、blend_prob、gsq_prob、native_folds（5×280×18）、s10_final_prob、s10_final_logits、post_glm_stage、v1_heads（pb115/legacy54 logp，选中行 112/280 = 覆盖率 0.40，member_mode=pb115_lr_lgb_direct3）、v1_post（ramp 前后）、apex_probs（refined/final）+ manifest.json。
- 校验：全部文件 ids 与 eval 行序逐一对齐；全部真概率流 rowsum ∈ [0.99999982, 1.00000024]（log 空间数组 pb115_logp/legacy54_logp/ll_m3/logits 按构造为负值，不在此列）；submission 280 行。

## 4. 裁决结果

本地脚本 `work/eval_stacking/eval_run.py`（镜像 prod_run 协议），产物 `work/eval_stacking/results.json`、`oof_eval_main.npz`、`oof_eval_supp.npz`。

### 4.1 成员单分（12 类子集 BA，诚实口径——成员未在 eval 行上训练）

生产参考点：**s10_final 0.7703**、v1_post 0.7633、apex_refined 0.7597、**apex_final（生产最终输出）0.7385**、native_mean 0.7362、s10_blend 0.7528、gsq 0.6312。单成员较强者：n14b_clean 0.7202、q8v5 0.7173、q14v5 0.7071、ll8v5 0.6560、svc4 0.5667；tfidf 0.4580（对照其在 train 帧的 in-sample 1.0000，eval 面上回到真实水平——本评测面的诚实性自检成立）；各 *_twin / *_gauss 变体仅 0.16–0.21（其在生产 blend 中权重小）。V1 头在 112 选中行上的子集 BA：pb115 0.1371、legacy54 0.2104（仅选中行口径、只报不入组，同先例）。

### 4.2 裁决表（对照 = 等权/加权几何融合取强者，四组均为等权胜出 0.7543）

| 组 | 对照 BA | stacker BA | Δ | bootstrap 95% CI | P(Δ>0) | 24 种子 | 分档 |
|---|---|---|---|---|---|---|---|
| 主组 16LP+gsq（子集特征） | 0.7543 | 0.6978 | **−0.0565** | [−0.1236, +0.0100] | 0.048 | −0.0565（0/24 正） | 证据不足（强负） |
| 附带组 +v1_post（子集特征） | 0.7543 | 0.7001 | **−0.0542** | [−0.1235, +0.0151] | 0.056 | −0.0542（0/24 正） | 证据不足（强负） |
| 附带组 +v1_post（全 18 类特征） | 0.7543 | 0.7049 | **−0.0494** | [−0.1309, +0.0241] | 0.105 | −0.0494（0/24 正） | 证据不足（强负） |
| 主组 不含 sonnet-5（11 类，271 行） | 0.7875 | 0.7414 | **−0.0461** | [−0.1228, +0.0278] | 0.123 | −0.0461（0/24 正） | 证据不足（强负） |

- sonnet-5 敏感性：含/不含两版结论一致（Δ 均负、CI 均跨零），sonnet 的低代表性不驱动结论。
- 全 18 类特征敏感性：Δ 略收窄（−0.0494）但仍为负，特征口径不驱动结论。
- 24 种子协议退化如预注册所述实测确认：四组种子间标准差均为 0.0000（单行 prompt 占 264/272，每种子取到几乎全部行），该协议在本 eval 上无判别力，统计权重以 bootstrap CI 为准。
- stacker 内层选出的 C：主组 [0.05, 0.05, 0.02, 0.02, 0.02]、附带组 [0.02, 0.02, 0.05, 0.02, 0.05]——全在强正则端，仍不足以在约 224 行训练折上驾驭 204–216 维特征。

### 4.3 结论分档

**证据不足（预注册三档之③），方向强负。** 四组 CI 均跨零（上界 +0.010 ～ +0.028），未触发硬 NO-GO；但点估计一致 ≈ −0.05、P(Δ>0) ≤ 0.123，GO 的可能性已被压到很低。按预注册：**复跑触发点 = eval 累计 600 行（中期）/ 1,200 行（定案）**，触发以 `r2proxy/all_generations.csv` 的 eval ok 行数计（当前 280）；复跑 = 换新 eval 全量重跑捕获 kernel + 本地裁决脚本，协议不变。若 600 行时点估计仍 ≈ −0.05，CI 半宽 ≈±0.045 将使结论转为可认证 NO-GO；若届时仍跨零，则等 1,200 行定案。**复跑前不组装 rehearsal。**

## 5. GPU 消耗与纪律

- Push 前预检：自有 batch GPU 会话 RUNNING/QUEUED 均为 0（近期 kernel 逐个查为 COMPLETE）；本周（2026-12-05 00:00 UTC 重置）NTL 线 GPU 用量此前为 0。
- 实耗：本 kernel 运行约 **1h24m GPU**（排队 7h54m 不计）；本周 NTL 累计 ≈1.4h / 30h。
- 纪律：只拉 member_cache 小文件（共约 0.6MB）回本地，未拉整包；无 429；未提交比赛、未发布数据集；kernel 仅 v1 一版、未重推。

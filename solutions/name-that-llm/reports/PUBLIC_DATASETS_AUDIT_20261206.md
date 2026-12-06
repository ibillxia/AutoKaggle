# Name That LLM — 公开方案数据集融合利用审计

- 日期：2026-12-06
- 口径：只审计与裁决——未执行并池、未 push kernel、未提交、未发布数据集。下载仅限审计必需的小文件与三个候选池 parquet（落盘 `audit_dl/`，共约 253MB）。
- 重叠口径：文本规范化（小写 + 空白折叠）后 MD5 精确匹配，对 ext2（crt open pool 本地版，2026-11-26 下载，238,750 行 / 182,082 个 prompt×标签格 / 17,671 prompt）逐行实测，不靠猜。
- 保真口径：R1 本地标尺原样复用（仅用官方 train 2,699 条训 TF-IDF word 1–2 + LR；ratio = 候选行识别率 / 官方 train 分组 OOF 逐类 recall），对照基线为 ext2 同标签 ratio（`work/r1_pool_ruler.parquet` 实测）。脚本 `work/audit_inventory.py`、`work/audit_fidelity.py`、`work/audit_fidelity2.py`；原始结果 `work/audit_inventory.json`、`work/audit_fidelity2.json`。

## 结论先行

1. **公开数据的「新水」基本只剩两处**：crt 池自身 2026-11-30 的 v18 更新（+6,836 行，全部来自 c0nn1e 的 gemini 3.7/3.8 配对集），和从未被 crt 收编的 enaimaan GPT 生成集（9,719 行、与 ext2 零重叠）。其余公开集要么已被 crt 收编、要么是同一批上游源头的换壳合并池。
2. **替代合并池（mathleteutd pool v2 / dhruv nlm v5 / ahmedberatozer v4 / fleongg quality）合计有 44,635 条 ext2 没有的文本**，但主体是 crt 在 v14+ 路线核查清洗中剔掉的行（上游共剔 89,200 行）加少量未收编源；保真抽查显示其薄弱标签单元大多 ≤ ext2 同标签水平，只可按（来源×标签）单元过门后带标记增补，不可整池并入。
3. **gemini-3.7-flash 的处境实质改善**：v18 后池内 3.7 行 3,541 → 6,959，其中新增 3,418 行是 c0nn1e 逐行带 model_version 记录、同 prompt 与 3.8 配对的生成——这是目前唯一有来源证据的 3.7 增补。注意：词面标尺对 3.7/3.8 污染**无裁决力**（隔离的 11,001 行 unverified 在标尺上 ratio 0.992，与核查行 0.977 不可区分），3.7 的裁决只能靠 provenance，不能靠文本标尺放行隔离批。
4. 推荐并池方案（见 §5）：基底换 v18 + enaimaan + alt-pool 单元级增补，预计池规模 245,586 → 约 263–270k 行；对 pool_text 的预期作用是 3.7 召回的定性修复与 glm-5.3 的对冲，CV 增益量级 0 ~ +0.005、大概率仍在噪声带内——不构成 LB 增益承诺。

## 一、公开数据集清单（与本赛相关，2026-12-06 实查）

### 1.1 生成文本集 / 合并池

| 数据集 | 行数 | 标签覆盖 | prompt 来源 | 生成协议线索 | 许可 | 最近更新 | 与 ext2 关系（实测） |
|---|---|---|---|---|---|---|---|
| crtproduction/name-that-llm-open-pool（本地 ext2 = 11-26 版） | 238,750 | 18/18 | 社区 panel 17,671 个 prompt | 70 个公开生成集汇编 + 路线核查清洗（已剔 89,200 行） | 混杂（多 CC BY 4.0，含 BY-SA/CC0，见 sources.csv） | 2026-11-30 出新版 | 基准本身 |
| 同上 **v18 新版**（2026-11-30） | **245,586** | 18/18 | 同上 | 仅新增一个源：c0nn1e 配对集 | 同上 | 2026-11-30 | **ext2 的上游更新**：+6,836 文本、+4,164 格（3.7 +2,764 格 / 3.8 +1,400 格） |
| c0nn1e/ntl-gemini-37-38-flash-matched-pairs | 8,748（3.7: 4,377 / 3.8: 4,371） | 2/18（仅 Gemini Flash 兄弟对） | 自有 prompt（与 panel prompt 文本部分同源，id 体系不同） | 同 prompt 双模型配对生成，逐行 model_version、clean_pair 标记，2026-11-28/29 生成 | CC BY 4.0 | 2026-11-29 | 独立新源；其中 clean_pair 的 6,836 行已被 crt v18 收编，余 1,912 行（非 clean 对）未收编 |
| enaimaan/ntl-openai-generated-responses | 9,719 | 4/18（仅 GPT：luna 2,341 / sol 2,338 / terra 2,336 / astra 2,704） | 自有 prompt（prompt_sources 列） | OpenAI 直连生成，带 cv_group/prompt_hash | CC BY 4.0（包内 LICENSE） | 2026-10-29 | **独立新源，与 ext2 零重叠**；crt 从未收编（mathleteutd 池收了 9,281 行） |
| mathleteutd/ntl-public-pool-v2 | 233,934 | 18/18 | 社区 panel 为主 | 合并池：nlm 104,147 + crt open 74,541 + kilupy 17,279 + morginalium 12,783 + enaimaan 9,281 + illiadolenko 7,298 + 其余小源，带过滤 drops 记录 | CC BY-SA 4.0 | 2026-11-07 | 同源换壳合并：203,668 行（87%）在 ext2 内；**30,266 行不在 ext2**（见 §2） |
| dhruvtibarewal/nlm-matched-clean（nlm_pool_v5） | 119,899 | 18/18 | 社区 panel 为主 | 合并池（drjcfmd/arxitekton/willrice/trnhip/maniceet 等 40+ 源） | 数据集页未标注（包内无 LICENSE 文件） | 2026-10-23 | 同源换壳合并：97,315 行在 ext2 内；**22,584 行不在 ext2** |
| dhruvtibarewal/nlm-matched-clean（matched_clean / pool_v2） | 24,443 / 37,252 | 18/18 | 同上 | v5 的 prompt-matched 子集 / 早期版 | 同上 | 2026-10-23 | nlm v5 的子集，无独立增量 |
| ahmedberatozer/ntl-pool-v4 | 71,925 | 18/18 | 社区 panel | 早期合并池（arxitekton/willrice/maniceet/seyit 等短名源） | 未标注 | 2026-10-21 | 同源换壳合并：58,657 行在 ext2 内；13,268 行不在 ext2（更旧、被 mathlete/nlm 覆盖） |
| fleongg/ntl-quality-selected-public-svc-pool | 40,129 | 18/18 | 社区 panel | 用 SVC 质量分从公开源里**选**出的子集（source_catalog 列 30+ 源，全在 crt 源宇宙内） | 逐源标注 | —（本地快照） | 派生选择集：30,099 行在 ext2 内；10,030 行「新」实为 crt 已剔除行中过其 SVC 筛的部分 |
| prvsiyan/ntl-public-in-style-pool-v1 | 38,642 | 18/18 | 社区 panel | 15 个公开集（全是 crt 的源）合并 + 排版/长度过滤 | CC BY-SA 4.0 | 2026-10-26 | 派生子集：33,350 行在 ext2 内；5,292 行「新」= crt 已剔除行的排版过滤残部 |
| prvsiyan/prvsiyans-extended-name-that-llm-dataset | 5,070（passages_clean） | 18/18（每标签 ≈253–296） | prvsiyan 自有 prompt（≈282 个 × 18 模型 matched panel） | Kaggle Benchmarks proxy 生成，逐行 settings/route 记录 | CC BY-SA 4.0 | 2026-11-11 | 半独立：仅 679 行在 ext2（crt 只收了 266 行 fable）；**4,391 行未收编**，但体量小、保真分化（见 §3） |
| olegzholobov/name-that-llm-response-corpus | 135,171 unique responses（short 视图 24,025 格） | 18/18 | 外部 benchmark 原 prompt（EQ-Bench / APIFlow / VLADBench / HF 语料等） | 非生成协议——从公开评测语料汇编的 transcript，标签证据等级不一，含 Luna 隔离区 74,790 格 | Other（逐源混合，部分未知） | 2026-10-15 | 与 ext2 零重叠，但**协议不符**（见 §3），非池数据 |
| crt 旧快照（本地 ext/，v13 期） | 198,507 | 18/18 | 同 crt | — | 同 crt | — | ext2 的旧版；18,497 行不在 ext2 = 后续版本被上游剔除的行（3.7 unverified 10,610 为主） |
| ext2 旁置 gemini37_unverified.parquet | 11,001 | 1/18（仅 3.7） | 社区 panel | 路线未核查被上游隔离的 3.7 行 | 随 crt | 随 crt | ext2 内部隔离件，非主池 |

### 1.2 已被 crt 收编的原始生成集（本地 ext/ 均有，无独立增量）

| 数据集 | 本地行数 | crt 收编行数 | 未收编残量 | 备注 |
|---|---|---|---|---|
| willrice/name-that-llm-openrouter-harvest | 10,772 | 12,083（源版比本地快照大） | 本地版 885 行不在 ext2，其中 772 行是 3.7（被上游按未核查剔除） | OpenRouter，13 标签 |
| seyitkaangunes/ntl-extra-api-passages | 4,998（仅 Claude 5 标签） | 2,314 | 112 | Anthropic API 直连，fable 998 行是 fable 少有的直连源 |
| lucasboesen/ntl-free-proxy-generations | 7,714 | 3,674 | 1,098（Gemini 三标签为主，源集 v4 比 crt 收编时新） | Kaggle proxy，8 标签 |
| dophuchung/ntl-proxy-generations | 1,029 | 963 | 66 | Kaggle proxy，7 标签 |
| haileycheng/name-that-llm-same-prompt-passages | 1,002 | 899 | 103 | 免费额度同 prompt 生成，12 标签 |
| zbigniewkirchner/ntl-extra-gpt-passages | 2,003 | 1,949 | 54 | GPT + Gemini，7 标签 |
| prvsiyan/ntl-own-prompt-generations-v1 | 720 | 703 | 17 | 自有 prompt × 12 标签 |
| abdullah1afify/ntl-generations | ≈12k（ntl_generations.csv 等 3 文件） | 14,314（源版更大） | — | Claude plain + fal paid 等多路 |
| darragh1walsh/ntl-kaggle-ai-gen-run-1 | —（未下载） | 7,589 | — | CC0 |
| mathleteutd/ntl-12-model-proxy-passages | 2,103 级 | 2,063 | ≈40 | Kaggle proxy 12 标签 |
| zeminglii/ntl-own-exact-route-generations | —（未下载） | 2,000 | — | 17 标签 |
| dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks | 2,103 | 1,942 | 161 行 / 158 格（源集 11-30 更新后新增） | 与我方 r2proxy 同机制（Benchmarks proxy 补 panel 缺格） |
| 其余 ≈55 个小源（kilupy、arxitekton、drjcfmd、trnhip、elliotthankinson 等） | — | 合计 ≈150k | — | 全量清单见 ext2 的 sources.csv（70 源） |

### 1.3 非文本池资产（特征 / 权重 / 诊断，不进并池讨论）

| 资产 | 内容 | 状态 |
|---|---|---|
| lumibee/ntl-prefixb-full-115 | PB115 特征集（GLM 似然 115 维特征） | 已在生产管线使用 |
| jamesliebel/glm53-*-segs-mirror ×3 | GLM-5.3/Flash IQ3_XXS 分段权重 | **已撤下**：2026-11-30 后仅剩 232 字节空壳（与 MEMORY 既有记录一致） |
| jinghengwu/ntl-glm53-iq3xxs-segs-a/b、ntl-flash-iq3xxs-segs | 同上权重的现行托管 | 权重资产、非生成数据；fork 挂载已切换至此 |
| kirilltym/ntl-spectral-style-heads-paired-4404 | 谱风格头（特征/模型资产） | 非文本 |
| sefacicek46/name-that-llm-18-model-forensic-xray-engine（2026-12-02） | 官方 train 的 forensic 特征 + 18×18 混淆矩阵 + 消融表 | 诊断资产，可参考 |
| pablodiegoo/name-that-llm-stylometric-family-audit-priors（2026-11-28） | 官方 train 文体特征 + canonical GroupKFold 5 折划分 | 诊断/校验资产，其折划分可作本地评测口径参照 |
| mercurydust/ntllm-chatgpt-a-b | ChatGPT A/B 标注工程（annotation inputs） | 非 passage 池，不用 |
| kozykappa / k3rn3l | **无任何公开数据集**（实查） | — |

## 二、与 ext2 的关系判定（文本哈希实测汇总）

| 候选 | 行数 | 在 ext2 内 | ext2 外 | 关系判定 |
|---|---|---|---|---|
| crt v18 | 245,586 | 238,750 | **6,836** | 上游更新（增量 = c0nn1e clean 对） |
| mathleteutd pool v2 | 233,934 | 203,668 | **30,266** | 同源合并 + 未收编源 + crt 已剔除行 |
| nlm_pool_v5 | 119,899 | 97,315 | **22,584** | 同上 |
| ahmedberatozer pool v4 | 71,925 | 58,657 | 13,268 | 同上（更旧） |
| fleongg quality pool | 40,129 | 30,099 | 10,030 | 派生选择（新行 = crt 已剔除行过 SVC 筛） |
| prvsiyan in-style v1 | 38,642 | 33,350 | 5,292 | 派生子集（新行 = crt 已剔除行过排版筛） |
| prvsiyan extended | 5,070 | 679 | **4,391** | 半独立 matched panel（crt 只收 266 行） |
| enaimaan | 9,719 | 0 | **9,719** | **独立新源** |
| c0nn1e | 8,748 | 0（对 ext2） | 8,748 | **独立新源**；对 v18 则 6,836 已收编、余 1,912 |
| oleg corpus（short） | 24,025 格 | 0 | 24,025 | 独立但协议不符 |
| crt 旧快照 | 198,507 | 180,010 | 18,497 | 旧版残差 = 上游已剔除行 |
| gemini37_unverified | 11,001 | 0 | 11,001 | 上游隔离件 |
| alt 四池并集（mathlete ∪ nlm ∪ ahmed ∪ fleongg） | — | — | **44,635 unique** | 其中 mathlete ∪ nlm 的薄弱标签增量：glm-5.3 5,104 / 3.7 4,441 / glm-flash 3,459 / kimi 948 / qwen 609 / fable 592 |

注：alt 池的「ext2 外」行与 crt 的 89,200 剔除行高度同源——crt 的剔除理由（served_model 不符、3.7 路线未核查、风格离群）正是这批行的主要成因，故其增量必须按单元过保真门，不可整批回收。

## 三、保真抽查（R1 标尺，ratio；括号内为 ext2 同标签基线）

### 3.1 gemini-3.7 / 3.8 专项

| 单元 | n | ratio | 基线 | 读法 |
|---|---|---|---|---|
| ext2 已核查 3.7（主池内） | 3,541 | 0.977 | — | 标尺下与真 3.7 几乎不可分 |
| **隔离批 unverified 3.7** | 11,001 | **0.992** | 0.977 | **标尺分不开**——污染嫌疑来自路线证据与 pool_text 成员行为（borrow 审计 135/0 不对称），词面标尺无裁决力；隔离批既不能凭标尺放行、也不能凭标尺定罪 |
| c0nn1e 3.7 clean_pair | 3,418 | 0.919 | 0.977 | 与核查行同档；价值在 provenance（逐行 model_version + 与 3.8 同 prompt 配对），已被 v18 收编 |
| c0nn1e 3.7 非 clean | 959 | 1.126 | 0.977 | 标尺不差（n 小、CI 宽）；未被 crt 收编的原因是配对不完整而非文本异常 |
| c0nn1e 3.8 clean | 3,418 | 0.683 | 0.690 | 与池内 3.8 同档 |
| c0nn1e 3.8 非 clean | 953 | 0.531 | 0.690 | 略低 |
| mathlete-new 3.7 | 2,646 | 0.905 | 0.977 | 标尺同档，但来源是未核查代际行，与隔离批同风险类 |
| nlm_v5-new 3.7 | 3,589 | 0.874 | 0.977 | 同上 |
| in-style-new 3.7 | 1,300 | 0.810 | 0.977 | 同上（排版筛后） |

裁决要点：3.7 的增补只认 provenance 证据链（c0nn1e 式逐行版本记录 / 上游路线核查）。alt 池与隔离批的 3.7 行（合计约 15k）一律只进诊断轨，不进 pool_text 训练轨——这与 R1「坏单元要补保真体积不是删」的结论不冲突：补的是**可验证的**保真体积。

### 3.2 薄弱标签增量单元

| 单元 | n | ratio | ext2 基线 | 判定 |
|---|---|---|---|---|
| nlm_v5-new glm-5.3 | 2,308 | **0.820** | 0.717 | 过门（高于池内同标签） |
| mathlete-new glm-5.3 | 4,555 | 0.664 | 0.717 | 接近、略低；带标记可用（与 nlm 单元部分重叠，合并去重后 glm-5.3 候选共 5,104） |
| mathlete-new glm-5.3-flash | 2,983 | 0.872 | 0.966 | 略低，带标记可用 |
| nlm_v5-new glm-5.3-flash | 3,228 | 0.816 | 0.966 | 略低，带标记可用 |
| mathlete-new sonnet-5 | 3,084 | 0.623 | 0.597 | 过门 |
| mathlete-new qwen3.8-max | 267 | **0.194** | 0.528 | **明确排除**（且 n 小） |
| mathlete-new kimi-k3 | 176 | 0.310 | 0.387 | 不优、n 小，不可裁亦不补 |
| mathlete-new fable-5 | 183 | 0.814 | 0.620 | 点估计高但 n=183、CI 宽，不可单独裁 |
| nlm_v5-new kimi-k3 | 772 | 0.367 | 0.387 | 与池内同档（同为低保真），补之无益 |
| nlm_v5-new fable-5 | 428 | 0.580 | 0.620 | 同档偏低，不补 |
| nlm_v5-new qwen3.8-max | 346 | 0.500 | 0.528 | 同档，不补 |
| enaimaan luna / terra / astra / sol | 2,341 / 2,336 / 2,704 / 2,338 | 1.068 / 0.728 / 0.843 / 0.598 | 1.054 / 0.670 / 0.884 / 0.790 | luna/terra/astra 过门；sol 偏低（0.598 < 0.790），带标记或降权 |
| prvsiyan extended-new（逐标签 n≈253） | 4,391 | glm-5.3 1.323、gpt-5.5 1.383、opus-5 1.169、3.1-pro 0.989、glm-flash 0.922、astra 0.915 为高；sonnet 0.257、opus-4-6 0.376、opus-4-8 0.395、fable 0.523、kimi 0.337 为低 | — | 分化严重且 n 小（CI 约 ±0.15–0.2）：高档标签行可标记用，Claude 非 opus-5 行不用；整体更宜作 matched-panel 诊断集 |
| oleg short 采样（每标签 ≤800） | ≈12k | 绝大多数标签 0.06–0.43（fable 0.062、glm-5.3 0.096、qwen 0.087、sonnet 0.125）；仅 opus-5 1.354、astra 0.735 例外 | 各标签 0.49–1.05 | **协议不符实锤**：benchmark transcript 与比赛单段文本风格距离过大，无并池价值 |

## 四、四档裁决汇总

**A. 可直接并池**
1. crt open pool **v18 升级**（基底替换）：+6,836 行 / +4,164 格；3.7 3,541→6,959、3.8 23,601→27,019。
2. **enaimaan** GPT 集：+9,719 行（luna/sol/terra/astra）；其中 sol 行带低保真标记（ratio 0.598），其余三标签直接并。

**B. 需标记后用（带 source 标记、按单元过门、可降权）**
3. alt 池（mathlete ∪ nlm_v5 为主）ext2 外增量中的过门单元：门槛 = 单元 ratio ≥ ext2 同标签 ratio × 0.9 且 n ≥ 300。已实测过门/近门单元：glm-5.3（nlm 2,308 @0.820 + mathlete 独有部分）、glm-5.3-flash（两池共 ≈3,459 候选）、sonnet-5（3,084 @0.623）。预计过门量约 8–15k 行（按已测单元外推的量级估计，非逐单元全测）。**明确排除**：mathlete qwen 单元（0.194）、一切 alt 池 3.7 行（provenance 不足，见 §3.1）、kimi/fable/qwen 的同档低保真单元（补之无益）。
4. prvsiyan extended 的高保真标签行（glm-5.3 / gpt-5.5 / gemini-3.1-pro / opus-5 / glm-flash，约 1,260 行）：可标记并入；其余行留诊断轨。

**C. 仅作 eval / 诊断用**
5. c0nn1e 非 clean 对 1,912 行：3.7/3.8 配对判别诊断。
6. gemini37_unverified 11,001 行：污染对照组（与 c0nn1e 真 3.7 行做对照判别实验），不进训练。
7. prvsiyan extended 全量：matched panel（≈282 prompt × 18 模型）评测/配对方法验证。
8. pablodiegoo 折划分与文体特征、sefacicek46 forensic 特征：本地评测口径与诊断参照。
9. oleg corpus：分布外语料，仅在需要 OOD 诊断时取用，本轮不推荐动。

**D. 无增量不用**
10. 全部原始生成集的已收编部分（willrice / seyit / lucas / dophuchung / haileycheng / zbigniewkirchner / prvsiyan-own / abdullah / darragh / mathleteutd-12 / zeminglii 等）及其未收编尾巴（合计 <3k 行，多为被上游剔除的 3.7 或版本漂移，等 crt 下版自动收编即可）。
11. crt 旧快照、prvsiyan in-style、ahmedberatozer pool v4、dhruv matched_clean/pool_v2、fleongg quality pool、mercurydust A/B 集、jamesliebel 空壳分段集。

## 五、推荐并池方案（ext2 → ext3，本轮未执行）

| 步 | 动作 | 新增行 | 主要补的标签 |
|---|---|---|---|
| 1 | 基底换 crt v18（已下载于 `audit_dl/crt_v18/`） | +6,836（池 245,586） | gemini-3.7-flash +3,418（核查级）、gemini-3.8-flash +3,418；新增 4,164 格 |
| 2 | 并 enaimaan（sol 行打标记） | +9,719（池 ≈255,305） | GPT 四标签各 +2.3–2.7k（独立 OpenAI 路由，与池内 proxy 路由互补） |
| 3 | alt 池单元级增补（mathlete ∪ nlm_v5 的 ext2 外行，按 §四 B 门槛逐单元筛、逐行带 source 标记） | +约 8–15k（池 ≈263–270k） | glm-5.3 +≈5.1k 候选、glm-5.3-flash +≈3.5k 候选、sonnet-5 +≈3.1k 候选 |
| 4 | prvsiyan extended 高保真标签行标记并入（可选） | +≈1.3k | glm-5.3 / gpt-5.5 / 3.1-pro 等 |

对 pool_text 成员重训的预期作用（方向与量级，不作 LB 承诺）：
- **3.7 是结构性修复而非增益**：R1 实测新池下 pool_text 的 3.7 recall = 0.000（仅剩 3,541 核查行学不动）；v18 后训练行近翻倍且全为核查/配对验证行，预期 recall 恢复到旧池时代 0.100 量级——先把「完全失明」治好，谈不上分数增益。
- **glm-5.3 对冲**：R1 中 glm-5.3 recall 随同步从 0.300 退化到 0.180；增补行 ratio 0.82 高于池内 0.72、且 +5k 量级，对该标签是净正向补量。
- **整体量级**：R1 装置下 +40k 行的代际同步只测得 +0.0034（噪声内）；本方案净增约 17–25k 行，预计 pool_text 分组 CV 变化在 0 ~ +0.005，大概率仍在噪声带——价值在薄弱标签的体积与保真结构，不在总量。
- GPT 增补（enaimaan）针对的是家族内兄弟混淆（错误第一大构成）：独立路由的同标签行对 luna/sol/terra 的家族内判别可能有边际帮助，但 sol 行保真偏低需标记，量级预期同样在噪声带边缘。
- 规则 2.6：合并池进提交管线前须先发布为公开 Kaggle 数据集；来源许可混杂（CC BY 4.0 / CC BY-SA 4.0 / CC0），发布时按最严的 BY-SA 标注并逐源保留 provenance 列。

## 六、与自有数据线的分工

| 线 | 与公开池的关系 | 结论 |
|---|---|---|
| proxy 每日攒量（r2proxy，累计 1,459 行） | 与 dhananjayk2609 的 panel-gap 集是同一机制（Benchmarks proxy 补缺格）——他的集已被 crt 收编 1,942 行，说明我方 train_sup 攒量未来可能与 crt 收编同源重复；但我方 **eval 留出集是公开池没有的资产**（公开池无带标签的独立评测面） | **互补**：train_sup 继续攒但边际价值随 crt 收编下降；eval 部分不可替代，继续 |
| R2 定向自生成（待用户回传/key） | 公开数据补不上的仍是：kimi-k3（high 档核查行，公开增量全是同档低保真）、qwen3.8-max（公开增量要么同档 0.50、要么 0.194 的坏单元）、fable-5（增量 n 小不可裁）、glm-5.3-flash（增补后仍薄）。3.7 已被 c0nn1e/v18 部分补上，优先级下调；glm-5.3 被 alt 池补 ≈5k 行 @0.82，R2 优先级可下调 | **互补、靶单收缩**：R2 靶心收敛为 kimi-k3（reasoning=high）> qwen3.8-max > fable-5；3.7 改为「先用 v18 的 6,959 行，不够再生成」 |
| 生产 stacking / eval 集裁决线 | 公开池无带标签独立评测面，替代不了 proxy eval | 不冲突 |

## 七、限定与未核实项

- enaimaan、alt 池增补的 (prompt × 标签) 新格数未逐格实测（enaimaan 的 prompt 未做 canon 匹配；alt 池 prompt 信息不全），§5 的格数只有 v18 部分是实测值（+4,164）。
- §四 B 的过门量（8–15k）是按已抽测单元外推的量级估计；执行并池前须对全部 (source × label) 单元逐个跑标尺定门。
- n < 300 的单元 ratio 置信区间宽（mathlete kimi/fable、prvsiyan extended 逐标签），报告中已标注不可单独裁。
- oleg corpus 只测了 short 视图的采样（每标签 ≤800 行）；all 视图（135k）未测——基于 short 的结果与协议分析，不建议再测。
- crt 上游 fidelity 表与本地标尺口径不同（hit_real 定义不同，如上游 3.7 ratio 0.818 vs 本地 0.977），跨表只比排序、不比绝对值。
- dhruvtibarewal 数据集许可未在 Kaggle 页标注，§四 B 若用到 nlm 单元，发布合并集时需逐源回溯其上游源许可（nlm 本身是汇编）。
- 本轮未下载的大体量件：oleg all 视图（226MB）、各原始生成集的远端最新版（仅以本地快照 + crt 收编台账核对）。

## 附：本轮产物

- 下载：`audit_dl/`（crt_v18 parquet + sources/fidelity 表、mathleteutd pool v2、prvsiyan in-style pool_v1、c0nn1e、dhananjayk2609、oleg short 视图与文档）
- 脚本与结果：`work/audit_inventory.py` / `work/audit_inventory.json`、`work/audit_fidelity.py`、`work/audit_fidelity2.py` / `work/audit_fidelity2.json` / `work/audit_fidelity2.log`

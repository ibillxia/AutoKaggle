# fork773 — omerfarukmerey 0.773 四 bi-cluster reader fork（2026-12-25 04:43 CST 巡查）

## 发现
- `omerfarukmerey/0-773-four-bi-cluster-readers-gemma-4-31b-nf4`，2026-12-24 20:21 UTC 运行（上一轮 02:43 CST 巡查之后新公开）。
- 作者榜面已证：0.773，rank 140/11,378，last submission 2026-12-24 00:01 UTC（先打分、后披露公开本；markdown 明言 code cells 即打分版逐字节）。
- 相对队内最好 0.767 为 +0.006（0.012 噪声带内，但作者同本 A/B：去 Gemma 0.767 → 加 Gemma 0.773）；含内嵌 base64 归档（max cell 481,560，与 766/769/772 代同档）。按 biubiu 2026-12-23 内嵌归档放行口径（榜面已证 + 增益 ≥约 +0.005）直接 fork，不等逐本放行。

## 真实差异（vs 现任 0.767 banany V39 / vs omer769）
- 第四 bi-cluster reader：Gemma-4 31B NF4（cluster_gemma4_31b_soup3_v21r_final，w 0.2652，temp 0.9116，max_cluster_tokens 1900，gpu0_layers 26，precopy）。
- phi4/q14 权重 0.118/0.154 → 0.14982/0.12258（55/45，和不变）；mistral w 0.2987 不变；bicl_share 0.7。
- native-q8 步关闭（native_share 0.40 → 0.0，省约 62 分钟）；作者打分运行 <5h15m，但自述 runtime 是抽签（同日三 reader 版超 9h）。
- 逐单元比对：58 单元 vs lbjyang771/posuto775（同四 reader 未证版）52/58 相同，差异在 markdown、cell10 reader 规格（权重/路径解析）、cell17 bicl_reader（Gemma 滑窗 mask 处理、fast_copy、attention 调用校验）、cell23 native_share、cell24 smoke 范围、cell56 variant 名。vs omer769 亦 52/58。非改名重抽，是已证源头代。

## fork 编辑面（必须修挂载，逐项）
作者明言 Mistral/Gemma 两个 NF4 副本是其私有 notebook 输出、fork 原样跑不了，并给出公开副本链接。本 fork 仅改 2 个单元，其余 56 单元逐字节一致：
1. cell10：mistral glob 增加 `mistral-small-24b-base-2501-nf4/config.json`（挂 chesteryuan/mistral-small-24b-base-2501-nf4 数据集）；gemma glob 增加 `ntl-gemma4-31b-text-nf4/**/config.json`（挂 naotaka1128/ntl-gemma4-31b-text-nf4 模型 Transformers/default/1）；mistral/gemma spec 增加 `double_quant: True`。
2. cell17：`load_model_4bit(..., double_quant=False)` 参数透传到 BitsAndBytesConfig，调用处传 `spec.get("double_quant")`（公开副本为 double-quant，作者私有副本不是；改法同 posuto0774）。
- metadata：id 改 ibillxia/ntl-0-773-omer-fork-check、私有、删 id_no、kernel_sources 去空串保留 estopadilla/ntl-glm-prefix-ab、GLM 分段仍 jinghengwu 三件套、docker 镜像保留作者版 sha256:2757e0c7…、T4。
- 等价性未证：double-quant 公开副本作者未打分验证（Section 7 明言）。commit-run smoke 会对 mistral/gemma 两 reader 做 train 行前向校验（作者私有副本 acc 0.887/0.868，断言 ≥0.6），smoke 通过只证前向正确、不证榜面等价；落点可能偏离 0.773，极端情形参照 V16 变体 -0.029 教训如实计入风险。

## 状态
- kernel ibillxia/ntl-0-773-omer-fork-check v1 已 push（2026-12-25 约 04:52 CST），build md5 94b10ead。
- 提交时点：当日 UTC 已用 3/5（60368402、60399957、60406808），剩 2；posuto 0770/0772 两发仍 PENDING（同代 all5/四 reader 线）。kernel COMPLETE 且 smoke 正常后再提交；若 0772 先落 ≥0.772，本发增益预期收窄至约 +0.001，提交前复核。
- 预期落点口径：名义约 0.773（+0.006 vs 队内最好，噪声带 0.012 内），double-quant 替换与 runtime 抽签（9h 上限）为主要下行风险；超时无分不等于同字节重抽，届时另议。

## v1 ERROR 诊断与 v2 修复（2026-12-25 05:30–05:35 CST）
- 日志单次拉取成功（未遇 429，存 diag/log.txt）：Mistral smoke 通过，acc **0.868**，与作者私有副本逐位一致——chesteryuan double-quant 副本前向等价性得到 smoke 级实证。Gemma smoke 崩溃：`AutoModel refused the config, loading Gemma4ForConditionalGeneration | ValueError('The device_map provided does not give any device for ... language_model.embed_tokens...')`，device_map 全部 flat key（embed_tokens/rotary_emb/norm/layers.0–59）无一匹配，fallback 同 kw 同错，worker 退出。
- 根因：naotaka1128 公开副本是 `Gemma4ForConditionalGeneration` 包装（config 含 text_config、权重带 `language_model.` 前缀、double_quant=True/compute fp16 已核模型页），作者私有副本是 flat `Gemma4TextModel`（LoRA adapter_config auto_mapping 亦为 Gemma4TextModel）；原 load_model_4bit 的 flat device_map 只适配后者。posuto0774 用 device_map="balanced" 绕开此问题。注：config 自带 quantization_config 时 cell17 的 double_quant 透传实际不生效（line205 条件），量化参数由副本 config 决定，与作者私有副本的差异只剩 double-quant 本身。
- v2 最小修复（仅 cell17 load_model_4bit，非打分项）：arch 为 *ForConditionalGeneration 且含 text_config 时，device_map key 加 `language_model.` 前缀并加 `""` catch-all 落 GPU1（lm_head/包装残余）；加载后若 model 无 layers，unwrap 到 model.language_model（或 model.model.language_model），下游 _layers_of/model.norm/model.embed_tokens/attach_lora 均按 flat text model 工作、无需改。打分参数与权重不动；与原版 diff 仍仅 cell10+17；全单元 compile 检查与原版一致（cell30/40 writefile payload 固有）；build md5 83341c7a。
- v2 已 push（2026-12-25 05:33 CST，RUNNING；push 前在跑 batch GPU 0）。提交监听 cron `ntl-omer773-submit-watch2`（30 分钟）：COMPLETE 后核 UTC 配额/防重复/posuto0772（ref 60406808）落点（≥0.772 停手等 biubiu 拍板），满足则以 -v 2 提交并转分数监听；ERROR 则汇报根因、不自动第三次重试。
- 残余风险：Gemma smoke acc 待 v2 实证（作者私有 0.887，断言 ≥0.6）；double-quant 等价性仍未榜面证实；runtime 抽签（作者 <5h15m、同日三 reader 版超 9h）不变。

## v2 ERROR 结果（2026-12-25 05:59 CST 监听轮）
- kernel ibillxia/ntl-0-773-omer-fork-check v2 状态 KernelWorkerStatus.ERROR，未提交、未耗配额，队内最好仍 0.767。
- 日志单次拉取成功（未遇 429，存 diag_v2/log.txt）：Mistral smoke acc **0.868**（与作者私有副本再次逐位一致）；v2 的 `language_model.` 前缀修复已越过 v1 的 device_map 不匹配（仅剩 `language_model.embed_dropout` 未匹配 warning），Gemma 权重 832/832 加载完成，但在 accelerate_dispatch 阶段 GPU0 OOM（试分配 56 MiB、GPU0 14.56 GiB 已满、PyTorch 已分配 14.41 GiB；fallback 同 kw 重试、同样 OOM 共 3 次），bicl_gemma smoke worker 退出，Gemma smoke acc 未测得。
- 根因判断：公开 wrapper 副本在 gpu0_layers=26 切分下的显存落位超过 T4 单卡（wrapper 额外组件/物化相对作者 flat Gemma4TextModel 的增量），非打分参数问题。若 biubiu 批准 v3，候选修法：下调 gpu0_layers、embed/lm_head/vision 残余移 GPU1 或 CPU、或 device_map="balanced"（posuto0774 路线）；double-quant 等价性仍未榜面证实。
- 按监听指令：不自动第三次 push，提交监听 cron ntl-omer773-submit-watch2 已自停（enabled=false），等 biubiu 决定是否做 v3。

## v3 修复 push（2026-12-25 约 06:02 CST，巡查自动跟进授权内）
- 选型：balanced 路线（非保守切分）。逐行对照 posuto0774 cell19 load_model_4bit：其以 `device_map="balanced"` + `max_memory={0,1:"20GiB", cpu:"48GiB"}` + 显式 BitsAndBytesConfig（NF4、fp16 compute、double_quant 透传）加载同类公开副本并已跑通。v3 仅在 cell17 `load_model_4bit` 的 `_wrapped and two` 分支移植该写法；非 wrapper 的其余 reader（phi4/q14/mistral）保持原显式切分不动，避免扰动已两次 smoke 逐位一致（0.868）的 Mistral 路径。未选下调 gpu0_layers 保守切分：wrapper 残余（vision/lm_head/embed_dropout 等）物化量未知、显式切分需猜层数，balanced 由 accelerate 按量化后尺寸均分双卡、且有 posuto0774 实跑先例。
- 与 LoRA attach/unwrap 的兼容：加载后仍 unwrap 到 flat text model（v2 已验证越过 device_map 阶段）；attach_lora 按 named_modules 逐模块取 device 放 A/B，forward 经 accelerate hooks 跨卡搬运 hidden、embed 输出显式 `.to(self.dev)`，均不假设层连续落位，balanced 非连续落位可兼容。
- 等价性口径：balanced 只改显存落位，不改权重、量化（NF4 + double_quant=True，与公开副本 config 一致；v3 显式传 quantization_config 同 posuto0774，double_quant 由 spec 透传为 True）与 fp16 计算精度。Gemma smoke acc 待 v3 实证，对照作者私有副本 0.887、断言 ≥0.6；smoke 通过只证前向正确，double-quant 公开副本的榜面等价仍未证，落点可能偏离 0.773。
- diff 范围：与原版仍仅 cell10+17 两单元（逐单元核对确认）；本轮只改 cell17 load_model_4bit 的 wrapper 分支（balanced/max_memory/显式量化 config），打分参数、权重、其余单元不动。cell17 compile 通过（cell30/40 compile 异常与原版一致，为 writefile payload 固有）。build md5 a34c8bad。
- preflight：metadata 与 v2 相同（21 dataset / 1 kernel / 22 model sources、私有、T4 byod 镜像、删 id_no、无 jamesliebel）；push 前在跑 batch GPU 0（773 v2 ERROR、770/772 COMPLETE）。kernel ibillxia/ntl-0-773-omer-fork-check **v3 已 push，push 后状态 RUNNING**。v1/v2 均 ERROR 未提交未耗配额；posuto0770 ref 60399957、posuto0772 ref 60406808 仍 PENDING。
- 提交监听 cron `ntl-omer773-submit-watch3`（goal 拥有、30 分钟、delivery 侧边聊天）：COMPLETE 后核当日 UTC 配额 <5 用量、防重复（description 含 omerfarukmerey-0.773）、posuto0772 落点（≥0.772 停手汇报等 biubiu 拍板；PENDING 或 <0.772 则以 -v 3 提交 `-m "omerfarukmerey-0.773 fork 20261225"`、回查 ref、转分数监听 ntl-omer-<ref>-score-watch）；ERROR 汇报根因自停、绝不自动 v4。

## v3 COMPLETE 与提交（2026-12-25 06:29 CST 监听轮）
- kernel ibillxia/ntl-0-773-omer-fork-check v3 状态 KernelWorkerStatus.COMPLETE（balanced 落位修复跑通 commit run，smoke 断言通过；Gemma smoke 具体 acc 未拉日志核对，对照作者私有 0.887、断言 ≥0.6）。
- 提交前核对：当日 UTC（2026-12-24）已用 3/5、无 description 含 omerfarukmerey-0.773 的既有提交；posuto0772 ref 60406808 仍 PENDING（未达 ≥0.772 停手条件），posuto0770 ref 60399957 亦 PENDING。
- 已提交：`kaggle competitions submit name-that-llm -k ibillxia/ntl-0-773-omer-fork-check -v 3 -f submission.parquet -m "omerfarukmerey-0.773 fork 20261225"`，ref **60412271**，2026-12-24 22:29 UTC（06:29 CST），回查状态 SubmissionStatus.PENDING；提交后当日 UTC 剩 1 次额度。
- 预期口径：名义约 0.773（作者榜面已证；vs 队内最好 0.767 为 +0.006，0.012 噪声带内）。balanced 仅改显存落位、权重/NF4 double-quant/fp16 compute 不变，但 double-quant 公开副本榜面等价仍未证，hidden 集 runtime 抽签风险仍在（作者 <5h15m、同日三 reader 版超 9h 先例），落点可能偏离甚至超时无分；同字节绝不重交。
- 分数监听 cron `ntl-omer-60412271-score-watch` 已挂（goal 拥有、30 分钟、delivery 侧边聊天，PENDING 静默、出分汇报并自停）；提交监听 `ntl-omer773-submit-watch3` 已自停。状态文件 pending 已加 60412271，watch_submissions/seen 已更新。

## 落点（2026-12-25 15:59 CST 分数监听轮）
- ref **60412271** 状态 SubmissionStatus.COMPLETE，publicScore 为空，无分落点。
- errorDescription（单次查询确认）：`Your submission notebook exceeded the allowed runtime. Review the competition's Code Requirements page for the time limits. Note that the hidden dataset can be larger/smaller/different than the public dataset.`
- 作者榜面 0.773 未复现；队内最好保持 **0.768**（posuto 0770 prequant fork，ref 60399957；提交时为 0.767，其后已刷新），current_config 不变。double-quant 公开副本榜面等价性仍未证（本发死于 hidden 集 runtime，未进入打分）。
- 同字节绝不重交；若再试须先做 runtime 削减并经新决定。分数监听 cron `ntl-omer-60412271-score-watch` 本轮自停（enabled=false）。

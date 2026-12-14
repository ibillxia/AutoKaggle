# FORK737 报告：公开 0.737 方案扫描 + kozykappa《ATLAS Pair Review LB[0.737]》fork 提交

日期：2026-12-14（CST）。用户 2026-12-14 09:10 CST 指示「公开有到0.737的，赶紧fork提交下」。队内最好 0.733（areebbb 旧版《0.734》fork ref 59772603，2026-12-13 出分）。

## 1. 榜面核实（2026-12-14 01:11 UTC 全量榜快照）

- 总队数 9,424；榜首 0.842（UC Berkeley 私线）；≥0.741 共 115 队（无可归因公开新代际证据，仍为私线带）。
- **0.737 簇 102 队**（约第 147–248 名）；0.736 簇 15 队、0.735 簇 153 队、0.734 簇 344 队、0.733 簇 158 队。
- 我方（ibillxia）0.733，第 **916 / 9,424**。
- 相关作者榜面：kalidenaiarys 0.737（第 150，2026-12-13 12:21 UTC 最后提交）、kozykappa 0.737（第 151，13:47 UTC）、kirilltym 0.737（第 158，16:01 UTC）、sanpier 0.737（第 226，14:33 UTC）；areebbb 0.735（第 275）；aikhmelnytskyy 0.735（第 293，标题宣称 0.737 但榜面只到 0.735）；lightningv08 0.734。

## 2. 候选扫描与逐单元比对

扫描方式：`kernels list --competition name-that-llm --sort-by dateRun` 近 100 本 + 标题搜索 0.737/0.736/0.735。宣称 ≥0.735 的主要候选全部 pull 原版，与现任 areebbb 旧版（fork734b/build，68 单元/37 代码）、sanpier 旧版（fork733/build，36 代码）、lightningv08（fork734/build，35 代码）逐单元代码哈希比对。

**核心发现：0.737 是整代新谱系，不是旧构型增量。** 新谱系全部候选与旧三版代码单元重叠为 **0**（in-areeb=0）。谱系源头是 kirilltym《LoRA + GLM | Exact Prompt Matching in 2^18 Sets》（185 票，其 V27 上榜 0.737）：streamed GLM-5.3 INT4 + Flash、GLM offset 0.50、class-tagged GPT LM（CLM_W=0.60）、exact prompt matching（prompt_dp 精确后验、2–18 作者集）、Kimi-K3 reader（USE_KIMI）、ATLAS pair duel。后续各本是在此骨架上的变体：

- **kozykappa《NTL | ATLAS Pair Review | LB[0.737]》**（108 票，2026-12-13 13:46 UTC 最后运行）——94 单元/54 代码。ATLAS family weights 实验版：Claude 兄弟对用 ATLAS likelihood contrast 权重 0.20、Gemini 兄弟对用三特征 joint calibration 权重 0.40，margin ±0.35 内、改动上限 1%。**锚定最强**：作者榜面 0.737（最后提交 13:47 UTC，与本运行仅差约 1 分钟）；且 areebbb 当前《0.734》本（2026-12-14 01:06 UTC 运行，148 票）明言「reproduces kozykappa's ATLAS Pair Review V42, which scored 0.737」，其 54 个代码单元与 kozykappa 版**逐哈希全同（54/54）**——双重锚定。**本次 fork 对象。**
- kirilltym《GLM, Kimi & ATLAS | Which Vote Changed the Score?》（120 票，2026-12-14 00:39 UTC）——56 代码，与 kozy 共享 45 个；是作者的五实验消融汇总版（GLM_OFFSET=0.00、FAMILY_WEIGHT=0.60），运行时间在作者 0.737 提交之后，当前版本是否即上榜版本不确定，未取。
- kirilltym 原创本《LoRA + GLM | Exact Prompt Matching》（40 代码）——谱系源头，当前拉到的版本与 kozy 共享 33 个代码单元；sanpier 自述其 V27 上榜 0.737，但当前公开版本未必是 V27 本体，未取（kozy 锚定更明确）。
- sanpier《🏆 0.734 | GLM Ramp + Class-Tagged GPT Sibling LM》当前版（96 票）——已换成新谱系（53 代码，与 kozy 共享 49 个）：kirill V27 + ATLAS duel 权重 0.40→0.20 一行改动，作者自述上榜 0.737。近重复变体，未取（kozy 版有 areebbb 复现背书）。
- kalidenaiarys《Adaptive Prompts | V1 0.737 | Soft Exclusion》（8 票）与《GPT Consensus | V2 0.737 | Style Transfer》（3 票）——各 56 代码，与 kozy 共享 46/45 个；自述 scored version 在另一 notebook，当前本是后续组合实验（soft exclusion / style transfer + adaptive 组合，组合分未知），且后者是 CPU 镜像（kaggle-images/python），未取。kaliden《ATLAS Pair Calibration | V2 0.735》同理（CPU 镜像、宣称 0.735）。
- aikhmelnytskyy《0-737-glm-kimi-atlas-tiebreak-lora24-cl5》（92 票）——kirill 原创本 40 代码全同 + LoRA24/cl5 tie-break；但作者榜面只到 **0.735**（最后提交与运行同刻），标题宣称未兑现，未取。
- areebbb《0.735 | The Model Lineup》（258 票）——旧谱系（37 代码中 31 个在 areebbb 旧版内，lightningv08 之上 GPT style/pairs 变体），宣称 0.735 低于 0.737 带，未取。
- banany338《0.737 explained》（0 票）——kirill 谱系文档化副本（54 代码，与 kozy 共享 50 个），无独立锚定，未取。csvyyds/ievafil/baonguyenduyquoc 等 0 票 fork737/v737 衍生本同理未取。

**未走兜底重抽**——kozykappa 版与现任构型零代码重叠、机制整代不同，且有双重上榜锚定。

## 3. 实际提交构型与真实差异（对现任 areebbb 旧版 0.733）

整代换骨架，要点：MIX_FROM=10、USE_STREAMED_GLM=True（GLM-5.3 INT4 streamed + Flash，jinghengwu 分段三件套）、USE_KIMI=True（Kimi-K3 int3 reader，andy2709 模型源）、USE_ATLAS=True（ATLAS pair review，family weights：Claude 0.20 / Gemini joint calibration 0.40）、GLM_ALPHA=0.55、CLM_W=0.60（sanpier class-tagged GPT LM 权重由旧版 0.5 升至 0.6）、exact prompt matching（prompt_dp 精确后验 + prompt 分组）、siddhantrajhans pipeline code/weights + harshitakumari256 atlas-bundle。旧版的 apostrophe veto 不在本构型内。

## 4. 备置与核验

- ipynb sha256：`4f203c617516d7e7592deb8574d2460ad0845d73e4cdaf93bb5c2db068f16177`，build 副本逐字节一致，代码零改动。
- metadata 只改 id/title/is_private=true、删 id_no。作者 metadata 本就是 byod GPU 镜像（`gcr.io/kaggle-private-byod/python@sha256:9a6bcfda…`）+ NvidiaTeslaT4。
- 挂载：jinghengwu GLM 分段三件套 + `sanpier/ntl-classlm-gpt4`，无 jamesliebel。preflight（fork684/preflight.py 口径）：**34/34、missing 0**（13 数据集 + 1 kernel 源 + 20 模型源）。
- 私有 kernel：**`ibillxia/ntl-0-737-kozykappa-fork-check`** v1，2026-12-14 01:13 UTC push。
- 今日额度：2026-12-14 UTC 日此前 0 次提交（最近一笔为 12-12 的 areebbb ref 59772603），余 5 次。

## 5. 运行与提交

- v1 push 后在 T4 队列等待约 58 分钟（2026-12-14 01:13 UTC 入队，约 02:11 UTC 转 RUNNING），02:13 UTC 前 **COMPLETE**（public preview 冒烟形态，本谱系预期；评分 rerun 才跑全量）。
- 日志核验：Traceback 0；`Exact public format preview: True`；逐个写出 prompt_dp/gauss/qwen_groups/glm_reader/kimi_reader/clm_member/atlas_rules/atlas_duel/atlas_pair_review 等模块；`Public example only. Three placeholders check the file format.`；`Verified rows 3 SHA-256 cc49ddf4…`。冒烟形态正常。
- **ref 59840531，2026-12-14 02:14:06 UTC**，描述 "kozykappa-0737 atlas-pair-review fork 2026-12-14"；提交回执 "4 submissions remaining today"，提交后回查 submissions 列表确认 **PENDING**。今日（2026-12-14 UTC 日）剩余 4 次。
- 出分监听：cron `ntl-kozykappa-59840531-score-watch`（goal name-that-llm-model-attribution，每 30 分钟一轮，首轮 2026-12-14 10:29 CST）；PENDING 静默，终态后回报侧边聊天并把结果补写进本报告，然后自停。

## 6. 出分结果

- 待出分。口径：作者宣称/上榜 0.737（kozykappa 与 areebbb 复现双锚定，0.737 簇已有 102 队）；我方队内最好 0.733，名义增益 +0.004 **仍在 0.012 噪声带内**，落点大概率 0.733–0.737，即便刷新也不构成代际突破的实证；但构型是整代新谱系（exact prompt matching + Kimi + ATLAS），不是旧构型抽奖。

### 出分终态（2026-12-14 17:59 CST 监听轮核实）

- ref 59840531 已 **COMPLETE，publicScore 0.737**，与作者宣称/上榜 0.737 逐位一致。
- 刷新队内最好：0.733（areebbb 旧版 fork ref 59772603）→ **0.737**，名义增益 +0.004。
- 全量榜快照（2026-12-14T09:59:38 UTC，存 ~/workspace/goals/name-that-llm-model-attribution/hidden_files/name-that-llm.zip）：我方 **第 211 / 9,482**，0.737 簇已膨胀至 243 队（>0.737 共 160 队）。
- 口径：+0.004 仍在 0.012 噪声带内，不构成代际突破的实证；但构型为整代新谱系（kirilltym exact prompt matching + Kimi-K3 reader + ATLAS pair review），且落点兑现作者上榜分。
- 出分监听 cron ntl-kozykappa-59840531-score-watch 已停用。

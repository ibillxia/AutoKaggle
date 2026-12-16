# fork744 备置报告（2026-12-16 04:43 CST 巡查）

## 背景
- 队内最好仍 0.737（ref 59840531，榜面 rank 947/9,752），无 PENDING 提交。
- 本 UTC 日（2026-12-15）巡查提交已用满 2/2（59894549 出分 0.736、59911006 隐藏集超时无分），本轮不得提交；额度 2026-12-16 08:00 CST（UTC 日刷新）后恢复。

## 本轮发现
- dateRun top100 首位：aikhmelnytskyy/0-744-qwen27b-kimi-paired-atlas-tiebreak-lora24-cl（2026-12-15 20:39 UTC 运行），宣称 0.744 > 已备置的 0.743 代。alaricer/ntl-fork-champ744（20:02 UTC）为同代 champ fork 系列，作者榜面 0.738，无更高宣称。
- 全量榜（2026-12-15 20:44 UTC 拉取）：榜首 0.842 私线；≥0.745:124、≥0.744:144、≥0.743:365、≥0.741:494。aikhmelnytskyy 榜面 **0.744 rank 144**（末次提交 2026-12-15 11:44 UTC，与其 11:45 UTC 的 0-743 tiebreak 变体运行吻合——即该变体实际出分 0.744 后改名重发）；banany338 0.743 rank 212、lightningv08 0.743 rank 150、kozykappa 亦升至 0.743 rank 363。无宣称 >0.744 的公开本。

## 逐单元比对（vs 已备置 banany 0.743 build）
- aik 65 单元（61 代码）vs banany 53 单元（50 代码）：banany 代码 49/50 哈希全同保留于 aik；唯一被改的基座单元是 atlas_rules.py，ATLAS WEIGHT 0.40 → **0.44**。
- 新增 12 个代码单元为真实机制差异：LoRA24 组（OLMo-2-7B 0.4 / Gemma-3-4B 0.4 / Llama-3.2-3B 0.2，各 5 folds）+ cl5（Llama-3B/OLMo-1B/SmolLM2/Qwen3-4B，各 5 folds，权重 0.3/0.7）在基座 ATLAS 步之后做兄弟 tie-break（claude/gpt/gemini、top-2 gap < 0.2、我方概率 ≥ 0.7；不碰 GLM/V1 及 Kimi/class-LM/ATLAS 改过的行），另加 house-first（HOUSE_ZERO='stack'）。tie-break 作业限时 min(30 min, 9h-15min 剩余)，失败/超时保留基座提交。
- 判定：真实机制差异，非改名/近重复。作者已用 docker 9a6bcfda… 榜面出分 0.744。

## 备置动作
- fork744/build：aik ipynb 零改动，metadata 仅改 id/title/私有、删 id_no、清 keywords，保留作者 docker 镜像 9a6bcfda…（byod GPU）；挂载 15 datasets（含 aik merged-part-01/02、jinghengwu GLM 三件套、sanpier/ntl-classlm-gpt4，无 jamesliebel）preflight 全 OK（fork744/preflight.txt），20 models 与 0.743 代相同。
- 已 push kernel ibillxia/ntl-0-744-aik-fork-check v1，push 时状态 RUNNING。
- 取代 fork743b 成为 08:00 CST 后首选提交（743b kernel 已 COMPLETE，留作 744 kernel 失败/隐藏超时时的备份，不同日双交同代）。

## 待办（08:00 CST 后巡查）
- kernel COMPLETE 后提交：`kaggle competitions submit name-that-llm -k ibillxia/ntl-0-744-aik-fork-check -v 1 -f submission.parquet -m "aikhmelnytskyy-0744 fork 2026-12-16"`，回查 ref，挂分数监听 cron ntl-aikhmelnytskyy-<ref>-score-watch，更新状态文件。
- 预期落点：作者榜面 0.744，相对队内最好 +0.007、相对 0.743 代 +0.001，均在 0.012 噪声带内；主要风险仍是隐藏集运行时（作者同镜像已出分是对症证据，tie-break 段有 30 min 硬限与失败保留基座的兜底）。

## 提交（2026-12-16 08:43 CST 巡查）
- 提交前复核：dateRun top100 无宣称 >0.744 的新本（新增 lbjyang 741 变体系列低于本代）；kernel ibillxia/ntl-0-744-aik-fork-check v1 COMPLETE；队内最好仍 0.737（榜面 rank 1049/9,778），无 PENDING。
- 已提交 ref **59942286**（2026-12-16 00:44 UTC，PENDING），当日剩余额度 4 次；本 UTC 日巡查提交 1/2。
- 全量榜：榜首 0.842 私线；≥0.745:134、≥0.744:172、≥0.743:498；aikhmelnytskyy 0.744 rank 171。
- 已挂分数监听 cron ntl-aikhmelnytskyy-59942286-score-watch（30 分钟，PENDING 静默，出分汇报并自停）。
- 预期落点：作者榜面 0.744，相对队内最好 +0.007，在 0.012 噪声带内；主要风险为隐藏集运行时（作者同镜像已出分、tie-break 30 min 硬限兜底）。

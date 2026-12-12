# FORK734 报告：lightningv08《0.734》fork + 提交

日期：2026-12-12（CST）。用户 2026-12-12 10:39 CST 指示「公开有到0.734的，赶紧fork提交下」。队内最好现为 0.732（sanpier《0.733》fork ref 59709390，2026-12-12 早上出分，排名 235/9,113）。

## 1. 候选定位与取舍

宣称 0.734 的公开本共五本，逐一核查后取 lightningv08：

- **lightningv08《0.734 | Qwen3.8-27B + GLM + GPT Style & Pairs》**（Vladislav Lavrentev，2026-12-12 02:40 UTC 最后运行，16 票）——今晨刚跑完的新本，构型与现任 sanpier 有真实机制差异，**本次 fork 对象**。
- sanpier《🏆 0.734 | GLM Ramp + Class-Tagged GPT Sibling LM》——ipynb 与昨日 fork 的 0-733 版**逐字节相同**（sha256 `92e28f65…`），系作者重抽出 0.734 后改标题，非新构型，排除。
- areebbb《0.734 | Every Model Leaves a Fingerprint》（135 票）——68 单元中 36 个与 sanpier 同哈希，代码主体即 sanpier 谱系 + 大量文档，差异小于 lightning，未取。
- potterhan《NTL 0734 Residual Sibling Gating》、romanrozen《IceFire v4 | The 0.734 Stack, Mirrored》——0 票衍生本，未取。
- 12-10 见过的 xiaohuab《NTL 0734x compw0》已不在近期列表前列，且当时判为已知件权重调整，未取。

## 2. 与现任 sanpier 构型的真实差异（逐单元比对：38 单元仅 11 个同哈希）

不是改名换挂，是 sanpier 之上的下一代改进（作者自述 V46→本版）：

- **class-tagged LM 系数 0.50 → 1.00**，且修复分数交接：GPT reader 改用产生入选标签的 post-Sibling-Odds/typography 分数（旧版用决策前分数，515 路由行中 6 行因此选错）。
- **新增 contrast classifier 头**：同一 token 概率上按 surprisal/标点/位置/重复池化标签差特征，学 24 个共享系数 + per-tag 归一化；与原 54 特征分类器以 log 系数 0.544632 / 0.533851 混合（600 官方回复、150 prompt 组 GroupKFold 拟合）。
- **GPT writing-style 模型 + pair rule**（`gpt_writing_style.py`，STYLE_SCALE 0.50）：标点/功能词/段落/词长/大小写特征，GPT-5.6 三兄弟内两读数一致时启用；同 prompt 两行同判 Luna 时 pair rule 可改判。
- 上游：Qwen3.8-27B GSQ3 全文分类器权重 3.25%、Qwen3-Embedding 五折占 log blend 40%、PB115 + GLM queue ramp 覆盖最高优先级 40%（hybrid 系数队列尾段 0.50→0.60）。
- 作者离线 replay 自述：对 V46 基线净修复 +33 行（5,004 行合并集），mean recall 68.02%→68.68%——开发集口径，非 LB 实证。

## 3. 备置与核验

- ipynb sha256：`9e4c9538b51dc66a98b4fe8b4bcbe0d0aa66a76669999729c4ef78dad136c448`；build 副本逐字节一致，代码零改动。
- 挂载：GLM 分段为 tbn12321 镜像三件套，无 jamesliebel；含 `sanpier/ntl-classlm-gpt4`。preflight（fork684/preflight.py 口径）：**47/47、missing 0**（28 数据集 + 10 kernel 源 + 9 模型源）。
- 私有 kernel：**`ibillxia/ntl-0-734-lightning-fork-check`**。metadata 只改 id/title/is_private=true、删 id_no。作者 metadata 本就是 byod GPU 镜像（`gcr.io/kaggle-private-byod/python@sha256:2757e0c7…`，与 sanpier fork v2 修复所用相同）+ T4，未重蹈 CPU 镜像坑。
- push 前 GPU 预检：自有 kernel 无在跑（最近 casmi26-v214 已 COMPLETE）。
- v1 push 后约 1 分钟 **COMPLETE**（FAST_COMMIT 冒烟形态，本谱系预期；评分 rerun 才跑全量）。

## 4. 运行日志核验（v1）

- 日志 Traceback 0；挂载行 `Model inputs checked. GLM segment counts {'flash': 6, 'glm53': 19}`。
- 模块写出齐全，含 `clm_member.py`、`gpt_writing_style.py`。
- variant-proof.json：rows=3、visible_preview=true；submission.parquet 3 行 × (id, model)，冒烟形态正常。

## 5. 提交

- 提交前回查：今日（2026-12-12 UTC 日）此前 0 笔。
- **ref 59729180，2026-12-12 02:43:01 UTC**，描述 "lightningv08-0734 fork 2026-12-12"；提交后回查 submissions 列表确认 **PENDING**。今日已交 1 笔、剩余 4 次。
- 出分监听：cron `ntl-lightning-59729180-score-watch`（goal name-that-llm-model-attribution，每 30 分钟一轮，首轮 2026-12-12 10:59 CST）；PENDING 静默，终态后回报侧边聊天并把结果补写进本报告，然后自停。

## 6. 出分结果

- 待出分。口径：作者单发宣称 0.734，我方落点大概率 0.731–0.734，仍在 0.012 噪声带内；即便刷新队内最好 0.732，也不构成代际突破的实证。

### 出分（2026-12-12 18:29 CST 巡查确认）

- ref 59729180 **COMPLETE，publicScore 0.730**，未刷新队内最好 0.732（sanpier fork ref 59709390）。
- 全量榜快照 2026-12-12T10:29:32 UTC：队内最好 0.732 排名 **422/9,173**（Bill Xia / ibillxia，LastSubmissionDate 2026-12-12 02:43:01）；榜上 0.734 共 161 队、0.733 共 113 队、0.732 共 34 队、0.730 共 660 队。快照存 `~/workspace/goals/name-that-llm-model-attribution/hidden_files/lb-20261212/`。
- 口径：作者单发宣称 0.734，我方落点 0.730，低于预期区间 0.731–0.734 下沿，仍在 0.012 噪声带内，不构成代际突破或退步的实证；本发未带来队内刷新。
- 出分监听 cron `ntl-lightning-59729180-score-watch` 已停用。

# FORK734B 报告：0.734 候选再扫描 + areebbb《0.734》fork 提交

日期：2026-12-12（CST）。用户 2026-12-12 22:54 CST 指示「继续看0.734的方案并提交」。队内最好 0.732（sanpier《0.733》fork ref 59709390）；今晨 lightningv08《0.734》fork ref 59729180 出分 0.730 未刷新。

## 1. 0.734 候选重新扫描（2026-12-12 约 22:55 CST，含今晨 02:43 UTC 后新本）

逐单元代码哈希比对基准：sanpier fork（fork733/build，39 单元/36 代码）、lightningv08 fork（fork734/build，38 单元/35 代码）。候选与取舍：

- **areebbb《0.734 | Every Model Leaves a Fingerprint》**（Areeb Ali，2026-12-11 19:49 UTC 最后运行，143 票）——68 单元/37 代码，其中 **36 个与 sanpier 代码单元逐哈希相同，仅多 1 个新代码单元：GPT-family apostrophe veto**（见 §2）。差异干净、作者可信，**本次 fork 对象**。devdoingdev《ntl fork ab734》（今晨新出）与 areebbb 新单元同哈希，即 areebbb 的原样 fork，不另取。
- alexchilton《Name That LLM 0.734 | What Moved the Board》（2026-12-12 06:21 UTC，64 票）与 zhengguangxi《NTL 0734 GPT Style NoSink》（14:36 UTC，0 票）——两者新代码单元几乎全同（C17_7 版 clm_member + 组合单元 + 文档/绘图单元，39 代码中 33 个在 san/lig 内），属同一谱系的近重复本；与 lightning 的差异主要是 class-LM 单元版本，未取（areebbb 差异更明确）。
- kengia《Name That LLM 0734 ClassLM GPT》（07:46 UTC，0 票）——37 代码中 34 个在 san/lig 内，新单元为 C17_7 clm 变体，未取。
- romanrozen《IceFire v4 Ember | GLM 0.55 + Class-LM 0.6》（2026-12-11 21:22 UTC，88 票）——旧谱系参数变体（GLM 0.55/Class-LM 0.6 preset），35 代码仅 22 个在 san 内、无 apostrophe veto，未取。
- potterhan《NTL 0734 Residual Sibling Gating》（00:21 UTC，0 票）——整套自有模块代码（34 代码仅 3 个在 san/lig 内），含其转述的 areebbb apostrophe veto（Stage-5，注明 "areebbb 0.734 breakthrough"），宣称可信度低、构型不可比，未取。
- souvikdbiswas《ntl 0734x quotemask》（2026-12-10，1 票）——quote-mask 机制的旧谱系本，未取。
- xiaohuab《NTL 0734x compw0》——已不在公开列表（作者名下仅剩无关草稿），无法 fork。
- sanpier《0.734》与 lightningv08《0.734》——已交/同字节，按指示排除。flexonafft《When the Ensemble Disagrees》标题无 0.734 宣称，不在候选内。

## 2. areebbb 与已交两版的真实差异

- 对 sanpier（队内最好构型）：全部 36 个代码单元相同，**唯一新增 apostrophe veto 单元**（6,527 字符，APOS_VETO=True）：train 中直引号 `'` 在 gpt-5.6-sol 0/150、gpt-5.6-luna 1/150（gpt-5.5 17/150、gpt-5.6-terra 8/150）；class-tagged LM 之后若终判为 sol/luna 且文本含 `'`，按同一分数（post-GLM log-prob + CLM_W×log p_head）改判 gpt-5.5/gpt-5.6-terra 中较优者，家族不变；fail-safe 写旁路文件校验后原子替换，commit 时在 rehearsal 文件上演练全路径。
- 对 lightningv08：不含其 class-LM 系数 1.00、contrast 头、writing-style/pair rule；即 sanpier 谱系 + 单点规则，与今晨已交版是不同方向的增量。

## 3. 备置与核验

- ipynb sha256：`53c47119c3961936f5a33a4c6a9fa80526b9e45ea8f6ae4aa6751e2da2018f57`，build 副本逐字节一致，代码零改动。
- 挂载：tbn12321 GLM 镜像三件套 + `sanpier/ntl-classlm-gpt4`，无 jamesliebel。preflight（fork684/preflight.py 口径）：**47/47、missing 0**（28 数据集 + 10 kernel 源 + 9 模型源）。
- 私有 kernel：**`ibillxia/ntl-0-734-areebbb-fork-check`**。metadata 只改 id/title/is_private=true、删 id_no。作者 metadata 本就是 byod GPU 镜像（`gcr.io/kaggle-private-byod/python@sha256:de153e6d…`）+ T4。
- push 前 GPU 预检：自有最近两 kernel 均 COMPLETE，无在跑会话。

## 4. 运行日志核验（v1）

- v1 push 后在 T4 队列中等待约 5 小时 55 分（2026-12-12 14:55 UTC 入队，20:50 UTC 转 RUNNING），20:51 UTC **COMPLETE**（FAST_COMMIT 冒烟形态，本谱系预期；评分 rerun 才跑全量）。
- 日志 Traceback 0；挂载行 `inputs checked: 36 absent: [] | models missing: []`；`[clm] smoke ok`。
- **apostrophe veto rehearsal 实演通过**：`[apos rehearsal] applied: {"status": "applied", "hit": 1, "hit_from": {"gpt-5.6-sol": 1}, "with_head": 1, "moves": {"gpt-5.6-sol->gpt-5.5": 1}, "changed": 1}`——新机制路径在 commit 冒烟中真实执行并改判 1 行。
- variant-proof.json：rows=3、visible_preview=true；submission.parquet 3 行 × (id, model)，冒烟形态正常。

## 5. 提交

- 提交前回查：今日（2026-12-12 UTC 日）此前已交 1 笔（lightningv08 ref 59729180）。
- **ref 59772603，2026-12-12 20:52:17 UTC**，描述 "areebbb-0734 fork 2026-12-12b"；提交后回查 submissions 列表确认 **PENDING**。今日剩余 3 次。
- 出分监听：cron `ntl-areebbb-59772603-score-watch`（goal name-that-llm-model-attribution，每 30 分钟一轮，首轮 2026-12-13 04:59 CST）；PENDING 静默，终态后回报侧边聊天并把结果补写进本报告，然后自停。

## 6. 出分结果

- 待出分。口径：作者单发宣称 0.734，我方落点大概率 0.730–0.734，仍在 0.012 噪声带内；队内最好现为 0.732，即便刷新也不构成代际突破的实证。

### 出分（2026-12-13 13:29 CST 监听轮核实）

- ref 59772603 已 **COMPLETE，publicScore 0.733**（提交 2026-12-12 20:52:17 UTC）。
- **刷新队内最好：0.732（sanpier fork ref 59709390）→ 0.733（+0.001）**。
- 全量榜核实（2026-12-13 05:29 UTC 快照，存 `~/workspace/goals/name-that-llm-model-attribution/hidden_files/name-that-llm.zip`）：**名次 682 / 9,290**，TeamName Bill Xia、Score 0.733。
- 口径：作者单发宣称 0.734，我方落点 0.733 在预期 0.730–0.734 区间内；+0.001 在 0.012 噪声带内，不构成代际突破的实证，apostrophe veto 增量无法与抽签噪声区分。
- 监听 cron `ntl-areebbb-59772603-score-watch` 出分后自行停用。

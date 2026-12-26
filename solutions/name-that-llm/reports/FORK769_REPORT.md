# FORK769 报告：banany338 V16（0.769 代 supervisor 版）fork 并提交

日期：2026-12-24。提交 ref **60368402**，2026-12-24 02:31 UTC，PENDING；当日额度剩 4/5。
Kernel：`ibillxia/ntl-0-769-banany-v16-fork-check` v1（私有），push 后约 14 分钟 COMPLETE（02:16–02:30 UTC）。
分数监听 cron `ntl-banany-60368402-score-watch` 已挂（goal 拥有、30 分钟、PENDING 静默、出分汇报并自停）。

## 源本切换（用户原文）

- biubiu 2026-12-24 10:14 点选：「放行 fork omer 0.769 并提交」。
- 随后 10:15 改口：「fork新的这版提交吧」，指 banany338 V16 supervisor 版替代 omer 原版。
- 执行时 omer 原版仅做了本地 build、未 push 未提交，已弃用；实际 fork 源为 banany338 V16。
- 附带发现（切换前核查）：omer 原版 kernel_sources 中的 `omerfarukmerey/ntl-mistral-nf4` 已被作者删除（fresh pull 显示 `deleted/154164752`），原版字节直接 fork 大概率挂载缺失；V16 已改挂公开数据集 `chesteryuan/mistral-small-24b-base-2501-nf4`（config 核为 Mistral bnb NF4），这也是 V16 更稳的一点。

## 源本与版本核对

- 源：`banany338/name-that-llm-0-744-small-experiments-explained` V16（标题仍 0.744，2026-12-23 23:07 UTC 运行；作者榜面 0.767、未证 0.769）。
- fresh pull 与巡查拉取（patrol_20261224_0843/pull_banany338）ipynb md5 一致（2a30f53e…），metadata 逐字段一致（列表顺序除外），版本未变。

## 逐单元比对

- vs omer769 原版：同为 51 个代码单元，34 个逐字节相同；其余差异逐行核对后仅三类非打分变化：
  1. Mistral 路径：`mistral-nf4/config.json` → `mistral-small-24b-base-2501-nf4/config.json`（配合 chesteryuan 数据集挂载）；
  2. bicl_reader fp16 修复：加载前把 `bnb_4bit_compute_dtype` 改为 float16（T4 无原生 bf16）；
  3. 打包/supervisor：多格改为 `%%writefile ntl_stage_*.py`（剥离首行后与 omer 对应格逐行相同），末尾新增 stage_worker + supervisor 两格（8h50m 限时、阶段快照校验恢复，FAST_COMMIT 时断言 00_cpu 阶段完成）。
- 打分参数与 omer769 等价：bicl_phi4 w0.1184/temp0.9482、bicl_q14 w0.154/temp1.0122、bicl_mistral（cluster_mistral24b_soup_v20_v18r_final）w0.2987/temp0.9844、Kimi PROBE_WEIGHT 0.08，内嵌 flash-pair 归档同字节（4854c273…）。
- vs 现任 fork766（队内最好 0.767，banany V39）：51 vs 50 代码单元、30 个共同哈希；真实增量为第三个 Bi-Cluster reader Mistral-Small-24B NF4 + phi4/q14 非对称权重 + probe 0.07→0.08，非改名/重抽。

## Build 与 preflight

- build 在 `fork769/build/`：ipynb 零改动；metadata 只改 id/title/私有、删 id_no、keywords 清空；保留作者镜像 byod fc720c15（与已出分 fork766 同镜像）、T4、internet=false；GLM 挂 jinghengwu、class-LM 挂 sanpier 原版、Mistral NF4 挂 chesteryuan 数据集、kernel_sources 仅 estopadilla/ntl-glm-prefix-ab。
- preflight 21/21 dataset 全 OK（见 preflight.txt）。

## 预期与风险口径

- 预期落点约 0.769，相对队内最好 0.767 为 +0.002，远在 0.012 噪声带内，不保证刷新；V16 本身未被作者榜面锚定（0.767），0.769 锚点来自 omer 同机制版。
- 超时风险：多一个 24B reader（此前 fork omer 0.764 超时无分）；V16 的 supervisor（8h50m 截断 + 已验证快照恢复）与 fp16 修复降低无分风险，但若截断时只恢复早期阶段快照，落点可能低于 0.769。
- 同字节不重交；出分后由监听 cron 更新状态文件。

## 出分结果（2026-12-24）

- ref **60368402** COMPLETE **0.740**，相对队内最好 0.767 为 −0.027、相对预期 ≈0.769 为 −0.029，远超 0.012 噪声带，未刷新。疑 supervisor 截断恢复早期快照 / 挂载降级。教训：运行时/量化变体在落点前不是打分等价，推荐变体替代作者已证字节时须明说等价未证并给下行定价。同字节勿重交。

# FORK772 报告 — posuto/ntllm-0772-all5 fork

- 用户放行：biubiu 2026-12-24 22:50 CST 点选，原文「放行 fork posuto 0772 提交」。含内嵌 base64 归档本子，作者榜面 0.768、宣称 0.772 未上榜证实，用户已知风险后放行。不换源（bigbag all5-asym 同机制变体不交）。
- 源本：posuto/ntllm-0772-all5，宣称 0.772。机制：omer769 三 bi-cluster reader（phi4/q14/Mistral-24B w0.2987）+ 新增 Gemma4-31B reader w0.2652 + Olmo-3.1-32B reader w0.1637（权重源 stupidxie e11b spec）。
- 版本核对：2026-12-24 fresh pull ipynb md5 f85966a153e452f05a81ef91adb3060b，与巡查拉取（patrol_20261224_2043/pull_posuto0772）逐位一致；metadata 仅 model_sources 排序差异。60 单元/51 代码单元；与 fork769（banany V16）51 代码单元中 34 个逐字节相同，差异为 all5 新增 reader 等；无 supervisor；最长代码单元约 481KB（内嵌归档）。
- Build：~/workspace/kaggle-ntl/fork772/build/，ipynb 零改动（md5 同上）；metadata 只改 id/title/私有、删 id_no、keywords 清空；保留作者 docker 镜像 byod sha256:2757e0c7…、T4、internet=false；21 个 dataset_sources 按原版（GLM jinghengwu 三件套、class-LM sanpier/ntl-classlm-gpt4、Mistral chesteryuan 数据集）；24 个 model_sources 按原版（含 google/gemma-4-31b、esthermaria/olmo-3-1-32b）；kernel_sources estopadilla/ntl-glm-prefix-ab 原版。无挂载路径修改。
- Preflight：21/21 数据集全过（preflight.txt）。
- Push：kernel ibillxia/ntl-0-772-posuto-fork-check v1 私有，2026-12-24 14:51 UTC push 成功。截至 18:08 UTC 仍 RUNNING（已运行约 3 小时 17 分），poll.log 记录。公开运行耗时长，隐藏集超时风险如实存在：无 supervisor 截断恢复，多两个 31/32B reader；上一发 banany V16 0.769gen ref 60368402 出分 0.740（疑 supervisor 截断/降级）。
- 提交：kernel 未终态，尚未提交（未终态提交会 400）。已挂提交监听 cron ntl-posuto-772-submit-watch（goal 拥有、15 分钟、delivery 侧边聊天 efeb4e8c-185b-441a-bc1f-3804a9e3420f）：COMPLETE 后核防重复与当日 UTC 额度再自动提交（message "posuto-0.772 fork 20261224"），回查 ref，挂 ntl-posuto-<ref>-score-watch 分数监听（30 分钟）并自停；ERROR 则不提交、汇报并自停。
- 额度：2026-12-24 UTC 已用 2/5（ref 60368402 02:31 UTC、posuto prequant ref 60399957 15:14 UTC PENDING，不同代际），剩 3/5（截至 18:08 UTC 核查）。
- 预期：约 0.772，相对队内最好 0.767（ref 60309937）+0.005，在 0.012 噪声带内，不保证刷新；作者榜面未证 + 双大 reader 超时/回退风险，落点可能显著偏低或无分。

- 提交结果（2026-12-25 02:34 CST / 2026-12-24 18:34 UTC）：kernel ibillxia/ntl-0-772-posuto-fork-check v1 已 COMPLETE；提交前核对无 description 含 posuto-0.772 的既有提交、UTC 12-24 已用 2/5；已提交 ref **60406808**，description "posuto-0.772 fork 20261224"，状态 PENDING（回查 submissions 确认，2026-12-24 18:34:12 UTC），当日额度剩余 2/5。预期约 0.772、相对队内最好 0.767 +0.005 在 0.012 噪声带内；无 supervisor、多两个 31/32B reader，隐藏集超时/回退风险仍在。已挂分数监听 cron ntl-posuto-60406808-score-watch（30 分钟），提交监听 ntl-posuto-772-submit-watch 自停。绝不重交同字节。

- 出分结果（2026-12-25 11:59 CST 核查）：ref **60406808** COMPLETE **无分**，publicScore null，errorDescription="Your submission notebook exceeded the allowed runtime"——隐藏集超时兑现（无 supervisor、多 Gemma4-31B + Olmo-3.1-32B 两 reader 的风险）。宣称/预期约 0.772、相对提交时队内最好 0.767 为 +0.005（0.012 噪声带内）未兑现落点；未刷新队内最好。当前队内最好已由 posuto prequant ref 60399957 的 0.768 刷新（状态文件已记录，current_config 不变）。同字节绝不重交；分数监听 cron ntl-posuto-60406808-score-watch 自停。

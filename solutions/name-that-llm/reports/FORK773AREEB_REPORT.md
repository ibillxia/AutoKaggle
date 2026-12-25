# fork773areeb — areebbb 0.773 备份路线 fork（2026-12-25 16:43 CST 巡查）

## 触发
- omer773 fork ref 60412271 已 COMPLETE 无分（隐藏集 runtime 超时，15:59 CST 核实），posuto0772 ref 60406808 同样超时无分。队内最好仍 0.768（posuto 0770 prequant ref 60399957），无 PENDING，UTC Dec25 额度 0/5、巡查触发 0/2。
- 启用预留备份 areebbb《0.773 | Who Wrote It?》：omer773 已出分 V2 适配版，public Mistral/Gemma 官方 base load 时 NF4 staging + deadline-preserve checkpoint（快照保全已验证输出，正对 omer773 超时点）；四 reader 权重 phi4 .14982 / q14 .12258 / mistral .2987 / gemma4 .2652 与 omer773 一致。
- 作者榜面已证 0.773 rank225（2026-12-25 08:43 UTC 快照，11,437 队；ibillxia 0.768 rank821），相对队内最好 +0.005，在 0.012 噪声带内；含内嵌 pipeline 字符串/归档单元，按 biubiu 2026-12-23 放行口径（已证 + 增益约 +0.005）自动 fork，事后汇报。

## 字节选择（关键）
- fork 作者已证旧版：2026-12-24 20:05 UTC run，作者 20:56 UTC 提交上榜 0.773。pull 存 hidden_files/patrol_20261225_1043/pull_areebbb_0-773-who-wrote-it，ipynb md5 199c890df86d6b93305d05539ba9ccf9，47 cells（27 code），pipeline cell41 len515874 sha bc52dac8e7c8，byod 镜像 fc720c15、T4、20 ds / 1 ks / 23 ms（GLM 分段 jinghengwu 三件套、class-LM sanpier/ntl-classlm-gpt4 原挂载、无 jamesliebel）。
- 不用作者 2026-12-25 03:26 UTC 新版（本轮 pull patrol_20261225_1643/pull_areebbb773）：pipeline cell 压缩改写 len383493 sha d054fbbc855d、docker 换 kaggle-images/python（CLM smoke 风险）、作者 last sub 仍 2026-12-24 20:56 UTC 未提交新版——未证运行时变体，不采。打分 setup cell20 新旧逐字相同（len10893）。
- build/ ipynb 与已证 pull 逐字节相同（md5 一致）；metadata 只改 id=ibillxia/ntl-0-773-areebbb-fork-check、title、is_private=true，删 id_no，其余原样。preflight 全过。

## 本轮其他候选（均未 fork）
- lbjyang/ntl-778-pair40-verbatim（08:02 UTC）：posuto0778 pair 谱系 verbatim（pair_share、归档 sha 4e7211af0c13 与 omer773 同），作者榜面 0.768、宣称 0.778 未证，rule6 hold。pull patrol_20261225_1643/pull_lbj778。
- youdai0429/0-775 verified lab（07:18 UTC，pull_youdai775，四 reader max_k=6 变体，归档 sha 79a651676cdb）：作者榜面 0.769 last sub 12-24 21:59 UTC 早于 run，0.775 未证，hold。gatewood 0.775 lab / bigbag1983 0775 fork 同窗同类，作者榜面均 0.768 未证，未拉。
- joey1d/ntllm-auto-areeb-0773：areeb773 代 plain auto-fork，与本 fork 同代，不重复。
- zehaozhao/ntl-v119-four-extra-cls（08:25 UTC，pull_zehao_v119）：四 reader + extra_cls LinearSVC，无标题宣称；作者榜面 0.773 rank288 但 last sub 01:04 UTC 早于 v115–v119 runs，本字节未证，recheck if board ≥0.774。
- matterhorn3838 四 reader / mizeroluckygall four-readers-groups-of-six：作者榜面均 0.769 且 last sub 早于 run，未证小增益，不 fork。
- 榜面 08:43:55 UTC 快照：≥0.774 共 208 队（多为私线/未归因尾部），无新的已证公开源；posuto 0.768 rank1012、omer 0.773 rank211、areebbb 0.773 rank225、zehao 0.773 rank288。

## 状态
- kernel ibillxia/ntl-0-773-areebbb-fork-check v1 已 push（2026-12-25 约 16:45 CST），16:52 CST 查 RUNNING（commit run 全量管线）。
- submit-watch cron ntl-areebbb773-submit-watch（30 分钟、goal 拥有、delivery 侧边聊天）：COMPLETE 且额度/防重复/队内最好未达 0.773 时自动提交 -v 1，msg "areebbb-0.773 fork 20261225"，随后挂分数监听并自停；ERROR 汇报根因自停、不自动 v2。
- 预期落点约 0.773（作者已证字节、+0.005 噪声带内）；deadline-preserve 降低超时全损风险，但隐藏集 runtime 仍是抽签，COMPLETE 无分可能仍在。
- ref/出分结果由 submit-watch / score-watch 回填本报告与状态文件。

## 提交（2026-12-25 17:29 CST submit-watch）
- kernel ibillxia/ntl-0-773-areebbb-fork-check v1 COMPLETE；核查：UTC 12-25 当日 0 发（额度 5/日）、无既有 areebbb-0.773 提交、队内最好 0.768 < 0.773。
- 已提交 ref **60438997**，2026-12-25 09:29 UTC，description "areebbb-0.773 fork 20261225"，回查 PENDING；提交后当日剩 4 发（巡查触发当日第 1 发）。
- 预期约 0.773（作者已证字节，+0.005、0.012 噪声带内）；deadline-preserve 针对 omer773 超时点，隐藏集 runtime 仍是抽签，COMPLETE 无分可能仍在。
- 分数监听 cron ntl-areebbb-60438997-score-watch（30 分钟、goal 拥有、delivery 侧边聊天）已挂；submit-watch ntl-areebbb773-submit-watch 自停。

## 出分（2026-12-26 00:59 CST score-watch 核实，00:43 巡查已先记录）
- ref **60438997** COMPLETE，publicScore **0.773**，与作者榜面 0.773 逐位一致；较提交时队内最好 0.768（posuto 0770 prequant ref 60399957）+0.005，在 0.012 噪声带内。
- 未刷新当前队内最好：siemmebrahtu 0.775 fork ref 60442519 已先 COMPLETE 0.775，队内最好已更新为 0.775、current_config 为 siemmebrahtu775 fork；本发 0.773 低于现任最好 0.002。team_best 只升不降，current_config 不回退。
- deadline-preserve 版未超时（对比 omer773 ref 60412271 COMPLETE 无分）。同字节勿重交。
- 状态文件 pending 已清、watch_submissions/seen 已记结果；分数监听 ntl-areebbb-60438997-score-watch 自停。

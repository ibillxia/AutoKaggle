# fork775siem — siemmebrahtu 0.775 fork（2026-12-25 18:43 CST 巡查）

## 触发
- 队内最好 0.768（posuto 0770 prequant ref 60399957）；areebbb773 fork ref 60438997 仍 PENDING（09:29 UTC 提交）。UTC Dec25 已交 1/5、巡查触发 1/2。
- kernels 2×100 扫（newest 10:40 UTC）+ 全量榜快照 2026-12-25T10:44:00Z（11,448 队，hidden_files/patrol_20261225_1843/lb）：ibillxia 0.768 rank870、omer 0.773 rank234、areebbb 0.773 rank248、siemmebrahtu **0.775 rank152**（末次提交 03:46 UTC）、posuto 0.768 rank1059、banany338 0.767 rank1172；≥0.774 共 230 队（多为私线/未归因）。
- siemmebrahtu《blend - siemina ntl 07 public》2026-12-25 00:42 UTC run，作者榜面已证 0.775，较队内最好 +0.007（0.012 噪声带内）、较 PENDING 的 0.773 代 +0.002。含内嵌归档单元（max cell 450146），按 biubiu 2026-12-23 放行口径（已证 + 增益≥约+0.005）自动 fork，事后汇报。

## 机制与比对
- dennis6886 V47（0.768）基 + omer 四 reader：Phi-4 / Qwen3-14B / Mistral-24B / Gemma-4 31B，权重 .14982/.12258/.2987/.2652，max_k=6 组读（ArtKoo groups-of-6）、70% 首融、native-q8 关、两大 reader 用 chesteryuan/naotaka1128 预量化 4bit 副本、supervisor 8h40m deadline 保全最后完整 stage，末步 romantamrazov sibling assignment。
- 与 areebbb773 build 仅 1/52 code 单元相同，与 posuto0781 11/52 相同——真实机制差异代，非改名/近重复。
- joey1d/ntllm-auto-siemm-0775（10:06 UTC）与 siem 原版 ipynb 字节全同（md5 8872f222cd2242b95c96735c42600223，52/52 code 单元），plain auto-fork，fork 原版。
- banany338 V24 重跑（09:08 UTC，标题仍 0.744）：51/52 code 单元与 siem 相同，唯一 code 差异 Kimi probe 0.08→0.07，markdown 自述「the 0.775 pipeline by siemmebrahtu…not scored yet」；作者榜面 0.767 末次提交 12-24 23:06 UTC 早于 run，未证变体不采，fork 已证原版。
- build/ ipynb 与原版 pull 逐字节相同（md5 一致）；metadata 只改 id=ibillxia/ntl-0-775-siemmebrahtu-fork-check、title、is_private=true，删 id_no；保留作者 byod 镜像 2757e0c7、T4、21 ds / 1 ks / 22 ms（GLM 分段 jinghengwu 三件套、class-LM sanpier/ntl-classlm-gpt4 原挂载、无 jamesliebel）。preflight 全过。

## 本轮其他候选（均未 fork）
- posuto/ntllm-0781-five-bicl-maxk6-pair-merged（08:57 UTC，宣称 0.781）：五 reader（四 bicl + olmo32）+ pair-merged + maxk6，内嵌归档 max cell 481560；作者榜面 0.768、末次提交 00:01 UTC 早于 run，宣称未证，rule6 hold（且双大 reader 隐藏集超时风险同 0772）。pull patrol_20261225_1843/pull_posuto_*。recheck if posuto board ≥0.774 且提交晚于 run。
- youdai0429/0-773 verified lab v110（09:07 UTC）、orel1986 auto-areeb-0-773（09:17 UTC）：0.773 代 lab/auto-fork，与 PENDING ref 60438997 同代，不重复；youdai 榜面 0.769、orel 0.762 均未证该字节。
- zgyyyl/ntl-0-769 fork（09:57 UTC）：作者榜面 0.756，0.769 代 plain fork，低于 PENDING 代，skip。
- mzishran bi-cluster ensemble（10:40 UTC，无宣称）：作者榜面 0.769 末次提交 12-24 17:30 UTC 早于 run，未证，skip，recheck if board ≥0.774。

## 状态
- kernel ibillxia/ntl-0-775-siemmebrahtu-fork-check v1 已 push（2026-12-25 约 18:47 CST），查 RUNNING。
- submit-watch cron ntl-siemmebrahtu775-submit-watch（30 分钟、goal 拥有、delivery 侧边聊天）：COMPLETE 且防重复/额度（UTC 日总 <5、巡查触发 <2）/队内最好 <0.775 时自动提交 -v 1，msg "siemmebrahtu-0.775 fork 20261225"，随后挂分数监听并自停；ERROR 汇报根因自停、不自动 v2。
- 预期落点约 0.775（作者已证字节、+0.007 噪声带内）；四 reader 含 Mistral-24B + Gemma-31B 两大模型，supervisor 保全降低超时全损风险，但隐藏集 runtime 仍是抽签，COMPLETE 无分可能仍在。
- ref/出分结果由 submit-watch / score-watch 回填本报告与状态文件。

## 提交（2026-12-25 18:59 CST submit-watch）
- kernel v1 COMPLETE；防重复核查无既有 siemmebrahtu-0.775 提交，UTC Dec25 总提交提交前 1/5、巡查触发 1/2，队内最好 0.768 < 0.775，三项均过。
- 已提交 ref **60442519**（2026-12-25 10:59 UTC，description "siemmebrahtu-0.775 fork 20261225"），回查 PENDING；CLI 报当日剩 3 次（总 2/5、巡查触发 2/2）。
- 预期约 0.775（+0.007、0.012 噪声带内）；隐藏集 runtime 仍是抽签（四 reader 含两大模型，supervisor 保全降全损风险但 COMPLETE 无分可能仍在）。
- 分数监听 cron ntl-siemmebrahtu-60442519-score-watch（30 分钟）已挂，submit-watch 自停。出分结果由 score-watch 回填。

## 出分（2026-12-26 00:29 CST score-watch）
- ref **60442519** COMPLETE，publicScore **0.775**，与作者榜面 0.775 逐位一致。
- 较提交时/此前队内最好 0.768 为 +0.007，仍在 0.012 噪声带内，属名义刷新；队内最好更新为 **0.775**，current_config 改为 siemmebrahtu775 fork（build ~/workspace/kaggle-ntl/fork775siem/，kernel ibillxia/ntl-0-775-siemmebrahtu-fork-check v1）。
- 状态文件 pending 已清除本条（areebbb773 ref 60438997 仍 PENDING 不受影响），watch_submissions 与 seen 已回填结果；同字节勿重交。score-watch 自停。

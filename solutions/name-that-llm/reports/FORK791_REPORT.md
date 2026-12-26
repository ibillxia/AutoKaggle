# FORK791 — posuto ntllm-0791 verified775 pair-five wcal sol

- 日期：2026-12-26
- 源：`posuto/ntllm-0791-verified775-pair-five-wcal-sol`（宣称 0.791）
- 放行：biubiu 2026-12-26 17:04 点选，原文「放行 fork posuto 0791 抢跑提交」。含内嵌 base64 归档、宣称未证，按未证本逐本放行执行；不换源（0792/0793 等更新变体不交）。

## 未证口径与风险

- 作者榜面 0.768（巡查 2026-12-26 08:43 CST 记录 rank1380，末次提交 12-25 10:00 UTC 早于该本 12-26 00:12 UTC 运行），宣称 0.791 未上榜证实。posuto 0774→0791 宣称一路抬升、榜面未动，兑现率存疑，本发为抢跑抽签票。
- 机制：verified775（siemmebrahtu 0.775 基）+ pair-five 谱系（五 bi-cluster reader 含 Olmo32 + Qwen3-14B pair reader，pair share 0.45，wcal/sol 步）；55 code 单元，52/55 与 posuto0787 相同、48/55 与 siem775 相同，内嵌归档 maxcell 450146 与 siem775 同源。
- 隐藏集超时风险高：0772 all5（ref 60406808）、omer773（ref 60412271）均隐藏集超时无分；siem775 supervisor 版成功落 0.775。五 reader + pair 更重，COMPLETE 无分可能实在。
- 队内最好 0.775（siemmebrahtu fork ref 60442519）。宣称增益 +0.016 超出 0.012 噪声带，但未证宣称不作预期；落点以出分为准。

## 版本核对与 build

- fresh pull（2026-12-26 17:05 CST）ipynb md5 `c027fede712c38da1f517d653a37b7b7`，与巡查拉取（patrol_20261226_0843）逐位一致，作者未更新版本；metadata 仅 model_sources 排序差异。59 单元 / 55 code，maxcell 450146。
- build/ ipynb 零改动（md5 同上）；metadata 只改 id=`ibillxia/ntl-0-791-posuto-fork-check`、title、is_private=true，删 id_no；保留作者 byod 镜像 2757e0c7、T4、internet=false，22 ds / 2 ks / 22 ms（GLM 分段 jinghengwu 三件套、class-LM sanpier/ntl-classlm-gpt4 原挂载、无 jamesliebel；kernel_sources estopadilla/ntl-glm-prefix-ab、zehaozhao/ntl-prequant-olmo 原版）。
- preflight 全过：22/22 dataset 存在性核查通过，2 个 kernel source 存在，静态检查（镜像/GPU/internet/挂载）通过。push 前我方无在跑 batch GPU kernel。

## 提交

- kernel `ibillxia/ntl-0-791-posuto-fork-check` v1 私有已 push（2026-12-26 约 17:10 CST），push 后数分钟仍 QUEUED。
- 提交监听 cron `ntl-posuto791-submit-watch` 已挂（goal 拥有、15 分钟、delivery 侧边聊天）：COMPLETE 后核当日 UTC 额度（push 时 5/5、巡查触发 0/2）与防重复，自动提交 `posuto-0.791 fork 20261226`、回查 ref、转分数监听 `ntl-posuto-<ref>-score-watch` 并自停；ERROR 汇报根因自停、不自动 v2。
- ref：**60498125**，2026-12-26 19:49 CST（11:49 UTC）提交，description `posuto-0.791 fork 20261226`，回查 PENDING。kernel 同轮查得 COMPLETE；提交前核对无 posuto-0.791 既有提交、当日 UTC 已用 0/5，提交后剩 4 次（CLI 回报）。
- 分数监听 cron `ntl-posuto-60498125-score-watch` 已挂（goal 拥有、30 分钟、delivery 侧边聊天 efeb4e8c-185b-441a-bc1f-3804a9e3420f）；提交监听 `ntl-posuto791-submit-watch` 自停。宣称 0.791 仍未证（巡查 18:43 CST 作者榜面升至 0.775，非本本已证），五 reader + pair 隐藏集超时风险不变；同字节不重交、不换源。

## 出分结果（2026-12-27 02:29 CST 查）

- ref 60498125 **COMPLETE，publicScore 0.760**（未超时，有分）。
- 与队内最好 0.775（siemmebrahtu fork ref 60442519）差 **−0.015**，超出 0.012 噪声带，属实质低于队内最好，**未刷新**；与宣称 0.791 差 −0.031，宣称未兑现。
- team_best 保持 0.775，current_config 不变；pending 已清除 ref 60498125，seen 与 watch_submissions 已回填。同字节不重交、不换源。

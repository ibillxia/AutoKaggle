# 等权 siem775 变体报告

- 用户指令：biubiu 2026-12-28 15:10「继续探索更佳方案」；15:16「预期提升超过0.002就可以提交，不用超过0.005」。
- 探索报告：~/workspace/kaggle-ntl/work/EXPLORE_20261228.md（推荐候选，预期中心 ≈0.780，0.778–0.782，噪声带 0.012，无证据高于现任 gate780，价值在 supervisor 保全基座）。
- 变体：siemmebrahtu 0.775 管线单变量改四 bi-cluster reader 权重为等权 0.209075×4（总和 0.8363 不变）；与 siem775 原版逐单元比对 55 单元仅 cell 8 一行权重不同，其余逐字相同。
- build：fork780eq-siem/build/（blend-siemina-ntl-07-equal-readers.ipynb + kernel-metadata.json，id ibillxia/ntl-0-780-eq-siem-variant，私有，无 id_no，保留 siem byod 镜像 2757e0c7、T4、jinghengwu GLM 分段、无 jamesliebel）。
- kernel v1 已 push（2026-12-28 约 15:20 CST），状态 QUEUED；提交监听 cron ntl-eqsiem-submit-watch（15 分钟）接续：COMPLETE 后核额度/防重复提交 "siem775-eq variant 20261228" 并转分数监听；ERROR 汇报自停、不自动 v2。
- 队内最好 0.780（gatewood fork ref 60552876）；UTC 12-28 额度已用 0/5。
- 门槛更新：巡查 cron ntl-frontier-watch 第 6 条已改为预期/已证提升 >0.002 自动跟进（证据要求不变，未证宣称仍停手），回读核对完成。
- 2026-12-28 提交：kernel v1 COMPLETE，无既有 siem775-eq 提交，UTC 当日额度充足，已提交 ref 60604785（2026-12-28 08:34 UTC，description "siem775-eq variant 20261228"），回查 PENDING，剩余额度 4 次；预期中心 ≈0.780（0.778–0.782），队内最好 0.780，噪声带 0.012；分数监听 ntl-eqsiem-60604785-score-watch（30 分钟）接续，提交监听自停。
- 2026-12-29 01:29 CST 出分：ref 60604785 COMPLETE publicScore **0.764**，较队内最好 0.780（gatewood fork ref 60552876）**−0.016**，超出噪声带 0.012；较 siemmebrahtu 0.775 基座 −0.011，低于预期中心 ≈0.780（0.778–0.782）。**未刷新队内最好**，team_best 仍 0.780、current_config 不变（gatewood780）；等权移植在 siem 基座上未兑现 gatewood 等权收益，同字节勿重交。状态文件 pending 已清除该项、seen/watch_submissions 已回填，分数监听自停。

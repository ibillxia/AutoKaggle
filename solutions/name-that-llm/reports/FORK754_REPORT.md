# fork754 巡查报告（2026-12-18 18:43 CST）

## 背景
- 队内最好 0.744（ref 59942286，榜面 rank 665/10,201）。
- paysis 0.752 fork ref 60035256 已 COMPLETE 无分：隐藏集超时（errorDescription='submission notebook exceeded the allowed runtime'），team_best 不变。同字节勿重交。
- 本 UTC 日已提交 1 次（巡查 1/2），额度余 4（提交前）。

## 本轮发现
- 搜索 0753–0758/0-753/0-755 无新宣称；0-754 命中 kozykappa《[LB 0.754] NTL | Qwen3.8-27B NF4 Weight 2.20》（2026-12-18 02:23 UTC 运行），作者榜面 0.754 rank 109、末次提交 02:25 UTC，与 kernel 运行吻合——同字节同镜像已榜面出分。
- areebbb/0-752 新版（10:29 UTC）同为 r27 w2.2、换 docker de153e6d，但其榜面 0.752 提交（03:02 UTC）早于该版本，未证；alaricer q38r4-w220 未出分（榜面 0.744）。取已证的 kozy 版。
- cosmorin 0.747 lab 系列、katsudonchan 0.748、gatewood 0.745 均低于 0.754 代，不 fork。

## 逐单元比对
- kozy754：51 代码单元，50 与 paysis pub27lp20 哈希相同，唯一差异 r27 reader 权重 2.0→2.2（cell 20）。相对现任 aik 0.744 为真实代际差异（新增 Qwen3.8-27B NF4 reader stage）；相对 paysis 为参数微调，但作者已榜面证 0.754，且正是 paysis 超时后需要的已证版本（类比 0.743 代 banany 换镜像重试）。
- metadata 与 paysis 完全一致：byod docker 2757e0c7、19 datasets（jinghengwu GLM 三件套、sanpier/ntl-classlm-gpt4、nischaydnk 27B 四分片，无 jamesliebel），preflight 全 OK。

## 动作
- fork754/build：ipynb 零改动（md5 c051d892… 与原版一致），metadata 仅改 id/title/私有、删 id_no、清 keywords。
- push kernel ibillxia/ntl-0-754-kozy-fork-check v1，COMPLETE 后提交 ref **60057724**（2026-12-18 10:49 UTC，PENDING），当日剩余额度 3 次；本 UTC 日巡查提交 2/2（已满）。
- 已挂分数监听 cron ntl-kozykappa-60057724-score-watch（30 分钟，PENDING 静默，出分汇报并自停）。

## 预期落点
- 作者榜面 0.754，相对队内最好 +0.010，在 0.012 噪声带内但为已证同字节代际；主要风险仍为隐藏集运行时（paysis 同镜像同管线刚超时，kozy 同镜像已出分，运行时有方差）。
- 全量榜 leaderboard_20261218_1843.zip：榜首 0.842，≥0.754:110、≥0.752:225、≥0.745:405、≥0.744:1,275；ratstar216 0.757 / yukitake93 0.755 仍无公开本。

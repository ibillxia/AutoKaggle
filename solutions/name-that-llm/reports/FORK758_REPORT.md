# fork758 — wellkilo Kimi 0.08 + ATLAS (2026-12-22 04:43 CST patrol)

- Discovery: title claim was only [LB 0.757], but author board newly rose to **0.758 rank155/10,803** (last submission 2026-12-21 11:51 UTC, 20 min after this notebook ran 11:31 UTC; previous LB snapshot 18:44 UTC still showed 0.757/last-sub 02:57, 20:44 UTC snapshot shows 0.758 — the 11:51 submission boarded in between). Team best before: 0.757 (marat fork ref 60209823 COMPLETE).
- Scan: kernels dateRun page-size 100 (latest 20:40 UTC Dec21) + search 0758/0.758/0759/0.759/0760/0.760/0761/0.761/0762/0.762: no new title claim >=0.758 (vkmxoa 0758/0761/0762 old Dec19, author board 0.754 unproven). New runs since 18:24 UTC: adityasharma926 (not on board), evgendvorkin rerun (board 0.757), lucifer19 Apex rerun (0.754), banany 0.754 rerun (board 0.757), akibshaikh07 hidden-signature (0.737) — none above team_best.
- LB cross-check vs 18:44 UTC snapshot: 10 teams newly crossed >=0.758 (incl. redappleeeee 0.773, l1ghtsource/chaojiwudiwujie 0.760, stricksin 0.759); checked each for public competition notebooks — only wellkilo has one, rest are private lines (record only). LB top 0.844, >=0.758:178, >=0.757:410, >=0.756:636; our rank 303/10,803 at 0.757.
- Byte comparison: wellkilo 35 code cells, compact repackaging (ntl_guard wall-clock + ntl_pipeline.py writefile) vs lightning756/marat757 expanded 46/47 cells; 12 cells hash-identical, most others differ by trailing newline/packaging. Real mechanism diffs vs 0.756/0.757 line: Kimi PROBE_WEIGHT 0.10 -> **0.08**, cross-review weight 0.30 -> **0.32**, and **no Flash Morphology Gate** (marat's gate absent). Same 19 datasets (jinghengwu GLM segs, sanpier/ntl-classlm-gpt4, no jamesliebel), same 20 model sources, byod docker fc720c15 (author's own image, kept), T4.
- Fork: ipynb zero-change (md5 ca5fa6fc893facead9d8cc00b230cf5e both), metadata id/title/private only + id_no deleted; preflight ALL_OK (preflight.txt). v1 push COMPLETE but submit 400 because original enable_internet=true; set enable_internet=false (required for code submission, same as fork757 build), v2 COMPLETE, submitted.
- Kernel ibillxia/ntl-0-758-wellkilo-fork-check v2; submission **ref 60236279 PENDING** 2026-12-21 20:51 UTC, 3 submissions remaining that UTC day, patrol submissions 2/2 UTC Dec21.
- Expected landing: author proven 0.758, +0.001 vs team_best — well inside 0.012 noise band; may land 0.755-0.758. Value is following the proven board generation, not a generational jump.
- Score-watch cron ntl-wellkilo-60236279-score-watch (30m, goal-owned).

## 出分结果（2026-12-22）

- ref **60236279** COMPLETE **0.757**，与队内最好持平，宣称 +0.001 未兑现，未刷新。同字节勿重交。

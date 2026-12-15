# fork743b 备置报告（2026-12-16 02:43 CST 巡查）

## 背景
- lightningv08 0.743 fork ref 59911006 COMPLETE 无分：隐藏集 `submission notebook exceeded the allowed runtime`。队内最好仍 0.737（rank 881/9,732）。
- 本 UTC 日（2026-12-15）巡查提交已用满 2/2（59894549、59911006），本轮不得提交；额度 2026-12-16 08:00 CST 刷新。

## 本轮扫描
- dateRun top100 + 标题搜索 0.744/0.745/0.746/0744/0745：无宣称 >0.743 的公开本。
- 全量榜：榜首 0.842 私线；≥0.745:122、≥0.744:138、≥0.743:276（上轮 203，同代簇膨胀）、≥0.741:408。lightningv08 0.743 rank143；banany338 榜面升至 0.743 rank205（末次提交 2026-12-15 08:59 UTC）；areebbb 0.743 rank235。

## 关键比对
- banany338/name-that-llm-0-743-small-experiments-explained（运行 2026-12-15 08:58 UTC，与其 08:59 UTC 出分 0.743 的提交吻合）：代码单元与我方已超时的 lightningv08 fork build 50/50 哈希全同、位置全同；挂载集相同（13 datasets、estopadilla/ntl-glm-prefix-ab、20 models，仅顺序不同）。唯一实质差异：docker_image digest——banany `fc720c15…`（已榜面出分）vs 我方/lightningv08 `2757e0c7…`（隐藏集超时）。
- areebbb/0-743-every-model-leaves-a-fingerprint：51 单元、47 与 base 全同，docker `de153e6d…`，亦已出分 0.743；作备选源。

## 备置动作
- fork743b/build：banany ipynb 零改动，metadata 仅改 id/title/私有、删 id_no，保留 banany docker 镜像。
- 已 push kernel ibillxia/ntl-0-743-banany-fork-check v1，状态已 COMPLETE（2026-12-16 02:48 CST 查），可直接提交。
- 待 kernel COMPLETE 且 UTC 日刷新（08:00 CST 后巡查）：提交 `kaggle competitions submit name-that-llm -k ibillxia/ntl-0-743-banany-fork-check -v 1 -f submission.parquet -m "banany338-0743 fork 2026-12-16"`，回查 ref，挂分数监听。
- 预期落点：作者榜面 0.743，相对队内最好 +0.006，在 0.012 噪声带内；主要风险仍是隐藏集运行时（换已出分镜像是对症重试，非同字节重抽——代码同、镜像不同）。

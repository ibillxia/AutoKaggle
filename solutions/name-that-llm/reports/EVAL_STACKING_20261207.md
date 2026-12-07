# 生产 stacking：eval 集 600 行中期复跑裁决（2026-12-07）

## 结论先行

**五组裁决全是「证据不足」（INSUFFICIENT）——既非 GO，也非可认证 NO-GO。**

280 行首轮的方向强负（Δ −0.046～−0.057）到 860 行已基本消失：主组 Δ −0.0022，另四组 Δ 全为正（+0.0044～+0.0197），但五组 bootstrap CI 全部跨零。预注册的「600 行时点估计仍 ≈−0.05 则转可认证 NO-GO」**没有发生**。280 行的强负信号很可能是小样本噪声（去 sonnet-5 行后主组 Δ 即翻正到 +0.0158）。

**下一步：eval 累计到 1,200 行时定案复跑（自动触发）。此前不投 GPU、不组装 rehearsal、不提交。**

## 设计（与首轮同协议，见 work/EVAL_STACKING_20261205.md §2）

- eval 集：proxy 生成 860 行，12/18 标签在场；成员由 kernel `ibillxia/ntl-eval-member-cache` v2 在 fake test = 全部 eval 行上捕获，成员未在 eval 行上拟合（eval 文本与官方 train、公开池均 0 精确重叠）。
- 对照 = 等权几何融合与加权几何融合中较强者；实验 = LR stacker 吃成员 log 概率；GroupKFold by prompt_id 嵌套评测；GO 门：Δ ≥ +0.005 且 bootstrap 95% CI 全在 0 上且 24 种子均值 > 0；NO-GO：CI 全在 0 下。
- 部分诚实性说明：池训成员见过同一 prompt 的其他标签段落（272 个 eval prompt 均在池 panel 内，平均每 prompt ~14.3 标签 / ~15.9 段落）；subset BA（12 类）相对完整 18 类 LB 天然偏乐观。

## 执行过程（据实记录）

- kernel v2 推于 2026-12-07 04:47 UTC，COMPLETE 于 11:34 UTC（约 6.8h，超 3–4h 预期；其间 Kaggle API 403 故障约 15 分钟，下载重试后成功）。10 个成员文件各 860 行，manifest 校验通过。
- `eval_run_v2.py` 在约 6227s（跑完 3/5 组）时被运行环境重启打断，`results_v2.json` 未生成。接续方案：写 `eval_run_v2_resume.py`（原脚本前缀 + 接续段），先用已落盘 OOF 复算前两组 bootstrap——与中断日志逐位一致（CI、P、seed24 均 4 位小数吻合），证明随机数状态回放正确——再只跑剩下两组敏感性。接续跑 rc=0，耗时 4267s。
- 中途修过一个解析 bug：`_parse_verdict` 原按固定行偏移取 geo/stacker 行，被 sklearn 警告行插队打断，改为按内容检索后通过。

## 五组裁决数字

| 组 | stacker | 对照 | Δ | bootstrap 95% CI | P(Δ>0) | 24 种子 | 定档 |
|---|---|---|---|---|---|---|---|
| main（16 LP + gsq） | 0.7378 | 0.7400 | −0.0022 | [−0.0480, +0.0408] | 0.453 | −0.0027±0.0022，3/24 正 | INSUFFICIENT |
| supp（+v1_post） | 0.7476 | 0.7432 | +0.0044 | [−0.0312, +0.0395] | 0.604 | +0.0066±0.0024，24/24 正 | INSUFFICIENT |
| supp full18 特征 | 0.7629 | 0.7432 | +0.0197 | [−0.0318, +0.0684] | 0.771 | +0.0193±0.0027，24/24 正 | INSUFFICIENT |
| main 去 sonnet-5（11 类） | 0.7887 | 0.7729 | +0.0158 | [−0.0117, +0.0441] | 0.869 | +0.0185±0.0026，24/24 正 | INSUFFICIENT |
| main 去 gpt-6-astra（11 类） | 0.7503 | 0.7459 | +0.0044 | [−0.0406, +0.0481] | 0.587 | +0.0061±0.0022，24/24 正 | INSUFFICIENT |

对照强度：主组等权几何 0.7400 强于加权 0.7239；补充组加权 0.7432 强于等权 0.7395。

## 解读

- **主组归零是最大信息**：280 行 Δ −0.05 → 860 行 Δ −0.0022。stacking 在 eval 面上没有可证的伤害，也没有可证的收益。
- **方向一致偏正但证据弱**：除主组外四组 Δ 全正、24 种子 24/24 正，但 bootstrap CI 半宽仍 ~±0.04，全部跨零。24 种子全正与 CI 跨零并存，说明组内差异小而 prompt 间差异大——这正是 280 行时 CI 半宽 ±0.067、600 行时 ±0.044 的功效问题，到 1,200 行半宽约 ±0.037，若点估计不动仍可能判不下来。
- **sonnet-5 行是 280 行负信号的可能来源**：去掉 sonnet-5 行后主组 Δ +0.0158（五组最大），P(Δ>0)=0.869。sonnet-5 仍暂停生成、保真未定位，其行在 eval 里占比小但影响方向。
- **full18 特征版 Δ 最大（+0.0197）但同样跨零**：不要据此改方向，它只是 18 维特征比 12 维 subset 特征多吃了信息，CI 仍宽。

## 资产

- `work/eval_stacking/results_v2.json`（五组全量数字）、`work/eval_stacking/eval_run_v2_resume.py`（接续脚本）、`work/eval_cache_build_v2/eval_v2.log`（中断前 3 组）、`work/eval_cache_build_v2/eval_v2_resume.log`（接续全程）、`work/eval_cache_v2/member_cache/manifest.json`。
- 生产参考点 subset BA（12 类，偏乐观）：s10_final 0.7654、v1_post 0.7566、apex_final 0.7356。

## 待办

- eval 累计 1,200 行时定案复跑（cron 自动触发，同协议；届时 CI 半宽约 ±0.037）。
- 若定案仍 INSUFFICIENT：stacking 线按「无 LB 可验证提升」处理，不再为它投 GPU；35h 真 OOF 路仍未被点选。

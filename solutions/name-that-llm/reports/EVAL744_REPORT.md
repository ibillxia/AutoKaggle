# eval744 捕获报告（2026-12-17）

## 任务与口径

- 模型：aikhmelnytskyy 0.744 fork（fork744/build，榜面 0.744）全管线，fake test = proxy eval 1,949 行（`r2proxy/all_generations.csv` split=eval 且 ok），标签留本地未入 kernel。
- kernel：`ibillxia/ntl-eval744-capture` v1，2026-12-17 06:46 UTC push、约 12:18 UTC COMPLETE，运行时长约 **5 小时 32 分**（日志总时长 19,912s）。未提交比赛。
- 接线：cell 4 rehearsal 替换为 eval 注入（私有数据集 `ibillxia/ntl-eval744-fake-test` 挂载 id+text，内嵌 blob 超 1MB kernel 上限故改挂载），FAST_COMMIT=False，GLM/Kimi/ATLAS/class-LM 全开；末尾捕获 cell 落盘预测与概率。挂载/docker 与 fork744 完全一致（15+1 datasets、20 models、byod 9a6bcfda…）。
- **口径限制**：eval 只覆盖 18 类中 11 主标签（+sonnet-5 9 行），下述 balanced accuracy 为 11 类口径，**不可与榜面 0.744 直接比**；eval 标签为 proxy 生成，保真分档不一，低保真标签 recall 须打折看。概率矩阵为 final-logits（ATLAS/tie-break 前的基座概率，与最终预测 argmax 一致率 84.4%），badcases 的 top-3/true 概率按此口径。
- 日志：`eval744/kernel.log`。阶段耗时（日志时间戳）：基座成员（l24 五成员+GSQ 27B+native folds）约 0–9,395s；GLM streamed+paired 约 9,402–13,796s（int4 835s、flash/paired 至 13,794s）；Kimi reader 约 13,807–17,802s（4,003s）；ATLAS 83s；tie-break 30min 硬限触发（olmo2_7b 只完成 4/5 folds，其余齐全，house-zero 改 3 行、tie-break 改 2 行，管线完整性基本无损）。

## 结果总览

- **11 类 balanced accuracy = 0.6821**（1,940 行；错误 616 行，含 sonnet-5 共 621 行进 badcases.csv）。
- sonnet-5 单列：9 行 recall 0.444（4/9），误判 fable-5×2、glm-5.3-flash×2、opus-4-6×1，不计入 BA。保真 ratio 0.122，此行无参考价值。

## 逐标签 recall

| label | n | recall | 保真 ratio | 分档 | 基座平均置信度 |
|---|---|---|---|---|---|
| gpt-6-astra | 156 | 0.904 | 0.858 | 直接 | 0.860 |
| gemini-3.1-pro-preview | 178 | 0.837 | 0.974 | 直接 | 0.857 |
| claude-opus-4-6 | 194 | 0.814 | 0.739 | 需注意 | 0.758 |
| claude-opus-5 | 190 | 0.795 | 0.883 | 直接 | 0.788 |
| gpt-5.5 | 144 | 0.722 | 0.98 | 直接 | 0.691 |
| gpt-5.6-luna | 167 | 0.695 | 2.093 | 直接 | 0.700 |
| claude-opus-4-8 | 193 | 0.694 | 0.482 | 需注意 | 0.680 |
| gemini-3.8-flash | 194 | 0.619 | 0.723 | 需注意 | 0.649 |
| gemini-3.6-flash | 190 | 0.579 | 0.75 | 需注意 | 0.680 |
| gpt-5.6-sol | 167 | 0.437 | 0.889 | 直接 | 0.611 |
| gpt-5.6-terra | 167 | 0.407 | 0.836 | 直接 | 0.578 |

## 混淆矩阵（计数，行=true，列=pred；→其他7类为 pred 落在 eval 未覆盖的 7 类）

| true \ pred | c-opus-4-6 | c-opus-4-8 | c-opus-5 | g-3.1-pro-preview | g-3.6-flash | g-3.8-flash | 5.5 | 5.6-luna | 5.6-sol | 5.6-terra | 6-astra | →其他7类 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-opus-4-6 | 158 | 7 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 27 |
| claude-opus-4-8 | 13 | 134 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 42 |
| claude-opus-5 | 2 | 0 | 151 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 1 | 34 |
| gemini-3.1-pro-preview | 6 | 4 | 0 | 149 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 11 |
| gemini-3.6-flash | 5 | 4 | 0 | 19 | 110 | 20 | 0 | 1 | 0 | 0 | 0 | 31 |
| gemini-3.8-flash | 4 | 4 | 1 | 7 | 18 | 120 | 0 | 2 | 0 | 2 | 0 | 36 |
| gpt-5.5 | 0 | 0 | 0 | 0 | 0 | 0 | 104 | 2 | 13 | 8 | 0 | 17 |
| gpt-5.6-luna | 1 | 0 | 0 | 0 | 0 | 0 | 3 | 116 | 14 | 6 | 16 | 11 |
| gpt-5.6-sol | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 45 | 73 | 10 | 21 | 9 |
| gpt-5.6-terra | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 37 | 26 | 68 | 14 | 10 |
| gpt-6-astra | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 4 | 1 | 141 | 4 |

## 混淆矩阵（行归一化）

| true \ pred | c-opus-4-6 | c-opus-4-8 | c-opus-5 | g-3.1-pro-preview | g-3.6-flash | g-3.8-flash | 5.5 | 5.6-luna | 5.6-sol | 5.6-terra | 6-astra | →其他7类 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-opus-4-6 | 0.81 | 0.04 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.14 |
| claude-opus-4-8 | 0.07 | 0.69 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.22 |
| claude-opus-5 | 0.01 | 0.00 | 0.80 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.00 | 0.01 | 0.01 | 0.18 |
| gemini-3.1-pro-preview | 0.03 | 0.02 | 0.00 | 0.84 | 0.02 | 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.06 |
| gemini-3.6-flash | 0.03 | 0.02 | 0.00 | 0.10 | 0.58 | 0.10 | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.16 |
| gemini-3.8-flash | 0.02 | 0.02 | 0.01 | 0.04 | 0.09 | 0.62 | 0.00 | 0.01 | 0.00 | 0.01 | 0.00 | 0.19 |
| gpt-5.5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.72 | 0.01 | 0.09 | 0.06 | 0.00 | 0.12 |
| gpt-5.6-luna | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | 0.69 | 0.08 | 0.04 | 0.10 | 0.07 |
| gpt-5.6-sol | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.05 | 0.27 | 0.44 | 0.06 | 0.13 | 0.05 |
| gpt-5.6-terra | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.07 | 0.22 | 0.16 | 0.41 | 0.08 | 0.06 |
| gpt-6-astra | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.03 | 0.01 | 0.90 | 0.03 |

## 主要混淆方向（top 12）

| true | pred | n |
|---|---|---|
| gpt-5.6-sol | gpt-5.6-luna | 45 |
| gpt-5.6-terra | gpt-5.6-luna | 37 |
| gpt-5.6-terra | gpt-5.6-sol | 26 |
| gemini-3.6-flash | kimi-k3 | 23 |
| gemini-3.8-flash | gemini-3.7-flash | 22 |
| gpt-5.6-sol | gpt-6-astra | 21 |
| gemini-3.6-flash | gemini-3.8-flash | 20 |
| gemini-3.6-flash | gemini-3.1-pro-preview | 19 |
| gemini-3.8-flash | gemini-3.6-flash | 18 |
| gpt-5.6-luna | gpt-6-astra | 16 |
| claude-opus-4-8 | claude-sonnet-5 | 16 |
| gpt-5.6-terra | gpt-6-astra | 14 |

## Badcase 定性归因（全量见 eval744/badcases.csv，621 行）

- **GPT 5.6 兄弟内混淆是最大块**：sol→luna 45、terra→luna 37、terra→sol 26、sol→astra 21、luna→astra 16、luna→sol 14，合计约 159 行，占全部错误约 26%。sol/terra recall 仅 0.437/0.407，但两者保真 ratio 0.889/0.836 属直接档——**这不是样本问题，是模型真分不开**。代表例 e0090（sol→luna，Casimir effect 开头）、e0102（terra→luna，Hammurabi）、e0098（terra→sol，Champollion）：均为流畅的百科式短文，无格式指纹，基座 true 概率中位约 0.19–0.24，属真兄弟混淆。长度有弱信号：sol 误判行词数中位 97 vs 判对 145；luna 误判 69 vs 判对 109——短文本更易被吸进 luna。terra 无此规律（105 vs 92.5）。
- **Gemini flash 系**：3.6→kimi-k3 23、3.8→3.7-flash 22、3.6→3.8 20、3.6→3.1-pro 19、3.8→3.6 18。3.6/3.8 保真 0.750/0.723 为需注意档，recall 0.579/0.619 部分是样本拖累；但 3.8→3.7（eval 无 3.7 真标签）与 3.6→kimi 是模型把 flash 文本判给邻近类，代表例 e0056（3.6→kimi，第一人称抒情体）、e0059（3.8→3.7，anātman 学术体）——文体偏离 flash 典型形态时易漂移。
- **Claude 系整体最稳**：opus-4-6 0.814、opus-5 0.795；opus-4-8 recall 0.694 且保真仅 0.482（全场最低），其 59 行错误中 42 行落入其他 7 类（sonnet-5 16、fable-5 等）——**先怀疑样本本身不像 opus-4-8**，不宜据此调模型。
- **astra 与 3.1-pro 是强项**：recall 0.904/0.837，保真直接档，可信。
- 错误行基座 true 概率中位 0.179、top1 中位 0.542：多数错误是模型有把握地判错（真混淆/样本漂移），不是临界抖动，靠阈值微调救不回多少。

## 结论与局限

- 0.744 管线在 proxy eval 11 类上 BA 0.682；与榜面不可比（类别覆盖、proxy 标签、prompt 分布均不同）。结构性短板集中在 GPT 5.6 三兄弟（sol/terra/luna 互混）与 Gemini flash 系；Claude/astra/pro 稳定。
- 局限：eval 无 glm/kimi/qwen/3.7/fable 真标签，这些类的 recall 无从评估，pred 落入其他 7 类共约 230 行无法区分对错方向；proxy 保真使低档标签 recall 系统性低估；单次捕获无重复，逐标签 recall 的抽样误差约 ±0.03–0.04。

## 下一步迭代方向（按证据强度排序，只建议不开实验）

1. **GPT 5.6 兄弟专项 tie-break/校准**（证据强）：sol/terra/luna 互混约 159 行、保真直接档、true 概率不低（中位约 0.2），是离线可测的最大增益池。若能把 sol/terra recall 各抬 0.05，11 类 BA 约 +0.009——但榜面增益须打折，0.012 噪声带内单发不可验证，须靠机制合理性+离线配对证据决策。train_sup 补量优先 sol/terra/luna 三标签的同 prompt 配对行（现有 train_sup 5,591 行中此三类配对结构最有价值）。
2. **Gemini flash 系校准**（证据中）：3.6/3.8 互混+漂移 kimi/3.7 约 102 行，但保真需注意档，先等保真定位（em-dash/词数形态）再决定是否调模型；train_sup 中 3.8 行暂缓并池的既有处置维持。
3. **opus-4-8 不调模型、先修样本**（证据强）：保真 0.482，recall 低估成分大；任何针对 opus-4-8 的校准都可能是在拟合 proxy 噪声。
4. **成员级概率捕获做 stacking 复检**（证据弱-中）：本次只拿到基座 final-logits；stacking 已于 12-09 定案关闭（主组 Δ−0.0018），新骨架成员结构不同，理论上可复检，但单次捕获 5.5h GPU、且旧证据为负，优先级最低，除非有新的成员多样性假设。
5. **扩 eval 覆盖**（基础设施）：glm/kimi/qwen/3.7/fable 无 eval 真标签是当前评估盲区；月刷新后（2027-01-03）proxy 攒量若恢复，优先补这几类的 eval 行（受模型目录可用性限制），否则下一代管线的增益无法离线归因。

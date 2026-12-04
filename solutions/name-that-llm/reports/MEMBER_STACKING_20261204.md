# 生产成员 OOF 缓存 + Stacking 裁决（2026-12-04）

批准依据：biubiu 2026-12-04 10:03 CST 点选（修正版「生产成员 OOF 缓存」kernel，只落盘成员级小 .npy、避开 684 改向教训；拿到生产成员 OOF 后同协议重训 stacker 裁决，GO 才组 rehearsal）。

## 0. 结论先行

- **缓存 kernel 机械层面完全成功**：全部预定捕获点落地，2,699 行、ids 与 train 断言一致、概率行和校验全过，总输出 17MB（其中捕获文件 <1MB）。
- **但裁决前提被实测推翻：生产 prefit 成员按设计就是含 train 拟合的**（tfidf 组件在 train 上 BA 恰为 1.0000、svc4 0.9989、native 0.9007）。单趟全量 train 运行拿到的成员流对 train 是 in-sample 的，**不存在可认证的诚实多成员集合**（唯一可能 train 全留出的只有 GSQ 一个成员，单成员无从 stacking）。因此本轮 stacker 裁决只能作**描述性参考、不可认证**；且即便在这种被记忆污染、天花板 ≈1.0 的流上，LR stacker 也**没有**跑赢几何对照（两组均 NO-GO）。
- **rehearsal 未组装**（GO 门未过）。要拿到真正的生产成员 OOF，唯一路径是按 prompt 分组的 K 折**全管线重训**（每折用 4/5 train 重拟合 prefit/V1 头再预测留出折），约 5 × 7h ≈ 35h GPU，超出本周余量，须用户另行决定。

## 1. 缓存 kernel

- slug：`ibillxia/ntl-0-730-member-cache`（私有）。基座 = fork730 源 ipynb；metadata 数据集源取 fork730nc 基底（jinghengwu 三件套，全程无 jamesliebel 数据集源；ipynb 内的 mirror 排序键已同步改名）。
- **v1 是冒烟空跑（4 分钟 COMPLETE、无缓存产出）**：cell 7 的 rehearsal 块在 `if not FAST_COMMIT:` 门内，手动运行 FAST_COMMIT=True 被整段跳过——正是任务书点名要避开的坑、也是斜坡 rehearsal 当年的根因。v2 在 cell 1 强制 `FAST_COMMIT=False` 后重推，全管线真跑。
- **v2 COMPLETE**：2026-12-04 02:10 UTC push，07:22 UTC 终态，墙钟约 7h12m。本周 GPU 累计估算 ≈13.3h / 30h（此前 ≈6h + v1 冒烟 0.07h + v2 7.2h），余 ≈16.7h。
- 捕获方式：patch S10 `infer.py`（LP 组件 dict 在 blend 前逐个落盘、blend/GSQ/native 五折/s10 final 各一份）、patch V1 stage（PB115/legacy54 头 logp、ramp 前后 post 各一份）、patch apex（refined 与排版后 final 各一份）；全部 env 门控、只写 `/kaggle/working/member_cache` 小文件；**无任何 working 目录改向**（gsq_work/native_work 保持 /kaggle/temp 默认）。
- GPU 预检（push 前）：自有 RUNNING batch GPU 会话 0 个；数据集挂载按 fork730nc 的 jinghengwu 口径。

## 2. 捕获清单与成员单分（train 帧，2,699 行）

| 流 | 来源阶段 | BA | 口径 |
|---|---|---|---|
| tfidf / svc4 / distort | S10 prefit core | 1.0000 / 0.9989 / 0.9956 | **in-sample**（prefit 含 train 拟合，实测坐实） |
| q14v5(+gauss,+twin) | S10 编码器 | 0.8926 / 0.9259 / 0.8974 | **in-sample**（同上） |
| q8v5(+gauss,+twin) | S10 编码器 | 0.8651 / 0.9059 / 0.8748 | **in-sample** |
| ll8v5(+twin) | S10 编码器 | 0.9300 / 0.9230 | **in-sample** |
| n14b_clean(+twin) | S10 编码器 | 0.8811 / 0.8863 | **in-sample** |
| q25_14(+twin) | S10 编码器 | 0.8607 / 0.8633 | **in-sample** |
| deb | S10 编码器 | 0.8407 | **in-sample** |
| s10_blend（组件几何 blend） | S10 | 0.9826 | in-sample（融合，非成员） |
| gsq | S10 GSQ 段 | 0.7836 | 唯一可能 train 全留出（120k 池自训头；无法在本轮内完全坐实） |
| native_mean（五折均值） | S10 native 段 | 0.9007 | **in-sample 风险**（>0.85 阈值触发重分类） |
| s10_final（+GSQ+native 后） | S10 出口 | 0.9737 | in-sample（参考值） |
| pb115 / legacy54（选中行） | V1 头 | —（仅 1,079 选中行有值） | **in-sample**（本轮 heads 拿 train 自拟合） |
| v1_post（ramp 后）/ preramp | V1 出口 | 0.9703 / 0.9703 | in-sample（参考值） |
| apex_refined / apex_final | apex | 0.9744 / 0.9703 | in-sample（参考值） |

产物：`work/member_cache/`（10 个 .npz + manifest.json）；原始整包在 `work/member_cache_raw/`（17MB）。manifest 内含逐文件形状与行和极值（全部概率流 rowsum ∈ [0.99999982, 1.00000024]）。

## 3. Stacker 裁决（阶段一同协议，描述性、不可认证）

协议：LR stacker 吃成员 log 概率，嵌套 GroupKFold-5 by prompt_id cross-fit（C 与几何权重只在内层/训练部选）；对照 = 等权与加权几何融合取强者；配对 bootstrap 2,000 次 + 每 prompt 2 条 × 24 种子。

| 组 | 成员 | 几何等权 | 几何加权（对照） | stacker | Δ | bootstrap 95% CI | 24 种子 | 裁决 |
|---|---|---|---|---|---|---|---|---|
| 主组 | 16 个 S10 组件 + gsq | 0.9793 | 0.9989 | 0.9981 | **−0.0007** | [−0.0026, +0.0009] 跨零 | −0.0010（3/24 正） | **NO-GO** |
| 附带组 | 主组 + v1_post | 0.9833 | 1.0000 | 0.9978 | **−0.0022** | [−0.0041, −0.0007] 全负 | −0.0023（0/24 正） | **NO-GO** |

读法：在成员流已被记忆抬到天花板（对照本身 0.9989–1.0000）的口径下，stacker 连描述性优势都没有；这不能证明生产口径下 stacking 无效（阶段一在诚实弱成员上测得的 +0.0401 机制证据不受影响），但**本轮没有任何正信号值得为它组 rehearsal**。

## 4. 后续选项（待用户决定，本轮未执行）

1. **真 OOF 路径**：按 prompt 分组 5 折，每折重拟合 prefit core/编码器头/V1 头并预测留出折——需要改管线拟合入口（prefit 包是预训练权重形态，部分成员无法从 4/5 train 快速重拟合），工程量与 ≈35h GPU 都不小；且 prefit 的池+train 配方本身是公开谱系的生产设计，折内重训改变了被测对象。
2. **维持阶段一结论**：stacking 机制证据停在弱成员层（Δ+0.0401），生产 LB 预期 +0.000–0.005；等下一个公开代际或 R2 数据腿推进，不再为 stacking 单独耗 GPU。
3. 缓存资产本身可复用：`work/member_cache/` 的成员流可供 cleanlab 审计 / 对级偏移等已批准的难样本优化腿使用（注意其 in-sample 属性只适合做相对排序类分析）。

产物：`work/stacking_prod/`（prod_run.py、results.json、oof_prod_main.npz、oof_prod_supp.npz、stacker_prod_frozen.json——冻结 stacker 仅为描述性工件、已注明不可用于生产注入、**未组装 rehearsal、未 push 任何新 kernel、未提交比赛**）。build 存档：`work/member_cache_build/`。

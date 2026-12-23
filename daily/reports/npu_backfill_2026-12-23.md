# 2026-12-23 NPU 定向补查 · 推理

本次逐条复核 13 个公开问题。主库候选 4 条，测试盲区 3 条，留观 3 条，不收录 3 条。本轮不改变日扫水位，也不代表全量历史覆盖。

按完整链接在推理和训练编目中查重，再比对算子、触发条件与机制。以下硬件结果来自原报告或维护者跟进，本次未在 NPU 上复跑。新编号均为 `pending_audit`，须经日常审计后才可进入公开检索快照。

TTK 两项额外检查仅复算主机端比较表达式。前向和反向共用的测试问题在本侧记录一次。

## 主库候选

| 来源 | 去向 | 判断依据 | 后续核查 |
|---|---|---|---|
| [flashserve/flash-linear-attention-npu #1549](https://github.com/flashserve/flash-linear-attention-npu/issues/1549) | [INF-3129](../../catalog/entries/INF-3129.yaml) | A5 GDN chunk32 显式零缩放被当作无缩放哨兵。原报告正式 1000 例中 16 例失败，另 4 例输出非零但容差放过。PR #1537 合入 main、#1538 回移 v26.11.0，非单位 scale 在 FP32 中相乘再转 BF16。#1537 说明 A5 定向回归 20/20，12 月 23 日回复确认 ±0 输出符合预期。 | 跟踪正式发布版本，补测低幅值下仅靠容差会漏掉的非零输出。 |
| [flashserve/flash-linear-attention-npu #1551](https://github.com/flashserve/flash-linear-attention-npu/issues/1551) | [INF-3130](../../catalog/entries/INF-3130.yaml) | 独立 KdaGateCumsum 在 H=T>1 由形状反推布局致转置错读。基线按 gShape 与序列优先形状比较。原报告 66 例方阵均错读，含 1 例容差放过。维护者复现独立 H=T=4。替代融合接口显式指定 BNSD/BSND 的 gk 与参考匹配 100%。 | 限定旧接口与受测版本，规避方案为迁移融合算子并显式指定布局。 |
| [flashserve/flash-linear-attention-npu #1553](https://github.com/flashserve/flash-linear-attention-npu/issues/1553) | [INF-3131](../../catalog/entries/INF-3131.yaml) | A5 RecurrentGatedDeltaRule 的 RAW_GATE 朴素 softplus 在双尾破坏状态。关联 INF-2757 的跨仓变体。A5 正负极值均异常，A2 同组正常。原报告 12/1000 例仅 state 失配，out 全过。arch35 源码按 Exp、加 1、Ln 顺序计算，正尾溢出，负尾舍入至 1。 | 在 A5 上分别检查正负极值的状态，跟踪本仓修复。 |
| [flashserve/flash-linear-attention-npu #1568](https://github.com/flashserve/flash-linear-attention-npu/issues/1568) | [INF-3132](../../catalog/entries/INF-3132.yaml) | GDN FwdH Preload 在更新前将 FP32 初态转为 BF16。报告的 T=1 普通用例终态超差。维护者另在 A5 零更新测试中确认了额外的 BF16 精度损失，未披露复测形状。 | 分别复测单块普通输入和零增量不变性。General 路径另行核验。 |

## 测试盲区

| 来源 | 去向 | 判断依据 | 后续核查 |
|---|---|---|---|
| [cann/ops-test-kit #665](https://gitcode.com/cann/ops-test-kit/issues/665) | [blindspots.md](../../catalog/blindspots.md) | TTK 的绝对 RMSE 配合固定下限造成大数误报。FP32 大值归约输出在与标杆相差少量 ULP 时，cross_check 直接累加绝对误差平方，并按固定的 2^-14 夹底计算 RMSE 比值，可能单项超限。比较器误报不能据此认定内核算错。 issue open。!795 与同根因 #664 共用修复，使用相对误差均方根。MR 仍 open，未合入。 | 在同一误差 ULP 下成比例放大三路输入，检查单纯改变尺度是否翻转判定。 |
| [cann/ops-test-kit #666](https://gitcode.com/cann/ops-test-kit/issues/666) | [blindspots.md](../../catalog/blindspots.md) | TTK 在比较 FP16 与 BF16 时类型提升失败。cross_check 的右嵌套 np.promote_types 会先合并无共同 dtype 的 FP16 与 BF16，导致 COMPARE_FAILURE。维护方已核实为比较阶段异常，未见算子数值损坏证据。 issue open。!804 仍 open，修改三个判据的类型提升及日志，未覆盖 XPU 输出 dtype 与插件 golden_mode，不能视为整单解决。 | 枚举输入、输出与参考的类型排列，确认比较阶段保留 FP64 并正确处理 FP16/BF16 的混用。 |
| [flashserve/flash-linear-attention-npu #1559](https://github.com/flashserve/flash-linear-attention-npu/issues/1559) | [blindspots.md](../../catalog/blindspots.md) | KDA 前向参考的 FP16 溢出和指数域错配。PR #1617 尚未合入，仅处理参数和指数域。FP16 溢出需单独跟进。 | 分别检查中间值有限性和自然对数域的累计值，保留默认 base-2 路径作对照。 |

## 留观

| 来源 | 去向 | 判断依据 | 后续核查 |
|---|---|---|---|
| [flashserve/flash-linear-attention-npu #1555](https://github.com/flashserve/flash-linear-attention-npu/issues/1555) | [rejected.md](../../catalog/rejected.md) | A5 GDN FwdH 在 V=256 尾块出现高列状态丢失和不确定性。错误现象可信，具体时序因果未闭合。按未定位根因者留观规则优先跟进，不写成已确认漏屏障。 | 对清零和 DMA 顺序、屏障、输出同步分别做单开关试验，记录 V=256 尾列复跑差异。 |
| [flashserve/flash-linear-attention-npu #1570](https://github.com/flashserve/flash-linear-attention-npu/issues/1570) | [rejected.md](../../catalog/rejected.md) | KDA Fwd C64 V2 的终态与 FP64 参考有偏差。已复测的单例可由分阶段舍入解释，暂无额外算子异常证据。不能概括其余全部样本，也不能由 FP32 容器推定全程 FP32 计算。 | 多块弱衰减用例改用分阶段参考复测，并明确终态精度契约。 |
| [flashserve/flash-linear-attention-npu #1571](https://github.com/flashserve/flash-linear-attention-npu/issues/1571) | [rejected.md](../../catalog/rejected.md) | KDA Fwd V1 的输入形状及计分 dtype 需要分别核验。形状前提不一致，FP16 大面积失败未复现。BF16 差异尚不能定为非预期。 | 核对归档输入和调用前预处理，再对比同一入参的高精及分阶段参考。 |

## 不收录

| 来源 | 去向 | 判断依据 | 后续核查 |
|---|---|---|---|
| [flashserve/flash-linear-attention-npu #1574](https://github.com/flashserve/flash-linear-attention-npu/issues/1574) | [rejected.md](../../catalog/rejected.md) | KdaGateCumsum 强相消用例与同序 FP32 参考一致。现有证据支持有限精度顺序累加差异，未见精度契约冲突或模型最终输出损坏。仅作精度改进建议保留。 | 出现下游模型影响或精度契约新证据时再评估。 |
| [cann/ops-cv #2661](https://gitcode.com/cann/ops-cv/issues/2661) | [rejected.md](../../catalog/rejected.md) | Ascend 950PR PixelDirect 重算闭边重心坐标时 FP32 顺序减法产生微负权重。该问题有复现和修复证据，现有材料仅涉及传统光栅化。缺少大模型训练或推理调用证据，按当前范围不收录。issue 仍 open。!3688 closed 且 merged_at 为空。!3820 于 2026-12-17 合入 master，未核实包含该修复的正式发布版本。 | 有模型调用证据时再复评。核查包含 !3820 的发布版本。 |
| [cann/ops-cv #2671](https://gitcode.com/cann/ops-cv/issues/2671) | [rejected.md](../../catalog/rejected.md) | Ascend 910B4 在闭边判定前先除后减，导致前景漏覆盖和重心权重归零。报告涉及传统图形光栅化，缺少大模型调用及影响证据。issue open。报告方补充说明当时无关联修复 PR，当前材料未提供合入或发布证据。 | 分别统计真实漏边和标杆误报。在出现大模型调用证据后复核影响。 |

## 审核口径

关单可能源于独立接口弃用。补丁合入、正式发布、实机复测分别核实。标杆与设备应使用相同输入，先检查分阶段参考，再比较高精度结果。留观项出现机制证据后按完整链接复核。

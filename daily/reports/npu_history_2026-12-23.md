# NPU 推理故障历史补录

截至 2026-12-23 15:47（北京时间），推理侧有 880 条公开来源进入下表，归为 338 组。新编目 28 条，测试盲区 178 组，留观 62 组，不收录 66 组。另为 3 条已有故障和 1 个已有盲区补充依据。

## 范围和核查方式

| 公开仓库 | Issue | PR 或 MR | 本侧来源 | 本侧主库候选 |
|---|---:|---:|---:|---:|
| cann/ops-cv | 2876 | 4052 | 196 | 0 |
| cann/ops-test-kit | 686 | 852 | 431 | 0 |
| flashserve/flash-linear-attention-npu | 529 | 1213 | 253 | 28 |

按创建时间分页取回公开记录，包含开放、关闭和已合入的条目。两库合计盘点 10,208 条。扣除[此前核查](npu_backfill_2026-12-23.md)涉及的 23 个问题、7 条相关修复，以及保守过滤的 72 项后，GLM-5.4 对 10,106 条标题及相关片段做了 29 批初筛，共标出 1,010 条。过滤项中有两份比较器报告经核对属于测试误判，已纳入对应盲区。

结合独立筛查与同因修复追溯，1,038 项公开来源在两库留下逐组判断。初筛未入选的记录没有逐条作出拒收判断。按源链接、调用路径和触发条件查重，分支回移合在同一组。三个根因同时涉及训练与推理，分别描述各自症状并用双向关系关联。

各项设备结果来自公开报告或维护者的验证记录。本次没有在 NPU 上独立复跑。只由代码和公式支持的结论已标明证据边界。候选写入为 pending_audit，后续按日常流程审计。未改日扫水位或生产检索快照。

## 候选复核与证据边界

逐条复核时，GLM-5.4 对本侧候选给出 17 条支持、8 条需核查、3 条建议留观。模型仅看到材料片段。以下记录说明建议留观后保留为待审候选的依据，以及部分额外核查。

- [INF-3151](../../catalog/entries/INF-3151.yaml)　本机用 C++ 复算无符号整数乘法。步长 524288、槽号 8191 时两种表达式一致。槽号 8192 时旧式回绕到 0，先升至 64 位则得到 4294967296。此处验证的是索引公式，尚无实机输出。
- [INF-3152](../../catalog/entries/INF-3152.yaml)　同一台 910B 的两轮对照均显示旧版求逆残差约 321.59，新版约 0.00457。保留可量化的历史精度损失。验收规范仍在讨论，未判定违反既定契约。
- [INF-3156](../../catalog/entries/INF-3156.yaml)　原问题和修复方使用的 CANN 版本不同。只采信第 150 例的持续超差和修复方的同例复检，原环境的回归仍待确认。
- [INF-3159](../../catalog/entries/INF-3159.yaml)　GSM8K 数据见 #1145 的下游端到端表格，#1070 的删除行和分窗循环说明内核变化。#1028 与 #1145 都已关闭，均未合入。

## 主库候选

| 主要来源 | 记录 | 判断依据 | 核查方法 |
|---|---|---|---|
| [flash-linear-attention-npu #236](https://github.com/flashserve/flash-linear-attention-npu/issues/236) 等 2 项 | [INF-3133 GDN 前向尾处理缓冲复用使固定输入产生非有限值](../../catalog/entries/INF-3133.yaml) | arch35 的更新和 v_new 尾处理存在 UB 地址重叠、宽搬运缓冲区复用及行缩放时序问题，导致同一输入重复执行不一致。 | 用相同的初态和序列分段重复运行 50 次。每轮同步，分别检查三个输出是否有限及逐位一致。 |
| [flash-linear-attention-npu #242](https://github.com/flashserve/flash-linear-attention-npu/issues/242) 等 3 项 | [INF-3134 SolveTri 尾对角块越过有效区使求逆结果出现 NaN](../../catalog/entries/INF-3134.yaml) | 对角子块数量向上取整后，每个子块仍按完整 16×16 搬运。尾部无效数据参与求逆，非有限值扩散至有效输出。 | 保持有效输入不变，将逻辑末尾填充从零改为 NaN，比较末块有效输出。用 32、39、48 三种有效长度对照。 |
| [flash-linear-attention-npu PR #254](https://github.com/flashserve/flash-linear-attention-npu/pull/254) | [INF-3135 KDA 满块连续复用累加器使局部项重复计入](../../catalog/entries/INF-3135.yaml) | 连续两次 MMAD 复用 L0C 中的累加状态，状态项与局部项未隔离，局部贡献被重复计入 attn_out。 | 分别使用零初态和非零初态，单独重算局部项与状态项。检查设备输出减去两项之和的残差是否近似局部项。 |
| [flash-linear-attention-npu PR #300](https://github.com/flashserve/flash-linear-attention-npu/pull/300) | [INF-3136 KDA 跨核握手不完整导致后续块出现离群值](../../catalog/entries/INF-3136.yaml) | AIC 与两个 AIV 子块共用一次完成信号，无法分别确认读完。缓冲区可能提前复用，融合路径的 kg 写回还会覆盖仍在使用的 V。 | 对固定长序列逐块比较每个头的最大误差，分别检查首块和后续块。保持输入一致重复 100 次，加入变长分段对照。 |
| [flash-linear-attention-npu PR #318](https://github.com/flashserve/flash-linear-attention-npu/pull/318) | [INF-3137 GDN 未传初态时按 BF16 分配 FP32 终态缓冲区](../../catalog/entries/INF-3137.yaml) | 主机端沿用 h_out 的 BF16 类型分配 final_state_out，内核按缺省 FP32 状态写回，输出缓冲区只有所需字节数的一半。 | 开终态输出，对比无初态与显式全零 FP32 初态。检查 final_state 的 dtype、有限性和首个 token 的 v_new。 |
| [flash-linear-attention-npu #367](https://github.com/flashserve/flash-linear-attention-npu/issues/367) 等 2 项 | [INF-3138 A2 分段重建同步资源使 GDN 变长尾块 v_new 错算](../../catalog/entries/INF-3138.yaml) | 将每核连续调度改为按 wave 重建 MMAD 和尾处理资源，事件与跨核标志在边界交接不完整，尾块 v_new 读取异常。 | 混合 2049、1011、513、65、32 和 1 等长度，分段检查 h 与 v_new。尤其比较尾块和最终输出。 |
| [flash-linear-attention-npu #440](https://github.com/flashserve/flash-linear-attention-npu/issues/440) 等 5 项 | [INF-3139 KDA 变长尾块按行原地回写破坏其他核仍需的输入](../../catalog/entries/INF-3139.yaml) | PostWU 的 preparedQG 种子与 w 共用同一段 GM。两个向量核分行写回时，后续行需要的低行输入可能已经被新值覆盖。 | 克隆每轮输出和中间 w，反复回放变长分段，对照等总长度的定长输入，并检查不同核的原地写回范围。 |
| [flash-linear-attention-npu #483](https://github.com/flashserve/flash-linear-attention-npu/issues/483) 等 3 项 | [INF-3140 A5 KDA 稠密快路径遗漏门控 K 的状态增量](../../catalog/entries/INF-3140.yaml) | 稠密快路径缺少供状态累加使用的门控 K，递推仅保留历史状态的衰减项，当前块对新状态的贡献丢失。 | 用两块稠密输入和零初态，第一块产生确定的非零更新，第二块仅查询历史。对照分步参考检查 kg、第二块 h 和终态。 |
| [flash-linear-attention-npu #519](https://github.com/flashserve/flash-linear-attention-npu/issues/519) 等 3 项 | [INF-3141 KDA 半精度计分因子在大门控跨度下失去抵消](../../catalog/entries/INF-3141.yaml) | 大跨度的指数因子先分别存入 FP16，再组合成分数。有限表示范围与舍入使本应相消的因子失配，Aqk 出现成块偏差。 | 保留原始 FP16 输入，分别对照高精与分阶段参考。检查两侧指数因子的有限性和 Aqk 的首个偏差位置，分开测 raw gate 与尾块。 |
| [flash-linear-attention-npu #965](https://github.com/flashserve/flash-linear-attention-npu/issues/965) 等 5 项 | [INF-3142 GDN 单任务尾组漏等矩阵写回而复用旧 W/U](../../catalog/entries/INF-3142.yaml) | 尾组只含一个任务时 AIV1 跳过早期阶段依赖，未等上一组 Stage7 的 Fixpipe 完成就写回了旧 W/U。 | 按尾组任务数做对照，逐块保存 W/U 并与前一组和参考值比较。比较单任务和完整任务组的交接顺序。 |
| [flash-linear-attention-npu #1051](https://github.com/flashserve/flash-linear-attention-npu/issues/1051) 等 3 项 | [INF-3143 KDA 安全门控按组取未来参考值改变因果前缀](../../catalog/entries/INF-3143.yaml) | 32 行分组使用中点的累计 gate 作指数参考。较早行因此依赖未来 token，指数钳位和低精度舍入使参考量无法严格相消。 | 冻结输入、初态及前缀，只扰动未来 gate。要求更早位置的输出与被消费的三角区分数保持不变，另测非安全门控路径。 |
| [flash-linear-attention-npu #1086](https://github.com/flashserve/flash-linear-attention-npu/issues/1086) 等 4 项 | [INF-3144 KDA 非原位递推从未初始化的状态缓冲区起算](../../catalog/entries/INF-3144.yaml) | 非原位入口为输出分配空缓冲区后，递推从该缓冲区读取首个状态，遗漏了调用方传入的 initial_state。 | 在支持的短序列内使用非零 FP32 初态，分别克隆初态调用原位和非原位入口。对比输出与终态，并确认非原位调用未改写输入。 |
| [flash-linear-attention-npu #1192](https://github.com/flashserve/flash-linear-attention-npu/issues/1192) 等 3 项 | [INF-3145 KDA 低精度幂链求逆失稳使有限前向输入产生 NaN](../../catalog/entries/INF-3145.yaml) | BF16 的 16 阶求逆幂链多次舍入。较大的中间项在抵消前丢失精度，错误的块逆矩阵经多块递推放大为非有限值。 | 保留真实相关输入，对照 FP64 的三角求解结果和各层块逆。逐块检查首个非有限值，以相同形状的独立随机键作对照。 |
| [flash-linear-attention-npu PR #1307](https://github.com/flashserve/flash-linear-attention-npu/pull/1307) 等 3 项 | [INF-3146 GDN 分块递推借道 BF16 快照丢失 FP32 状态精度](../../catalog/entries/INF-3146.yaml) | 块间携带状态经 h 工作区先转 BF16 再升回 FP32，下一块沿用已经舍入的历史值，量化噪声进入终态。 | 在 64 附近改变 T，给定无法由 BF16 精确表示的状态，比较分块边界前后的 FP32 携带值与 BF16 往返对照。 |
| [flash-linear-attention-npu #1567](https://github.com/flashserve/flash-linear-attention-npu/issues/1567) 等 5 项 | [INF-3147 KDA 分级归约后同一输入的块逆矩阵不稳定](../../catalog/entries/INF-3147.yaml) | arch22 的两轮 WholeReduceMax 之间只等待异步写回，第二轮可能提前读到旧的分组最大值，令求逆分支判定不稳定。 | 固定输入和分段，同流重复提交并比较 Akk 尾行字节。对照高精度参考，核对 1/32 临界值两侧选中的求逆路径及相同请求的 logprob。 |
| [flash-linear-attention-npu PR #169](https://github.com/flashserve/flash-linear-attention-npu/pull/169) | [INF-3148 KDA 分段前向过早降精度放大长序列输出误差](../../catalog/entries/INF-3148.yaml) | 第二阶段按用户输出类型暂存局部结果，合成输出前就发生舍入，放大接近零的输出误差。 | 固定有效门控和长序列，保留 FP32 分阶段参考。在同一输入上对比局部项、合成前后及最终转型后的 o，并在小值区同时看绝对与相对误差。排除 CPU 与 NPU 同时非有限的无效输入。 |
| [flash-linear-attention-npu PR #173](https://github.com/flashserve/flash-linear-attention-npu/pull/173) | [INF-3149 KDA 用绝对门控值分解指数使计分中间量溢出](../../catalog/entries/INF-3149.yaml) | 计分阶段分别计算 exp2(g) 和 exp2(-g)。即使有效行间门控差很小，其中一个指数也可能溢出，另一个下溢，乘积不再有限。 | 固定行间差值，将整块门控从接近零整体平移到 −460，逐项检查两侧指数、有效下三角分数和主输出是否有限。另用大跨度用例独立检查 #519。 |
| [flash-linear-attention-npu #554](https://github.com/flashserve/flash-linear-attention-npu/issues/554) 等 6 项 | [INF-3150 SolveTri 错用变长头优先布局的行步长和分块偏移](../../catalog/entries/INF-3150.yaml) | NTD 的连续行被按跨头布局跳过 H×BT 个元素，且块起点和有效行数未按变长序列元数据计算。 | 对多头不等长序列按头填入互异的三角矩阵，用 CPU 逐块求逆对照 NTD，转为 TND 后再转回比较。覆盖未对齐尾块，核对每个头的块首地址和有效长度。 |
| [flash-linear-attention-npu PR #841](https://github.com/flashserve/flash-linear-attention-npu/pull/841) 等 3 项 | [INF-3151 GDN 大状态表回写偏移在扩位前发生 32 位回绕](../../catalog/entries/INF-3151.yaml) | 回写表达式先用 uint32_t 步长乘 int32_t 状态槽号，低 32 位的乘积随后才转为 uint64_t，丢失高位。 | 先以 64 位参考核对槽 8191、8192 的地址。具备足够显存时在槽 0 和目标槽放置不同哨兵，仅请求目标槽，检查非目标槽不变和目标槽正确更新。 |
| [flash-linear-attention-npu #511](https://github.com/flashserve/flash-linear-attention-npu/issues/511) 等 2 项 | [INF-3152 SolveTri 分阶段反复舍入使求逆残差放大](../../catalog/entries/INF-3152.yaml) | 矩阵乘加在 FP32 完成后，各轮求逆结果又转为 BF16，舍入误差被后续依赖前序结果的阶段放大。 | 在首个 16×16 子块的严格下三角填入 1.45，其余置零。以量化后的 BF16 值 1.453125 构造 FP64 参考，分别检查阶段舍入仿真、求逆误差及 (I+X)Y−I 的最大绝对残差。 |
| [flash-linear-attention-npu #872](https://github.com/flashserve/flash-linear-attention-npu/issues/872) 等 3 项 | [INF-3153 KDA 前向把空序列误作任务流结束而漏算后续序列](../../catalog/entries/INF-3153.yaml) | AssignNextStream 取到零块序列便停用任务流，InitTasks 将它从活跃流计数中排除，导致同一流后续有效的序列和头被跳过。 | 在批首、批中、相邻位置插入空段，以删除空段的结果为对照。逐序列逐头核查 v_new 和 attn_out，并使任务数超过核心数。 |
| [flash-linear-attention-npu PR #920](https://github.com/flashserve/flash-linear-attention-npu/pull/920) | [INF-3154 KDA 按实际长度分配暂存区使补齐的尾块覆盖后续数据](../../catalog/entries/INF-3154.yaml) | Host 按实际 token 数分配 post-Wu 暂存区，内核却按逐段补齐后的块数寻址。多个尾块写入相邻的 fwd_h 工作区和 uSeed。 | 固定总长度，改变分段和尾长，比较逐段向上取整后的总槽位与分配容量。分别检查 u、v_new、h、attn_out 和上游 w、Akk 是否仍为有限值。 |
| [flash-linear-attention-npu #1036](https://github.com/flashserve/flash-linear-attention-npu/issues/1036) 等 2 项 | [INF-3155 CausalConv1d 把显式关闭过滤误解为跳过缓存行零](../../catalog/entries/INF-3155.yaml) | Stable 包装层把显式 null_block_id=None 与省略该参数都转为 0，丢失了调用方关闭空槽过滤的要求。 | 对 FN 和 UPDATE 分别覆盖省略参数、显式 None、0 和正整数，检查传给底层的值。用两个可区分的初态验证行 0 的输出与状态更新。 |
| [flash-linear-attention-npu #1327](https://github.com/flashserve/flash-linear-attention-npu/issues/1327) 等 3 项 | [INF-3156 KDA 分块前向过早舍入门控系数使终态超差](../../catalog/entries/INF-3156.yaml) | vec_v_corr 将 sigmoid 后的 beta_eff 从 FP32 压为 BF16，随后升回 FP32 做乘法，提前损失门控系数的有效位。 | 对 T=64 样本保留逐项终态，按相同形状与输入范围多轮复检，分别比较提前量化和保留 FP32 的结果，并把单轮失败与稳定超差分开统计。 |
| [flash-linear-attention-npu PR #1049](https://github.com/flashserve/flash-linear-attention-npu/pull/1049) | [INF-3157 KDA 按本轮查询长度校验上轮接受数导致状态漏写](../../catalog/entries/INF-3157.yaml) | 二维状态索引表保存上一轮的历史槽，设备侧却用本轮序列长度限制上一轮的接受数。查询缩短时，合法状态槽被拒绝，内核提前返回。 | 在同一状态窗口下缩短当前查询，预置可识别的输出和状态，逐请求与 CPU 递推比较。改变接受数后分别检查普通执行与图回放。 |
| [flash-linear-attention-npu PR #1337](https://github.com/flashserve/flash-linear-attention-npu/pull/1337) | [INF-3158 GDN 分块状态 H 偏移在扩为 64 位前已回绕](../../catalog/entries/INF-3158.yaml) | gated preload 在 uint32_t 表达式中先计算 H 的全局元素偏移，结果再赋给 64 位变量。元素下标达到 2^32 时已经回绕。 | 记录实际派发路径，在 H 元素偏移 2^32 的两侧与 64 位索引参考比较，分别传入 BF16 初始状态和省略初始状态。 |
| [flash-linear-attention-npu PR #1145](https://github.com/flashserve/flash-linear-attention-npu/pull/1145) 等 4 项 | [INF-3159 GDN 验证长度超过八个词元时静默跳过状态和输出](../../catalog/entries/INF-3159.yaml) | 旧版单窗口内核遇到单条序列长度超过 MAX_MTP=8 时直接返回，既不写输出也不更新状态。调用方仍会消费未写入或陈旧的数据。 | 记录实际加载的算子包版本。对长度 8、9、16、17 分别检查输出和终态是否写入，用同一组题目比较草稿长度 7 和 8。 |
| [flash-linear-attention-npu #870](https://github.com/flashserve/flash-linear-attention-npu/issues/870) 等 6 项 | [INF-3160 KDA 前向复用尚未读完的右操作数导致整块输出漂移](../../catalog/entries/INF-3160.yaml) | 前一块的矩阵核尚未读完右操作数就归还工作区。后一块准备分数时可复用同一片 L1，缺少对前一轮读取完成的等待。 | 在相同负载下以同一分段重复单流和八流调用，保留短尾前一满块的 u 与 w，逐位比较并核对输出。 |

## 补证据

| 主要来源 | 记录 | 判断依据 | 核查方法 |
|---|---|---|---|
| [flash-linear-attention-npu PR #830](https://github.com/flashserve/flash-linear-attention-npu/pull/830) 等 3 项 | [INF-1555 变长 MTP 验证按打包偏移错读定宽状态行](../../catalog/entries/INF-1555.yaml) | 与 INF-1555 的原始复现及寻址契约一致。该 PR 提供 FLA 侧的修订方案，未证明主线已完成修复。 | 同时验证变长与等长 batch，按行宽而非当前长度校验上轮接受数，逐行检查读写。 |
| [flash-linear-attention-npu #1690](https://github.com/flashserve/flash-linear-attention-npu/issues/1690) | [INF-3130 KDA 门控累加在三维方阵输入下错读布局](../../catalog/entries/INF-3130.yaml) | 与已有条目同属按形状推断布局的歧义。维护者表示独立接口计划下线，暂不安排单独修复。 | 核对头优先与序列优先布局下各轴的前缀和，再对照融合算子。 |
| [flash-linear-attention-npu PR #1395](https://github.com/flashserve/flash-linear-attention-npu/pull/1395) 等 2 项 | [INF-3132 GDN Preload 在 A5 上直接读取 FP32 初态的修复提案](../../catalog/entries/INF-3132.yaml) | 两项提案直接处理已记录的初态精度问题，另含尾块的读写次序改动。合入与正式发布待核。 | 按原条目回访合并状态，交叉开关终态输出，检查宽尾块和首块初态。 |

## 补盲区证据

| 主要来源 | 记录 | 判断依据 | 核查方法 |
|---|---|---|---|
| [ops-test-kit #664](https://gitcode.com/cann/ops-test-kit/issues/664) | [TTK 固定 RMSE 下限引入量级依赖](../../catalog/blindspots.md) | 与既有 #665 共用同一修复提案，在原盲区段落补充对照。 | 等比例缩放三路输入并保持相同 ULP 距离，核验 RMSE 比值。 |

## 测试盲区

| 主要来源 | 记录 | 判断依据 | 核查方法 |
|---|---|---|---|
| [ops-cv #861](https://gitcode.com/cann/ops-cv/issues/861) 等 4 项 | [按 zip 配对会忽略未匹配的输出或参考文件](../../catalog/blindspots.md) | 直接 zip 两个列表只检查较短的部分。即使公共前缀完全正确，也无法证明所有预期输出均生成并通过。 | 用缺一份、多一份、同数量错文件名三组反例，先核对标识集合与数量，再逐一比对内容。 |
| [ops-cv #878](https://gitcode.com/cann/ops-cv/issues/878) 等 14 项 | [单元测试运行内核后不校验输出，未写回也能通过](../../catalog/blindspots.md) | 测试输入全零、未初始化或输出预先写有参考值，计算后直接释放输出。即使分支跳过写回，也没有有效断言发现差异。 | 为不同位置构造可辨识的非零输入，参考与实测分配独立缓冲，输出预填哨兵。故意跳过写回应失败。 |
| [ops-cv #880](https://gitcode.com/cann/ops-cv/issues/880) 等 39 项 | [比较失败只打印日志，脚本和上层测试仍返回成功](../../catalog/blindspots.md) | 脚本丢弃 compare_data 或 process 的布尔结果，退出码仍为 0。多数外层 C++ 用例又忽略 system 状态，即使只修其中一层，自动验收仍可能漏掉错误。 | 令结果明显超差，依次断言比较器返回失败、子进程退出非零、C++ 用例失败。再用损坏输入区分校验失败和执行异常。 |
| [ops-cv #881](https://gitcode.com/cann/ops-cv/issues/881) 等 2 项 | [池化值与索引输出参数传反，测试未检查任一缓冲](../../catalog/blindspots.md) | 输出数据和索引分别使用浮点、整数缓冲，两个槽位次序错误且均无数值检查，运行成功不能发现写错目标。 | 用每个窗口具有唯一最大值的输入，同时验证池化值、索引 dtype 和索引对应的实际元素。 |
| [ops-cv #1211](https://gitcode.com/cann/ops-cv/issues/1211) 等 4 项 | [只打印比较结果或把执行成功写成精度通过](../../catalog/blindspots.md) | 测试进程可能成功退出，底层比较结果却是 false。形状校验也不能证实数值正确。 | 保持形状不变，只改一个输出值，检查 pytest 与示例的最终结论。报告应区分执行、形状和数值三项。 |
| [ops-cv #1240](https://gitcode.com/cann/ops-cv/issues/1240) 等 6 项 | [误差阈值比较放过有限值与 NaN 或无穷的差异](../../catalog/blindspots.md) | 比较器只在误差大于阈值时判错，NaN 与阈值的有序比较为假。相对误差还可能因参考为无穷而生成 NaN。AICPU 共享实现还涉及复数分量。 | 在实测和参考两侧分别放置 NaN、正负无穷和有限值，按语义逐项断言，复数实虚部分开验证。 |
| [ops-cv #1241](https://gitcode.com/cann/ops-cv/issues/1241) 等 2 项 | [测试标杆与内核在半整数位置使用不同舍入规则](../../catalog/blindspots.md) | NumPy 默认舍入到最近偶数，与设备在半整数处远离零的规则不同。故障属于历史判据差异，不能外推到当前主线实现。 | 选择恰好半整数及两侧相邻可表示数，核对舍入、裁剪和转整顺序。 |
| [ops-cv #1242](https://gitcode.com/cann/ops-cv/issues/1242) 等 2 项 | [把 ND 存储格式当作图像通道布局](../../catalog/blindspots.md) | ND 描述存储，逻辑通道轴由 data_format 决定。忽略属性会使合法布局被拒或按错误通道读取。 | 对语义等价的 NCHW、NHWC 输入使用相同 ND 标记，分别核验三通道提取及输出转换。 |
| [ops-cv #1342](https://gitcode.com/cann/ops-cv/issues/1342) 等 3 项 | [同尺寸快捷分支漏检 dtype，标杆跳过了梯度散射](../../catalog/blindspots.md) | ResizeBilinearV2Grad 设备的 ALL_COPY 要求空间尺寸与输入输出 dtype 均相同。旧参考只检查尺寸，FP32 梯度配低精度图像、显式非默认比例时误走拷贝。 | 固定空间尺寸，交叉切换图像与梯度精度及 scales，分别验证全拷贝和散射分支的输出。 |
| [ops-cv #1497](https://gitcode.com/cann/ops-cv/issues/1497) 等 3 项 | [参考实现共用错误裁剪规则，彼此一致仍可能同时出错](../../catalog/blindspots.md) | 直接使用目标张量完整形状会裁掉 axis 之前本应原样保留的维度。两个参考共享预处理，因此相互对照也发现不了这一偏差。 | 让目标与输入的批次和通道维不同，独立按 x_shape[:axis]+size_shape[axis:] 验算形状和内容。 |
| [ops-cv #1520](https://gitcode.com/cann/ops-cv/issues/1520) 等 4 项 | [第三方参考的参数绑定失败和默认值回退](../../catalog/blindspots.md) | 按名字绑定参数时，算子 self 与实例槽可冲突。构造参数绑定异常被忽略后，device 或 input_formats 丢失，参考可能按错误默认值生成。单纯加载失败未算作数值错判。 | 显式指定非常用布局和设备，观察第三方实现收到的实参及运行后端。核对实际发现的用例清单和独立参考输出。 |
| [ops-cv #1521](https://gitcode.com/cann/ops-cv/issues/1521) 等 5 项 | [相近比例的对数公式用于极小正比值时产生负无穷](../../catalog/blindspots.md) | FP32 中先减后除使 (wg-wa)/wa 舍入到 -1，再计算 log1p 会丢失原本有限的 log(wg/wa)。补丁对远比例改用直接比值。仅按可迁移的参考数值问题登记。 | 比较极小正比例、接近 1 和分支阈值两侧，与 FP64 直接比值对数对照，单独检查有限性。 |
| [ops-cv #1632](https://gitcode.com/cann/ops-cv/issues/1632) 等 3 项 | [float64 未注册容差而沿用 float32 的宽松判据](../../catalog/blindspots.md) | GridSampler2D 自定义核不接收 float64。aclnn 和 Torch 走内置 AICPU，旧容差表缺双精度档，降精度可能漏检。!2553 在相应位置采用 binary_equal。 | 构造 float32 舍入后不可区分的相邻双精度值，检查实际调用路径与最终容差档，避免向自定义核误归因。 |
| [ops-cv #1752](https://gitcode.com/cann/ops-cv/issues/1752) 等 2 项 | [插值过零点的相对误差放大及标杆精度与设备不一致](../../catalog/blindspots.md) | 纯相对误差会放大近零结果的舍入噪声。部分参考经框架升精度后以 FP64 生成权重或累加，偏离被测 FP32 路径，部分等尺寸和显式 scales 分支也不一致。 | 分别比较过零点、同尺寸、非默认比例与混合精度，保留高精度真值和按算子契约计算的参考，分开判断容差与索引错误。 |
| [ops-cv #1930](https://gitcode.com/cann/ops-cv/issues/1930) 等 23 项 | [空产物、缺文件或字节不完整时，比较器仍可能成功](../../catalog/blindspots.md) | 逐元素全称判断对空数组可返回真，按完整元素读取时可能忽略尾字节，广播还可掩盖形状差异。跳过缺失样本且不记失败也会高估通过率。 | 按清单核对有效样本数、文件是否存在、精确字节数和形状，注入缺失、零字节、残字节及可广播的错形状。合法空结果另按预期形状处理。 |
| [ops-cv #1983](https://gitcode.com/cann/ops-cv/issues/1983) 等 2 项 | [比较器把参考值与自身比较，实测输出未参与](../../catalog/blindspots.md) | 参考与自身比较时，任意错误的实测文件都不能改变结论。两个脚本还丢弃比较结果。 | 仅修改实测输出一个足以超差的元素，确认比较布尔值、进程状态和外层测试都失败。 |
| [ops-cv #2094](https://gitcode.com/cann/ops-cv/issues/2094) 等 3 项 | [TTK 按完整 API 名找不到指定标杆，回退仍可能报通过](../../catalog/blindspots.md) | 短名注册无法匹配用例中的完整 API 名，默认 CPU 参考又能正常执行，精度栏通过不能证明指定标杆曾参与计算。 | 分别按短名和完整 API 调用，记录实际匹配的 Spec、函数命中次数与参数。指定插件未命中时中止精度验收，并用手算小样本复核。 |
| [ops-cv #2310](https://gitcode.com/cann/ops-cv/issues/2310) 等 2 项 | [精度报告表头错位，失败样本细项显示为缺失](../../catalog/blindspots.md) | 汇总脚本预置单一 precision 列，读取时却按动态、常量、二进制三项指标取列。错误发生在报告层，已有材料未显示 PASS/FAIL 翻转。 | 用三个互不相同的已知指标构造失败记录，逐列核对源文件、CSV 汇总、终端表格和最终状态。 |
| [ops-cv #2454](https://gitcode.com/cann/ops-cv/issues/2454) 等 2 项 | [特定 dtype 的失败未计入总失败数](../../catalog/blindspots.md) | 汇总结果只依赖 totalFailures，遗漏支持 BF16 平台上的数值不匹配时仍可能打印 ALL PASS。 | 单独令 BF16 结果不匹配，确认汇总失败且退出非零。平台不支持时单列跳过原因。 |
| [ops-cv #2598](https://gitcode.com/cann/ops-cv/issues/2598) 等 4 项 | [ST 合并未保留文件或记录边界，结果行被丢弃或粘连](../../catalog/blindspots.md) | 路径按空白切分会丢失文件，直接追加文本会破坏 CSV 的行边界。两者都会让汇总结果与原始测试集合不一致。 | 文件名含空格、缺末尾换行、首文件仅含表头时，逐项核对原始文件清单和汇总中的用例标识、列数、FAIL 数。 |
| [ops-cv #2618](https://gitcode.com/cann/ops-cv/issues/2618) 等 2 项 | [where 未选中的 log1p 分支在反向产生 NaN](../../catalog/blindspots.md) | 远比例时 FP32 仍可使 t=-1。where 前向选择有限分支，未使用的 log1p 分支仍参与求导，零上游梯度乘无穷导数产生 NaN。修复将该分支输入下限设为 -0.5。 | 同时检查前向和两个输入的参考梯度，覆盖 t=-1 及 &#124;t&#124;=0.5 附近。保留 FP64 对照。 |
| [ops-cv #2659](https://gitcode.com/cann/ops-cv/issues/2659) 等 5 项 | [日志管道掩盖测试进程提前失败](../../catalog/blindspots.md) | 只检查 tee 的返回值和固定日志文字，测试未跑完且没有输出失败标记时会漏报。 | 用不含失败关键字的非零退出和含失败标记的零退出分别验证，检查子进程与汇总退出码，并确认全量流程完成必要的诊断收尾。 |
| [ops-cv #2668](https://gitcode.com/cann/ops-cv/issues/2668) 等 3 项 | [仿真器中止内核，单测仍按 tiling 成功报告通过](../../catalog/blindspots.md) | 用例只断言 tiling 成功，仿真器的异常未传给测试框架，也没有核对输出。暂时停用用例仍缺少相应覆盖。 | 恢复用例前，用非法尺寸确认内核中止能使测试失败，使用合法尺寸与预填哨兵逐项核验写回，另记录实际执行的测试数。 |
| [ops-cv #2707](https://gitcode.com/cann/ops-cv/issues/2707) 等 4 项 | [当前包未生效，样例或 ST 仍可能使用旧包](../../catalog/blindspots.md) | 仅看示例是否运行成功、或按包是否非空判断本轮构建，均无法确认实际测试了当前代码。 | 预装旧版本后模拟安装失败，再用已有非空包进入跳过编译分支。校验安装退出码、包来源和被测版本，失败或跳过时不得生成当前版本通过结论。 |
| [ops-cv #2756](https://gitcode.com/cann/ops-cv/issues/2756) 等 2 项 | [参考实现遗漏连续切片的存储偏移，裁剪读到前一批](../../catalog/blindspots.md) | 该视图已经连续，contiguous() 后仍有 16 个元素的起始偏移。as_strided_copy 所需的绝对偏移只计入裁剪距离。 | 用跨批次值互异的输入，覆盖零偏移、连续非零偏移、转置视图。连续化后重新读取 storage_offset，再叠加裁剪距离并与直接切片对照。 |
| [ops-cv #2757](https://gitcode.com/cann/ops-cv/issues/2757) 等 3 项 | [合法空输入在标杆生成或序列化阶段失败](../../catalog/blindspots.md) | 空输入可能仍需输出定长全零标志，也可能要求返回具有明确形状的空张量。标杆分支漏掉类型转换或依赖含零乘积推断维度，导致合法边界未进入数值核验。 | 输入 (0,4) 空框、特征图 [2,3]、每点 2 个锚框时核对 12 个 uint8 零标志和序列化。输入 (0,2,3,4) 放大至 [6,8] 时核对 (0,2,6,8) 的空结果及 dtype。 |
| [ops-cv #2762](https://gitcode.com/cann/ops-cv/issues/2762) 等 2 项 | [浮点数值相等掩盖逐位比较中的正负零差异](../../catalog/blindspots.md) | 数值上 +0 与 -0 相等，直接比较浮点数组不能验证位级契约。只在要求位级一致的模式下构成漏检。 | 用仅符号位相反的零值检查默认逐位模式，并将其与非零容差的数值模式分开测试。 |
| [ops-cv #2794](https://gitcode.com/cann/ops-cv/issues/2794) 等 2 项 | [将实测梯度放在 allclose 的参考侧，阈值随误差变化](../../catalog/blindspots.md) | np.allclose 按第二个参数的幅度计算相对容差。旧脚本传入 golden、real_result，补丁改为实测在前，固定参考在后。 | 按 atol=0.0001、rtol=0.001，用同一真值两侧边界样本校验比较器返回值和进程退出码。 |
| [ops-cv #2799](https://gitcode.com/cann/ops-cv/issues/2799) 等 2 项 | [显式缩放与形状比不符时，参考是否钳位决定梯度归属](../../catalog/blindspots.md) | 指定平台在 align_corners=false、正 scales 与形状比不一致时不把越界索引钳到末个源位置。按钳位公式构建参考或强求梯度总和守恒会误判。 | 分别验证默认、与形状一致及不一致的显式比例，按接口定义逐位置展开累加区间。 |
| [ops-cv #2902](https://gitcode.com/cann/ops-cv/issues/2902) 等 3 项 | [Python 优化模式移除断言，初始化和精度检查一并消失](../../catalog/blindspots.md) | 依赖 assert 执行必要调用或判定，启用优化后测试代码的执行路径发生变化。 | 把初始化、状态检查和数值比较移出 assert，在三种模式下构造失败码、错误统计量和系数偏差，检查异常、退出码、初始化与清理计数。 |
| [ops-cv !3488](https://gitcode.com/cann/ops-cv/merge_requests/3488) | [输出缺项被 NumPy 广播补齐，容差比较误通过](../../catalog/blindspots.md) | 比较器在核对形状前进行 NumPy 运算，广播把一个值复用到多个位置，无法识别截短的输出。 | 先核对 shape 和元素数，再做误差计算。把相同常数截为一个元素，另用同元素数不同形状、完整等值输出做对照。 |
| [ops-cv !3641](https://gitcode.com/cann/ops-cv/merge_requests/3641) 等 2 项 | [按逐位或过严精度标准验收浮点散射累加](../../catalog/blindspots.md) | 多个贡献值在 FP16 舍入后原子累加，或以不同顺序进行浮点散射，允许误差取决于实际计算路径。按纯搬运判断会误拒合规输出。 | 按算子精度标准验证允许误差，保留更高精度参考和超限反例。单项 2 ULP 不能推广到其他内核。 |
| [ops-cv !3701](https://gitcode.com/cann/ops-cv/merge_requests/3701) 等 4 项 | [符号零注入覆盖多行输入，错误采样索引仍能通过](../../catalog/blindspots.md) | 输入钩子将每行前两列都覆写为同样的符号零。输出只采首列的用例中，选对或选错高度索引都会得到相同结果。修订后只改开头两个位置。 | 让各行、通道和深度可区分，分别变更采样索引，确认错误结果会导致失败，同时保留符号零覆盖。 |
| [ops-cv !3785](https://gitcode.com/cann/ops-cv/merge_requests/3785) | [非精确最近邻的反向标杆误用 nearest-exact](../../catalog/blindspots.md) | 两套算法的像素坐标规则不同，整数倍采样掩盖了把梯度加到相邻格点的偏差。 | 加入 2×3→3×5、3×4→5×7 及缩小用例，按非精确规则 floor(i×输入尺寸/输出尺寸) 逐点累加，再单独验收 Exact 算子。 |
| [ops-cv !3801](https://gitcode.com/cann/ops-cv/merge_requests/3801) | [低精度输入落盘前已用未舍入的梯度生成标杆](../../catalog/blindspots.md) | 设备与标杆使用的起始数值不同，比较结果混入输入量化误差。 | 按实际 dtype 写入再回读输入，从同一批已量化的数值升到 FP32 计算参考，覆盖 FP16、BF16、FP32 及梯度累加。 |
| [ops-cv !3802](https://gitcode.com/cann/ops-cv/merge_requests/3802) | [标杆转置到通道优先计算后按错误顺序落盘](../../catalog/blindspots.md) | 单通道时两种内存次序相同，现有用例没有暴露多通道错排。 | 从真实文件回读互异的三通道像素，以 2×3→4×6 空间复制为独立参考，按 NHWC 逐元素核对两种通道数和各个 dtype。 |
| [ops-cv !3913](https://gitcode.com/cann/ops-cv/merge_requests/3913) 等 21 项 | [单测未核对输入读取长度，短文件可改变后续比对范围](../../catalog/blindspots.md) | 测试驱动未分开保存按形状计算的期望长度和读取器回填的实际长度。另有驱动忽略准备命令状态，可能沿用旧输入。 | 对输入和参考分别保留固定的期望字节数。依次构造短读、文件缺失、数据生成失败和合法空输入，要求异常时停止启动内核，并检查输出长度和比较进程状态。 |
| [ops-test-kit #13](https://gitcode.com/cann/ops-test-kit/issues/13) 等 3 项 | [Kernel 常量依赖输入按错参数名匹配，显式值失效](../../catalog/blindspots.md) | 指定的控制输入未真正进入本次测试。 | 用与随机默认值明显不同的常量，核对构图及执行两端实际值。 |
| [ops-test-kit #35](https://gitcode.com/cann/ops-test-kit/issues/35) 等 2 项 | [BF16 类对象解析失败，stat_rel_err 误用 FP32 阈值](../../catalog/blindspots.md) | 低精度结果被更严阈值误拒，原报告标题只写 float16，正文指向 BF16。 | 用同一 BF16 数组分别传类型对象和 dtype 实例，核对标准名称、阈值及结果。 |
| [ops-test-kit #45](https://gitcode.com/cann/ops-test-kit/issues/45) | [worker 级随机播种让同一用例输入随并发调度变化](../../catalog/blindspots.md) | 对照实验未保持输入一致。与上游算子插件自己漏传 PyTorch 种子分开。 | 固定种子和用例名，交换顺序、并发数后逐字节比输入。 |
| [ops-test-kit #46](https://gitcode.com/cann/ops-test-kit/issues/46) 等 2 项 | [没有实际执行精度比较仍被算为通过](../../catalog/blindspots.md) | 未比较与显式豁免混在一起会高估通过率。 | 逐项关闭标杆、删去输入、令算子缺失，检查明细和汇总。 |
| [ops-test-kit #47](https://gitcode.com/cann/ops-test-kit/issues/47) 等 10 项 | [原地或别名输入未逐轮复位，更新反复累加污染标杆与实测](../../catalog/blindspots.md) | 多轮设备测试与单轮参考使用的初值不同，精度或确定性误报。 | 用非幂等更新，对照单轮、多轮、预热后第一个状态与标杆初值。 |
| [ops-test-kit #57](https://gitcode.com/cann/ops-test-kit/issues/57) 等 3 项 | [余弦比较未处理零范数，窄类型点积先溢出](../../catalog/blindspots.md) | 点积和范数的中间结果会先于最终相似度失真。 | 比较相同全零、一侧零、相同大整数向量并核对相似度。 |
| [ops-test-kit #63](https://gitcode.com/cann/ops-test-kit/issues/63) 等 7 项 | [确定性等级在部分执行通路未生效](../../catalog/blindspots.md) | 用例声明确定性但后端未启用该等级，结果无法证明相应能力。 | 分别核对后端配置、图选项和实际重复执行状态。 |
| [ops-test-kit #65](https://gitcode.com/cann/ops-test-kit/issues/65) 等 9 项 | [ACLNN 低比特和非连续输出回读混用存储长度与元素数](../../catalog/blindspots.md) | 主机侧误读或 reshape 失败使设备产物不能按实际形状比对。 | 用奇偶元素数、非连续输出和屏蔽槽，分别核对存储长度、解包长度及有效项。 |
| [ops-test-kit #76](https://gitcode.com/cann/ops-test-kit/issues/76) | [stat_rel_err 的固定近零地板放大相消残差](../../catalog/blindspots.md) | 近零点的正常低精度舍入主导最大相对误差。 | 在同一归约输入下分 FP16、BF16、FP32 检查近零噪声和注入的真实偏差。 |
| [ops-test-kit #77](https://gitcode.com/cann/ops-test-kit/issues/77) 等 2 项 | [Kernel 三方执行仍收到定制前的输入](../../catalog/blindspots.md) | 设备和第三方在比较两个不同的样本。 | 令插件替换为特征鲜明的常量，分别读取三路输入。 |
| [ops-test-kit #79](https://gitcode.com/cann/ops-test-kit/issues/79) 等 3 项 | [非连续输入在搬运或图克隆时变稠密](../../catalog/blindspots.md) | 用例名标注非连续，执行时未走目标分支。 | 核对源视图、设备入参和 tiling 收到的 stride。 |
| [ops-test-kit #94](https://gitcode.com/cann/ops-test-kit/issues/94) 等 4 项 | [输出槽缺失仍被其他槽或其他模式的结果掩盖](../../catalog/blindspots.md) | 与 INF-1761 同属截短配对，TTK 是独立实现。须区分数值槽与明确豁免的辅助槽。 | 双向增删末尾数值槽，另在 Eager 与图并跑时清空 Eager，检查单模式与总判定。 |
| [ops-test-kit #98](https://gitcode.com/cann/ops-test-kit/issues/98) 等 2 项 | [NPUSim 已执行但归档前缀不匹配，被误列为精度失败](../../catalog/blindspots.md) | 结果尚未参与数值比较就被判为精度异常。 | 分别模拟缺少结果、可解析归档和真实精度失败，核查状态与执行日志。 |
| [ops-test-kit #104](https://gitcode.com/cann/ops-test-kit/issues/104) 等 5 项 | [cross_check 计算大值差平方时溢出，RMSE 比值异常](../../catalog/blindspots.md) | 统计量中间上溢被当作设备精度更差。与按固定地板缩放 RMSE 的 #665 分开。 | 用极大有限值比较相同输出和不同幅度的扰动，逐项核对高精度 RMSE。 |
| [ops-test-kit #107](https://gitcode.com/cann/ops-test-kit/issues/107) 等 5 项 | [GEIR 动态 shape 或未知秩在传递中变成具体维度](../../catalog/blindspots.md) | 动态用例显示通过时实际可能只测了静态分支。 | 记录图描述、原始 shape 和运行时 Tensor，验证 −1、−2 都到达目标接口。 |
| [ops-test-kit #110](https://gitcode.com/cann/ops-test-kit/issues/110) 等 4 项 | [量化判据的适用性检查排除合法输入和输出](../../catalog/blindspots.md) | 真实量化场景无法按预期精度口径核验。 | 混用浮点输入、整数偏移和 uint8 输出，检查 quant 路由并对照纯整数用例。 |
| [ops-test-kit #124](https://gitcode.com/cann/ops-test-kit/issues/124) 等 7 项 | [三方参考未收到输入布局或输出类型，按默认参数计算](../../catalog/blindspots.md) | 远端按 NCHW、int32 或输入类型推导参考，可能误判 NHWC、int64 或指定输出类型。 | 逐通路记录远端实参，覆盖 NHWC、int64 和低精度输入高精度输出。 |
| [ops-test-kit #129](https://gitcode.com/cann/ops-test-kit/issues/129) 等 6 项 | [XPU 派发把名为 self 的实际张量当作方法占位符](../../catalog/blindspots.md) | 必需的输入可能被丢弃或只按错误的参数通道送达。 | 覆盖 self 为首位和非首位，分别核对类方法和普通函数接收的数据。 |
| [ops-test-kit #131](https://gitcode.com/cann/ops-test-kit/issues/131) 等 4 项 | [小张量混入边界值改变 dtype 或漏掉必现值](../../catalog/blindspots.md) | 边界测例未按声明的类型和值集生成。 | 用容量小于、等于和大于必现集合的张量，核对 dtype 和有符号零。 |
| [ops-test-kit #135](https://gitcode.com/cann/ops-test-kit/issues/135) 等 2 项 | [全值域线性抽样几乎只覆盖大数](../../catalog/blindspots.md) | 极值主导造成大量溢出，小量级和近零路径覆盖不足。 | 按数量级分桶检查正负、近零、常规和边界覆盖。 |
| [ops-test-kit #141](https://gitcode.com/cann/ops-test-kit/issues/141) 等 5 项 | [三方或标杆装配把纯输出、原地输入和展平索引混用](../../catalog/blindspots.md) | 参数位置移动或输入被丢弃，参考端不再接收设备使用的参数。 | 将纯输出放在中间，加入原地输入和多成员列表，用不同哨兵值检查三端逐槽绑定。 |
| [ops-test-kit #142](https://gitcode.com/cann/ops-test-kit/issues/142) 等 3 项 | [FRACTAL_Z_C04 备数时通道补齐和分块排布错误](../../catalog/blindspots.md) | 预期权重和设备读取顺序可能不同。 | 构造带通道标识的权重，覆盖非对齐通道及批维并逐元素核对。 |
| [ops-test-kit #147](https://gitcode.com/cann/ops-test-kit/issues/147) 等 4 项 | [GEIR 动态输出追加形状元数据后仍用旧比较判据](../../catalog/blindspots.md) | 新增 shape 槽缺少判据或以错误类型读取，造成比对异常。 | 追加元数据后核对槽数、实际 dtype 和形状，特别检查设备 int64 与声明 int32 的差异。 |
| [ops-test-kit #152](https://gitcode.com/cann/ops-test-kit/issues/152) 等 2 项 | [TF E2E 零维标量转换成一维张量](../../catalog/blindspots.md) | 被测算子收到的入参阶数与声明不同。 | 对同一输入分别声明 () 和 (1,)，逐步核对 NumPy、TF 与图签名。 |
| [ops-test-kit #158](https://gitcode.com/cann/ops-test-kit/issues/158) 等 2 项 | [命令和用例模式错配时静默切换测试通路](../../catalog/blindspots.md) | 被报告通过的通路可能没有执行。 | 交叉传入不兼容 CSV 并核对实际后端和失败原因。 |
| [ops-test-kit #159](https://gitcode.com/cann/ops-test-kit/issues/159) 等 2 项 | [GEIR 预填输出 dtype，算子的 InferDataType 回调未被验证](../../catalog/blindspots.md) | 预先代填正确答案会绕过待测推导代码。 | 注入可识别的推导结果，验证回调执行及实际 dtype。 |
| [ops-test-kit !164](https://gitcode.com/cann/ops-test-kit/merge_requests/164) | [Golden 抛异常后未恢复上下文 dtype，污染后续建图](../../catalog/blindspots.md) | 只用于参考计算的类型泄漏到设备侧，改变待测条件。 | 让标杆抛出可控异常，核对前后上下文和后续图输入类型。 |
| [ops-test-kit #168](https://gitcode.com/cann/ops-test-kit/issues/168) 等 2 项 | [cross_check 特殊位错误要求第三方也一致](../../catalog/blindspots.md) | 单侧第三方非有限值会牵连正确设备输出。 | 分别覆盖第三方单侧 NaN、同号无穷、异号无穷与全部不一致。 |
| [ops-test-kit #169](https://gitcode.com/cann/ops-test-kit/issues/169) 等 2 项 | [超大张量切换随机源，未按同一规则混入边界值](../../catalog/blindspots.md) | 同 seed 和分布在尺寸阈值两侧的覆盖规则变化。 | 跨阈值复测随机可重复性和必现值覆盖。 |
| [ops-test-kit #172](https://gitcode.com/cann/ops-test-kit/issues/172) | [零步长输出视图要求同一存储承载不同的期望值](../../catalog/blindspots.md) | 给相同物理位置安排互不一致的期望值，合法结果无法满足。 | 执行前核对输出视图是否重叠，区分可广播输入和实际可写输出。 |
| [ops-test-kit #177](https://gitcode.com/cann/ops-test-kit/issues/177) 等 3 项 | [混合容差固定绝对上限与大值域舍入预算不一致](../../catalog/blindspots.md) | 局部匹配率达标仍可能被与量级无关的硬阈值误拒。 | 固定 ULP 距离并放大数值，分别记录匹配率和最大误差约束。 |
| [ops-test-kit #178](https://gitcode.com/cann/ops-test-kit/issues/178) 等 2 项 | [ACLNN 执行失败被归入跳过，汇总漏计异常](../../catalog/blindspots.md) | 执行异常被当作未测，自动汇总无法发现这类失败。 | 混合一条发生 tiling 拦截的用例和正常用例，核对 CSV 逐行状态、错误原因和失败总数。 |
| [ops-test-kit #179](https://gitcode.com/cann/ops-test-kit/issues/179) 等 2 项 | [GEIR 将未打包 4 位输入直接写为设备字节流](../../catalog/blindspots.md) | 设备读取的元素序列与参考不同。 | 用可辨识的高低半字节交替序列，逐项解码核验。 |
| [ops-test-kit #188](https://gitcode.com/cann/ops-test-kit/issues/188) 等 4 项 | [比较失败或执行异常未传递到批次退出状态](../../catalog/blindspots.md) | 上层若只读进程状态，会把有失败的批次当作成功。 | 混入单条失败与单条执行异常，检查明细、失败总数和退出状态。 |
| [ops-test-kit !192](https://gitcode.com/cann/ops-test-kit/merge_requests/192) | [批切片失败后退回整张量比较，失去逐样本对应关系](../../catalog/blindspots.md) | 整组比较不能证明指定切片正确，切片失败也可能被当成通过。 | 保持整体数据集合相同，交换两个逻辑样本，另测试无效切片。 |
| [ops-test-kit #202](https://gitcode.com/cann/ops-test-kit/issues/202) 等 4 项 | [Golden 参数绑定丢失默认值或使后续实参左移](../../catalog/blindspots.md) | 参考函数实际执行的参数与调用方预期不同。 | 省略中间默认参数，核对其默认值和后续具名参数的实收值。 |
| [ops-test-kit #215](https://gitcode.com/cann/ops-test-kit/issues/215) 等 4 项 | [ACLGraph 或 SuperKernel 编译失败回退后仍报通过](../../catalog/blindspots.md) | 正确结果可能来自未指定的另一条路径。 | 强制预期编译失败并核对实际执行来源，不能因备用路径成功而通过。 |
| [ops-test-kit #225](https://gitcode.com/cann/ops-test-kit/issues/225) 等 6 项 | [标杆升档或设备搬运只复制逻辑视图，丢失底层存储和偏移](../../catalog/blindspots.md) | 算子或标杆需要完整物理存储，普通复制会截短视图之外的数据。 | 构造非零偏移和外部哨兵值，比较升档及设备搬运后的完整基底与视图。 |
| [ops-test-kit #227](https://gitcode.com/cann/ops-test-kit/issues/227) 等 3 项 | [整数先转 float64，超出 2⁵³ 时区间端点失真](../../catalog/blindspots.md) | 抽样和边界注入可能产生声明外的整数。 | 以大整数单点和窄区间覆盖 int64、uint64 边界。 |
| [ops-test-kit #228](https://gitcode.com/cann/ops-test-kit/issues/228) 等 2 项 | [非对称区间被当作对称全值域，生成越界数据](../../catalog/blindspots.md) | 单侧极值触发全值域采样后忽略另一端边界。 | 对两种方向的非对称范围核对最小值、最大值和越界数。 |
| [ops-test-kit #232](https://gitcode.com/cann/ops-test-kit/issues/232) 等 2 项 | [FP8 requant 用 int8 计算编码差导致正负值误判相同](../../catalog/blindspots.md) | 相反符号的大差异未计入超差。 | 对调操作数并遍历正负边界编码，以宽整数计算差值作对照。 |
| [ops-test-kit !235](https://gitcode.com/cann/ops-test-kit/merge_requests/235) | [LI 与 QLI 的批比较误把物理 K 补齐差异视为数值失败](../../catalog/blindspots.md) | 有效样本应由逻辑长度决定，与 QSLI 针对物理 S 的检查属于相近案例。 | 固定有效 Q、K 和索引，仅调整物理 K 长度，再对有效位置注入偏差。 |
| [ops-test-kit #241](https://gitcode.com/cann/ops-test-kit/issues/241) 等 3 项 | [ELEWISE 按逐轴最大值推导广播结果，空维被扩大](../../catalog/blindspots.md) | 参考输出形状和用例有效性都可能失真。 | 对照标准广播语义核验零维长度、单例维和互不兼容维度。 |
| [ops-test-kit #245](https://gitcode.com/cann/ops-test-kit/issues/245) 等 4 项 | [TensorList 首项为 None 时分组或范围广播错误](../../catalog/blindspots.md) | 可选槽位置改变了其他成员的备数范围。 | 在首、中、末三处插空，每个成员设置不同范围再检查实际值。 |
| [ops-test-kit #247](https://gitcode.com/cann/ops-test-kit/issues/247) 等 2 项 | [E8M0 编码辅助函数把指数码再次当数值转换](../../catalog/blindspots.md) | 位编码和数值转换混用使量化 scale 失真，仅限旧路径。 | 以 1、2、4 等幂对照原始指数码和解码值。 |
| [ops-test-kit #254](https://gitcode.com/cann/ops-test-kit/issues/254) 等 2 项 | [DHWCN 分块转换注册到错误的目标格式](../../catalog/blindspots.md) | 结果数组维数与声明布局冲突。 | 检查目标格式、阶数和逆转换逐值一致性。 |
| [ops-test-kit #257](https://gitcode.com/cann/ops-test-kit/issues/257) 等 4 项 | [元素数量校验太晚，广播或空数组捷径造成假通过](../../catalog/blindspots.md) | 同一输出槽内部未先核对元素数，与输出槽总数漏查是不同环节。 | 覆盖一对多、两空一非空、两空一缺失，要求在广播及空数组短路前返回明确结果。 |
| [ops-test-kit !257](https://gitcode.com/cann/ops-test-kit/merge_requests/257) 等 2 项 | [单标杆沿用被测精度，舍入误差可能被抵消](../../catalog/blindspots.md) | 设备和参考在同一精度下舍入，可能同时抹去偏差。此机制与升档后声明类型丢失分开核验。 | 固定临界输入，分别生成同类型和升精度的参考，检查实际计算类型与最终误差。 |
| [ops-test-kit #263](https://gitcode.com/cann/ops-test-kit/issues/263) 等 3 项 | [布尔均匀输入由连续浮点转换，几乎没有 False](../../catalog/blindspots.md) | 测试无法覆盖依赖 False 的分支。 | 固定种子，比较默认与显式零一区间的两个取值计数。 |
| [ops-test-kit !264](https://gitcode.com/cann/ops-test-kit/merge_requests/264) | [大张量造数中断后结果缺行，批次仍通过](../../catalog/blindspots.md) | 计算进程未完成的样本被漏掉，剩余样本全部成功会掩盖覆盖损失。 | 核对计划、实际执行、结果三组用例 ID，在小规模模拟中断并检查总判定。 |
| [ops-test-kit #265](https://gitcode.com/cann/ops-test-kit/issues/265) 等 2 项 | [整型随机输入向外取整混入非法端点](../../catalog/blindspots.md) | 随机抽样与必现值注入都可能引入区间外的数据。 | 用含一个整数、多个整数和无整数的区间分别检验。 |
| [ops-test-kit #275](https://gitcode.com/cann/ops-test-kit/issues/275) 等 2 项 | [远端重建输入只按内容字节查配方，shape 与 dtype 可错配](../../catalog/blindspots.md) | 旧流程能给参考端重建不同逻辑张量。 | 用相同字节、不同形状和类型的输入，核对两端张量元数据。 |
| [ops-test-kit #286](https://gitcode.com/cann/ops-test-kit/issues/286) 等 3 项 | [HIFLOAT8 原始编码距离不代表数值相邻距离](../../catalog/blindspots.md) | 把编码差等同于 ULP 会误判跨编码段的量化结果。 | 按解码出的有限数排序，以数值序位差对照原始编码差。 |
| [ops-test-kit #287](https://gitcode.com/cann/ops-test-kit/issues/287) 等 2 项 | [确定性摘要丢失输出边界、类型和空槽](../../catalog/blindspots.md) | 多输出重分组或换槽会被当成同一轮结果。 | 保持原始字节不变，只改边界、形状或空槽位置，逐轮核验。 |
| [ops-test-kit #288](https://gitcode.com/cann/ops-test-kit/issues/288) 等 4 项 | [极大有限 FP64 区间被裁半或计算中点时溢出](../../catalog/blindspots.md) | 合法区间被倒置或中间值成为非有限数。 | 对极大同号区间及跨零区间检查有限性和边界。 |
| [ops-test-kit #298](https://gitcode.com/cann/ops-test-kit/issues/298) 等 5 项 | [批一致性比较忽略声明的切片步长与批轴](../../catalog/blindspots.md) | 样本坐标错误可使不等数据通过，或让相同数据失败。 | 用非首轴和隔行采样，交换样本后再仅篡改一个目标样本。 |
| [ops-test-kit #331](https://gitcode.com/cann/ops-test-kit/issues/331) 等 2 项 | [ACLGraph 在恢复原地输入后才采集结果](../../catalog/blindspots.md) | 回读时机晚于复位，正确输出被覆盖。 | 用前后值不同的原地操作，切换 profiling，核对回读与复位顺序。 |
| [ops-test-kit #333](https://gitcode.com/cann/ops-test-kit/issues/333) 等 2 项 | [ACLNN 三方 ScalarList 仅下发首元素](../../catalog/blindspots.md) | 多项标量属性被压缩为单项。 | 构造各项不同的列表，核对远端类型、长度和顺序。 |
| [ops-test-kit #336](https://gitcode.com/cann/ops-test-kit/issues/336) 等 4 项 | [Golden 将最大有限值当作舍入溢出阈值](../../catalog/blindspots.md) | 本应舍入为有限值的参考过早变成 Inf。 | 在各精度最大值、舍入中点内外及饱和模式分别核对。 |
| [ops-test-kit #371](https://gitcode.com/cann/ops-test-kit/issues/371) 等 4 项 | [恰好达到 ptol 边界时浮点相减误拒](../../catalog/blindspots.md) | 浮点抵消让本应允许的等号边界变为严格超出。 | 在同一千元素张量中注入 0、1 和 2 个超差，核对比例和判决。 |
| [ops-test-kit #380](https://gitcode.com/cann/ops-test-kit/issues/380) 等 5 项 | [压缩可选空槽后执行参数或 atomic 初始化标记错位](../../catalog/blindspots.md) | 测试框架把设备缓冲区和参数对应错误，可能误报或清错输出。 | 用中间空槽、末尾非空槽和有无 workspace 的组合，核对槽映射、初值和回读。 |
| [ops-test-kit #382](https://gitcode.com/cann/ops-test-kit/issues/382) 等 2 项 | [XPU 参考按物理存储而非逻辑视图取数](../../catalog/blindspots.md) | 同一份底层字节可代表不同逻辑输入。 | 对照算子实际读取的逻辑元素与远端接收的输入形状、顺序和数量。 |
| [ops-test-kit #384](https://gitcode.com/cann/ops-test-kit/issues/384) 等 4 项 | [ACLNN Promote 把纯输出占位和实际 HIF8 输入混为一类](../../catalog/blindspots.md) | 生成标杆阶段可能提前失败，与设备计算无关。 | 分别设置 HIF8 输入、纯输出和 FP32 scale，检查插件是否取得正确的真实输入。 |
| [ops-test-kit #389](https://gitcode.com/cann/ops-test-kit/issues/389) 等 7 项 | [Promote 覆写声明 dtype，插件按升档后类型走错分支](../../catalog/blindspots.md) | 计算精度与接口声明承担不同作用，部分修复不覆盖全部通路。 | 对同一用例分别记录原声明、实际工作 dtype、插件选择的分支及最终量化类型。 |
| [ops-test-kit #390](https://gitcode.com/cann/ops-test-kit/issues/390) 等 4 项 | [Promote 后特殊位用不同精度的有限值直接判等](../../catalog/blindspots.md) | 跨精度精确判等会拒绝正确舍入。折回后仍差 1 ULP 的情况另行留观。 | 第三方设为 Inf 或 NaN，分别喂入正确舍入、相差 1 ULP 和显著错误的输出。 |
| [ops-test-kit #398](https://gitcode.com/cann/ops-test-kit/issues/398) 等 2 项 | [多卡 E2E 把逻辑 rank 当成物理设备编号](../../catalog/blindspots.md) | 报告的设备集合与实际测试硬件可能不同，无法证明指定设备已经验证。 | 用非连续设备编号逐 rank 对照请求设备、选中设备及通信 rank。 |
| [ops-test-kit #400](https://gitcode.com/cann/ops-test-kit/issues/400) 等 7 项 | [远端传输扩展低精度张量时类型元数据丢失](../../catalog/blindspots.md) | 低精度三方验证可能提前失败或按错误的物理类型解读。 | 对 FP8、FP4 逐维检查往返后的符号、字节、形状和语义类型。 |
| [ops-test-kit !416](https://gitcode.com/cann/ops-test-kit/merge_requests/416) | [TF complex32 视图按逻辑形状截断交错实虚数据](../../catalog/blindspots.md) | 工作量及输入覆盖不符合声明，证据未指向内核数值错误。与 PyTorch 参考错误解释实虚分量分属不同通路。 | 分别给实部与虚部设置独立标记，逐层检查存储、TF 视图及实际设备收到的分量数量。 |
| [ops-test-kit #457](https://gitcode.com/cann/ops-test-kit/issues/457) 等 3 项 | [TF 动态图批跑复用同名节点，沿用上条用例常量](../../catalog/blindspots.md) | 图模式实际常量取决于执行顺序，单独运行可能正常。 | 同算子以不同常量正反序批跑，与逐例独立进程结果对照。 |
| [ops-test-kit #464](https://gitcode.com/cann/ops-test-kit/issues/464) 等 2 项 | [真实比较与空输出捷径在结果表中无法区分](../../catalog/blindspots.md) | 缺少被比较元素的存在性证据，不能据此认定这些用例实际未执行。 | 用非空、合法空和缺失输出三种情况检查 metrics 与形状字段。 |
| [ops-test-kit #472](https://gitcode.com/cann/ops-test-kit/issues/472) 等 2 项 | [ONNX 模型指定旧 opset 却按当前最新签名装配](../../catalog/blindspots.md) | 测试不能代表目标接口版本。 | 用同一算子的两个 opset 分别检查参数位置、属性和节点约束。 |
| [ops-test-kit #484](https://gitcode.com/cann/ops-test-kit/issues/484) 等 4 项 | [GEIR 将多维静态空输出恢复为一维空数组](../../catalog/blindspots.md) | 零字节无法唯一确定空张量的维度。 | 在不同轴包含零的多组静态 shape 上核对输出描述和回读形状。 |
| [ops-test-kit #487](https://gitcode.com/cann/ops-test-kit/issues/487) 等 4 项 | [第三方非有限时强制有限结果逐位一致，误报正常舍入](../../catalog/blindspots.md) | 折回输出 dtype 后仍可能有 1 至 3 ULP 的正常误差。局部和整组非有限的处理方案尚待落地。 | 分别设第三方局部及全部非有限，对正常舍入、显著超差和分类错误做回归。 |
| [ops-test-kit #493](https://gitcode.com/cann/ops-test-kit/issues/493) 等 2 项 | [克隆非连续输入时遗漏共轭或取负标记](../../catalog/blindspots.md) | 物理数据相同但逻辑值不同，原地回归会测错输入。 | 对共轭或取负的转置切片克隆后逐值检查。 |
| [ops-test-kit #498](https://gitcode.com/cann/ops-test-kit/issues/498) 等 2 项 | [GEIR 以单算子 kernel 名单过滤纯图 IR 节点](../../catalog/blindspots.md) | 可验证的图优化路径被排除在回归之外。 | 对比已注册 IR、存在 kernel 与真正不支持三类节点的准入结果。 |
| [ops-test-kit #515](https://gitcode.com/cann/ops-test-kit/issues/515) 等 3 项 | [逐槽选择比较标准与整例 Promote 冲突](../../catalog/blindspots.md) | 标准逐槽生效仍不能保证每个槽按相同计算精度生成参考。 | 固定量化输入，分别单测量化槽及加入 FP32 scale 的混合输出，核对逐槽参考和判据。 |
| [ops-test-kit #518](https://gitcode.com/cann/ops-test-kit/issues/518) 等 2 项 | [E8M0 固定区间被随机采样覆盖](../../catalog/blindspots.md) | 固定量化 scale 变成随机值，失去对照条件。 | 以多个可精确表示的幂为常量，检查全部实际解码值。 |
| [ops-test-kit #524](https://gitcode.com/cann/ops-test-kit/issues/524) 等 2 项 | [TF raw_ops 的标量属性被空张量覆盖](../../catalog/blindspots.md) | 三方计算收到的属性不同于设备。 | 指定明显偏离默认值的标量，核对远端和设备实际参数。 |
| [ops-test-kit #525](https://gitcode.com/cann/ops-test-kit/issues/525) 等 7 项 | [NZ 权重转换丢失转置视图或恢复错单例轴](../../catalog/blindspots.md) | 布局转换改变矩阵逻辑方向，可能误测或拒绝合法图。 | 保留大小为 1 的批维，对照基底转置、显式物化及真实图输入。 |
| [ops-test-kit #526](https://gitcode.com/cann/ops-test-kit/issues/526) | [Kernel 用有效输出长度代替预留容量，比较插件拿不到实际 shape](../../catalog/blindspots.md) | 动态输出的可写容量和应检元素数被混为一谈。 | 用重复值改变有效长度，核验声明容量、实际 shape 和插件收到的有效部分。 |
| [ops-test-kit #531](https://gitcode.com/cann/ops-test-kit/issues/531) 等 3 项 | [ACLNN TensorList 采集粒度不一致，尾部成员漏检](../../catalog/blindspots.md) | 按槽采集和按成员比较会丢失或错配列表成员。 | 只改最后一个成员，覆盖多列表和原地输出，核对读回与比对数量。 |
| [ops-test-kit #533](https://gitcode.com/cann/ops-test-kit/issues/533) 等 2 项 | [未声明输出槽时 E2E 错选 Golden 升档策略](../../catalog/blindspots.md) | 未声明输出时的默认升精度会与插件要求不符。 | 同一显式 Spec 分别有无输出槽声明，核查实际 Golden 工作精度。 |
| [ops-test-kit #534](https://gitcode.com/cann/ops-test-kit/issues/534) 等 2 项 | [解析 torch.ops 参数时丢失已注册图转换器](../../catalog/blindspots.md) | 测试工具重建算子对象，使原注册转换器丢失，导致实际图走了其他版本。 | 对照解析前后的算子对象、转换器注册和图中实际 IR 名称。 |
| [ops-test-kit !538](https://gitcode.com/cann/ops-test-kit/merge_requests/538) | [4 位 Golden 与宽类型封装输出未统一解包即比较](../../catalog/blindspots.md) | 封装宽度不同会改变表面元素数和数值，不能直接比较底层载体。 | 将同一组逻辑值分别封装为字节和 32 位元素，逐项核对解包次序，并仅改一个 4 位值作反例。 |
| [ops-test-kit #540](https://gitcode.com/cann/ops-test-kit/issues/540) 等 3 项 | [统计复检合并比值时丢失逐轮特殊值失败](../../catalog/blindspots.md) | 只统计有限值区域的误差比值会掩盖持续失败。 | 固定全部有限位，单独注入一次或持续多轮特殊值错误，核对明细、汇总与退出状态。 |
| [ops-test-kit !550](https://gitcode.com/cann/ops-test-kit/merge_requests/550) | [浮点输出归一化将特殊值写入整数参考数组](../../catalog/blindspots.md) | 参考工作数组类型不能表示无穷或 NaN，也可能污染与其他输出共享的输入。证据限于 CPU 归一化。 | 构造整型、布尔、只读和共享引用的参考数组，检查归一化结果以及原数组是否被修改。 |
| [ops-test-kit !562](https://gitcode.com/cann/ops-test-kit/merge_requests/562) | [手工回放再次执行输入插件，改写已保存样本](../../catalog/blindspots.md) | 回放测的已不是首次失败输入。 | 用非幂等输入插件，对照落盘和回读后送入算子的字节。 |
| [ops-test-kit !563](https://gitcode.com/cann/ops-test-kit/merge_requests/563) | [手工数据准备未写入文件或标杆槽数不符仍可进入后续流程](../../catalog/blindspots.md) | 准备状态不能证明所有要求的数据真实存在并与输出对应。 | 比对前核对每个角色的实际文件、槽数和顺序。另测合法的首次仅准备输入场景。 |
| [ops-test-kit !567](https://gitcode.com/cann/ops-test-kit/merge_requests/567) | [mix_tolerance 默认参数表与精度标准不一致](../../catalog/blindspots.md) | 不同默认参数会让同一偏差在框架与标准下得出不同结论。 | 直接比对标准表，在每种 dtype 的相对和绝对阈值两侧跑样例。 |
| [ops-test-kit !569](https://gitcode.com/cann/ops-test-kit/merge_requests/569) | [E2E 未声明输出槽时漏派第三方参考任务](../../catalog/blindspots.md) | 空输出类型表导致派发条件直接返回假，第三方根本没有参与数值比较。 | 在同一个 Spec 下分别声明和省略输出槽，检查第三方调用次数、回包及结果。 |
| [ops-test-kit #573](https://gitcode.com/cann/ops-test-kit/issues/573) 等 2 项 | [Torch functional 标量从默认值误推为整数被截断](../../catalog/blindspots.md) | 设备和参考可能一致地执行另一个参数配置。 | 分别传分数、极大浮点和整数，核对实参及输出。 |
| [ops-test-kit !573](https://gitcode.com/cann/ops-test-kit/merge_requests/573) 等 2 项 | [合法空输出槽使整组自定义比较失效](../../catalog/blindspots.md) | 其他有效输出未必使用指定的 pre_compare 和 compare，可能绕过定制判据。 | 将一组输出分别设为双方空、单侧空及有值，观察比较钩子执行次数，并注入仅由定制判据识别的差异。 |
| [ops-test-kit !578](https://gitcode.com/cann/ops-test-kit/merge_requests/578) | [图模式缓存到达上限后静默回退 eager](../../catalog/blindspots.md) | 测试成功不能证明指定静态图或动态图真正执行。 | 连续执行足够多的不同图，核对后端编译、图调用计数及回退标记。 |
| [ops-test-kit !587](https://gitcode.com/cann/ops-test-kit/merge_requests/587) | [零维 complex64 随机输入组装后提升为 complex128](../../catalog/blindspots.md) | 低精度用例实际测到了另一种类型或提前报错。 | 以零维与一维复数对照，检查生成器、设备接口和参考三端类型。 |
| [ops-test-kit #620](https://gitcode.com/cann/ops-test-kit/issues/620) 等 2 项 | [插件源版本检出失败后仍返回缓存目录](../../catalog/blindspots.md) | 测试可能使用上次提交的标杆，当前证据为脚本级复现。 | 核对期望提交和实际插件版本，在隔离环境模拟检出失败并确认后续比对停止。 |
| [ops-test-kit !626](https://gitcode.com/cann/ops-test-kit/merge_requests/626) | [手工回放按声明窄类型读取高精度标杆](../../catalog/blindspots.md) | 回放值可能已经不同于落盘值，文件名不足以保证计算域一致。 | 分别用 NPY、BIN 对 Promote 产物做字节数、形状、dtype 和逐值回环校验。 |
| [ops-test-kit #628](https://gitcode.com/cann/ops-test-kit/issues/628) 等 3 项 | [QSLI 批一致性误将物理补齐长度当作有效上下文](../../catalog/blindspots.md) | 额外的填充维度不应改变逻辑样本是否一致。 | 改变物理补齐长度但保持有效行不变，再修改一条有效行作反例。 |
| [ops-test-kit !630](https://gitcode.com/cann/ops-test-kit/merge_requests/630) | [TensorFlow CPU Golden 受上次设备执行影响转到 NPU](../../catalog/blindspots.md) | 标杆设备随执行顺序变化，独立参考无法保证。 | 单独和批量执行同一用例，记录插件设备与输入 dtype。 |
| [ops-test-kit #635](https://gitcode.com/cann/ops-test-kit/issues/635) | [E8M0 在线传输后保留 uint8 存储码而未恢复数值类型](../../catalog/blindspots.md) | 指数码被当作整数参与比较。 | 对已知幂值往返传输，核对协议名称、dtype、解码数值和原始字节。 |
| [ops-test-kit #638](https://gitcode.com/cann/ops-test-kit/issues/638) 等 4 项 | [MC2 索引未选到用例仍返回成功](../../catalog/blindspots.md) | 空批次可能被自动化当成完整覆盖。 | 分别指定有效、部分有效和全无效索引，核对执行总数。 |
| [ops-test-kit #641](https://gitcode.com/cann/ops-test-kit/issues/641) 等 2 项 | [GEIR 硬编码训练图，无法覆盖仅推理图启用的融合路径](../../catalog/blindspots.md) | 待测节点依赖推理图变换，执行前即被训练图语义改变，不能据此判断算子是否正确。 | 同一张图分别设置训练与推理模式，记录常量节点类型、融合通过情况和实际执行节点。 |
| [ops-test-kit #645](https://gitcode.com/cann/ops-test-kit/issues/645) 等 2 项 | [requant 在单侧 NaN 时漏报超差](../../catalog/blindspots.md) | FP8 编码距离无法替代非有限分类。普通浮点显式选择 requant 另有适用范围限制。 | 双向构造单侧 NaN、双方同位 NaN、最大有限值相邻编码，逐元素核对超差数。 |
| [ops-test-kit #654](https://gitcode.com/cann/ops-test-kit/issues/654) 等 2 项 | [插件换序回写覆盖共享输入，设备和参考同算错用例](../../catalog/blindspots.md) | 测试和参考共用已污染的输入，彼此一致也不能发现偏差。 | 对交换、循环换位与共享视图先保存独立副本，再核验每个槽的实际值。 |
| [ops-test-kit #659](https://gitcode.com/cann/ops-test-kit/issues/659) | [测试框架提前拦截缺失必选张量，负向用例未到达被测接口](../../catalog/blindspots.md) | 异常测试实际检查了框架自身的参数数量逻辑，未验证算子的拒绝行为。 | 分别省略中间和末尾必选项，确认算子收到的参数及返回错误的实际来源。 |
| [ops-test-kit #669](https://gitcode.com/cann/ops-test-kit/issues/669) 等 2 项 | [TensorFlow 的 Promote 转换将 FP32 次正规数冲为零](../../catalog/blindspots.md) | 升精度改变了参考的运算输入，除法等路径因此出现非有限值。 | 以最小正负次正规值和正负零做除数，逐步核对转换前后数值和符号。 |
| [ops-test-kit #675](https://gitcode.com/cann/ops-test-kit/issues/675) 等 2 项 | [FP8 最大有限值的动态 ULP 上限失效](../../catalog/blindspots.md) | 边界处的一个合法 ULP 可能被固定兜底误拒。 | 覆盖 ±448 和相邻两个编码，核验实际间隔及逐点与全局阈值。 |
| [ops-test-kit #682](https://gitcode.com/cann/ops-test-kit/issues/682) 等 2 项 | [TF Const 绑定转 Python 值后丢失 int64 声明](../../catalog/blindspots.md) | 声明为 int64 的用例实际未覆盖该类型。 | 在图签名和执行入口复查常量 dtype，增加超出 int32 的有效边界。 |
| [ops-test-kit #685](https://gitcode.com/cann/ops-test-kit/issues/685) 等 2 项 | [stat_rel_err 先减后除导致可表示相对误差变为无穷](../../catalog/blindspots.md) | 定制容差允许相对误差为 2 时也可能错误失败。 | 在有限正负大值和自定义阈值附近对照 FP64 统计。 |
| [ops-test-kit #688](https://gitcode.com/cann/ops-test-kit/issues/688) 等 2 项 | [close 在 FP8 原精度求差时吞掉全部超差](../../catalog/blindspots.md) | FP8 减法误差足以改变容差判断。 | 固定绝对和相对容差，以 FP32 差值复算所有元素的匹配掩码。 |
| [ops-test-kit #690](https://gitcode.com/cann/ops-test-kit/issues/690) 等 2 项 | [复数近似比较求模溢出，有限分量超差仍通过](../../catalog/blindspots.md) | 两个无穷相互比较会把明显误差当作满足阈值。 | 用接近上限的复数输入，检查等值、方向相反及单分量错误。 |
| [ops-test-kit #692](https://gitcode.com/cann/ops-test-kit/issues/692) 等 2 项 | [PyTorch Golden 将 complex32 的实虚载体当成独立输入](../../catalog/blindspots.md) | 参考计算消费了实虚分量而非原始复数。 | 对 real、imag、view_as_real、abs 核对逻辑输入形状和输出元素数。 |
| [ops-test-kit #694](https://gitcode.com/cann/ops-test-kit/issues/694) 等 2 项 | [复数输入组装丢失虚部负零](../../catalog/blindspots.md) | 依赖有符号零的复数分支未被覆盖。 | 分别检查实部和虚部 signbit，覆盖四种零符号组合。 |
| [ops-test-kit #696](https://gitcode.com/cann/ops-test-kit/issues/696) 等 2 项 | [混合通路 CSV 读取失败被误报为精度不匹配](../../catalog/blindspots.md) | 下游在没有有效测量结果时仍输出精度异常，可能错误归因到算子。 | 对照真实超差、读取失败、未执行和正常结果，核对退出码及报告。 |
| [ops-test-kit !803](https://gitcode.com/cann/ops-test-kit/merge_requests/803) | [binary 以整元素 NaN 豁免掩盖复数另一分量差异](../../catalog/blindspots.md) | 整元素 isnan 会同时豁免另一个不相等的分量。 | 交替固定实部或虚部 NaN，只改另一分量，结果应失败。 |
| [ops-test-kit !809](https://gitcode.com/cann/ops-test-kit/merge_requests/809) 等 2 项 | [TensorList 原地输出仅首成员绑定原输入](../../catalog/blindspots.md) | 列表的原地语义在参数展开时丢失，无法实际验证全部成员。 | 设多个成员及前置普通输入，核对每个输出的原地别名和修改后的值。 |
| [ops-test-kit !827](https://gitcode.com/cann/ops-test-kit/merge_requests/827) | [MC2 首轮特殊值归一化污染下一路 CPU 标杆](../../catalog/blindspots.md) | 参考被前一次比较修改，判决依赖调用顺序。 | 两路依次和逆序执行，比较前后保留同一份参考副本核验。 |
| [ops-test-kit !830](https://gitcode.com/cann/ops-test-kit/merge_requests/830) | [GEIR 建图丢失声明格式，融合路径未覆盖](../../catalog/blindspots.md) | 预期的多节点融合路径未获得验证。 | 显式声明 NCHW，检查 Data 及中间张量描述和最终融合记录。 |
| [flash-linear-attention-npu #128](https://github.com/flashserve/flash-linear-attention-npu/issues/128) 等 3 项 | [CI 仅按手动验证状态跳过精度复测](../../catalog/blindspots.md) | 去重条件漏看精度检查，导致应执行的复测缺失。 | 分别构造精度失败、缺失及成功，只有两类检查都成功时才允许跳过。 |
| [flash-linear-attention-npu #134](https://github.com/flashserve/flash-linear-attention-npu/issues/134) 等 5 项 | [CI 可能验证过期合并版本且旧分支只跑一条用例](../../catalog/blindspots.md) | 运行成功也可能没有验证预期版本和矩阵。 | 核对实际源提交、合并基线和启用用例清单，再核对报告条数。 |
| [flash-linear-attention-npu #175](https://github.com/flashserve/flash-linear-attention-npu/issues/175) 等 3 项 | [长序列 BF16 变长用例未进入默认回归](../../catalog/blindspots.md) | 已有配置不表示日常执行，未提供单独归因给 BT 的失败对照。 | 显式启用用例，按序列边界和块长对照前缀和，记录实际执行数。 |
| [flash-linear-attention-npu #210](https://github.com/flashserve/flash-linear-attention-npu/issues/210) 等 4 项 | [精度报告缺少可回溯到当次执行的标识](../../catalog/blindspots.md) | 报告关联丢失会造成错误判定。 | 逐轮核对提交、运行编号、重试次数和最终回写结果。 |
| [flash-linear-attention-npu #225](https://github.com/flashserve/flash-linear-attention-npu/issues/225) | [跨平台算子缺少统一回归门槛](../../catalog/blindspots.md) | 测试覆盖提案，不能把编译成功当作设备精度通过。 | 按算子与平台分开核对已编译、已执行、精度通过数量。 |
| [flash-linear-attention-npu PR #347](https://github.com/flashserve/flash-linear-attention-npu/pull/347) | [GDN 测试中同精度矩阵乘参考与设备算术不一致](../../catalog/blindspots.md) | 影响测试判断，未证明具体算子退化。 | 在同一份量化输入上分别保留两种参考，核对乘加精度及各项误差。 |
| [flash-linear-attention-npu #362](https://github.com/flashserve/flash-linear-attention-npu/issues/362) 等 5 项 | [递推 GDN 用例缺少原地状态和步长校验](../../catalog/blindspots.md) | 多个接口、描述符与内核调整合并验证，未提供可单独归因的旧版有效输出偏差。不能把早期非 128 维演示当作当前有效输入。 | 取 Dk=Dv=128，对连续与受支持的非连续状态各做副本，同时核对返回值、原地状态和未写入区。 |
| [flash-linear-attention-npu #365](https://github.com/flashserve/flash-linear-attention-npu/issues/365) 等 2 项 | [ATK 公共运行器可能将未完成验证判为通过](../../catalog/blindspots.md) | 属于测试误判，影响精度、性能、确定性及内存检查结果的可信度。 | 注入空报告、失败汇总和未启动目标内核三种场景，要求每种场景均判失败。 |
| [flash-linear-attention-npu #385](https://github.com/flashserve/flash-linear-attention-npu/issues/385) 等 2 项 | [ATK 多种参考路径和结果校验口径并存](../../catalog/blindspots.md) | 针对同一测试的比较角色与配置一致性，无独立错算证据。 | 校验每个用例实际选择的参考实现、角色和精度策略，并确认运行结果完整。 |
| [flash-linear-attention-npu PR #468](https://github.com/flashserve/flash-linear-attention-npu/pull/468) | [Phase6 旧版本缺少完整角色报告却返回成功](../../catalog/blindspots.md) | 可确定旧测试会漏判。多项代码调整缺少单项故障的前后数值对照，不能据此确认 #407。 | 校验角色、条数、设备错误及实际报告，对固定输入逐阶段核对 KKT、Solve、H 和终态。 |
| [flash-linear-attention-npu PR #506](https://github.com/flashserve/flash-linear-attention-npu/pull/506) | [GDN 示例在融合输出后多做一次转置](../../catalog/blindspots.md) | 示例消费的布局可能偏离实际接口，未涉及内核数学改动。 | 用头数和序列长不同的输入验证示例轴顺序及元素值。 |
| [flash-linear-attention-npu PR #517](https://github.com/flashserve/flash-linear-attention-npu/pull/517) | [GDN Prepare 测试缺少关闭 beta sigmoid 的分支](../../catalog/blindspots.md) | 接口适配与测试同时调整，缺少旧输出受损的原始对照。 | 对照三种开关组合下的 beta、sigmoid(beta)、2×sigmoid(beta)，逐项检查辅助输出。 |
| [flash-linear-attention-npu #526](https://github.com/flashserve/flash-linear-attention-npu/issues/526) 等 2 项 | [融合 GDN 的标杆和设备输出布局未统一](../../catalog/blindspots.md) | 能定位比较口径差异，但没有独立的旧融合路径数值对照。#511 的独立算子数据不可外推到此处。 | 先统一 o 的轴顺序，再对照 Solve、H、O 各阶段精度和最终结果。 |
| [flash-linear-attention-npu #534](https://github.com/flashserve/flash-linear-attention-npu/issues/534) | [W/U 重算双标杆的乘加口径与输入配对影响小值统计](../../catalog/blindspots.md) | 原报告的 8 比 1 不能由同输入同口径复现。有关数据配对的说法仍是推断。 | 冻结量化输入并核对数据指纹，同时保留同精度模拟、FP64 参考和 DUT。 |
| [flash-linear-attention-npu #543](https://github.com/flashserve/flash-linear-attention-npu/issues/543) | [FwdO 的 GPU 双标杆导致特定用例误报](../../catalog/blindspots.md) | 没有公开具体标杆差异或内核变更。 | 保留修正前后参考结果，在相同输入上比对两套参考和设备输出。 |
| [flash-linear-attention-npu #592](https://github.com/flashserve/flash-linear-attention-npu/issues/592) | [局部前缀和更换标杆后通过](../../catalog/blindspots.md) | 未给出新旧标杆的具体差异，无法进一步断言是何种舍入或算法问题。 | 冻结原始输入，逐块保存两份参考前缀和，找到首个分歧位置。 |
| [flash-linear-attention-npu #640](https://github.com/flashserve/flash-linear-attention-npu/issues/640) | [递推 GDN 使用未归一化输入引发非有限值](../../catalog/blindspots.md) | 测试分布与目标模型路径不符，无证据表明在正常归一化条件下也会出现同样故障。 | 复用同一份输入实际执行 L2 归一化后复测，勿用逐元素裁剪替代。 |
| [flash-linear-attention-npu PR #992](https://github.com/flashserve/flash-linear-attention-npu/pull/992) | [KKT 标杆沿错误轴广播 beta 且未映射分组头](../../catalog/blindspots.md) | 改变系数广播轴会使严格下三角区域的标杆系统性偏离。PR 尚未合入，具体受影响版本有待核实。 | 用逐行变化的 beta 在严格下三角挑选非零点手算，覆盖 Hv≠Hk、尾块、多块，并对错误按列实现作反例。 |
| [flash-linear-attention-npu #1014](https://github.com/flashserve/flash-linear-attention-npu/issues/1014) | [连续矩阵累加的依赖被旧检测工具误报为读写竞争](../../catalog/blindspots.md) | 工具告警恰在指令形式切换处出现。维护者判断无需改动算子。 | 围绕矩阵形状切换点保留最小对照，固定内核并比较工具版本、指令依赖和数值输出。 |
| [flash-linear-attention-npu #1278](https://github.com/flashserve/flash-linear-attention-npu/issues/1278) 等 2 项 | [递推状态的逐步舍入与末次舍入需分平台建标杆](../../catalog/blindspots.md) | 维护者决定保留 A5 行为，公开 CPU 标杆和文档仍需按平台区分状态写回时机。 | 按架构和状态 dtype 分别构造逐步量化、末次量化参考，独立比较输出和末态。 |
| [flash-linear-attention-npu #1338](https://github.com/flashserve/flash-linear-attention-npu/issues/1338) 等 2 项 | [跨两个 Vector 核的相同局部地址被误报为重叠写](../../catalog/blindspots.md) | 相同的局部地址还需区分目标子核。工具修复已消除告警，不能据此确认内核数值错误。 | 冻结二进制与分段输入，先在新旧检测器之间对照，再单独验证输出数值和核间地址归属。 |
| [flash-linear-attention-npu PR #1432](https://github.com/flashserve/flash-linear-attention-npu/pull/1432) | [KDA 边界失败用例退出持续集成后容易被误判为已修复](../../catalog/blindspots.md) | 用例退出默认运行后，后续通过率不能说明这 4 条已修复。需核实父套件是否保留等价覆盖。 | 按测试输入、dtype、布局和输出槽比对迁移前后清单，为被移除的失败用例保留独立复测结果。 |
| [flash-linear-attention-npu PR #1618](https://github.com/flashserve/flash-linear-attention-npu/pull/1618) | [KDA V2 冒烟测试的 FP64 标杆重复计算当前块贡献](../../catalog/blindspots.md) | 测试标杆因存储别名失去了块前状态。直接采用该标杆可将正确输出误判为失败。原 PR 待合入，修改范围仅限 CPU 参考和单测。 | 用独立逐 token 递推校验块边界，覆盖输入同 dtype、异 dtype 及非零初态，确认快照与更新张量互相独立。 |
| [flash-linear-attention-npu PR #1698](https://github.com/flashserve/flash-linear-attention-npu/pull/1698) | [日常精度复测通过仍需保留首轮失败](../../catalog/blindspots.md) | 若只保留末轮状态，偶发误差的发生频率会被低估。复测通过本身不能确定首轮失败的原因。 | 保留首轮样本、种子、环境和两轮指标，分别统计首次失败与复测仍失败的用例。 |

## 留观

| 主要来源 | 记录 | 判断依据 | 核查方法 |
|---|---|---|---|
| [ops-cv #265](https://gitcode.com/cann/ops-cv/issues/265) | [Qwen3-VL 高分辨率输入出现 NaN 日志与错误回答](../../catalog/rejected.md) | 跟进要求指明 ops-cv 算子，公开讨论未提供可定位调用栈、故障张量与最终输出之间的联系或修复。已关闭，不能据此归因给 patch embedding 或认定静默传播。 | 固定图片、解码种子与模型权重，跟踪视觉特征、CPU 回退后的实际输出及首个分歧算子。 |
| [ops-cv #2640](https://gitcode.com/cann/ops-cv/issues/2640) 等 2 项 | [仅含表头的精度报告在独立检查函数中被判通过](../../catalog/rejected.md) | 测试条数与成功条数都为零会满足全量成功条件，但尚不能据此认定生产流程漏检。 | 核对实际执行退出状态、发现的测试数及结果行数，检查上游是否已阻断零样本。 |
| [ops-test-kit #153](https://gitcode.com/cann/ops-test-kit/issues/153) 等 4 项 | [普通比较器在数值运算之前异常中断](../../catalog/rejected.md) | 属于无法验证，未证明错误数值已经通过。 | 比较相同的连续、非连续输入，确认真实计算并生成指标。 |
| [ops-test-kit #174](https://gitcode.com/cann/ops-test-kit/issues/174) | [高精度真值超出 FP32 表示范围时的仲裁待确认](../../catalog/rejected.md) | 尚缺明确应当放行的判例，不能直接认定工具错误。 | 用饱和与溢出策略分组复核。 |
| [ops-test-kit #199](https://gitcode.com/cann/ops-test-kit/issues/199) 等 2 项 | [扁平精度容差的负数曾仅告警放行](../../catalog/rejected.md) | 非法声明可能影响旧结果，未证明合法用例受到影响。 | 用嵌套和扁平两种格式检查负值均被拒绝。 |
| [ops-test-kit #201](https://gitcode.com/cann/ops-test-kit/issues/201) 等 6 项 | [手工输入和标杆文件未装载或无法回读](../../catalog/rejected.md) | 已证实回放中断，尚无静默通过证据。 | 逐文件回环检查实际输入、参考的类型、形状和内容。 |
| [ops-test-kit #362](https://gitcode.com/cann/ops-test-kit/issues/362) 等 3 项 | [精度汇总未包含确定性或批一致性判断](../../catalog/rejected.md) | 精度和一致性分开报送，是否强制联合失败取决于流程要求。 | 消费汇总的任务必须分别读取确定性和批一致性结果。 |
| [ops-test-kit #421](https://gitcode.com/cann/ops-test-kit/issues/421) 等 2 项 | [极端 float64 向量的余弦平方和上下溢](../../catalog/rejected.md) | 已知比较器边界，实际算子可达性尚无公开样本。 | 在能输出这些量级的正式用例中，用归一化余弦作对照。 |
| [ops-test-kit #434](https://gitcode.com/cann/ops-test-kit/issues/434) 等 2 项 | [AscendQuantV2 示例参考没有计算非零 offset](../../catalog/rejected.md) | 只有复用示例并传非零 offset 才受影响，缺乏生产测试集复用证据。 | 检查实际标杆是否取第三个输入，对照非零偏移和饱和边界。 |
| [ops-test-kit #436](https://gitcode.com/cann/ops-test-kit/issues/436) | [Conv2D 示例把非对称 padding 左右对调](../../catalog/rejected.md) | 只在复制该示例且左右补齐不一致时适用。 | 用仅左侧非零的输入对照手算输出位置。 |
| [ops-test-kit #440](https://gitcode.com/cann/ops-test-kit/issues/440) | [DynamicQuantUpdateScatterV2 示例的第三方参考复用 CPU 计算](../../catalog/rejected.md) | 与 INF-1760 同属参考独立性不足，尚未证实已被真实测试使用。 | 核对参与计算的实际设备和实现，注入单侧参考偏差验证独立性。 |
| [ops-test-kit #469](https://gitcode.com/cann/ops-test-kit/issues/469) 等 2 项 | [批一致性脚本未识别目录式输出文件](../../catalog/rejected.md) | 样本结果存在但无法读取，属证据链中断。 | 用相同结果分别按两种布局归档，验证配对数一致。 |
| [ops-test-kit #480](https://gitcode.com/cann/ops-test-kit/issues/480) 等 2 项 | [MX 参考舍入先加半单位会把 0.5 的前驱提前进位](../../catalog/rejected.md) | 参考算法对恰好一半和前一个可表示值未作区分。 | 比较正负 0.5、两侧相邻值与有符号零，保持原输入精度。 |
| [ops-test-kit #486](https://gitcode.com/cann/ops-test-kit/issues/486) 等 5 项 | [转置低精度输入在搬运到设备或 NPU 标杆时失败](../../catalog/rejected.md) | 目前表现为显式搬运失败，不能判为内核精度错误。 | 分别对照连续基底和转置视图，先核验输入是否实际送达。 |
| [ops-test-kit #497](https://gitcode.com/cann/ops-test-kit/issues/497) 等 2 项 | [TND 和分页 KV 需要按逻辑样本映射做批一致性检查](../../catalog/rejected.md) | 属于映射能力扩展，尚不足以确认线上漏检。 | 先用已知对应的样本对检查有效行，再交换物理页验证逻辑等价。 |
| [ops-test-kit #514](https://gitcode.com/cann/ops-test-kit/issues/514) | [确定性检查覆盖未定义区域，可能引入无关差异](../../catalog/rejected.md) | 尚无充足的真实误判日志。 | 只改未定义区域，观察有效样本判定能否保持稳定。 |
| [ops-test-kit #552](https://gitcode.com/cann/ops-test-kit/issues/552) 等 2 项 | [cosine 未隔离特殊值，相同输入也得到 NaN 相似度](../../catalog/rejected.md) | 维护者确认纯 CPU 合成样本，正式算子触发证据不足，已关闭。 | 覆盖双方同位、单侧和异号无穷，独立验证剩余有限位。 |
| [ops-test-kit #563](https://gitcode.com/cann/ops-test-kit/issues/563) | [标杆文件不能区分同一存储类型下的不同计算精度](../../catalog/rejected.md) | 有实际来源歧义，单凭命名不能证明已经误用某个标杆。 | 在同一目录分别生成普通和升精度文件，核查回放选择及元数据。 |
| [ops-test-kit #582](https://gitcode.com/cann/ops-test-kit/issues/582) 等 3 项 | [uint1 将 uint8 所有非零值压成 1 导致偏置](../../catalog/rejected.md) | 生成器层存在偏置，未见真实算子遗漏分支的证据。 | 在实际掩码用例上核对打包前和解包后的比特分布。 |
| [ops-test-kit !582](https://gitcode.com/cann/ops-test-kit/merge_requests/582) | [按单维基底克隆转置权重可能使设备侧误认方向](../../catalog/rejected.md) | 主机结构证据充分，尚缺真实设备前后对照。 | 比较克隆前后基底描述、转置判定及相同权重的实际输出。 |
| [ops-test-kit #600](https://gitcode.com/cann/ops-test-kit/issues/600) 等 2 项 | [UniqueSpec 示例错误地将两路实测彼此配对](../../catalog/rejected.md) | 维护者明确该示例不进入安装和执行链，保留复用风险。 | 令两个实测完全相同但均错误，确保与对应参考逐一比较。 |
| [ops-test-kit #621](https://gitcode.com/cann/ops-test-kit/issues/621) 等 3 项 | [TF 图签名未还原 TensorList 层级](../../catalog/rejected.md) | 显式阻断用例，无假通过证据。 | 验证单成员、多成员列表在 eager、静态图和动态图的绑定一致。 |
| [ops-test-kit #695](https://gitcode.com/cann/ops-test-kit/issues/695) 等 2 项 | [正态分布整数采样会越过小数边界](../../catalog/rejected.md) | 与均匀采样处理不同，限于这个备数配置，尚无支持契约。 | 先声明有采样宽度的整数范围，核对 normal 和 uniform 的区间外样本数。 |
| [ops-test-kit #702](https://gitcode.com/cann/ops-test-kit/issues/702) 等 3 项 | [三方特殊值互异时硬失败与待复核的标准差异](../../catalog/rejected.md) | 三方互异缺少可信多数，不能据此确认设备错误或认定通过。 | 区分同号无穷、异号无穷、NaN 与有限值，核验标准和最终状态。 |
| [ops-test-kit #704](https://gitcode.com/cann/ops-test-kit/issues/704) 等 3 项 | [Host tiling 测试容量未按具体产物声明设置](../../catalog/rejected.md) | 可能漏测产物容量约束，未见真实算子错误通过的直接证据。 | 核对产物声明和测试上下文容量，记录约束检查是否触发。 |
| [ops-test-kit #706](https://gitcode.com/cann/ops-test-kit/issues/706) 等 2 项 | [相邻 FP64 端点生成正态样本时标准差归零](../../catalog/rejected.md) | 当前可证备数中断，尚无错误结果被判通过的证据。 | 以相邻可表示值做上下界，检查退化分布和显式错误。 |
| [ops-test-kit !848](https://gitcode.com/cann/ops-test-kit/merge_requests/848) | [MC2 参考工具中的类型字符串映射错误](../../catalog/rejected.md) | 目前只有映射层测试，暂无正式比较受影响的样例。 | 从实际参考调用核对输入类型、导出的字符串和消费端解释。 |
| [flash-linear-attention-npu #39](https://github.com/flashserve/flash-linear-attention-npu/issues/39) | [GDN FwdH 的 v_new 出现非有限值](../../catalog/rejected.md) | 缺少两种调用的逐项实测、版本定位和修复，不能套用 A5 的 #236。 | 固定输入检查各阶段有限性，分别保存初态为空和为零的 h、v_new，与逐块参考对照。 |
| [flash-linear-attention-npu PR #163](https://github.com/flashserve/flash-linear-attention-npu/pull/163) | [分段 KDA 的中间结果依赖未明确表达](../../catalog/rejected.md) | 缺少同一输入修改前的失败记录，不能把通过的单次结果视为依赖缺失已导致可复现错算。 | 比较原版和仅补显式输入版本，重复检查阶段间产物与最终输出。 |
| [flash-linear-attention-npu PR #283](https://github.com/flashserve/flash-linear-attention-npu/pull/283) 等 2 项 | [KKT 开发版尾块与写回宽度不一致](../../catalog/rejected.md) | 旧版 #283 未合入，#319 连同修正一起合入，未证明有缺陷的版本曾出现在上游主线。 | 比较 #283 与 #319 的部分尾块及变长读回值，并与后续 #475 的有效长度搬运分开。 |
| [flash-linear-attention-npu PR #297](https://github.com/flashserve/flash-linear-attention-npu/pull/297) | [A2 多个混合尾长用例出现成片非有限值](../../catalog/rejected.md) | 缺少定位根因的独立修复。与 #440 等 KDA 尾块问题症状重叠，未建立一一映射。 | 在已合入尾块修复的版本复用原始矩阵，分析首个异常阶段及重算开关差异。 |
| [flash-linear-attention-npu PR #324](https://github.com/flashserve/flash-linear-attention-npu/pull/324) 等 3 项 | [KKT 尾块读取超出有效列](../../catalog/rejected.md) | 内存检查通过不能证明此前已经发生数值错误。两条已合入 PR 明示精度和确定性未验证。 | 对尾长 1、15、16、BT−1 分别检查内存和每行结果，与 CPU 参考比较。 |
| [flash-linear-attention-npu #325](https://github.com/flashserve/flash-linear-attention-npu/issues/325) 等 3 项 | [KDA 单尾块递推与多阶段同步争议](../../catalog/rejected.md) | 原报告混合多个问题，后续主线未复现，未见单项修复前后隔离对照。 | 固定原始版本、初态与变长元数据，分别对照尾块的递推恒等式和同步状态。 |
| [flash-linear-attention-npu #349](https://github.com/flashserve/flash-linear-attention-npu/issues/349) 等 2 项 | [A5 KDA 短尾块重复运行输出位模式变化](../../catalog/rejected.md) | Post-WU 与 #440 的工作区别名问题相关，系数事件未提供单独消融，尚不能单列独立根因。 | 在 #440 修复后基线上逐项切换 Finalize 事件修正，重复检查零和非零初态。 |
| [flash-linear-attention-npu PR #359](https://github.com/flashserve/flash-linear-attention-npu/pull/359) | [FwdO 空子块仍构造指针和执行搬运](../../catalog/rejected.md) | 改动前描述的是卡住或访问异常风险，未给出有效输出行被污染的对照。 | 在尾长 1 与 2 下比较有效行输出并行做内存检查。 |
| [flash-linear-attention-npu #360](https://github.com/flashserve/flash-linear-attention-npu/issues/360) 等 4 项 | [KKT 重复调用时事件可能重复初始化](../../catalog/rejected.md) | 事件风险存在，现有对照未呈现数值退化。 | 固定输入反复调用并交替不同形状，分别比对结果和事件检查。 |
| [flash-linear-attention-npu #407](https://github.com/flashserve/flash-linear-attention-npu/issues/407) | [GDN 变长短尾块仅终态误差明显升高](../../catalog/rejected.md) | 增加子块屏障未改善，报告没有确定根因。未证明上游 #468 就是对此问题的修复。 | 在原分支与上游同输入扫尾长 1、15、16、17，分别检查 o 和终态，对照 BF16 与 FP32 初态。 |
| [flash-linear-attention-npu #428](https://github.com/flashserve/flash-linear-attention-npu/issues/428) | [A5 KDA 短尾与常规路径有 63 条终态未过精度](../../catalog/rejected.md) | 解决 launch 卡住或通过确定性检查，均不足以说明已解决终态偏差。报告缺少逐例归因。 | 保留原 63 个用例并核对修复后结果，分别检查初态、分块更新和终态。 |
| [flash-linear-attention-npu PR #463](https://github.com/flashserve/flash-linear-attention-npu/pull/463) 等 2 项 | [递推 KDA 在 K=128 时调整片上状态缓冲](../../catalog/rejected.md) | 未给出调整前后同一输入的数值偏差或现场故障记录。 | 核对 K=128 下状态输入输出与非连续步长，并检查缓冲区使用。 |
| [flash-linear-attention-npu PR #518](https://github.com/flashserve/flash-linear-attention-npu/pull/518) | [GDN 省略可选 A 时路径选择及多阶段写回风险](../../catalog/rejected.md) | 多项修复共同验证，未显示旧路由返回了错误数值还是拒绝执行。 | 固定合法自然指数输入，仅切换可选 A 和 cumsum，比较路径选择、状态及主输出。 |
| [flash-linear-attention-npu PR #542](https://github.com/flashserve/flash-linear-attention-npu/pull/542) | [融合 GDN 私有 tiling 与公开实现可能冲突](../../catalog/rejected.md) | 不能把结构隔离改动认定为该形状的已证实修复。 | 固定安装包和加载顺序，核对实际 tiling 类型、形状与输出差异。 |
| [flash-linear-attention-npu #550](https://github.com/flashserve/flash-linear-attention-npu/issues/550) | [MindSpore 调用 SolveTri 后返回空结果](../../catalog/rejected.md) | 未证实是内核计算问题，类型转换未生效仅为推测。 | 在入口记录真实 dtype、shape 和调用状态，检查返回张量与有效块元数据。 |
| [flash-linear-attention-npu #555](https://github.com/flashserve/flash-linear-attention-npu/issues/555) | [SolveTri 部分用例的确定性报告未能复现](../../catalog/rejected.md) | 没有同版本同种子的修复前后差异，不能归于 #554。 | 固定原失败 ID、输入和设备，逐轮保留输出位模式与形状信息。 |
| [flash-linear-attention-npu #563](https://github.com/flashserve/flash-linear-attention-npu/issues/563) 等 2 项 | [A5 FwdO 的 Stage5 缩放顺序与 Triton 不同](../../catalog/rejected.md) | 缺少前后误差、门限及通过结果。问题由管理规则关闭。 | 冻结两项中间值，比较两种浮点运算顺序的误差及最终输出。 |
| [flash-linear-attention-npu #575](https://github.com/flashserve/flash-linear-attention-npu/issues/575) 等 3 项 | [KDA 门控暂存区缺少读完后再写的依赖](../../catalog/rejected.md) | 可证实的是竞争告警，未给出由此导致的有效输出偏差，不能据此确认 #325 的症状。 | 同时运行竞争检查及重复输入数值对照，逐项核对门控前缀和及尾块。 |
| [flash-linear-attention-npu #731](https://github.com/flashserve/flash-linear-attention-npu/issues/731) 等 3 项 | [GDN 前向精度复检原始失败集未完整对齐](../../catalog/rejected.md) | 复测未列出与原失败用例逐一对应的证据，无法断言原 7 例全部修复或归因于单一算法。 | 按原 10 个用例 ID 和量化输入重跑，分开比较 cumsum、其他中间输出和主输出。 |
| [flash-linear-attention-npu #875](https://github.com/flashserve/flash-linear-attention-npu/issues/875) | [A5 KDA 多组精度异常的统计口径不一致](../../catalog/rejected.md) | 分组计数超过该报告精度失败总量。没有逐例记录证明与其他平台的调度、工作区或尾块问题同因。 | 按设备、布局、头数、序列长度重新导出失败样本，区分超时和数值异常后分别复现。 |
| [flash-linear-attention-npu PR #941](https://github.com/flashserve/flash-linear-attention-npu/pull/941) | [GDN 输出与掩码阶段复用局部缓冲区的竞争待分离](../../catalog/rejected.md) | 探针所属版本与上游基线的对照不足，且同一 PR 同时改写掩码分片和流水。尚不能确认已发布版本存在相同竞争。 | 在上游父提交、引入分片的中间提交、仅移动等待点的版本固定种子逐一回放。 |
| [flash-linear-attention-npu #1165](https://github.com/flashserve/flash-linear-attention-npu/issues/1165) | [Triton KKT 在不同进程中间歇返回有限错误值](../../catalog/rejected.md) | 多节点复现支持现象存在，尚无责任代码和单独修复对照。与 AscendC 的 CPU 标杆争议分开处理。 | 保存相同输入和中间张量，在新进程及同进程多轮复测，按后端独立比对。 |
| [flash-linear-attention-npu PR #1203](https://github.com/flashserve/flash-linear-attention-npu/pull/1203) | [KDA chunk32 单 token 用例重复运行时精度判定不稳定](../../catalog/rejected.md) | PR 清理实现格式，作者未将超差归因于该变更。同输入和同环境的原版对照不足。 | 冻结输入、标杆和种子，保存每轮输出，对照原实现和清理后的实现。 |
| [flash-linear-attention-npu PR #1204](https://github.com/flashserve/flash-linear-attention-npu/pull/1204) 等 2 项 | [GDN Preload 等待信号的环形队列索引变更待验证](../../catalog/rejected.md) | 代码可确认修改了同步目标，但无法从标题推断是算术溢出、非有限值还是其他表现。 | 构造队头非零和回绕场景，逐流记录等待对象及状态输出，和串行版本对照。 |
| [flash-linear-attention-npu #1207](https://github.com/flashserve/flash-linear-attention-npu/issues/1207) 等 2 项 | [GDN 分块前向终态与中间态超差，调度归因缺乏版本对照](../../catalog/rejected.md) | 旧实现与评论中的根因描述矛盾。原例未展示 packed 元数据，缺少相同输入对旧版的回放。非零缩放与零缩放哨兵问题应分开。 | 固定执行器、样本和输入，比较 35b8c19 与 00e7284e 的定长和 packed 路径，逐头追踪 h、final_state。 |
| [flash-linear-attention-npu PR #1413](https://github.com/flashserve/flash-linear-attention-npu/pull/1413) 等 2 项 | [GDN Preload 的双重衰减描述缺少旧版本实现佐证](../../catalog/rejected.md) | 不能确认所谓双重衰减存在于修复前的上游版本，可能来自开发中间态。广播分段和 FP32 递推属于不同变更，整组 5600 例通过不能拆分为各项独立证据。 | 保留旧版本、开发中间提交和最终提交，在固定门控下核对每步衰减次数，并独立开关尾块广播分段。 |
| [flash-linear-attention-npu #1419](https://github.com/flashserve/flash-linear-attention-npu/issues/1419) | [Kimi Linear 实际预填输入的逐 token 输出偏差仍待定位](../../catalog/rejected.md) | 两个入口的支持范围和输出问题不同。递推入口超规格可解释其自身失败，不能据此判断分块前向偏差已解决。 | 在各版本支持的输入范围内分开回放两条路径，分别比对逐 token 输出、终态及块内外贡献。 |
| [flash-linear-attention-npu PR #1496](https://github.com/flashserve/flash-linear-attention-npu/pull/1496) | [KDA C64 的 K128 BF16 路径调整缺少单项故障对照](../../catalog/rejected.md) | 缺少可独立复核的旧版失败样本与单一变更对应关系。 | 固定 K128 和原输入，逐项切换 gate 与中间状态精度，保留第一次差异的位置。 |
| [flash-linear-attention-npu PR #1599](https://github.com/flashserve/flash-linear-attention-npu/pull/1599) | [KDA C64 集成修复中的前向门控变化缺少独立故障对照](../../catalog/rejected.md) | 缺少前向旧版、仅替换尾部公式后的同输入输出对照。反向参考差异无法证明前向内核出错。 | 独立固定负尾输入和 gate 放大倍率，分别记录激活值、状态与输出，再对照高精度参考。 |
| [flash-linear-attention-npu PR #1630](https://github.com/flashserve/flash-linear-attention-npu/pull/1630) | [KDA KV64 的 BF16 输出在门控输入适配前已超差](../../catalog/rejected.md) | FP16 门控输入适配无法解释基线偏差。尚不能确认和非方形规格或其他门控舍入同因。 | 固定输入与初态分开比较 KV64、KV128 的首个误差位置和独立递推参考。 |
| [flash-linear-attention-npu PR #1632](https://github.com/flashserve/flash-linear-attention-npu/pull/1632) 等 2 项 | [KDA BF16 非方形前向超差仍需区分参考误差与实现问题](../../catalog/rejected.md) | 现有证据不能归因为新增规格处理。#1634 明确历史差异尚待对当前包复测。 | 保留阈值和种子，比较原生、补零裁剪、独立高精度递推三组结果。 |
| [flash-linear-attention-npu #1666](https://github.com/flashserve/flash-linear-attention-npu/issues/1666) 等 2 项 | [显式传入负一的卷积缓存更新异常缺少可复现输入](../../catalog/rejected.md) | 与 #1036 中 None 被错误转为 0 的证据不同。直接传入负值时究竟哪些行发生异常仍未确认。 | 分别用省略参数、None、-1、0 及混合状态索引，保存更新前后逐行值并核对实参。 |
| [flash-linear-attention-npu #1693](https://github.com/flashserve/flash-linear-attention-npu/issues/1693) | [AscendC KKT 严格下三角比对集中失败](../../catalog/rejected.md) | 高占比零元素会影响全矩阵统计。其他版本测试代码存在 beta 广播方向争议，尚未核实本次执行器版本及其参考实现。 | 核对真实形状而非占位字段，用独立标量公式按行施加 beta，分别比较下三角非零区及其余零区。 |
| [flash-linear-attention-npu PR #1726](https://github.com/flashserve/flash-linear-attention-npu/pull/1726) 等 2 项 | [A2 ChunkFwdH 矩阵流水复用 L0C 的写序风险](../../catalog/rejected.md) | 跨核信号和矩阵流水的排序范围不同。旧版竞争告警未附带实际数值偏差。 | 沿相同几何重复执行，逐块比较状态并对照有无矩阵流水屏障的结果。 |
| [flash-linear-attention-npu #1737](https://github.com/flashserve/flash-linear-attention-npu/issues/1737) 等 2 项 | [A6 卷积原地更新跨窗口时可能重读上一窗口输出](../../catalog/rejected.md) | 尚缺修复前上游版本在显式别名条件下的逐项错误对照。报告另列 varlen-qsl 在两版完全相同的偏差，不能归于本问题。 | 在相同输入下比较 out=x 与独立输出缓冲，逐窗核对原始历史行、输出和 conv_state。 |

## 不收录

| 主要来源 | 记录 | 判断依据 | 核查方法 |
|---|---|---|---|
| [ops-cv #1109](https://gitcode.com/cann/ops-cv/issues/1109) 等 5 项 | [传统光栅化深度离散化导致近邻面排序丢失](../../catalog/rejected.md) | 几何绘制的面排序误差。现有材料没有把这一输入条件与大模型推理结果关联，不能只凭仓库支持混元 3D 纳入主库。 | 需要实际模型的可追踪调用和输出影响证据。 |
| [ops-test-kit #18](https://gitcode.com/cann/ops-test-kit/issues/18) 等 3 项 | [确定性选项咨询、性能采样和批比较能力需求](../../catalog/rejected.md) | 这些记录本身不证明精度误判。 | 以实际运行记录为依据评估相关缺陷。 |
| [ops-test-kit #39](https://gitcode.com/cann/ops-test-kit/issues/39) 等 4 项 | [报告展示、校验退出方式和空目录回退缺少精度错判证据](../../catalog/rejected.md) | 各项无法证明数值比较出错。 | 核对同一用例、同一执行通路的实际输出和判据。 |
| [ops-test-kit #53](https://gitcode.com/cann/ops-test-kit/issues/53) 等 3 项 | [静态审查提出的潜在异常仍缺复现路径](../../catalog/rejected.md) | 尚不足以证明目标算子的测试结论失真。 | 需要正式用例、输入及被错误判定的输出。 |
| [ops-test-kit #95](https://gitcode.com/cann/ops-test-kit/issues/95) 等 5 项 | [同元素数的不同 shape 通过数值比较属于约定](../../catalog/rejected.md) | 单独调用展平比较器不能证明真实执行漏检。输出数目不一致另行核查。 | 需在正式入口复现错误形状绕过契约，或单列 shape 断言。 |
| [ops-test-kit #180](https://gitcode.com/cann/ops-test-kit/issues/180) 等 5 项 | [声明、支持范围或复现材料不足](../../catalog/rejected.md) | 不能据此推定正式路径存在数值错误。 | 补齐受支持的 dtype、精度标准、同一版本的原始比对记录。 |
| [ops-test-kit #246](https://gitcode.com/cann/ops-test-kit/issues/246) 等 4 项 | [整数和布尔输出绕过正式路由直测浮点判据](../../catalog/rejected.md) | 直接调用 stat_rel_err 或 isclose 的极值反例未进入正式执行路径。 | 保留 CLI、Spec 与默认路由的断言，实际路由变化时再评估。 |
| [ops-test-kit #314](https://gitcode.com/cann/ops-test-kit/issues/314) 等 4 项 | [独立调用批一致性脚本时空结果和零字节样本可通过](../../catalog/rejected.md) | 脱离实际调用约束的合成样例暂不作为已发生漏检。 | 若独立使用脚本，额外断言非空记录和有效输出。 |
| [ops-test-kit #323](https://gitcode.com/cann/ops-test-kit/issues/323) 等 2 项 | [双侧同位 NaN 允许不同载荷](../../catalog/rejected.md) | 只改变载荷不能证明数值语义错误。 | 需要逐位一致性时另行核验载荷，复数另一分量仍须单独比较。 |
| [ops-test-kit #343](https://gitcode.com/cann/ops-test-kit/issues/343) 等 6 项 | [空 worker 或不合规 TensorList 直接调用反例缺正式入口](../../catalog/rejected.md) | 直接调用内部工具暴露的防御性空缺未证实在真实链路可达。 | 先提供正式用例和实际入口调用栈。 |
| [ops-test-kit #437](https://gitcode.com/cann/ops-test-kit/issues/437) | [MatMulV3 的性能示例缺数值参考](../../catalog/rejected.md) | 没有将未比较报告为通过的证据。 | 按新增测试覆盖需求处理。 |
| [ops-test-kit #442](https://gitcode.com/cann/ops-test-kit/issues/442) 等 2 项 | [随机抽取用例未承诺受输入生成种子控制](../../catalog/rejected.md) | 选择集合不同与同一条备数不可复现是两种问题。 | 用固定 ID 对照输入一致性。 |
| [ops-test-kit #517](https://gitcode.com/cann/ops-test-kit/issues/517) 等 2 项 | [越界整数固定值在 NumPy 1.x 回绕](../../catalog/rejected.md) | 错误用例声明无法作为合法输入的验证结论。 | 生成前校验固定整数是否属于目标 dtype。 |
| [ops-test-kit #560](https://gitcode.com/cann/ops-test-kit/issues/560) 等 5 项 | [未支持的格式别名、假设分支和缺省属性需求](../../catalog/rejected.md) | 缺乏既有支持契约下的错误结论。 | 先用合法格式和显式属性核对正式入口。 |
| [ops-test-kit #569](https://gitcode.com/cann/ops-test-kit/issues/569) 等 3 项 | [辅助输出按设计省略参考，原报告撤回](../../catalog/rejected.md) | 此复现不能证明正常数值槽漏检。 | 与 #597 的强制数值输出区分，按 TestSpec 确认槽位用途。 |
| [ops-test-kit #577](https://gitcode.com/cann/ops-test-kit/issues/577) | [未自动将确定性等级传给参考插件属于契约范围](../../catalog/rejected.md) | 自动透传是功能建议，尚无实际错判。 | 对依赖等级的插件显式声明对应参数。 |
| [ops-test-kit #684](https://gitcode.com/cann/ops-test-kit/issues/684) 等 2 项 | [requant 低精度减法把略大于 1 的差值舍入到 1](../../catalog/rejected.md) | 维护者复现后说明普通浮点显式指定 requant 不属于当前支持场景，已关闭。 | 穷举差值等于 1 和刚刚大于 1 的双向样例，与加宽参考对照。 |
| [flash-linear-attention-npu PR #108](https://github.com/flashserve/flash-linear-attention-npu/pull/108) 等 2 项 | [CausalConv1D 修正 head_num 参数透传](../../catalog/rejected.md) | 缺少旧版在合法调用下的输出错误对照。 | 检查头数实参和设备端收到的属性是否一致。 |
| [flash-linear-attention-npu PR #152](https://github.com/flashserve/flash-linear-attention-npu/pull/152) | [KDA 尾块计算性能优化](../../catalog/rejected.md) | 没有独立错算证据。 | 仅在同输入输出不等价时重审。 |
| [flash-linear-attention-npu PR #157](https://github.com/flashserve/flash-linear-attention-npu/pull/157) | [KDA 前向补充导出项](../../catalog/rejected.md) | 接口扩展未给出错误计算样本。 | 核对输出项顺序、形状和数值。 |
| [flash-linear-attention-npu PR #178](https://github.com/flashserve/flash-linear-attention-npu/pull/178) | [KDA 安全门控分支改为模板分派](../../catalog/rejected.md) | 本项记录的是执行方式调整，未证明独立的错误累加。 | 对照两种门控开关下相同输入的累加结果。 |
| [flash-linear-attention-npu PR #181](https://github.com/flashserve/flash-linear-attention-npu/pull/181) | [补充 KDA FP16 中间输出路径](../../catalog/rejected.md) | 说明对应能力补充，缺少合法执行后的错误值。 | 检查中间结果可用性及与参考的逐项差异。 |
| [flash-linear-attention-npu PR #216](https://github.com/flashserve/flash-linear-attention-npu/pull/216) | [GDN 示例切换到 AscendC 的局部前缀和](../../catalog/rejected.md) | 实现切换本身不能证明历史数值错误。 | 在相同分块和变长边界下比较各实现。 |
| [flash-linear-attention-npu #234](https://github.com/flashserve/flash-linear-attention-npu/issues/234) | [A3 算子验证进程异常退出](../../catalog/rejected.md) | 没有产出可比较的数值。 | 复测安装版本、内存及进程状态后另作数值验证。 |
| [flash-linear-attention-npu PR #240](https://github.com/flashserve/flash-linear-attention-npu/pull/240) | [GDN 输出阶段的矩阵乘优化](../../catalog/rejected.md) | 未见具体数值故障或错误结果。 | 回归核对输出矩阵和性能即可。 |
| [flash-linear-attention-npu #258](https://github.com/flashserve/flash-linear-attention-npu/issues/258) 等 2 项 | [异步 ctypes 调用未及时释放工作区](../../catalog/rejected.md) | 属于资源生命周期问题，未证实错误结果。 | 同步完成后记录长循环的工作区占用。 |
| [flash-linear-attention-npu #337](https://github.com/flashserve/flash-linear-attention-npu/issues/337) 等 2 项 | [A5 KDA 多块执行超时](../../catalog/rejected.md) | 日志证据指向执行中断，未见输出错误。 | 分开检查同步超时和已完成调用的正确性。 |
| [flash-linear-attention-npu PR #422](https://github.com/flashserve/flash-linear-attention-npu/pull/422) | [独立 FwdH 的模板与测试交付](../../catalog/rejected.md) | 缺少错算记录。 | 确认各有效 V 分支的结果通过回归。 |
| [flash-linear-attention-npu PR #495](https://github.com/flashserve/flash-linear-attention-npu/pull/495) 等 2 项 | [GDN 前向未透传可选分块状态输出](../../catalog/rejected.md) | 接口缺项，未给出已返回的 o 或 h 错算。 | 分别启用和关闭可选 h，检查返回项和状态布局。 |
| [flash-linear-attention-npu #515](https://github.com/flashserve/flash-linear-attention-npu/issues/515) | [RecomputeWUFwd 对非法输入返回不同错误码](../../catalog/rejected.md) | 属于非法参数反馈，未涉及有效输入的计算结果。 | 分别断言空指针和类型、形状错误码。 |
| [flash-linear-attention-npu #539](https://github.com/flashserve/flash-linear-attention-npu/issues/539) 等 2 项 | [A5 GDN 拼接路径扩展指数与归一化开关](../../catalog/rejected.md) | 主要是支持范围扩展，没有证据表明原已支持配置返回错误结果。 | 核对各开关组合与独立阶段的输出和布局。 |
| [flash-linear-attention-npu #578](https://github.com/flashserve/flash-linear-attention-npu/issues/578) | [KDA 的 K/V 支持范围曾与文档不符](../../catalog/rejected.md) | 版本间的参数范围不同，未给出合法成功调用后的数值错误。 | 按版本对齐公开范围、host 校验和实际支持档位。 |
| [flash-linear-attention-npu #581](https://github.com/flashserve/flash-linear-attention-npu/issues/581) 等 2 项 | [GDN 混合精度输入与六项输出接口不一致](../../catalog/rejected.md) | 已知现象是参数和解包异常，未证实有效输出存在误差。 | 分别检查六项返回值与自动、显式升精度的一致性。 |
| [flash-linear-attention-npu PR #748](https://github.com/flashserve/flash-linear-attention-npu/pull/748) 等 2 项 | [SolveTri 包装层移除布局防护](../../catalog/rejected.md) | 没有独立的求解故障。#554 的实证限于 A3 NTD，不以这两个标题扩大到其他布局。 | 对照各版本可达布局与实际 kernel 分派。 |
| [flash-linear-attention-npu #768](https://github.com/flashserve/flash-linear-attention-npu/issues/768) | [KDA 性能优化方向协调](../../catalog/rejected.md) | 没有实际错算报告。 | 若出现可复现偏差另行跟踪。 |
| [flash-linear-attention-npu PR #887](https://github.com/flashserve/flash-linear-attention-npu/pull/887) | [GDN 融合前向的 BF16 门控组合在准备阶段报错](../../catalog/rejected.md) | 调用显式失败，未返回错误数值。 | 把 dtype 支持矩阵和接口可执行性单独回归。 |
| [flash-linear-attention-npu #936](https://github.com/flashserve/flash-linear-attention-npu/issues/936) 等 5 项 | [GDN 跨核前缀表在异步变长执行中触发设备异常](../../catalog/rejected.md) | 主要证据是设备执行中止。未取得执行成功却数值错误的独立对照。 | 按分支检查游标化改动是否覆盖复用内核，对成功运行另作数值回放。 |
| [flash-linear-attention-npu PR #937](https://github.com/flashserve/flash-linear-attention-npu/pull/937) | [A5 Merge 的搬运竞争引发明确设备报错](../../catalog/rejected.md) | 可核实的影响是显式异常，未提供静默错误结果。 | 区分运行错误、内存告警和精度对比，逐项验收。 |
| [flash-linear-attention-npu #942](https://github.com/flashserve/flash-linear-attention-npu/issues/942) 等 2 项 | [张量被直接用作条件导致入口异常](../../catalog/rejected.md) | 显式调用错误，没有错误结果被下游消费的证据。 | 分别测试列表、Tensor、缺省索引与预计算索引。 |
| [flash-linear-attention-npu PR #947](https://github.com/flashserve/flash-linear-attention-npu/pull/947) | [GDN 前缀表回合未独立给出错误输出](../../catalog/rejected.md) | 没有可单独归因的数值失败证据。 | 结合实际合入分支和最小失败输入核对。 |
| [flash-linear-attention-npu PR #1087](https://github.com/flashserve/flash-linear-attention-npu/pull/1087) | [GDN 尾段的空子块仍发起零计数搬运](../../catalog/rejected.md) | 检测记录没有给出有效输出发生偏差的例子。 | 在长度 64、65、66 时分别检查空子块搬运和有效行输出。 |
| [flash-linear-attention-npu #1161](https://github.com/flashserve/flash-linear-attention-npu/issues/1161) | [KDA 因果评分的统一要求源自同一缺陷](../../catalog/rejected.md) | 该需求把已有问题推广到更多入口，未独立确认其他实现出现同类错误。 | 在每个入口固定前缀并扰动后缀，独立检查前缀评分。 |
| [flash-linear-attention-npu PR #1209](https://github.com/flashserve/flash-linear-attention-npu/pull/1209) | [KDA 分块精度套件合并本身未修改数值实现](../../catalog/rejected.md) | 本次变更范围为测试迁移，缺少可确认的错误输出。 | 逐项比对迁移前后形状、容差及输出槽。 |
| [flash-linear-attention-npu PR #1211](https://github.com/flashserve/flash-linear-attention-npu/pull/1211) | [GDN 尾窗归一化会读到未填满的临时向量](../../catalog/rejected.md) | 未写槽位被整向量读取，尚无证据表明这些槽位改变了有效 token 的结果。 | 用非整窗长度和不同填充值回放，单独核对有效槽。 |
| [flash-linear-attention-npu #1240](https://github.com/flashserve/flash-linear-attention-npu/issues/1240) | [前处理内核的调试分支属于静态审查风险](../../catalog/rejected.md) | 未证实默认运行路径启用了调试逻辑，也无明确对照表明计算结果受到影响。 | 在发布构建中核查调试开关和输出对照。 |
| [flash-linear-attention-npu #1254](https://github.com/flashserve/flash-linear-attention-npu/issues/1254) | [分块累加的静态审查未给出数值异常](../../catalog/rejected.md) | 没有标杆算错或有效输入出现错误数值的复现证据。 | 分别维护接口约束、负例断言和精度回归。 |
| [flash-linear-attention-npu #1275](https://github.com/flashserve/flash-linear-attention-npu/issues/1275) | [KDA 分块融合入口补充一种变长布局](../../catalog/rejected.md) | 属于规格扩展，未给出原有支持范围内的错误结果。 | 按布局覆盖首尾空段和不同头数，验证接口支持范围。 |
| [flash-linear-attention-npu PR #1276](https://github.com/flashserve/flash-linear-attention-npu/pull/1276) | [A2 短首块提前舍入初态与已有递推机制重合](../../catalog/rejected.md) | 与 #1307 已归纳的同一路径首块读值、后续块状态传递重叠。没有独立新增机制。 | 用单 token 和多块样本分开检查初态读取及跨块携带精度。 |
| [flash-linear-attention-npu #1308](https://github.com/flashserve/flash-linear-attention-npu/issues/1308) | [KDA 阶段算子按物理形状拒绝合法逻辑视图](../../catalog/rejected.md) | 执行尚未到达计算内核，未证实成功返回错误值。 | 保留相同逻辑张量、不同物理形状的输入对照。 |
| [flash-linear-attention-npu #1320](https://github.com/flashserve/flash-linear-attention-npu/issues/1320) | [GDN chunk32 长序列 L1 写后写告警经确认为工具问题](../../catalog/rejected.md) | 已有具体工具误报案例，此处没有给出新的误判机制或修复前后数值差异。 | 用同一二进制比较检测器版本，独立保存输出。 |
| [flash-linear-attention-npu PR #1348](https://github.com/flashserve/flash-linear-attention-npu/pull/1348) | [KDA 非连续输入适配方案仍在评审](../../catalog/rejected.md) | 未证实原有合法输入存在静默数值错误。 | 统一基线后用相同逻辑内容的连续张量和视图互为对照。 |
| [flash-linear-attention-npu #1353](https://github.com/flashserve/flash-linear-attention-npu/issues/1353) 等 3 项 | [分块累加的缺省索引及输出类型在包装层被拒绝](../../catalog/rejected.md) | 目前只证实接口拒绝，未提供返回错误数值的样本。 | 覆盖缺省和显式索引，对照输出 dtype 及实际结果。 |
| [flash-linear-attention-npu PR #1372](https://github.com/flashserve/flash-linear-attention-npu/pull/1372) | [A2 Prepare 临时描述区复用出现检测告警](../../catalog/rejected.md) | 没有报告成功调用的有效结果发生偏差。 | 固定多头输入比较同步调整前后输出，分开核查无效输入的报错路径。 |
| [flash-linear-attention-npu PR #1380](https://github.com/flashserve/flash-linear-attention-npu/pull/1380) | [KDA 变长寻址优化的两条单轮超差经重复检查通过](../../catalog/rejected.md) | 没有确认游标寻址改变有效结果，单轮差异缺少稳定失败证据。 | 保留首次差异记录和重复检验分布，对照完整索引表与游标寻址。 |
| [flash-linear-attention-npu #1406](https://github.com/flashserve/flash-linear-attention-npu/issues/1406) 等 2 项 | [GDN ABI 静态自检脚本与实现不同步](../../catalog/rejected.md) | 现有证据指向静态检查失效，未涉及 CPU 数值标杆或实际输出。 | 保持接口检查与公开入口一致，单独验证数值测试是否正常运行。 |
| [flash-linear-attention-npu PR #1427](https://github.com/flashserve/flash-linear-attention-npu/pull/1427) | [CI 分阶段失败报告漏列一个跳过阶段](../../catalog/rejected.md) | 属于测试调度器的报告结构问题，没有算子精度证据。 | 用实际阶段清单核对失败和跳过状态。 |
| [flash-linear-attention-npu PR #1434](https://github.com/flashserve/flash-linear-attention-npu/pull/1434) | [GDN packed 调度调整缺少可单独归因的数值样本](../../catalog/rejected.md) | 未给出独立精度证据，不据此推断其他状态超差源于分核错误。 | 需取得实际布局、提交和逐头结果后再判断。 |
| [flash-linear-attention-npu PR #1442](https://github.com/flashserve/flash-linear-attention-npu/pull/1442) | [GDN 分块前向缩放已有同因记录](../../catalog/rejected.md) | 零缩放哨兵问题已在首阶段核查。性能变更不能解释其他输出槽的数值异常。 | 按原记录分别验证正零、负零和非零缩放下的输出。 |
| [flash-linear-attention-npu #1508](https://github.com/flashserve/flash-linear-attention-npu/issues/1508) 等 2 项 | [GDN 混合批非法元数据导致设备中止](../../catalog/rejected.md) | 可确认的是设备异常。重建环境差异不足以支持合法输入下静默数值错误。 | 在相同官方构建上分别回放合法和非法元数据，明确区分设备异常与结果偏差。 |
| [flash-linear-attention-npu PR #1520](https://github.com/flashserve/flash-linear-attention-npu/pull/1520) | [A5 守护报告拟允许缺少曾发生超时的 FP16 用例](../../catalog/rejected.md) | 属于覆盖策略提案，未证实错误数值或已生效的漏检。 | 单独报告必测、豁免与未执行的数量，超时用例保留复跑入口。 |
| [flash-linear-attention-npu PR #1539](https://github.com/flashserve/flash-linear-attention-npu/pull/1539) | [KDA 和 GDN 的直接启动适配未证实输出差异](../../catalog/rejected.md) | 提案聚焦启动方式和接口覆盖，未提供成功执行却输出异常的独立样本。 | 区分未支持、启动失败和两侧执行成功后的结果差异。 |
| [flash-linear-attention-npu #1612](https://github.com/flashserve/flash-linear-attention-npu/issues/1612) | [ChunkFwdO 单行尾块的空子块搬运已有历史修复](../../catalog/rejected.md) | 未给出修复前有效行错误输出的对照。该记录与 GDN vnew 阶段属于不同实现。 | 对于只有一行的尾块，分别验证两段尾处理均不向空子块分配任务。 |
| [flash-linear-attention-npu PR #1672](https://github.com/flashserve/flash-linear-attention-npu/pull/1672) 等 2 项 | [KDA 空序列逐字节对照拟退出默认检查](../../catalog/rejected.md) | 未合入的覆盖变更尚无证据表明导致漏检。 | 核对其余套件是否覆盖首部、内部、连续空段和保留初态。 |
| [flash-linear-attention-npu PR #1675](https://github.com/flashserve/flash-linear-attention-npu/pull/1675) | [KDA 原入口名变更导致 Python 显式失败](../../catalog/rejected.md) | 可复核的影响是调用无法执行。 | 覆盖扩展规格与小维度回调，分别检查函数解析和输出。 |
| [flash-linear-attention-npu #1677](https://github.com/flashserve/flash-linear-attention-npu/issues/1677) 等 3 项 | [KDA V2 遇重复序列边界时回退旧入口](../../catalog/rejected.md) | 报告证明路由限制，未证明 V2 悄然吞掉后续请求。与空段调度流被提前终止的机制不同。 | 逐段核对初态与终态，并记录实际路由，防止回退路径掩盖覆盖范围。 |
| [flash-linear-attention-npu PR #1733](https://github.com/flashserve/flash-linear-attention-npu/pull/1733) | [KDA 状态提交的双槽流水属于性能改造](../../catalog/rejected.md) | 没有已支持样本在旧版返回错误值的直接对照。 | 对同一批请求用独立串行提交比对状态及边界快照。 |

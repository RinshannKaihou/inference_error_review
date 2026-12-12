# 推理故障每日扫描 2026-12-12

## 1. 窗口与结论

- 扫描窗口：`2026-12-11T22:00:22Z` – `2026-12-12T23:00:22Z`（NPU 增量 cursor `2026-12-11T23:00:22Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261212T230022870195-dfpaak3e`，`generated_at=2026-12-12T23:00:22Z`；22 个来源全部 `complete=true`、`failures=[]`、`incomplete=null`。
- 候选：`inference.jsonl` 70,295 条；`inference_delta.jsonl` **2,654** 条，其中窗口内新建 **1,024** 条（issue 365、PR 659），窗口内被更新的旧条目 **1,630** 条。
- 本轮新建 **14 条** `pending_audit`：`INF-2786`–`INF-2799`；补充/勘误既有条目 7 条（`INF-2261` 补 5 条同机制证据，`INF-2775`、`INF-2153`、`INF-2074` 回访，`INF-0227`、`INF-2777`、`INF-2780` 返工单）；处理返工单 3 条。
- 有效覆盖与未覆盖范围见第 3–7 节；本轮不能表述为“22 仓逐条评估”。

## 2. Git 前置

- 分支 `main`，上游 `origin/main`；`git status --porcelain -uall` 为空；`HEAD` 与 `origin/main` 均为 `de87cf392ae7e59f2a589092998f01c75693e685`；`git fetch origin main` 成功且 fetch 后两侧仍一致。
- 前置脚本未报 BLOCKED；未执行 pull/reset/push --force。本轮提交与远程核验结果见最终摘要（报告随提交写入，无法包含自身 commit ID）。

## 3. NPU 共享批次覆盖

逐仓 fetched（issue+PR）：`cann/ops-nn` 661、`cann/ops-transformer` 463、`cann/ops-math` 423、`vllm-project/vllm-ascend` 332、`Ascend/pytorch` 187、`Ascend/torchair` 99、`cann/ge` 89、`cann/hcomm` 87、`cann/runtime` 74、`cann/hccl` 72、`Ascend/op-plugin` 67、`triton-lang/triton-ascend` 40、`mindspore/mindspore` 25、`sgl-project/sgl-kernel-npu` 12、`Ascend/msmodelslim` 9、`Ascend/msprobe` 6、`Ascend/MindSpeed-LLM` 5、`Ascend/MindSpeed` 3、`Ascend/mssanitizer` 3、`mindspore/mindformers` 1、`Ascend/MindSpeed-RL` 0、`Ascend/MindIE-LLM` 0。

- **完整**：22 个来源的 issues 与 pulls 分页均 `complete=true`、`incomplete=null`；`failures=[]`。
- 2,654 条 delta 中 1,630 条是窗口内被更新的旧条目（含评论/状态变化），只做标题级核对；1,024 条窗口内新建进入二级筛选。
- 深读约 40 条正文/源码，包括 `ops-transformer#9823`、`#9822`、`#9787`、`#9788`；`ops-nn#12593`、`#12595`、`#12572`、`#12541`；`ops-math#6075`–`#6084`；`Ascend/pytorch#6835`、`#6836`、`#6826`、`#6816`；`vllm-ascend#25753`、`#25754`；`hcomm#1604`；`triton-ascend#3848/#3850/#3852/#3844`；`mssanitizer#300/#301` 等。其余候选只按标题/摘要判定。

## 4. GitHub 7 仓查询账本（已认证，Search ≥2 秒间隔）

cutoff `2026-12-05`（UTC，7 天）；`gh_api.py` 从 profile `.env` 读取 token，未回显；所有查询均为 `repo:<repo> is:issue created:>=2026-12-05`，per_page=100。

| 仓库 | A 组 `correctness OR silent OR wrong OR incorrect OR corrupt OR NaN` | B1 `quantization OR precision OR accuracy` | B2 `kv_cache OR overflow OR mismatch` | 分页/完整性 |
|---|---:|---:|---:|---|
| vllm-project/vllm | 111 | 66 | 89 | A 2 页；B 各 1 页；均 complete=true |
| sgl-project/sglang | 73 | 34 | 30 | 各 1 页完整 |
| huggingface/transformers | 11 | 9 | 9 | 各 1 页完整 |
| NVIDIA/TensorRT-LLM | 8 | 4 | 1 | 各 1 页完整 |
| triton-lang/triton | 6 | 0 | 5 | 各 1 页完整 |
| tenstorrent/tt-metal | 56 | 13 | 24 | 各 1 页完整 |
| flashinfer-ai/flashinfer | 27 | 7 | 11 | 各 1 页完整 |

- A 组 292、B1 133、B2 169，跨组去重 **454** 个唯一 issue；全部 `has_more=false`、`incomplete_results=false`。
- 深读约 20 条正文：`vllm#73893`、`#73866`；`sglang#57460`、`#57444`、`#57431`、`#56575`、`#56582`；`transformers#51994`；`TRT-LLM#23413`；`flashinfer#10476` 等。
- **缺口**：本轮仍只检索 issue，没有单独跑 PR 查询；PR 侧覆盖以 NPU 批次与既有条目回访为准。

## 5. arXiv

4 组查询均以 `curl -fsSL` 返回有效 Atom（各 8 条）：`"silent data corruption"+LLM`、`"KV cache"+corruption`、`"bit flip"+inference`、`"numerical correctness"+transformer`。窗口内没有新的 SDC/KV 损坏/数值正确性论文：最新相关仍是 [BlockJack 2611.25945](https://arxiv.org/abs/2611.25945)（2026-11-19）、[KVGuard 2611.06138](https://arxiv.org/abs/2611.06138)（2026-11-04）、[BridgeHammer 2611.34684](https://arxiv.org/abs/2611.34684)（2026-11-25），均已被现有方法/结论条目覆盖。本轮不因 arXiv 新建条目。

## 6. 新增条目（14 条，均 `pending_audit`）

| 编号 | 来源 | 判定要点 |
|---|---|---|
| `INF-2786` | [ops-math #6075](https://gitcode.com/cann/ops-math/issues/6075)、[#6076](https://gitcode.com/cann/ops-math/issues/6076)、[#6078](https://gitcode.com/cann/ops-math/issues/6078)、[#6079](https://gitcode.com/cann/ops-math/issues/6079)、[#6080](https://gitcode.com/cann/ops-math/issues/6080)、[#6081](https://gitcode.com/cann/ops-math/issues/6081)、[#6084](https://gitcode.com/cann/ops-math/issues/6084) | Ascend 950 arch35 向量数学算子先 flush 次正规操作数为 0：Log 返回 -inf、Rsqrt 得 +Inf、Reciprocal 得 ±Inf/0、BF16 Sqrt 全 0、Atan2(d,d)=NaN；正规数路径正常。 |
| `INF-2787` | [sglang #57444](https://github.com/sgl-project/sglang/issues/57444) | 同一张量名出现在两个 shard 且值不同时静默择一，最终权重与 weight_map 不一致；三引擎贪心输出各异且无警告。 |
| `INF-2788` | [Ascend/pytorch #6826](https://gitcode.com/Ascend/pytorch/issues/6826) | `npu_combine_tensors` 合并连续切片时重定向整个存储却只拷切片内元素，`x[:2]` 后原张量变 `[0,1,0,0]`。 |
| `INF-2789` | [ops-transformer #9822](https://gitcode.com/cann/ops-transformer/issues/9822) | A3 双机 RoCE 下 CombineV2 写 `RDMA_TOKEN_END_FLAG` 无边界检查，覆盖相邻 Server 到达标志致归约缺失；diff 2.5e-6→0.230352。 |
| `INF-2790` | [Ascend/pytorch #6816](https://gitcode.com/Ascend/pytorch/issues/6816) | op-plugin c5853e35 撤回 BN 推理保存量补写，eval 模式 `save_mean`/`save_invstd` 返回未初始化内存（NaN/6.49/12.97）；`cross` → `TRN-0518`。 |
| `INF-2791` | [ops-transformer #9787](https://gitcode.com/cann/ops-transformer/issues/9787) | QGMMDequant 动态 pertoken 先用 VDEQ16 收窄 FP16，K=256、x=1、w=4 时 130048 超 65504，1024 个输出全 inf。 |
| `INF-2792` | [ops-transformer #9788](https://gitcode.com/cann/ops-transformer/issues/9788) | QGMMDequant smoothScale 行系数在 pts≈6e-8<1e-7 时整行置 0；x=2^-8/smoothScale=2^-9 时输出全 0（应 0.001953125）。 |
| `INF-2793` | [ops-transformer #9823](https://gitcode.com/cann/ops-transformer/issues/9823) | RopeWithSinCosCache Arch22 交错 MRoPE 循环越界读 cos/sin cache 与未初始化 UB，4 段式误用 section1 长度破坏第三段；mssanitizer 报 16/10 条未初始化读；`var` → `INF-1980`。 |
| `INF-2794` | [sglang #57431](https://github.com/sgl-project/sglang/issues/57431) | DSV4 SWA 窗口缓存末 64 个 key 通道直接存 BF16，跳过参考 G32 FP8 量化；channel 448 读回 0.50390625（参考 0.5）。 |
| `INF-2795` | [sglang #57460](https://github.com/sgl-project/sglang/issues/57460) | PD(mooncake)+EAGLE+`mamba extra_buffer` 时 PD 只传一个 state slot、extra_buffer 多 ping-pong 槽，`mamba_needs_clear` 延迟清零晚于传输，首 forward 用空状态；每 token 全错但 HTTP 200。 |
| `INF-2796` | [Ascend/pytorch #6835](https://gitcode.com/Ascend/pytorch/issues/6835) | triton_experimental rsplit 被拆 kernel 带无关 `inplace_buffers` 时绑定收集返回 None，combine kernel 未发射、target_out 未写；Super_SloMo 误差约 9.09；`var` → `INF-2495`。 |
| `INF-2797` | [vllm-ascend #25754](https://github.com/vllm-project/vllm-ascend/issues/25754) | MXFP8 `restore_weights_for_rl_loading` 未撤销列 padding（496→512）且 528 列/17 scale 时 reshape 异常；4/4、8/8 rank 失败。 |
| `INF-2798` | [vllm-ascend #25753](https://github.com/vllm-project/vllm-ascend/issues/25753) | MXFP4/MXFP8 行并行 scale 按 `ceil(K/32)` 分配未计首组偏移，TP 切组时最后一个 scale 用 padding 0；640 列/TP32 下 16/32 rank 错，GMM 40950/40960 不符。 |
| `INF-2799` | [vllm #73893](https://github.com/vllm-project/vllm/issues/73893) | vLLM RoPE 的 inv_freq/freqs 全 float32，1M 位置相对 float64 最大偏差 6.83e-2（约 3.91°）；短上下文无感；`var` → `INF-0888`。 |

`effect.objects` 均按物理因果直接度排序；返回的 `relations` 回显目标标题已核对（`INF-1980`、`INF-2495`、`INF-0888`、`TRN-0518` 均为预期条目）。

## 7. 拒绝 / 留观 / 训练域（完整 URL）

### 7.1 归并既有条目（同机制，不另占新号）

- [ops-nn #12593](https://gitcode.com/cann/ops-nn/issues/12593)、[#12595](https://gitcode.com/cann/ops-nn/issues/12595)、[#12578](https://gitcode.com/cann/ops-nn/issues/12578)、[#12601](https://gitcode.com/cann/ops-nn/issues/12601)、[ops-transformer #9774](https://gitcode.com/cann/ops-transformer/issues/9774)：aclnn 非连续出参未拦截、按连续布局回写族，已并入 `INF-2261` 证据。
- [triton-ascend #3848](https://github.com/triton-lang/triton-ascend/issues/3848)、[#3850](https://github.com/triton-lang/triton-ascend/issues/3850)：libdevice.sin/cos/tan/fmod 大输入归约失效（1e10 输出越出 [-1,1]、fmod(1e20,3)=2^41），与 `INF-2611` 的次正规 FTZ 触发面不同，**留观下轮**（本轮未建号，避免与次正规条目混淆）。
- [sglang #56582](https://github.com/sgl-project/sglang/issues/56582)：NPU 非量化 MoE 原地权重重载 FRACTAL_NZ 腐蚀——已由 `INF-2747` 覆盖。
- [flashinfer #10476](https://github.com/flashinfer-ai/flashinfer/issues/10476)：triton.norm 非连续内维写坏输出——已由 `INF-2741` 覆盖。
- [TensorRT-LLM #23413](https://github.com/NVIDIA/TensorRT-LLM/issues/23413)：Qwen3.5 config shim 在有 mRoPE 键时丢弃 `rope_type: yarn`——已由 `INF-0885` 引用。

### 7.2 留观 / 拒收（无新证据，不新建）

- [ops-nn #12572](https://gitcode.com/cann/ops-nn/issues/12572)：`aclnnEmbeddingBag` 把 `offsets[0]` 强制改为 0，聚合结果错值不报错——留观（embedding bag 非 LLM 主路径，待任务影响评估）。
- [ops-nn #12541](https://gitcode.com/cann/ops-nn/issues/12541)：AddLayerNormQuant 末维 2^32 列数回绕走空 tiling，残差未写——留观（极端 shape）。
- [ops-nn #12519](https://gitcode.com/cann/ops-nn/issues/12519)：ScatterNdAdd var 行数 >2^30 时 int32 行下标累加不生效——留观（极端 shape）。
- [ops-nn #12612](https://gitcode.com/cann/ops-nn/issues/12612)：HardSwish 大正数返回 +Inf；[#12613](https://gitcode.com/cann/ops-nn/issues/12613)：SoftplusV2 beta=±2^-128 输出无穷；[#12615](https://gitcode.com/cann/ops-nn/issues/12615)：Elu alpha/scale 互逆中间溢出——均留观（极端幅值/参数，非典型 LLM 路径）。
- [ops-nn #12568](https://gitcode.com/cann/ops-nn/issues/12568)：CELU 极端有限 alpha 对零输出 NaN；[#12570](https://gitcode.com/cann/ops-nn/issues/12570)：EuclideanNorm int32 与 fp16 计算误差——留观。
- [ops-math #6082](https://gitcode.com/cann/ops-math/issues/6082)：IsClose 容差溢出把无穷与有限值判为相近——留观（比较语义边缘）。
- [ops-math #6083](https://gitcode.com/cann/ops-math/issues/6083)：Sinc 对大整数 πx 溢出返回 NaN——拒收（非 LLM 核心路径）。
- [ops-nn #12553](https://gitcode.com/cann/ops-nn/issues/12553)、[#12550](https://gitcode.com/cann/ops-nn/issues/12550)、[#12551](https://gitcode.com/cann/ops-nn/issues/12551)、[#12552](https://gitcode.com/cann/ops-nn/issues/12552)：tiling 对非法 dim/rank 未校验导致栈越界读/下溢——拒收（契约外非法入参，属于 fail-loud 前校验缺失）。
- [ops-transformer #9768](https://gitcode.com/cann/ops-transformer/issues/9768)：`und_gen_qkv_rms_norm_rope_cache` 未拦截 NaN `norm_eps`——拒收（契约外 NaN 入参 GIGO）。
- [vllm #73866](https://github.com/vllm-project/vllm/issues/73866)：CPU MoE top-k softmax 在 BF16 下权重和 1.064453（应 0.997947）——留观（幅度小，待任务影响实测）。
- [sglang #56575](https://github.com/sgl-project/sglang/issues/56575)：HiCache storage key 不含 model revision，滚动升级时加载旧 checkpoint 的 KV——留观（部署期条件，根因清楚但未读全复现）。
- [transformers #51994](https://github.com/huggingface/transformers/issues/51994)：EmbeddingGemma2 音频 soft token 用 int64 mask 合并致每行都是第 1 行——留观（音频塔）。
- [vllm #73882](https://github.com/vllm-project/vllm/issues/73882)：Cohere ASR 特征提取共享 dither generator，输出随 batch 组成变化——留观（音频）。
- [sglang #57310](https://github.com/sgl-project/sglang/issues/57310)：KV-cache Triton 核 int32 偏移溢出——沿用 2026-12-11 留观。
- [ops-transformer #9825](https://gitcode.com/cann/ops-transformer/issues/9825)：MlaPrologV3WeightNz 示例把 INT8 结果按浮点打印——拒收（文档示例）。
- [ops-nn #12581](https://gitcode.com/cann/ops-nn/issues/12581)、[#12605](https://gitcode.com/cann/ops-nn/issues/12605)、[#12607](https://gitcode.com/cann/ops-nn/issues/12607)：UT 假绿/从不执行/补齐负例——记测试盲区但不建故障条（无静默计算影响证据）。

### 7.3 归训练域（不在本库新建 `INF-*`）

- [ops-nn #12646](https://gitcode.com/cann/ops-nn/issues/12646)（LogSigmoidGrad）、[#12622](https://gitcode.com/cann/ops-nn/issues/12622)（MishGrad）、[#12623](https://gitcode.com/cann/ops-nn/issues/12623)（SoftsignGrad）、[#12624](https://gitcode.com/cann/ops-nn/issues/12624)（SoftplusGrad）、[#12625](https://gitcode.com/cann/ops-nn/issues/12625)（SwishGrad）、[#12614](https://gitcode.com/cann/ops-nn/issues/12614)（FastGeluBackward）、[#12532](https://gitcode.com/cann/ops-nn/issues/12532)（EluGrad）：反向激活算子数值缺陷，归训练域。
- [ops-math #6114](https://gitcode.com/cann/ops-math/issues/6114)（AtanGrad）、[ops-nn #12609](https://gitcode.com/cann/ops-nn/issues/12609)/[#12610](https://gitcode.com/cann/ops-nn/issues/12610)（EmbeddingDenseBackward）、[#12620](https://gitcode.com/cann/ops-nn/issues/12620)（SituGluGroupGrad）、[#12586](https://gitcode.com/cann/ops-nn/issues/12586)/[#12587](https://gitcode.com/cann/ops-nn/issues/12587)（SwiGluGrad）、[#12526](https://gitcode.com/cann/ops-nn/issues/12526)（InplaceCrossEntropySumExpAndIndexLogit）：纯训练反向/损失路径。
- [Ascend/pytorch #6836](https://gitcode.com/Ascend/pytorch/issues/6836)：triton_experimental 2D width-2 `tl.where` 未对齐误编译，现有证据仅为 `select_backward` 反向梯度错乱与 loss 偏差，先归训练域；若后续出现推理侧证据再回评。
- [mindspore #29888](https://gitcode.com/mindspore/mindspore/issues/29888)、[#29889](https://gitcode.com/mindspore/mindspore/issues/29889)、[#29890](https://gitcode.com/mindspore/mindspore/issues/29890)：MSAdapter all_gather_object 缓冲混用、topk 缺命名字段、分块交叉熵 no_grad 求导失败——训练/适配层，且 topk 为 fail-loud。

### 7.4 工具/判定存疑

- [mssanitizer #300](https://gitcode.com/Ascend/mssanitizer/issues/300)：MixedQuantSparseFlashMla 报 UB WAR 与多条 GM RAW hazard；[#301](https://gitcode.com/Ascend/mssanitizer/issues/301)：`multiple_blocks_simt` 60 例中 21 例 memory check failed，报告者称“工具误报”但正文又列出 illegal read of size 4。两者是“工具误报”还是 kernel 真缺陷尚未定论，本轮不记为盲区、也不作为计算损坏证据，留观。

## 8. 回访与勘误

- `INF-2775`（[torchair #1124](https://gitcode.com/Ascend/torchair/issues/1124)）：回访确认 issue 已 **closed**，两个修复 MR [!4299](https://gitcode.com/Ascend/torchair/merge_requests/4299)、[!4300](https://gitcode.com/Ascend/torchair/merge_requests/4300) 均 **merged**（2026-12-12T02:41Z）；已更新 `mitigation.fix` 并加 note，**未核实是否进入发布版本**。
- `INF-2153`（[ops-transformer #6533](https://gitcode.com/cann/ops-transformer/issues/6533)）：状态 open→**closed**（2026-11-11T04:44:49Z），未见关联修复 MR；已加 note，closed 不证明修复或发布。
- `INF-2074`（[Ascend/pytorch #3762](https://gitcode.com/Ascend/pytorch/issues/3762)）：状态 open→**closed**（2026-12-01T08:59:15Z），issue 未附修复 PR；已加 note。
- `INF-2698`（[ops-transformer #9289](https://gitcode.com/cann/ops-transformer/issues/9289)）：仍 open，最后更新 2026-12-07，无新证据，不改判定。
- `INF-2261`：新增 5 条同机制证据（见 7.1），未改因果与置信度。
- 返工单：`list-todos --scope inference` 返回 3 条（`INF-0227` 因果逆序、`INF-2777`/`INF-2780` 弱可检索）。`INF-0227` 的 `effect.objects` 已改为 `[数值结果, 可用性/进度]`；`INF-2777` 与 `INF-2780` 在不超出原文证据的前提下重写 `effect.detail`，补入口语症状词（“注意力掩码极小值屏蔽失效”“分离部署不同并行度键值缓存没写入”）；3 条均 `done-todo` 核销。

## 9. 未覆盖范围

- NPU：22 个来源分页完整；但 1,024 条新建与 1,630 条更新旧条目中，仅约 40 条深读正文/源码，其余只按标题/摘要判定。`MindSpeed-RL`、`MindIE-LLM` 本窗 0 条，不代表这两个仓库长期无问题。
- GitHub：只检索 issue，未单独跑 PR 查询；454 个唯一 issue 中约 20 条读正文，其余按标题分类；`sdc OR bit_flip OR logits` 等其它组合未覆盖。
- arXiv：4 组关键词查询，未覆盖其它检索词。
- 以上缺口不改变本轮已写入条目的判定；但不能表述为“NPU/GitHub 全量逐条评估”。

## 10. 写入与校验

- 写入方式：全部经 `tools/catalog_tool.py new/update`，未手改 YAML/`views/`；本轮未新增 `catalog/blindspots.md` 条目（见 7.4 存疑）。
- `build` 生成了 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`；`validate` 结果 `ok=true`、`entries=2799`、`patterns=235`、`n_errors=0`、`n_warnings=79`、`pending_audit=14`。
- `git diff --cached --check` 仅报 `catalog/id_registry.tsv` 新增行的尾部 tab（空 `legacy_id` 字段，由 `catalog_tool new` 生成，与既有全部登记行格式一致），未手改该文件；其余 Markdown/源码无空白错误。

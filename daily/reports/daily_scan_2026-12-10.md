# 推理故障每日扫描 2026-12-10

## 1. 窗口与结论

- 扫描窗口：`2026-12-07T22:00:12Z` – `2026-12-10T06:27:23Z`（NPU 增量 cursor `2026-12-07T23:00:12Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261210T062723778234-c2uzt4gh`，`generated_at=2026-12-10T06:27:23Z`，22 个来源中 20 个 `complete=true`，2 个 pulls 分页未完成（见第 3 节）。
- 候选：`inference.jsonl` 66,865 条；`inference_delta.jsonl` **8,431** 条，其中窗口内新建 **2,846** 条（issue 775、PR 2,071），窗口内被更新的旧条目 **5,585** 条。
- 本轮新建 **18 条** `pending_audit`：`INF-2743`–`INF-2760`；补充 3 条既有条目证据/勘误（`INF-2217`、`INF-2707`、`INF-2732`）。
- 有效覆盖与未覆盖范围见第 3–7 节；本轮不能表述为“22 仓逐条评估”。

## 2. Git 前置

- 分支 `main`，上游 `origin/main`；`git status --porcelain -uall` 为空；`HEAD` 与 `origin/main` 均为 `746c00a0f5473e700a2c671f08b9b8932a994035`；`git ls-remote origin refs/heads/main` 与本地一致。
- 前置脚本未报 BLOCKED；未执行 pull/reset/push --force。本轮提交与远程核验结果见最终摘要（报告随提交写入，无法包含自身 commit ID）。

## 3. NPU 共享批次覆盖

22 个来源逐仓 fetched：`vllm-project/vllm-ascend` 2310、`cann/ops-nn` 1255、`cann/ops-transformer` 1128、`Ascend/pytorch` 808、`cann/runtime` 693、`cann/ops-math` 614、`cann/hcomm` 363、`cann/hccl` 248、`Ascend/op-plugin` 248、`cann/ge` 158、`triton-lang/triton-ascend` 147、`Ascend/torchair` 128、`mindspore/mindspore` 128、`Ascend/MindSpeed-LLM` 80、`Ascend/msmodelslim` 63、`Ascend/msprobe` 58、`Ascend/MindSpeed` 36、`sgl-project/sgl-kernel-npu` 32、`Ascend/mssanitizer` 29、`mindspore/mindformers` 6、`Ascend/MindSpeed-RL` 6、`Ascend/MindIE-LLM` 3；合计 **8,541** 条（issue+PR 原始条目）。

- **完整**：20 个来源的 issues 与 pulls 分页均 `complete=true`、`incomplete=null`。
- **缺口（2 个来源的 pulls 未完成）**：
  - `Ascend/pytorch` pulls：`validated_pages=4`、`total_page=6`、`total_count=577`，遍历中总数变化，第 5–6 页未取完；
  - `cann/ops-transformer` pulls：`validated_pages=8`、`total_page=9`、`total_count=820`，第 9 页未取完。
  - 两个来源的 issues 均完整；上述 pulls 尾页候选**未评估**，本轮不宣称这两个仓库的 PR 全量覆盖。
- 2,846 条窗口内新建中，标题/摘要命中精度、错值、静默、NaN、溢出、越界、量化、KV、竞争等关键词的 **1,732 条**（issue 424、PR 1,308）进入二级筛选。
- 对约 50 条做正文/源码/PR 状态深读，包括 `vllm-ascend#25312`、`#25078`；`cann/ops-transformer#9538`、`#9548`、`#9565`、`#9566`、`#9642`、`#9648`、`#9534`、`#9645`、`#9623`、`#9567`、`#9579`、`#9583`；`cann/ops-math#5834`、`#5836`、`#5861`、`#5865`、`#5873`、`#5877`、`#5911`、`#5918`、`#5920`、`#5922`；`cann/ops-nn#12185`、`#12190`、`#12195`、`#12210`、`#12212`、`#12233`、`#12254`、`#12257`、`#12316`、`#12319`、`#12320`、`#12321`；`cann/ge#1051`；`Ascend/pytorch#6750`、`#6751`、`#6721`、`#6764`；`cann/ops-nn#12178` 等。其余 1,732 条只做标题/摘要判定，未逐条读正文。

## 4. GitHub 7 仓查询账本（已认证，Search ≥2.5 秒间隔）

cutoff `2026-12-03`；`gh_api.py` 从 profile `.env` 读取 token，未回显。查询均为 `repo:<repo> is:issue created:>=2026-12-03`，per_page=100，`--max-pages 3`。

| 仓库 | A 组 `wrong OR incorrect OR precision OR NaN OR silent OR corrupt` | B 组 `mismatch OR "KV cache" OR quantization OR accuracy OR overflow` | 分页/完整性 |
|---|---:|---:|---|
| vllm-project/vllm | 101 | 173 | A 2 页、B 2 页，均 complete=true、has_more=false |
| sgl-project/sglang | 56 | 90 | 各 1 页完整 |
| huggingface/transformers | 15 | 12 | 各 1 页完整 |
| NVIDIA/TensorRT-LLM | 7 | 3 | 各 1 页完整 |
| triton-lang/triton | 4 | 2 | 各 1 页完整 |
| tenstorrent/tt-metal | 45 | 38 | 各 1 页完整 |
| flashinfer-ai/flashinfer | 21 | 25 | 各 1 页完整 |

- A 组 249、B 组 343，跨组去重 **460** 个唯一 issue（open 414、closed 46）；全部 `has_more=false`、`incomplete_results=false`。
- 对 17 条新候选读正文：`vllm#72945`、`#72991`、`#71781`、`#73074`、`#72477`、`#71494`、`#72571`、`#73267`；`sglang#56262`、`#56469`、`#56582`、`#56109`、`#56680`、`#56682`；`flashinfer#10622`、`#10486`、`#10419`。
- **缺口**：本轮 GitHub 仍只检索 issue，没有单独跑 PR 查询；PR 侧覆盖以 NPU 批次与既有条目回访为准。

## 5. arXiv

4 组查询均以 `curl -fsSL` 返回有效 Atom（各 5–6 条）：`"silent data corruption"+LLM`、`"KV cache"+corruption`、`"bit flip"+inference`、`"numerical correctness"+transformer`。窗口内没有新的 SDC/KV 损坏/数值正确性论文：最新相关仍是 [BlockJack 2611.25945](https://arxiv.org/abs/2611.25945)（2026-11-19）、[KVGuard 2611.06138](https://arxiv.org/abs/2611.06138)（2026-11-04）、[BridgeHammer 2611.34684](https://arxiv.org/abs/2611.34684)（2026-11-25），均已被现有方法/结论条目覆盖。本轮不因 arXiv 新建条目。

## 6. 新增条目（18 条，均 `pending_audit`）

| 编号 | 来源 | 判定要点 |
|---|---|---|
| `INF-2743` | [cann/ops-nn #12316](https://gitcode.com/cann/ops-nn/issues/12316) | `aclnnIndexPutImpl` 混型 int32/int64 索引未校验未强转，910B4/CANN 9.3 返回 0 但静默错写 15–21/60 元素；ATK 1000 例 13 失败。 |
| `INF-2744` | [cann/ops-nn #12320](https://gitcode.com/cann/ops-nn/issues/12320) | `inplace_index_add` 在 useSort≥5 切到 SIMT sort 模板后几乎丢失全部更新（matched 0–0.7%），perf 正常、无报错。 |
| `INF-2745` | [vllm-ascend #25078](https://github.com/vllm-project/vllm-ascend/issues/25078) | `grouped_matmul_swiglu_quant_v2` RowMax 生产/消费竞争，A8W4 12608 行中 5591 行 scale 错、5616 行 INT8 错；PR #25067 后全过。 |
| `INF-2746` | [vllm-ascend #25312](https://github.com/vllm-project/vllm-ascend/issues/25312) | CacheConfig 默认 block_size=16 与 Ascend 后端硬编码 128 不一致，prefill 写入未被 block_table 引用的块、decode 读全零 KV，任意 prompt 返回同一音频；`var` → `INF-1842`。 |
| `INF-2747` | [sglang #56582](https://github.com/sgl-project/sglang/issues/56582) | NPU 未量化 MoE 原地重载把 ND 字节写进 FRACTAL_NZ storage，专家权重语义全坏、下一轮 rollout 起乱码；`var` → `INF-1516`。 |
| `INF-2748` | [cann/ops-math #5861](https://gitcode.com/cann/ops-math/issues/5861) | AddN K=1 双非连续路径按底层连续缓冲拷贝，输入间隙保护值泄漏进输出逻辑位置；10/10 用例全败。 |
| `INF-2749` | [cann/ops-math #5865](https://gitcode.com/cann/ops-math/issues/5865) | Multinomial 组合路径行和溢出或 bf16 随机数舍入到 1.0 时输出索引等于类别数 C（如 5001），越出 [0,C)。 |
| `INF-2750` | [cann/ops-math #5922](https://gitcode.com/cann/ops-math/issues/5922) | MaskedFillScalar 的 INT64 标量经 double 中转，|value|>2^53 时按 binary64 尾数静默截断（2^53+1→2^53）。 |
| `INF-2751` | [Ascend/pytorch #6751](https://gitcode.com/Ascend/pytorch/issues/6751) / [#6750](https://gitcode.com/Ascend/pytorch/issues/6750) | NPU FlexAttention decode 两处布局缺陷：非连续 pointwise query 的原始 stride 被固化进 GQA 视图（93.8% 错），SAFE_M_BOUNDARY 早于 fwd_BLOCK_M 覆盖（18.6% 错并越界写）。 |
| `INF-2752` | [vllm #71781](https://github.com/vllm-project/vllm/issues/71781) | TRITON_ATTN + per-token-head 量化 KV + sliding window 时 null block 的 V scale 未随 V 清零，0×NaN 使整行输出 NaN。 |
| `INF-2753` | [vllm #72945](https://github.com/vllm-project/vllm/issues/72945) | XPress 两个 argmax kernel 在全 NaN logits 时选中 padding lane，无 mask 的 8 字节 load 读到相邻请求 token；`var` → `INF-1286`。 |
| `INF-2754` | [vllm #72991](https://github.com/vllm-project/vllm/issues/72991) | `enable_adaptive_verification` 在 MTP/DFlash 下产生重复/丢失/插入 token，关该项即恢复，GLM-5.3 评测约 −2pp。 |
| `INF-2755` | [cann/ops-transformer #9538](https://gitcode.com/cann/ops-transformer/issues/9538) | ScatterPaKvCache 忽略 key/value 非连续 stride 与 PA_NZ cache stride，间隙值写入 KV 并覆写 HBM 间隙；10/10 失败。 |
| `INF-2756` | [cann/ops-transformer #9548](https://gitcode.com/cann/ops-transformer/issues/9548) | compressor_v2 arch35 RING_BUFFER 回绕覆写前缀槽位，首组读到脏 state_cache；最小例 50/50 失败，大尺寸 29/50 偶发。 |
| `INF-2757` | [cann/ops-transformer #9565](https://gitcode.com/cann/ops-transformer/issues/9565) / [#9648](https://gitcode.com/cann/ops-transformer/issues/9648) | arch22 RecurrentKda/FusedGdnGating 朴素 softplus：大负输入门控归零、大正输入溢出，状态衰减系数算成 0 或 1；`var` → `INF-1567`。 |
| `INF-2758` | [cann/ops-transformer #9566](https://gitcode.com/cann/ops-transformer/issues/9566) | MoeGatingTopK arch22 normType=2 出零权重、NaN，并把递增分数的专家顺序选反（应 [31..28]、实际 [0..3]）；`var` → `INF-1567`。 |
| `INF-2759` | [cann/ops-transformer #9642](https://gitcode.com/cann/ops-transformer/issues/9642) | KeyPool D=512 + LayerNorm 时 tmpBuff2 64KB 不足，33 行起越界写 UB、128 行触发 507015；ATK 9 精度失败/26 执行错误。 |
| `INF-2760` | [cann/ge #1051](https://gitcode.com/cann/ge/issues/1051) | GE 常量折叠 NCHW→FRACTAL_Z:G 漏判 groups>1，depthwise 权重分形块错排，Qwen3.5-0.8B 18 层 Conv1d 真机输出乱码。 |

`effect.objects` 均按物理因果直接度排序：KV状态/模型权重/数值结果在前，输出内容/跨请求数据按受影响路径排后。返回的 `relations` 回显目标标题已核对（`INF-1842`、`INF-1516`、`INF-1286`、`INF-1567` 均为预期条目）。

## 7. 拒绝 / 留观（完整 URL）

**留观（下轮候选，证据已读但本轮未写）**：
- [cann/ops-nn #12195](https://gitcode.com/cann/ops-nn/issues/12195) — Celu FP32 负支小输入 exp−1 灾难性相消，37/1000 FAIL；机制清楚，本轮未写。
- [cann/ops-math #5911](https://gitcode.com/cann/ops-math/issues/5911) — 310P3 TopKV2 末维非 16 倍数且取到 −inf 时返回越界索引 4（C=4）；平台特定，留观。
- [cann/ops-transformer #9567](https://gitcode.com/cann/ops-transformer/issues/9567) — KvCompressEpilog INT8 半整数舍入不满足 RNE；影响面较窄，留观。
- [cann/ops-transformer #9623](https://gitcode.com/cann/ops-transformer/issues/9623) — SparseFlashMla int64 属性 ≥2^32 被 int32 截断后静默接受；需超大属性，留观。
- [cann/ops-transformer #9579](https://gitcode.com/cann/ops-transformer/issues/9579) — moe_gating_top_k_softmax v1/v2 六类 32 位越界/截断；多为静态检视，留观。
- [cann/ops-transformer #9583](https://gitcode.com/cann/ops-transformer/issues/9583) — BlockAttnResUpdateV2 接受 2^-127 eps 致全零残差行 NaN；极端 eps，留观。
- [cann/ops-nn #12210](https://gitcode.com/cann/ops-nn/issues/12210) — conv2d_v2 5HD Cin=72 非 K0 对齐时尾块错值；视觉通路，留观。
- [cann/ops-nn #12319](https://gitcode.com/cann/ops-nn/issues/12319) — conv2dv2 NHWC/HWCN 分组卷积 3×3 小 Cout 输出 NaN/Inf；视觉通路，留观。
- [cann/ops-nn #12233](https://gitcode.com/cann/ops-nn/issues/12233) — AvgPool3D NDHWC fp16/bf16 + W padding 读未初始化 UB；视觉通路，留观。
- [cann/ops-nn #12212](https://gitcode.com/cann/ops-nn/issues/12212) — ReluV2 mask 通道维为 −1 时被折算成 0；静态 shape，留观。
- [cann/ops-nn #12257](https://gitcode.com/cann/ops-nn/issues/12257) — DynamicQuant MoE smooth 偏移 uint32 回绕；静态检视，留观。
- [cann/ops-math #5920](https://gitcode.com/cann/ops-math/issues/5920) — MaskedSelect 高维不可折叠广播 fp64/int16 触发 507018；fail-loud 且需特定 dtype，留观。
- [vllm #73074](https://github.com/vllm-project/vllm/issues/73074) — Triton MXFP4 `.ftz` 清零 [2^-126,2^-125] 并丢 NaN；留观。
- [vllm #72477](https://github.com/vllm-project/vllm/issues/72477) — `_quantize_pad_fp8_kernel` int32 token-stride 溢出；留观。
- [vllm #71494](https://github.com/vllm-project/vllm/issues/71494) — FlashInfer metadata paged_kv_indptr staging buffer 被下一步覆写；留观。
- [vllm #72571](https://github.com/vllm-project/vllm/issues/72571) — HF3FS kv_cache_gather/scatter int32 block offset >2GiB 溢出；留观。
- [vllm #73267](https://github.com/vllm-project/vllm/issues/73267) — DP + fp8 MoE 输出垃圾后 all_gatherv 断言；证据强，留观。
- [sglang #56262](https://github.com/sgl-project/sglang/issues/56262) — scale_shift_triton 把 `.contiguous()` 后的指针与旧 stride 混用，B≥2 越界读；留观。
- [sglang #56469](https://github.com/sgl-project/sglang/issues/56469) — `_mx_e8m0_from_amax` 把 E8M0 255 clamp 到 247，+inf/NaN 变有限；留观。
- [sglang #56109](https://github.com/sgl-project/sglang/issues/56109) — HiCache storage 在 `flush_cache=True` 后仍重载旧 KV；留观。
- [sglang #56680](https://github.com/sgl-project/sglang/issues/56680) — page2d_cos_sin 非 2 次幂 dim 越界读；留观。
- [sglang #56682](https://github.com/sgl-project/sglang/issues/56682) — fused_qk_gemma_rmsnorm 末维 stride≠1 静默错值；与 `INF-2550` 同族，留观。
- [flashinfer #10622](https://github.com/flashinfer-ai/flashinfer/issues/10622) — cudnn paged decode page size 1/sm107/head dim 128 静默错值；留观。
- [flashinfer #10486](https://github.com/flashinfer-ai/flashinfer/issues/10486) — merge_states 用有限 −5e4 哨兵，低 LSE 输出被污染；留观。
- [flashinfer #10419](https://github.com/flashinfer-ai/flashinfer/issues/10419) — xqa_batch_decode 的 spec-dec mask 未覆盖 batch 时越界读；留观。

**拒收 / 不占编号**：
- [cann/ops-math #5917](https://gitcode.com/cann/ops-math/issues/5917)、[cann/ops-nn #12310](https://gitcode.com/cann/ops-nn/issues/12310)、[cann/ops-nn #12278](https://gitcode.com/cann/ops-nn/issues/12278) — 只对 NaN 标量参数缺校验，属契约外非法入参 GIGO，不入库。
- [cann/ops-nn #12254](https://gitcode.com/cann/ops-nn/issues/12254) — RmsNorm epsilon<0 当前直接报错，属 fail-loud 与公式语义之争，无静默后果。
- [Ascend/op-plugin #844](https://gitcode.com/Ascend/op-plugin/issues/844) — slow_conv_transpose3d 无 NPU 实现静默回落 CPU，输出正确、纯性能，不占静默编号。
- [Ascend/pytorch #6764](https://gitcode.com/Ascend/pytorch/issues/6764) — hccl broadcast 越界 src 延后到 synchronize 才报错，fail-loud 延迟，未给静默错值证据。
- [cann/ops-math #5834](https://gitcode.com/cann/ops-math/issues/5834) — Remainder 朴素公式与 `INF-2462`/`TRN-0673` 同机制，沿用旧判定，不新建。
- [cann/ops-nn #12185](https://gitcode.com/cann/ops-nn/issues/12185) — `_index_put_impl_` 尾部 undefined 索引与 `INF-1400` 同机制，沿用旧判定。
- [cann/ops-math #5836](https://gitcode.com/cann/ops-math/issues/5836) — StdMeanCorrection 与 `INF-2732` 同一 ReduceVar two-pass 核，已 `update --add-evidence` 归并。
- [cann/ops-math #5918](https://gitcode.com/cann/ops-math/issues/5918) — ClampMax 窄化 out 与 `INF-2217` 同一 promoteType 路径，已 `update --add-evidence` 归并。

**归训练域（不在本库新建 `INF-*`）**：
- [cann/ops-nn #12277](https://gitcode.com/cann/ops-nn/issues/12277)（fused_sgd/adam/adamw NaN 标量放行，优化器）、[Ascend/pytorch #6741](https://gitcode.com/Ascend/pytorch/issues/6741)（FlexAttention backward dQ/dK/dV 错）、[mindspore #29872](https://gitcode.com/mindspore/mindspore/issues/29872)（双向 LSTM GRAPH O2 梯度异常）、[cann/ops-transformer #9533](https://gitcode.com/cann/ops-transformer/issues/9533)（BlockAttentionResiduals 反向维度错）、[cann/ops-transformer #9563](https://gitcode.com/cann/ops-transformer/issues/9563)（engram_fetch_train 收尾 507035）、[Ascend/op-plugin #832](https://gitcode.com/Ascend/op-plugin/issues/832)（bce_with_logits 反向低精度）、[cann/ops-nn #12325](https://gitcode.com/cann/ops-nn/issues/12325)（SwigluGroupGrad FP32 大数相消）、[cann/ops-transformer #9649](https://gitcode.com/cann/ops-transformer/issues/9649)（InplacePartialRotaryMul 自动微分不支持）。

## 8. 回访与勘误

- `INF-2707`（triton #13059）：源 issue 由 open 变 **closed**（2026-12-10T04:16:28Z，state_reason=completed）；close 由 PR #13062 “[AMD] Saturate nested loop trip count in range analysis” 合入触发（merged=true，2026-12-10T04:16:26Z）。评论给出 `tl.assume(K>=0/K<=65536)` 规避；**未核实包含该修复的正式发布版本**，未把 merge 当作已发布。已更新 `mitigation.fix` 并记 note。
- `INF-2732`（cann/ops-math #5815）：新增 [cann/ops-math #5836](https://gitcode.com/cann/ops-math/issues/5836) 作为同机制证据——`aclnnStdMeanCorrection` 走同一 arch35 `ReduceVar`/`VFMeanVarTwoPassAR`，高偏置 FP32 下 stdOut 相对 FP64 误差达 2.308%（263,426 ULP），`large_dc` 族失败 12/37；条目适用范围由 BatchNormStats 扩到 StdMeanCorrection。
- `INF-2217`（cann/ops-math #3849/#3850）：新增 [cann/ops-math #5918](https://gitcode.com/cann/ops-math/issues/5918) 作为同一 `promoteType=out dtype` 路径的变体证据——clipValueMax=100 在 int8 值域内，self=int32 200 在比较前先被 Cast 到 int8，输出 −56（应为 100），说明除标量越界环绕外 self 元素也会被提前窄化；未另占新号。
- 抽查 3 个更早来源：triton #13059（见上，已 closed）；flashinfer #10324 仍 open（2026-12-03T06:05Z 更新，0 评论）；triton-ascend #3692 仍 open（2026-12-08T12:36Z 更新，3 评论，无状态变化）。
- 返工单：`list-todos --scope inference` 返回 `count=0`，无待处理项。

## 9. 未覆盖范围

- NPU：`Ascend/pytorch` pulls 第 5–6 页、`cann/ops-transformer` pulls 第 9 页未取完，相关 PR 候选未评估；其余 20 个来源完整。1,732 条关键词命中中仅约 50 条深读，其余只按标题/摘要判定；5,585 条窗口内更新的旧来源只做标题级核对。
- GitHub：只检索 issue，未单独跑 PR 查询；460 个唯一 issue 中约 25 条读正文，其余按标题分类。
- arXiv：4 组关键词查询，未覆盖其它检索词。
- 以上缺口不改变本轮已写入条目的判定；但不能表述为“NPU/GitHub 全量逐条评估”。

## 10. 写入与校验

- 写入方式：全部经 `tools/catalog_tool.py new/update`，未手改 YAML/`views/`。
- `build` 生成了 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`；`validate` 结果 `ok=true`、`entries=2760`、`patterns=226`、`n_errors=0`、`pending_audit=18`、`n_warnings=70`。

---

# 第二轮扫描（2026-12-10T05:27:23Z – 2026-12-10T23:00:22Z）

## 11. 第二轮窗口与结论

- 扫描窗口：`2026-12-10T05:27:23Z` – `2026-12-10T23:00:22Z`（NPU 增量 cursor `2026-12-10T06:27:23Z`；`Ascend/pytorch` 与 `cann/ops-transformer` 自 `2026-12-07T22:00:12Z` 起滚动）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261210T230022970154-9aojyhl7`，`generated_at=2026-12-10T23:00:22Z`，22 个来源全部 `complete=true`、`failures=[]`。
- 候选：`inference.jsonl` 67,856 条；`inference_delta.jsonl` 3,169 条，其中窗口内新建 **869** 条（issue 232、PR 637），窗口内被更新的旧条目 2,300 条；新建中命中精度/错值/静默/NaN/溢出等关键词 480 条（issue 109、PR 371）。
- 本轮新建 **13 条** `pending_audit`：`INF-2761`–`INF-2773`；补强 2 条既有条目（`INF-0532`、`INF-0329`），修正 1 条返工单（`INF-2718`）。
- 本轮不是“22 仓逐条评估”：深读约 40 条，其余按标题/摘要判定，范围见 11.10 节。

## 12. 第二轮 Git 前置

- 分支 `main`，上游 `origin/main`；`git status --porcelain -uall` 为空；`git fetch origin main` 成功；`HEAD` 与 `origin/main` 均为 `95ac219444e47b3108d5414895601f7c75fdf418`（含第一轮提交）。
- 前置脚本未报 BLOCKED；未执行 pull/reset/push --force。本轮提交与远程核验结果见最终摘要（报告随提交写入，无法包含自身 commit ID）。

## 13. 第二轮 NPU 共享批次覆盖

22 个来源逐仓 fetched（窗口内）：`cann/ops-transformer` 1380、`Ascend/pytorch` 1181、`cann/ops-nn` 556、`vllm-project/vllm-ascend` 518、`cann/ops-math` 357、`cann/hcomm` 157、`Ascend/torchair` 118、`cann/ge` 100、`cann/runtime` 93、`cann/hccl` 90、`Ascend/op-plugin` 75、`Ascend/msmodelslim` 48、`mindspore/mindspore` 37、`triton-lang/triton-ascend` 36、`sgl-project/sgl-kernel-npu` 21、`Ascend/msprobe` 16、`Ascend/MindSpeed` 12、`Ascend/MindSpeed-LLM` 11、`mindspore/mindformers` 10、`Ascend/mssanitizer` 8、`Ascend/MindIE-LLM` 3、`Ascend/MindSpeed-RL` 0；合计 **4,827** 条。

- **完整性**：22 个来源的 issues 与 pulls 均 `complete=true`、`incomplete=null`，`validated_pages` 与 `total_page` 一致；本轮无尾页缺口。
- 869 条新建中，232 条 issue 全部过标题；480 条关键词命中进入二级筛选，对约 40 条读正文/源码/修复 PR。

## 14. 第二轮 GitHub 7 仓查询账本（已认证，Search ≥2.5 秒间隔）

cutoff `2026-12-03`；`gh_api.py` 从 profile `.env` 读取 token，未回显。查询均为 `repo:<repo> is:issue created:>=2026-12-03`，per_page=100，`--max-pages 3`。

| 仓库 | A 组 `wrong OR incorrect OR precision OR NaN OR silent OR corrupt` | B 组 `mismatch OR "KV cache" OR quantization OR accuracy OR overflow` | 分页/完整性 |
|---|---:|---:|---|
| vllm-project/vllm | 103 | 185 | 各 2 页，complete=true、has_more=false |
| sgl-project/sglang | 57 | 96 | 各 1 页完整 |
| huggingface/transformers | 17 | 15 | 各 1 页完整 |
| NVIDIA/TensorRT-LLM | 7 | 5 | 各 1 页完整 |
| triton-lang/triton | 6 | 5 | 各 1 页完整 |
| tenstorrent/tt-metal | 47 | 42 | 各 1 页完整 |
| flashinfer-ai/flashinfer | 25 | 28 | 各 1 页完整 |

- 跨组去重 **498** 个唯一 issue；全部 `status=200`、`has_more=false`、`complete=true`。窗口内新建 38 条逐条过标题，深读 12 条（vllm #73347、#73433、#73436、#73457；transformers #51964、#51981、#51988；sglang #57022；flashinfer #10677、#10697；triton #13220；tt-metal #69256）。
- **缺口**：本轮 GitHub 仍只检索 issue，未单独跑 PR 查询；PR 侧覆盖以 NPU 批次与既有条目回访为准。

## 15. 第二轮 arXiv

4 组查询均以 `curl -fsSL` 返回有效 Atom（各 6 条）：`"silent data corruption"+LLM`、`"KV cache"+corruption`、`"bit flip"+inference`、`"numerical correctness"+transformer`。窗口内无新的 SDC/KV 损坏/数值正确性论文：最新相关仍是 [BridgeHammer 2611.34684](https://arxiv.org/abs/2611.34684)（2026-11-25）、[BlockJack 2611.25945](https://arxiv.org/abs/2611.25945)（2026-11-19）、[KVGuard 2611.06138](https://arxiv.org/abs/2611.06138)（2026-11-04），均已被现有方法/结论条目覆盖。本轮不因 arXiv 新建条目。

## 16. 第二轮新增条目（13 条，均 `pending_audit`）

| 编号 | 来源 | 判定要点 |
|---|---|---|
| `INF-2761` | [cann/ops-transformer #9678](https://gitcode.com/cann/ops-transformer/issues/9678) | INT4 KV 奇数尾列 `DealKvInt4ColumnOdd` 只清 8 个 query head 首行补位，翻转不可见 V[1] 输出最大变化 13.875（应恒 0）；修复 PR !19373 open。 |
| `INF-2762` | [cann/ops-nn #12351](https://gitcode.com/cann/ops-nn/issues/12351) | conv2d_v2 `l0PingPong=ALL_CLOSE` 且 nL0=80/nBL1=96 时只写 Co0–15，Co16–95 完全未写回，dump 保留 1.0。 |
| `INF-2763` | [cann/ops-nn #12380](https://gitcode.com/cann/ops-nn/issues/12380) | LayerNormV3/V4 统计量尾块先按 float 下标取子张量再 ReinterpretCast，B16 mean/rstd 尾块写错位置；R=2 方差另有精度损失。 |
| `INF-2764` | [cann/ops-math #5933](https://gitcode.com/cann/ops-math/issues/5933) | HansEncode `Sync()` 把 magic=12138 放进原子累加区，2/3/6 核实测 header 为 24276/36414/72828；arch35 decode 校验后早退，输出全未写且不报错。 |
| `INF-2765` | [Ascend/pytorch #6779](https://gitcode.com/Ascend/pytorch/issues/6779) / [#6781](https://gitcode.com/Ascend/pytorch/issues/6781) | AscendC AOT/FX 缓存键漏 `allow_hf32` 与控核数：65533/65536 元素不同、maxdiff 0.0457；控核切换后 maxdiff 68.6、16961 元素为 0。 |
| `INF-2766` | [Ascend/pytorch #6772](https://gitcode.com/Ascend/pytorch/issues/6772) | A5 triton_experimental grid 与 kernel tile 数不一致，原地别名算子被重复写 1–7 次；33.5M neg_ 只覆盖前一半。 |
| `INF-2767` | [triton-ascend #3805](https://github.com/triton-lang/triton-ascend/issues/3805) / [#3806](https://github.com/triton-lang/triton-ascend/issues/3806) | 950 上 tl.dot 操作数 staging 损坏：全掩码 other 未搬运（other=1 得 28.4481，应 67.63）；16 位 load 转 fp32 进 dot 的 GKA 反向 reldiff 0.904。 |
| `INF-2768` | [triton-ascend #3807](https://github.com/triton-lang/triton-ascend/issues/3807) | 950 动态循环 loop-carried 状态循环后读 NaN：fp16 T=65 时 ht NaN=6120，T=64/fp32 全对，多种源码级规避无效。 |
| `INF-2769` | [vllm-ascend #25515](https://github.com/vllm-project/vllm-ascend/issues/25515) | TP2 并发解码下 1%–3% 流突破 `allowed_token_ids=[300]`（出现 198/220 等），关 MTP/前缀缓存仍复现，根因未隔离。 |
| `INF-2770` | [transformers #51964](https://github.com/huggingface/transformers/issues/51964) | 压缩缓存 `crop(-1)` 回滚按旧 batch 行恢复尾部；reorder/select/repeat 后 7/7 用例与“先回滚再变换”参考不一致；`var` → `INF-2401`。 |
| `INF-2771` | [vllm #73457](https://github.com/vllm-project/vllm/issues/73457) | Responses API 直接复用调用方 request_id 作 response id 且不查重，两个 background+store 请求互相覆盖消息/任务；源码定位，未实机复现。 |
| `INF-2772` | [vllm #73433](https://github.com/vllm-project/vllm/issues/73433) | hybrid 页对齐最大值恰好等于 attn page 时提前 return，较小 PLE Mamba spec 不 padding，Offload 恢复按 163840 而非 2162688 步长读写，恢复后 0/32 token 正确、NaN logits；`var` → `INF-0850`。 |
| `INF-2773` | [mindspore #29879](https://atomgit.com/mindspore/mindspore/issues/29879) / [#29880](https://atomgit.com/mindspore/mindspore/issues/29880) | ms.jit O0 丢失 View/reshape 别名：对 View 原地 mul_ 不传播到 base，Eager base=[3,6,9,12] 而 O0 base=[1,2,3,4]。 |

`effect.objects` 均按物理因果直接度排序（数值结果/KV状态/隐状态在前，输出内容/测试判定在后），数组内无重复枚举。`relations` 回显已核对：`INF-2770` → `INF-2401`“DeepSeek-V4 beam search 压缩缓存未随 beam 重排”、`INF-2772` → `INF-0850`“hybrid 对齐按语义 head size 定 MLA 页大小漏算打包位宽”，均为预期目标。

## 17. 第二轮补强既有条目（未新占编号）

- [vllm-ascend #25498](https://github.com/vllm-project/vllm-ascend/issues/25498) → `INF-0532`（`update --add-evidence`）：同步 `load_async=false` + `kv_load_failure_policy=recompute` 下 KV load 失败后，scheduler 置 `num_computed_tokens=0`，但 Model Runner V2 只改 CPU 镜像、未回滚 device 侧 `num_computed_tokens/total_len`，step 2 从未初始化 HBM block 继续前向；实测 HTTP 200 乱码，`load_async=true` 或 `policy=fail` 正常。把原“罕见 overlap 推测帧”扩到默认同步配置，symptom 由未观测变为 200 乱码。
- [sglang #57022](https://github.com/sgl-project/sglang/issues/57022) → `INF-0329`（`update --add-evidence`）：SM100/SM120 的 `_resolve_trtllm_sparse_decode()` 走 FlashInfer `trtllm_batch_decode_with_kv_cache`，`computeCtaAndClusterConfig` 按 batch 可用 SM 分配 KV split，batch 24 与 32 结果不同（32 并发 0/32 与单请求一致）；标准后端会传 `fixed_split_size/disable_split_kv`，此路径没有。为本条“确定性 flag 覆盖不全”补上具体根因实例。

## 18. 第二轮拒绝 / 留观（完整 URL）

**留观（证据已读，本轮未写）**：
- [cann/ops-transformer #9688](https://gitcode.com/cann/ops-transformer/issues/9688) — KeyPool LayerNorm 先平方后除 D，2^64 输入使 2^128 溢出，池化输出全零；幅度极端，留观。
- [cann/ops-transformer #9671](https://gitcode.com/cann/ops-transformer/issues/9671) — BlockAttnResPrepare 未归一化点积和在 2^60 残差下溢出为 +Inf；极端幅度，留观。
- [cann/ops-transformer #9669](https://gitcode.com/cann/ops-transformer/issues/9669) — AttentionUpdate 合并两个 FP32 max 有限值输出 +Inf；需接近 FLT_MAX 的 localOut，留观（`INF-2254` 已覆盖大 LSE 偏移族）。
- [cann/ops-transformer #9694](https://gitcode.com/cann/ops-transformer/issues/9694) — SparseFlashMlaSoftmaxL1Norm 256 条 UB WAR，仅 sanitizer 告警、无错值实测，留观。
- [cann/ops-transformer #9693](https://gitcode.com/cann/ops-transformer/issues/9693) — QFA metadata maskmode 默认值非 0，无影响证据，留观。
- [cann/ops-nn #12377](https://gitcode.com/cann/ops-nn/issues/12377) — unsorted_segment 输出元素 >2^32 写错行，尺寸极端，留观。
- [cann/ops-math #5951](https://gitcode.com/cann/ops-math/issues/5951) — TopKV2 临时空间超 UB 预算与尾块候选多搬 115 槽，精度影响未确认，留观。
- [cann/ops-math #5935](https://gitcode.com/cann/ops-math/issues/5935) — aclnnTopk fp64 含 NaN 选值语义与 fp32/bf16 不一致，接续 #5067，留观。
- [cann/ops-math #5936](https://gitcode.com/cann/ops-math/issues/5936) — HansEncode 三出参非连续声明与实现不符，与 `INF-2521` 同族，待并证据，留观。
- [cann/ops-math #5940](https://gitcode.com/cann/ops-math/issues/5940) — HansDecode fixed header 校验仅 950 生效，A2/A3 越界读，留观。
- [vllm-ascend #25494](https://github.com/vllm-project/vllm-ascend/issues/25494) — GLM-5.2 MLA DSpark 长上下文首候选接受率 6.78%，根因未定位，留观。
- [vllm-ascend #25554](https://github.com/vllm-project/vllm-ascend/issues/25554) — add_lora_logits 读未初始化 `_sampler_indices` 触发 507035，fail-loud，留观。
- [vllm #73347](https://github.com/vllm-project/vllm/issues/73347) — DP rank1 全词表 logit NaN，被 NaN checker 捕获并报错，fail-loud，留观。
- [flashinfer #10677](https://github.com/flashinfer-ai/flashinfer/issues/10677) — custom allreduce 1/4096 元素超 1e-3 容差（0.00146），测试容差问题，留观。
- [flashinfer #10697](https://github.com/flashinfer-ai/flashinfer/issues/10697) — autotune 将全局 CUDA RNG 重置为 515，影响 `bench_moe_ep.py` 输入，benchmark 脚本，留观。
- [tt-metal #69256](https://github.com/tenstorrent/tt-metal/issues/69256) — test_topk 无法覆盖 K=64，测试盲区，不入故障编号。
- [transformers #51988](https://github.com/huggingface/transformers/issues/51988) — DeepSeek-VL2/Nemotron-H Omni 丢 router_logits，观测缺失，留观。

**拒收 / 不占编号**：
- [vllm #73436](https://github.com/vllm-project/vllm/issues/73436) — async scheduling 自抢占只影响延迟/吞吐（输出正确），纯性能，不入库。
- [cann/ops-nn #12341](https://gitcode.com/cann/ops-nn/issues/12341)（PreluBackward 空输入 gradWeight 未写）、[#12328](https://gitcode.com/cann/ops-nn/issues/12328)（FastGeluBackward fp16 大输入 NaN）、[#12366](https://gitcode.com/cann/ops-nn/issues/12366)（EmbeddingDenseGradV2 尾列错）、[#12384](https://gitcode.com/cann/ops-nn/issues/12384)（GeGluV3Backward NaN）、[#12361](https://gitcode.com/cann/ops-nn/issues/12361)（avg_pool3_d_grad）、[#12352](https://gitcode.com/cann/ops-nn/issues/12352)（bn3d_training_update_grad 溢出）— 纯反向/训练算子，归训练域。
- [cann/ops-math #5945](https://gitcode.com/cann/ops-math/issues/5945)（ExpSegsumGrad）、[#5957](https://gitcode.com/cann/ops-math/issues/5957)（StridedSliceGrad uint32 截断）— 训练域。
- [cann/ops-transformer #9681](https://gitcode.com/cann/ops-transformer/issues/9681)（flash_attention_score_grad TND EOD）、[#9665](https://gitcode.com/cann/ops-transformer/issues/9665)（rotary_position_embedding_grad）、[#9697](https://gitcode.com/cann/ops-transformer/issues/9697)（MoeGatingTopKBackward）— 训练域。
- [cann/ops-nn #12376](https://gitcode.com/cann/ops-nn/issues/12376)（ChunkLossBackward）、[#12334](https://gitcode.com/cann/ops-nn/issues/12334)（BatchNormGradV3）— 训练域。

**归训练域（不在本库新建 `INF-*`）**：上述反向/优化器/训练 loss 类共 12 条，均在日报记录，训练库当日任务自行判定。

## 19. 第二轮回访与勘误

- `INF-2718` 返工单（`todo-2aef6b62b5`，因果逆序）：核对原 issue 后确认“后 top_p 残差质量整体下溢为 0（输出分布退化）”先于“采出 token 0”，已将 `effect.objects` 改为 `输出分布 → 输出内容` 并写 note；`rag_auto_sync.py done-todo` 返回 `status=done`。
- 旧来源回访 3 条：
  - `INF-2020`（[cann/ops-transformer #4532](https://gitcode.com/cann/ops-transformer/issues/4532)）仍 **closed**（2026-09-28 更新），标题即“修复空 Tensor blockNum=0”，无新评论或状态变化；未据此推断已发布修复。
  - `INF-1506`（[Ascend/op-plugin #495](https://gitcode.com/Ascend/op-plugin/issues/495)）仍 **closed**（2026-09-29 更新），标题“修复空输入 mean/rstd shape”；无新证据。
  - `INF-2701`（[Ascend/pytorch #6634](https://gitcode.com/Ascend/pytorch/issues/6634)）仍 **open**（2026-12-07 更新），无状态变化。
- 来源勘误：本轮无条目需要修正旧结论；`INF-0532`、`INF-0329` 为补证，不改原判定方向。

## 20. 第二轮未覆盖范围

- NPU：869 条新建中 480 条关键词命中，仅约 40 条读正文/源码；371 条新建 PR 绝大多数只按标题判定，232 条 issue 中约 25 条深读；2,300 条窗口内更新的旧来源只做标题级核对。
- GitHub：只检索 issue，未单独跑 PR 查询；498 个唯一 issue 中约 20 条读正文，其余按标题分类。
- arXiv：4 组关键词查询，未覆盖其它检索词。
- 以上缺口不改变本轮已写入条目的判定；不能表述为“NPU/GitHub 全量逐条评估”。

## 21. 第二轮写入与校验

- 写入方式：全部经 `tools/catalog_tool.py new/update`，未手改 YAML/`views/`。
- `build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`；`validate` 结果 `ok=true`、`entries=2773`、`patterns=226`、`n_errors=0`、`pending_audit=31`、`n_warnings=70`。

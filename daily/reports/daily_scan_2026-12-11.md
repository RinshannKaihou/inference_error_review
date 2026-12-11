# 推理故障每日扫描 2026-12-11

## 1. 窗口与结论

- 扫描窗口：`2026-12-10T22:00:22Z` – `2026-12-11T23:00:22Z`（NPU 增量 cursor `2026-12-10T23:00:22Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261211T230022870447-2n4b093f`，`generated_at=2026-12-11T23:00:22Z`；22 个来源全部 `complete=true`、`failures=[]`。
- 候选：`inference.jsonl` 69,188 条；`inference_delta.jsonl` **3,679** 条，其中窗口内新建 **1,275** 条（issue 390、PR 885），窗口内被更新的旧条目 **2,404** 条；带精度/错值/静默/NaN/溢出/量化/KV/竞争等关键词 **2,272** 条。
- 本轮新建 **12 条** `pending_audit`：`INF-2774`–`INF-2785`；补充/勘误 4 条既有条目（`INF-2401`、`INF-2636`、`INF-2653`、`INF-2160`）；处理返工单 3 条；新增盲区记录 2 条。
- 有效覆盖与未覆盖范围见第 3–7 节；本轮不能表述为“22 仓逐条评估”。

## 2. Git 前置

- 分支 `main`，上游 `origin/main`；`git status --porcelain -uall` 为空；`HEAD` 与 `origin/main` 均为 `3a669e6cbbbd3ae5bd6014b5bc5aff963902db47`；`git fetch origin main` 成功且 fetch 后两侧仍一致。
- 前置脚本未报 BLOCKED；未执行 pull/reset/push --force。本轮提交与远程核验结果见最终摘要（报告随提交写入，无法包含自身 commit ID）。

## 3. NPU 共享批次覆盖

逐仓 fetched：`cann/ops-nn` 786、`vllm-project/vllm-ascend` 590、`cann/ops-transformer` 586、`cann/ops-math` 405、`Ascend/pytorch` 378、`cann/hcomm` 187、`cann/runtime` 125、`cann/hccl` 120、`cann/ge` 110、`Ascend/torchair` 104、`Ascend/op-plugin` 78、`triton-lang/triton-ascend` 55、`mindspore/mindspore` 41、`sgl-project/sgl-kernel-npu` 34、`Ascend/msmodelslim` 30、`Ascend/MindSpeed-LLM` 22、`mindspore/mindformers` 20、`Ascend/msprobe` 16、`Ascend/MindSpeed` 13、`Ascend/mssanitizer` 9、`Ascend/MindSpeed-RL` 0、`Ascend/MindIE-LLM` 0；合计 **3,709** 条（issue+PR）。

- **完整**：22 个来源的 issues 与 pulls 分页均 `complete=true`、`incomplete=null`；`failures=[]`。
- 3,679 条 delta 中 2,404 条是窗口内被更新的旧条目（含评论/状态变化），只做标题级核对；1,275 条窗口内新建进入二级筛选。
- 深读约 30 条正文/源码，包括 `torchair#1124`、`!3823`、`!4299`、`!4300`；`cann/runtime#2051`；`cann/ops-transformer#9759`、`#9738`、`#9688`、`#9623`；`cann/ops-nn#10784`、`#10771`、`#10752`；`cann/hccl#1084`；`Ascend/pytorch#51538`、`#6382`；`vllm-ascend#25694`、`#25597`、`#25499`；`cann/ops-math#5313`；`mindspore#29886` 等。其余关键词候选只按标题/摘要判定。

## 4. GitHub 7 仓查询账本（已认证，Search ≥2 秒间隔）

cutoff `2026-12-04`（UTC，7 天）；`gh_api.py` 从 profile `.env` 读取 token，未回显；所有查询均为 `repo:<repo> is:issue created:>=2026-12-04`，per_page=100，`--max-pages 2`。

| 仓库 | A 组 `correctness OR silent OR wrong OR incorrect OR corrupt OR NaN` | B1 `quantization OR precision OR accuracy` | B2 `kv_cache OR overflow OR mismatch` | 分页/完整性 |
|---|---:|---:|---:|---|
| vllm-project/vllm | 104 | 62 | 88 | A 2 页，B 各 1 页；均 complete=true |
| sgl-project/sglang | 71 | 38 | 29 | 各 1 页完整 |
| huggingface/transformers | 16 | 10 | 10 | 各 1 页完整 |
| NVIDIA/TensorRT-LLM | 8 | 3 | 0 | 各 1 页完整 |
| triton-lang/triton | 5 | 0 | 4 | 各 1 页完整 |
| tenstorrent/tt-metal | 48 | 11 | 25 | 各 1 页完整 |
| flashinfer-ai/flashinfer | 31 | 9 | 13 | 各 1 页完整 |

- A 组 283、B1 133、B2 169，跨组去重 **445** 个唯一 issue（open/closed 混合）；全部 `has_more=false`、`incomplete_results=false`。
- 深读约 20 条正文：`vllm#73059`、`#73600`、`#73056`、`#73149`、`#73238`、`#71964`；`sglang#56527`、`#57112`、`#56403`、`#57280`；`flashinfer#10509`；`TRT#23660` 等。
- **缺口**：本轮 GitHub 仍只检索 issue，没有单独跑 PR 查询；PR 侧覆盖以 NPU 批次与既有条目回访为准。

## 5. arXiv

4 组查询均以 `curl -fsSL` 返回有效 Atom（各 9–15 条）：`"silent data corruption"+LLM`、`"KV cache"+corruption`、`"bit flip"+inference`、`"numerical correctness"+transformer`。窗口内没有新的 SDC/KV 损坏/数值正确性论文：最新相关仍是 [BlockJack 2611.25945](https://arxiv.org/abs/2611.25945)（2026-11-19）、[KVGuard 2611.06138](https://arxiv.org/abs/2611.06138)（2026-11-04）、[BridgeHammer 2611.34684](https://arxiv.org/abs/2611.34684)（2026-11-25），均已被现有方法/结论条目覆盖。本轮不因 arXiv 新建条目。

## 6. 新增条目（12 条，均 `pending_audit`）

| 编号 | 来源 | 判定要点 |
|---|---|---|
| `INF-2774` | [Ascend/pytorch !51538](https://gitcode.com/Ascend/pytorch/merge_requests/51538) | default 后端 autotune 候选池含 `simd_simt_template + X0BLOCK_SUB=1` 的坏 config，计时更快但 126/128 行错值；30 次重放 8 次选中（约 27%），过滤后 0/30。 |
| `INF-2775` | [Ascend/torchair #1124](https://gitcode.com/Ascend/torchair/issues/1124) | 首次延迟加载 AscendC 时 HF32/math type 未写入缓存配置；关 HF32 复用缓存仍返回开启时结果，49,849/65,536 元素超 1e-4、maxdiff 0.1048；`var` → `INF-2765`（编译缓存键漏精度配置）。 |
| `INF-2776` | [cann/runtime #2051](https://gitcode.com/cann/runtime/issues/2051) | 跨卡 `aclrtStreamWaitEvent` 被 `Event::WaitSendCheck` 按流 ID 误判同流并提前返回成功；Record 未执行时接收流 6/6、四卡 18/18 读到旧值 17，显式 IPC Notify 全部恢复正常。 |
| `INF-2777` | [cann/ops-transformer #9759](https://gitcode.com/cann/ops-transformer/issues/9759) | FA 每行唯一可见 score 恰为 `-FLT_MAX` 时，遮挡键被计入 softmax（输出 [1,1]、sum [2,2]），`innerPrecise=2` 又整行清零；邻近值即正确，原生 ACLNN 复现。 |
| `INF-2778` | [cann/ops-nn #10784](https://gitcode.com/cann/ops-nn/issues/10784) | `BatchMatMulWeightNz` n≥65536 两段 rc=0 但 out 整块未写（金丝雀 5/5 保留），n=65535 与 ND 入口正确；推理 lm_head/大投影命中即 logits 未写；`cross` → `TRN-0844`。 |
| `INF-2779` | [cann/ops-transformer #9738](https://gitcode.com/cann/ops-transformer/issues/9738) | `MoeDistributeCombineAddRmsNorm(V2)` 文档标 rstdOut 支持非连续，op_api 不校验、各 arch kernel 按线性地址写；视图后一半未写、gap 及父 tensor 相邻区被覆盖；`var` → `INF-2521`。 |
| `INF-2780` | [sglang #56527](https://github.com/sgl-project/sglang/issues/56527) | unified-memory PD 下 prefill/decode attention TP 不同（非 MLA）时，单 region 被按 `1//2` 切成 0 层，`send_kvcache_slice` 未发拷贝即返回 0，decode KV 从未写入；`var` → `INF-0364`。 |
| `INF-2781` | [vllm #73056](https://github.com/vllm-project/vllm/issues/73056) | Voxtral Realtime 混批时任一请求解码越过音频末尾，其他请求转写为空或串入另一条音频语音；FLEURS en_us WER 12.64%→105.4%，接口 200 无异常。 |
| `INF-2782` | [vllm-ascend #25694](https://github.com/vllm-project/vllm-ascend/issues/25694) | disagg encoder proxy 每 1024 字节 read 单独做 UTF-8 解码，跨读边界的多字节字符被丢弃；且在打开下游请求前就回 200/SSE，decoder 400 被隐藏、重复调用 3 次。 |
| `INF-2783` | [vllm #73600](https://github.com/vllm-project/vllm/issues/73600) | HiSparse+ShardQ、TP>1、共享 indexer 模型混批 decode/prefill 时，两次 `forward_mqa` 都从共享 `physical_topk_indices` 第 0 行写，follower 层 decode 读到另一请求 KV。 |
| `INF-2784` | [vllm #73149](https://github.com/vllm-project/vllm/issues/73149) | Triton/PyTorch/FlashInfer 三套 top-k/top-p 对并列 logits 截断规则不同；bf16 LM head 并列常见，开 MTP/EAGLE 或批内混入 greedy/seed 请求即切换实现，采样分布随批邻居改变。 |
| `INF-2785` | [triton #13175](https://github.com/triton-lang/triton/issues/13175) | `_swiglu` 与 `streaming_topk` 行偏移用有符号 int32 计算，≥2^31 回绕为负；H200 compute-sanitizer 报 258/8 次 Invalid `__global__` read，临界值以下 0；`var` → `INF-0227`。 |

`effect.objects` 均按物理因果直接度排序：数值结果/KV状态/输出分布在前，输出内容/隐状态/可用性在后。返回的 `relations` 回显目标标题已核对（`INF-2765`、`INF-2521`、`INF-0364`、`INF-0227`、`TRN-0844` 均为预期条目）。

## 7. 拒绝 / 留观 / 训练域（完整 URL）

### 7.1 沿用既有留观（无新证据，不新建）

- [cann/ops-transformer #9623](https://gitcode.com/cann/ops-transformer/issues/9623)：SparseFlashMla int64 属性 ≥2^32 被 int32 截断——沿用 2026-12-10 留观，需超大属性。
- [cann/ops-transformer #9688](https://gitcode.com/cann/ops-transformer/issues/9688)：KeyPool LayerNorm 2^64 输入中间溢出致池化全零——沿用 2026-12-10 留观（极端幅度）。
- [vllm #73074](https://github.com/vllm-project/vllm/issues/73074)：MXFP4 `.ftz` 清 [2^-126,2^-125] 并丢 NaN——沿用 2026-12-10 留观。
- [vllm #72477](https://github.com/vllm-project/vllm/issues/72477)：`_quantize_pad_fp8_kernel` int32 token-stride 溢出——沿用 2026-12-10 留观。
- [vllm #71494](https://github.com/vllm-project/vllm/issues/71494)：FlashInfer metadata staging buffer 竞争——沿用 2026-12-10 留观。
- [vllm #72571](https://github.com/vllm-project/vllm/issues/72571)：HF3FS int32 block offset >2GiB——沿用 2026-12-10 留观。
- [vllm #73267](https://github.com/vllm-project/vllm/issues/73267)：DP + fp8 MoE 垃圾输出后断言——沿用 2026-12-10 留观。
- [sglang #56682](https://github.com/sgl-project/sglang/issues/56682)：fused_qk_gemma_rmsnorm 末维 stride≠1——沿用 2026-12-10 留观。
- [sglang #56109](https://github.com/sgl-project/sglang/issues/56109)：HiCache flush 后仍重载旧 KV——沿用 2026-12-10 留观。
- [sglang #56262](https://github.com/sgl-project/sglang/issues/56262)：scale_shift_triton 旧 stride 越界读——沿用 2026-12-10 留观。
- [sglang #56469](https://github.com/sgl-project/sglang/issues/56469)：E8M0 255 clamp 到 247——沿用 2026-12-10 留观。
- [flashinfer #10622](https://github.com/flashinfer-ai/flashinfer/issues/10622)：cudnn page=1/sm107/head dim 128 静默错值——沿用 2026-12-10 留观。
- [flashinfer #10486](https://github.com/flashinfer-ai/flashinfer/issues/10486)：merge_states 有限 −5e4 哨兵——沿用 2026-12-10 留观。
- [flashinfer #10419](https://github.com/flashinfer-ai/flashinfer/issues/10419)：xqa spec-dec mask 未覆盖 batch 越界读——沿用 2026-12-10 留观。
- [tt-metal #68652](https://github.com/tenstorrent/tt-metal/issues/68652)：`untilize_with_unpadding` HEIGHT_SHARDED 静默错数据——沿用 2026-12-07 留观。
- [cann/hccl #1084](https://gitcode.com/cann/hccl/issues/1084)：`reduce_scatter_birs_executor.cc` dynamic_cast 失败返回 HCCL_SUCCESS——沿用 2026-11-30/12-01 留观（提问单，无运行复现）。

### 7.2 本轮留观 / 下轮候选（已读部分或仅标题级）

- [vllm #73014](https://github.com/vllm-project/vllm/issues/73014)：KV Offload P2P 复用 chunk 按 peer 自报成功计为已加载，可能读到未传完的 KV——下轮深读。
- [vllm #72241](https://github.com/vllm-project/vllm/issues/72241)：HadamardTransform 在权重 reload 时漏乘 `1/sqrt(N)`，`scaled_data_ptrs` 未清——下轮。
- [vllm #72637](https://github.com/vllm-project/vllm/issues/72637)：`hy_v4_ihc_boundary` 按 num_tokens 选 kernel，破坏 batch invariant——下轮。
- [sglang #56201](https://github.com/sgl-project/sglang/issues/56201)：`fused_add_rmsnorm` 在 512 token 边界改变 BF16 输出（closed）——下轮核对修复。
- [sglang #57310](https://github.com/sgl-project/sglang/issues/57310)：`cache_move.py` 与 `mla_buffer.py` 的 KV Triton kernel 偏移溢出——下轮。
- [sglang #56266](https://github.com/sgl-project/sglang/issues/56266)：deterministic + fa3 滑窗层结果随批变化——下轮。
- [tt-metal #68813](https://github.com/tenstorrent/tt-metal/issues/68813)：silu/swish/swiglu 在 [-91.5,-87.5] 输出 0——下轮。
- [transformers #51885](https://github.com/huggingface/transformers/issues/51885)：加载 FP8 checkpoint 后未量化权重仍被 converter 合并——下轮。
- [transformers #52020](https://github.com/huggingface/transformers/issues/52020)：GatedDeltaNet PyTorch fallback 在 autocast 下丢 FP32 精度——留观。
- [transformers #51993](https://github.com/huggingface/transformers/issues/51993)：Bark StaticCache 因果 mask 对齐到 cache 容量致 logits 偏移——留观（音频模型）。
- [NVIDIA/TensorRT-LLM #23660](https://github.com/NVIDIA/TensorRT-LLM/issues/23660)：`SamplingParams(best_of=0)` 被静默改成 n——留观（仅候选数语义）。
- [vllm-ascend #25597](https://github.com/vllm-project/vllm-ascend/issues/25597)：A2 v0.34rc1 DeepSeek-V4.1-flash 偶现 `<DSML>` 标签泄露、任务提前结束（0.5%）——根因未定位，留观。
- [vllm-ascend #25499](https://github.com/vllm-project/vllm-ascend/issues/25499)：KVPool Whole-block PoolKey 漏 tp_size，跨 TP=1/TP=2 共享 Mooncake 报 -600——留观（fail-loud）。
- [Ascend/pytorch #6456](https://gitcode.com/Ascend/pytorch/issues/6456)：triton_experimental max.dim/min.dim 跨进程 warm cache 边界——留观（未深读）。
- [cann/ops-nn #12435](https://gitcode.com/cann/ops-nn/issues/12435)：QuantMaxV2 动态量化 amax 为次正规时系数被钳制，y 小约 2e6 倍——留观。
- [cann/ops-nn #12446](https://gitcode.com/cann/ops-nn/issues/12446)：Hardswish x=-inf 输出 NaN——拒收（边缘元素算子，非 LLM 核心路径）。
- [cann/ops-math #6032](https://gitcode.com/cann/ops-math/issues/6032)：`aclnnAll` 含 NaN 与 0 同组返回 True——拒收（归约语义边缘，非任务路径）。
- [cann/ops-math #6029](https://gitcode.com/cann/ops-math/issues/6029)：`aclnnAny` out=UINT8 截断而非 0/1——拒收（非 LLM 核心路径）。
- [cann/ops-math #6011](https://gitcode.com/cann/ops-math/issues/6011)：AngleV2 尾块越界写 4–28B——拒收（非 LLM 数学算子）。
- [cann/ops-math #6028](https://gitcode.com/cann/ops-math/issues/6028)：SimThreadExponential rank>8 栈越界——拒收（仿真算子）。
- [cann/ops-nn #12462](https://gitcode.com/cann/ops-nn/issues/12462)：9.3.0 A5/A6 conv1d 带 bias 命中 matmul 特判丢 bias——拒收（视觉通路）。
- [cann/ops-nn #19302](https://gitcode.com/cann/ops-nn/issues/19302)：pooling 3d 精度与 64 位索引——拒收（视觉通路）。

### 7.3 归训练域（不在本库新建 `INF-*`）

- [cann/ops-nn #12513](https://gitcode.com/cann/ops-nn/issues/12513)：aclnnLstmBackward 空维输入返回成功但不写 dxOut——训练反向算子。
- [cann/ops-nn #12490](https://gitcode.com/cann/ops-nn/issues/12490)：ThnnFusedLstmCellBackward hasBias=false 时 gradBiasOut 未校验——训练反向。
- [cann/ops-transformer #9757](https://gitcode.com/cann/ops-transformer/issues/9757)：BlockSparseAttentionGradV2 TND 长度数组末项≠T 被静默接受——训练反向。
- [cann/ops-transformer #9756](https://gitcode.com/cann/ops-transformer/issues/9756) / [#9758](https://gitcode.com/cann/ops-transformer/issues/9758)：BlockSparseAttentionGradV2 校验缺失——训练反向。
- [Ascend/pytorch #6382](https://gitcode.com/Ascend/pytorch/issues/6382)：torchao MXFP8 训练图内 `x[idx]`/index_select 大面积算错、loss=NaN——训练域，建议训练库评估。
- [cann/ops-nn #12454](https://gitcode.com/cann/ops-nn/issues/12454)：segment_sum bf16 长段累加无 fp32 累加器——训练/嵌入场景，留训练域。

### 7.4 工具/判定盲区（记入 `catalog/blindspots.md`）

- [Ascend/torchair !3823](https://gitcode.com/Ascend/torchair/merge_requests/3823)：`TORCHINDUCTOR_ASCENDC_EAGER_OVERRIDE` 重建融合 kernel 子图失败时 `fabricate` 喂零，eager 重放结果静默错误，精度对拍失真。
- [Ascend/msprobe #728](https://gitcode.com/Ascend/msprobe/issues/728)：分布式通信 dump 输入输出错配、异步漏采，不能直接作为通信正确性证据。
- [Ascend/msprobe #752](https://gitcode.com/Ascend/msprobe/issues/752)：monitor 动态启停语义失效——已于 2026-12-07 记入 IB.8，本轮沿用。

## 8. 回访与勘误

- `INF-2401`（[transformers #50336](https://github.com/huggingface/transformers/issues/50336)）：源 issue 已 **closed(completed)**（2026-11-06T15:14:37Z）；修复 [PR #50348](https://github.com/huggingface/transformers/pull/50348) 于 2026-11-06T15:00:44Z 合入 `main`（merge commit `22c26e79`），报告者在评论中确认合并；**未核实 PyPI/正式发布版本**。已 `update --add-evidence` 并改写 `mitigation.fix`。
- `INF-2636`（[vllm #69130](https://github.com/vllm-project/vllm/issues/69130)）：源 issue 仍 open（2026-11-21 最后更新）；新增同核证据 [vllm #73059](https://github.com/vllm-project/vllm/issues/73059)（open）：CUDA/Triton 两套 `merge_attn_states` 均硬编码 token stride、前缀/后缀任意非连续 3D 视图都读错并覆盖相邻切片。已 `update --add-evidence`。该条目 `original.notes` 为字符串 `''`，`update --note` 触发 `notes.append` AttributeError（工具缺陷），本轮未改 notes，已在摘要记录。
- `INF-2022`（[vllm-ascend #6456](https://github.com/vllm-project/vllm-ascend/issues/6456)）：回访确认仍为 closed(completed)（2026-06-12），无新评论、无状态变化；条目无需修改。
- `INF-2653`：新增 [cann/ops-nn #10771](https://gitcode.com/cann/ops-nn/issues/10771) 作为同算子不同触发证据（`Addbmm` K=0 时 beta*self 被丢弃、输出全 0），已 `update --add-evidence`，不另占新号。
- `INF-2160`：新增 [cann/ops-math #5313](https://gitcode.com/cann/ops-math/issues/5313) 作为同一 `IsEqualToOne` 判等路径证据（`Adds` 的 alpha=NaN 与 fp64 alpha≈1 被当成 1），已 `update --add-evidence`。
- 返工单：`list-todos --scope inference` 返回 3 条（`INF-2401`、`INF-1930`、`INF-2769` 的 `effect.objects` 因果逆序）。核对原文后分别改为 `[KV状态, 输出内容]`、`[优化器状态, 训练轨迹]`、`[输出分布, 输出内容]`，均 `done-todo` 核销。

## 9. 未覆盖范围

- NPU：22 个来源分页完整；但 2,272 条关键词候选与 2,404 条更新旧条目中，仅约 30 条深读正文/源码，其余只按标题/摘要判定。`MindSpeed-RL`、`MindIE-LLM` 本窗 0 条，不代表这两个仓库长期无问题。
- GitHub：只检索 issue，未单独跑 PR 查询；445 个唯一 issue 中约 20 条读正文，其余按标题分类；B 组关键词拆成两组，未覆盖 `sdc OR bit_flip OR logits` 等其它组合。
- arXiv：4 组关键词查询，未覆盖其它检索词。
- 以上缺口不改变本轮已写入条目的判定；但不能表述为“NPU/GitHub 全量逐条评估”。

## 10. 写入与校验

- 写入方式：全部经 `tools/catalog_tool.py new/update`，未手改 YAML/`views/`；`catalog/blindspots.md` 仅追加 IB.10 两条盲区。
- `build` 生成了 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`；`validate` 结果 `ok=true`、`entries=2785`、`patterns=231`、`n_errors=0`、`n_warnings=75`、`pending_audit=13`。

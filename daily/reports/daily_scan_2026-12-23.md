# 2026-12-23 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`scope_window.since=2026-12-22T22:00:22Z`，`scope_window.until=2026-12-24T07:29:58Z`，`cursor=2026-12-22T23:00:22Z`；本批逐源覆盖窗口为 `2026-12-24T05:21:35Z`–`2026-12-24T07:29:58Z`。本轮为 2026-12-23 23:00 UTC 失败推理日扫的断点续办，实际执行时间为 2026-12-24 UTC，报告日期按原任务保留为 2026-12-23。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261224T072958491215-dzsidtxr`，`generated_at=2026-12-24T07:29:58Z`，`registry_hash=bd14eefb36e2287e32086344eeb5577c329f9be751b064369b01e44614730da7`，`registry_sources=26`、`selected_sources=26`，`candidate_count=82,753`，`inference_delta.jsonl` 7,129 条（issue 3,247 / PR 3,882；窗口内新建 1,602 条 = issue 529 + PR 1,073）。与上一批 `batch-20261224T062135329914-ycs6ce56` 的 6,842 个 key 逐条比对：0 条丢失，新增 287 个 key、138 条 content_digest 变更，已全部纳入本轮重筛。
- **批次 `partial=true, complete=false`**：26 个来源中 25 个 `complete=true`；唯一失败为 `opencann/operator-artifacts` 的 issues 端点 page 1 返回 HTTP 403（`access_restricted=true`，`validated_pages=0`、`fetched=0`），未覆盖窗口为 `2026-12-16T00:00:00Z`–`2026-12-24T07:29:58Z`。没有其他失败、限流、认证失效或分页不全。受限仓材料未公开、未据此推断无问题。
- 本侧 `tools/scan/npu/sources.json`、Hermes 运行目录 `scripts/fault_scan_sources/sources.json` 与训练库 `tools/scan/npu_sources.json` 三者 sha256 均为 `bd14eefb36e2287e32086344eeb5577c329f9be751b064369b01e44614730da7`，与批次 registry_hash 一致。
- Git 前置（互斥锁内）：`/workspace/inference_error_review`，分支 `main`、跟踪 `origin/main`、工作树干净；`git fetch origin main` 后 `HEAD = origin/main = 2bee82448a7b78f6d91e636e222367f70e3bb506`（基线 `2bee82448a7b78f6d91e636e222367f70e3bb506`）。未使用 force/reset/clean/stash。
- 规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；编目仅经 `tools/catalog_tool.py` 读写。

## 2. NPU 来源覆盖（26 个注册来源，逐仓账本）

| 来源 | fetched | 状态 |
|---|---:|---|
| gitcode Ascend/pytorch | 93 | complete |
| gitcode Ascend/op-plugin | 26 | complete |
| gitcode Ascend/torchair | 119 | complete |
| gitcode cann/ops-transformer | 144 | complete |
| gitcode cann/ops-nn | 142 | complete |
| gitcode cann/ops-math | 81 | complete |
| gitcode cann/ops-test-kit | 13 | complete |
| gitcode cann/ops-cv | 39 | complete |
| gitcode opencann/operator-artifacts | 0 | **incomplete：issues p1 HTTP 403（access_restricted）** |
| gitcode cann/ge | 58 | complete |
| gitcode cann/runtime | 39 | complete |
| gitcode cann/hccl | 22 | complete |
| gitcode cann/hcomm | 48 | complete |
| gitcode mindspore/mindspore | 13 | complete |
| gitcode mindspore/mindformers | 1 | complete |
| gitcode Ascend/msprobe | 17 | complete |
| gitcode Ascend/mssanitizer | 1 | complete |
| gitcode Ascend/MindSpeed | 2 | complete（训练域，不路由 inference） |
| gitcode Ascend/MindSpeed-LLM | 8 | complete（训练域，不路由 inference） |
| gitcode Ascend/MindSpeed-RL | 0 | complete（训练域，不路由 inference） |
| gitcode Ascend/MindIE-LLM | 0 | complete |
| gitcode Ascend/msmodelslim | 11 | complete |
| github vllm-project/vllm-ascend | 226 | complete |
| github sgl-project/sgl-kernel-npu | 13 | complete |
| github flashserve/flash-linear-attention-npu | 10 | complete |
| github triton-lang/triton-ascend | 22 | complete |

注册表 26 仓（22 GitCode/AtomGit、4 GitHub），推理任务覆盖其中 23 个有效增量来源；3 个训练专属仓不产生 inference delta。`opencann/operator-artifacts` 的 403 是本批唯一缺口。

## 3. 候选评估范围与 GitHub/arXiv 查询

- 评估范围：对 7,129 条 delta 全量按 key、content_digest、URL 与标题/关键词重筛，并对约 60 条高信号候选读取正文/PR 描述及关联修复（含 NPU 增量、GitHub 七仓与旧仓状态）；其余候选按标题/关键词、批次索引与已有摘要判定，未逐条深读正文，属未覆盖范围。无关键字命中静默/错值、纯文档/功能/性能/CI、纯训练反向/优化器/loss（归训练库）、非法入参 GIGO、fail-loud 崩溃与测试标杆问题按规则分流。
- GitHub 七仓 7 日窗口：查询 `created:>=2026-12-17`，每仓 3 组（all、关键词 A：silent/wrong/incorrect/corruption/mismatch/NaN，关键词 B：KV cache/quantization/kernel/SDC/bit flip/precision），`per_page=100`、`--max-pages 2`；**21 次 API 请求全部 HTTP 200、已认证**（2026-12-24 06:49–06:52 UTC）。去重共 2,486 条，其中 `created>=2026-12-23` 有 828 条（vllm 229、sglang 242、tt-metal 167、TensorRT-LLM 70、transformers 55、flashinfer 50、triton 15）。分页状态：`vllm` all/kwA/kwB 均为 2 页 200/总数 2331/784/1447（has_more）；`sglang` 200/200/200（总数 2285/711/1446，has_more）；`transformers` all 200（总数 206，has_more），kwA/kwB 53/45 complete；`TensorRT-LLM` 200/200/200（总数 452/287/304，has_more）；`triton` all 117、kwA 26、kwB 63 均 complete；`tt-metal` 200/200/200（总数 1325/420/687，has_more）；`flashinfer` all 200（总数 267，has_more），kwA 148 complete，kwB 200（总数 211，has_more）。未取全页的仓库只评估已返回的候选，属未覆盖范围。
- arXiv：3 组查询（silent failure/LLM inference；silent data corruption/inference；KV cache/bit flip）于 2026-12-24 06:52 UTC 执行，分别返回 0、7、2 条有效 Atom 记录（发表时间 2023-08 至 2026-10），未发现需要新建条目的新机制；无请求失败。
- 回访旧来源（3 个长期未复核/旧记录）：`INF-0008` 来源 tt-metal #51220 当前 closed/completed（updated 2026-09-14）；`INF-0684` 来源 TensorRT-LLM #16899 当前 open（updated 2026-07-31）；`INF-1246` 来源 vLLM #50235 当前 closed/not_planned（updated 2026-12-04）。已分别追加回访 note；关闭不等于已修复或已发布，原条目结论不改。

## 4. 本日新写入条目（37 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 | 关系 |
|---|---|---|---|
| `INF-3164` | [Ascend/op-plugin#937](https://gitcode.com/Ascend/op-plugin/issues/937) | 310P3 npu_rms_norm 小末维静默错值 | cross→TRN-1153 |
| `INF-3165` | [Ascend/op-plugin#938](https://gitcode.com/Ascend/op-plugin/issues/938) | 310P3 JIT 下 cumsum_ 原地静默清零 | cross→TRN-1154 |
| `INF-3166` | [cann/ops-math#6516](https://gitcode.com/cann/ops-math/issues/6516) | 950 Normal 广播复用同一噪声样本 | cross→TRN-0943 |
| `INF-3167` | [cann/ops-math#6517](https://gitcode.com/cann/ops-math/issues/6517) | 950 uniform 端点回绕致概率偏移 | cross→TRN-1155 |
| `INF-3168` | [cann/ops-math#6518](https://gitcode.com/cann/ops-math/issues/6518) | 950 Multinomial 低精度 cumsum 丢小类 | cross→TRN-1155 |
| `INF-3169` | [cann/ops-math#6521](https://gitcode.com/cann/ops-math/issues/6521) | 950 randint 模偏差与越界输出 | cross→TRN-1155 |
| `INF-3170` | [cann/ops-nn#13712](https://gitcode.com/cann/ops-nn/issues/13712) | 950 MaskedSoftmaxWithRelPosBias 小末维 NaN | — |
| `INF-3171` | [cann/ops-nn#13711](https://gitcode.com/cann/ops-nn/issues/13711) | LayerNormQuant tiling 丢校验致输出未写 | — |
| `INF-3172` | [cann/ops-transformer#10259](https://gitcode.com/cann/ops-transformer/issues/10259) | QuantFlashAttn INT8 D72 KV 尾块精度异常 | — |
| `INF-3173` | [cann/ops-transformer#10307](https://gitcode.com/cann/ops-transformer/issues/10307) | MoeTokenPermuteWithEp UB 缝隙静默未写 | — |
| `INF-3174` | [cann/ops-transformer#10216](https://gitcode.com/cann/ops-transformer/issues/10216) | FlashDecode KV 分片>24 LSE 缓冲区越界 | — |
| `INF-3175` | [cann/ops-transformer!20533](https://gitcode.com/cann/ops-transformer/merge_requests/20533) | moe_re_routing UB 字节容量当元素数越界 | — |
| `INF-3176` | [cann/ops-transformer!20435](https://gitcode.com/cann/ops-transformer/merge_requests/20435) | 310P MoeGatingTopKSoftmax 多核竞争错专家 | — |
| `INF-3177` | [cann/ops-transformer!20442](https://gitcode.com/cann/ops-transformer/merge_requests/20442) | A5 稀疏注意力 sinks 空行统计量初始化错 | — |
| `INF-3178` | [vllm-project/vllm-ascend#27910](https://github.com/vllm-project/vllm-ascend/issues/27910) | FIA 1→2 query 行 prefix 命中输出变 | — |
| `INF-3179` | [vllm-project/vllm-ascend#27930](https://github.com/vllm-project/vllm-ascend/issues/27930) | AscendStore 按 key 返回另一前缀 KV | var→INF-2938 |
| `INF-3180` | [vllm-project/vllm-ascend!28016](https://github.com/vllm-project/vllm-ascend/pull/28016) | 310P deq_scale 载入截断致缩放归零 | — |
| `INF-3181` | [cann/ops-nn#13706](https://gitcode.com/cann/ops-nn/issues/13706) | UniqueConsecutive AICPU 切换 dtype 错写越界 | — |
| `INF-3182` | [cann/ops-transformer#10274](https://gitcode.com/cann/ops-transformer/issues/10274) | FIA arch31 偏移 uint32 回绕错址 | var→INF-2197 |
| `INF-3183` | [Ascend/torchair!4365](https://gitcode.com/Ascend/torchair/merge_requests/4365) | torchair 图模式 gelu 忽略 approximate | cross→TRN-1164 |
| `INF-3184` | [triton-lang/triton-ascend#3860](https://github.com/triton-lang/triton-ascend/issues/3860) | triton-ascend 反向负 stride 载值错误 | cross→TRN-0946 |
| `INF-3185` | [triton-lang/triton-ascend#4035](https://github.com/triton-lang/triton-ascend/issues/4035) | triton-ascend maximum 忽略 PropagateNan | — |
| `INF-3186` | [mindspore/mindspore#30012](https://atomgit.com/mindspore/mindspore/issues/30012) | Ascend950 MSAdapter BF16 存取退化 FP16 | — |
| `INF-3187` | [vllm-project/vllm-ascend#27828](https://github.com/vllm-project/vllm-ascend/issues/27828) | AllGather MoE 输入加权重复乘 router 权重 | var→INF-3054 |
| `INF-3188` | [vllm-project/vllm-ascend!27821](https://github.com/vllm-project/vllm-ascend/pull/27821) | KDA p_gk 未掩码读与指针偏移溢出 | — |
| `INF-3189` | [vllm-project/vllm-ascend!27900](https://github.com/vllm-project/vllm-ascend/pull/27900) | softplus 负尾部下溢归零致数值误差 | — |
| `INF-3190` | [vllm-project/vllm-ascend#27950](https://github.com/vllm-project/vllm-ascend/issues/27950) | Kimi K3 DSpark 多步解码丢 KDA 状态 | — |
| `INF-3191` | [cann/ops-math#6519](https://gitcode.com/cann/ops-math/issues/6519) | 950 Bernoulli FP64 极小概率截断归零 | cross→TRN-1155 |
| `INF-3192` | [Ascend/pytorch!52262](https://gitcode.com/Ascend/pytorch/merge_requests/52262) | Inductor div floor 混合广播误编译 NaN | — |
| `INF-3193` | [NVIDIA/TensorRT-LLM#24571](https://github.com/NVIDIA/TensorRT-LLM/issues/24571) | LLaMA4 min-latency MoE 负 logit 路由分错 | — |
| `INF-3194` | [flashinfer-ai/flashinfer#11241](https://github.com/flashinfer-ai/flashinfer/issues/11241) | FP8 group GEMM 组跨 128 行块用错 scale | — |
| `INF-3195` | [huggingface/transformers#52332](https://github.com/huggingface/transformers/issues/52332) | ZAYA1-8B FP16 QK norm 溢出清零整头 | — |
| `INF-3196` | [sgl-project/sglang#60841](https://github.com/sgl-project/sglang/issues/60841) | DCP LSE combine 空分片 NaN 乘零传播 | — |
| `INF-3197` | [vllm-project/vllm#77087](https://github.com/vllm-project/vllm/issues/77087) | partial update 遗留 MegaMoE 检查点布局权重 | — |
| `INF-3198` | [tenstorrent/tt-metal!71441](https://github.com/tenstorrent/tt-metal/pull/71441) | Wormhole ROW broadcast 16-bit 写错行 | — |
| `INF-3199` | [cann/ops-math#6520](https://gitcode.com/cann/ops-math/issues/6520) | 950 exponential_ FP64 尾部截断与左端堆积 | cross→TRN-1155 |
| `INF-3200` | [cann/ops-transformer#10315](https://gitcode.com/cann/ops-transformer/issues/10315) | MoeTokenUnpermuteWithEp 无 probs 静默未写回 | — |

## 5. 既有条目补证据、返工单与拒收/盲区

- 既有条目补证据（10 条）：`INF-2933` ← ops-transformer #10306（950PR MoeFusedTopk 哨兵/FTZ）；`INF-2178` ← vllm-ascend #28152（MooncakeConnectorV2 lease 过期）；`INF-2964` ← vllm-ascend #27979（TQ4 SFA padded query NaN）；`INF-2461` ← ops-nn #13682（aclnnScatterNd 原地篡改只读 data）；`INF-3106` ← ops-nn !21438（FusedLinearOnlineMaxSum 修复）；`INF-2814` ← ops-nn #13637（MatmulV3 非连续 slice）；`INF-2898` ← ops-transformer !20475（FFNV2 GLU outOffset 64 位）；`INF-2793` ← ops-transformer !20519（RopeWithSinCosCache MRoPE 越界）；`INF-3062` ← sgl-kernel-npu #1290（alloc_extend UB 溢出修复）；`INF-2951` ← ops-math !9871（PowTensorScalar 整型提升）。
- RAG 返工单：开始时 10 条 open（4 条 topology_inversion、6 条 weak_retrievability）。已核对原 issue/原条目后经 `catalog_tool.py update --set` 修正 `effect.objects`（`INF-0450`→模型权重/KV状态/可用性；`INF-3070`→数值结果/可用性；`INF-3096`→KV状态/输出内容；`INF-3092`→数值结果/输出内容）并补充 `effect.detail` 用户侧表象词（`INF-3095` 批量推理/微调输出未覆盖、`INF-3091` 键值卸载恢复索引错位、`INF-3093` 查询行无有效键值、`INF-3158` 超大形状精度对照换版本通过、`INF-3154` 分段长序列数值爆/全零、`INF-3152` 量化输出有限但高精度残差偏高），10/10 `done-todo` 核销。
- 拒收/留观与测试盲区：已追加 `catalog/rejected.md` 的 R.25 节与 `catalog/blindspots.md` 的 2026-12-23 节（含完整规范 URL）。关键留观/拒收包括：cann/ops-math #6551（Reciprocal fp16 输出 NaN/Inf，疑似 uint16 loopNum 归因未源码确认）、cann/ops-transformer #10244/#10267（FFN GLU 漏检 K1==N2，非法 shape GIGO/重复）、#10263（keepProb NaN 绕过，非法入参）、#10290（MoeInitRoutingV2 racecheck/memcheck 告警，未证明静默错值）、vllm-ascend #28145/#28153（PR open，未深读）、vllm #77397（tool parser 字符串 union 强转，未深读）；训练域归口 cann/ops-math #6548（ExpSegsumBackward 纯反向）；测试盲区包括 ops-transformer #10296（MegaMhc Golden 舍入与内核不一致）、ops-nn #13718（QuantBatchMatmulV3 CPU Golden 与板上结果不一致）。
- 未覆盖/缺口：`opencann/operator-artifacts` 自 2026-12-16 起 HTTP 403 未采集；GitHub 七仓多数查询受 200 条上限（见第 3 节）；其余未深读候选仅按标题/关键词判定。本报告不宣称完整扫描或“今日无新发现”。

## 6. 机器核验

- `tools/catalog_tool.py build` 生成 views 成功；`tools/catalog_tool.py validate` 返回 `ok=true`（entries=3200，patterns=270，pending_audit=40，errors=0，warnings=114）。

# 2026-12-19 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`2026-12-18T22:00:22Z` – `2026-12-19T23:00:22Z`（cursor `2026-12-18T23:00:22Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261219T230022873077-u67nqf__`，`generated_at=2026-12-19T23:00:22Z`，`registry_hash=2f6422d0…`。22/22 来源 `complete=true`、`failures=[]`；候选总数 77,426，`inference_delta.jsonl` 1,735 条（issue 294 / PR/MR 1,441），其中窗口内新建 493 条（134 issue + 359 PR/MR），新建且关键词命中 342 条。
- Git 前置：`/workspace/inference_error_review`，分支 `main`、上游 `origin/main`，`git status --porcelain -uall` 为空；`git fetch origin` 成功，`HEAD = origin/main = 313031b17100ad23c7eb861d089e5254e0a09222`。未做 pull/reset/force。
- 规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；编目仅经 `tools/catalog_tool.py` 读写。
- 回访返工单：`rag_auto_sync.py list-todos --scope inference` 返回 0 个 open todo。

## 2. NPU 来源覆盖（22 源，逐仓账本）

| 来源 | delta issue | delta PR/MR | 窗口内新建 issue | 新建 PR | 关键词新建 | 状态 |
|---|---:|---:|---:|---:|---:|---|
| gitcode Ascend/pytorch | 21 | 139 | 11 | 33 | 34 | complete |
| gitcode Ascend/op-plugin | 1 | 20 | 1 | 2 | 3 | complete |
| gitcode Ascend/torchair | 0 | 101 | 0 | 0 | 0 | complete |
| gitcode cann/ops-transformer | 26 | 140 | 13 | 41 | 24 | complete |
| gitcode cann/ops-nn | 81 | 244 | 21 | 61 | 45 | complete |
| gitcode cann/ops-math | 26 | 115 | 11 | 27 | 25 | complete |
| gitcode cann/ge | 24 | 34 | 8 | 8 | 8 | complete |
| gitcode cann/runtime | 15 | 34 | 10 | 15 | 19 | complete |
| gitcode cann/hccl | 5 | 66 | 3 | 8 | 3 | complete |
| gitcode cann/hcomm | 12 | 63 | 9 | 15 | 17 | complete |
| gitcode mindspore/mindspore | 18 | 33 | 18 | 12 | 21 | complete |
| gitcode mindspore/mindformers | 1 | 4 | 1 | 1 | 1 | complete |
| gitcode Ascend/msprobe | 4 | 5 | 2 | 3 | 5 | complete |
| gitcode Ascend/mssanitizer | 0 | 4 | 0 | 0 | 0 | complete |
| gitcode Ascend/MindSpeed | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindSpeed-LLM | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindSpeed-RL | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindIE-LLM | 0 | 0 | 0 | 0 | 0 | complete |
| gitcode Ascend/msmodelslim | 1 | 3 | 0 | 0 | 0 | complete |
| github vllm-project/vllm-ascend | 84 | 364 | 25 | 109 | 114 | complete |
| github sgl-project/sgl-kernel-npu | 0 | 26 | 0 | 20 | 18 | complete |
| github triton-lang/triton-ascend | 4 | 17 | 1 | 4 | 5 | complete |

候选评估范围：493 条窗口内新建候选经标题/关键词筛选，对高信号及拟收录候选深读约 40 条正文（含 issue/PR 描述与关键评论），另对 `inference_delta` 中命中既有条目的 16 个来源 URL 做状态核对；其余候选仅按标题/关键词与批次索引判定，未逐条读正文，属于未覆盖范围。无 API 失败缺口。

## 3. 本日新写入条目（33 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 | 关系 |
|---|---|---|---|
| `INF-2982` | [cann/hccl #1205](https://gitcode.com/cann/hccl/issues/1205)（[!5014](https://gitcode.com/cann/hccl/merge_requests/5014)） | AllReduce OmniPipe 尾分片提前耗尽致跨轮读写偏移，原地 SUM 复读漏写 | cross→`TRN-1051` |
| `INF-2983` | [cann/ge !7044](https://gitcode.com/cann/ge/merge_requests/7044) | AutoFuse JIT 丢 dynamic_execute/dataInputsShapeRange，多 shape 静默返回首步形状 |  |
| `INF-2984` | [cann/ops-nn !21056](https://gitcode.com/cann/ops-nn/merge_requests/21056)（[!21055](https://gitcode.com/cann/ops-nn/merge_requests/21055)） | LayerNormV3 5162 短行 rAlign 路由致 padding 入方差；Welford tileLength 静默算错 |  |
| `INF-2985` | [cann/ops-nn !21072](https://gitcode.com/cann/ops-nn/merge_requests/21072) | FakeQuantAffineCachemask arch35 subnormal 除法 FTZ 致 out/mask 错 | var→`INF-2786` |
| `INF-2986` | [cann/ops-nn !21077](https://gitcode.com/cann/ops-nn/merge_requests/21077) | AddRmsNormDynamicQuant arch35 溢出模式污染非量化 x_out/y4 |  |
| `INF-2987` | [cann/ops-transformer #10114](https://gitcode.com/cann/ops-transformer/issues/10114)（[!20194](https://gitcode.com/cann/ops-transformer/merge_requests/20194)） | RecurrentKda arch22 缺 PipeBarrier，尾 2 元素陈旧值且跨次非确定 |  |
| `INF-2988` | [cann/ops-transformer #10119](https://gitcode.com/cann/ops-transformer/issues/10119)（[!20199](https://gitcode.com/cann/ops-transformer/merge_requests/20199)） | RopeQuantKvcache GEIR FP16 RoPE 中间致 k_cache 逐位偏差 |  |
| `INF-2989` | [Ascend/op-plugin #924](https://gitcode.com/Ascend/op-plugin/issues/924)（[!6646](https://gitcode.com/Ascend/op-plugin/merge_requests/6646)） | ASDSIP FFT 异步任务 workspace/handle/存储提前释放与并发改写 |  |
| `INF-2990` | [vllm-ascend #27163](https://github.com/vllm-project/vllm-ascend/issues/27163)（[#27165](https://github.com/vllm-project/vllm-ascend/pull/27165)） | triton_rms_kernel FP16 方差求和溢 +inf 致整行输出 0 |  |
| `INF-2991` | [vllm-ascend #27190](https://github.com/vllm-project/vllm-ascend/pull/27190) | softmax_batch_invariant FP16 大词表 sum_exp 溢出输出全零 |  |
| `INF-2992` | [vllm-ascend #27242](https://github.com/vllm-project/vllm-ascend/pull/27242) | Mamba align 位置状态 conv_width<0 误加 token_bias 读错块 |  |
| `INF-2993` | [vllm-ascend #27245](https://github.com/vllm-project/vllm-ascend/pull/27245) | causal FIA 滑窗 W 与 W-1 off-by-one 多算边界键 |  |
| `INF-2994` | [vllm-ascend #27196](https://github.com/vllm-project/vllm-ascend/pull/27196) | fused_recurrent_kda_fwd 输出按 K 分配而 kernel 按 HV,V 越界写 |  |
| `INF-2995` | [vllm-ascend #27244](https://github.com/vllm-project/vllm-ascend/pull/27244) | fused_eh_norm int32 偏移溢出、65535 grid 上限与空批 |  |
| `INF-2996` | [vllm-ascend #27194](https://github.com/vllm-project/vllm-ascend/pull/27194) | DSA V4.1 共享 C2 压缩元数据读未初始化缓冲/错 group_id |  |
| `INF-2997` | [sgl-kernel-npu #1244](https://github.com/sgl-project/sgl-kernel-npu/pull/1244) | update_oe_token_table host/kernel tile 对齐不一致越界致 token 重复 |  |
| `INF-2998` | [vllm #75730](https://github.com/vllm-project/vllm/issues/75730)（[#75745](https://github.com/vllm-project/vllm/pull/75745)） | runai_streamer 丢弃加载名集合，缺权重检查点静默起服 |  |
| `INF-2999` | [vllm #75767](https://github.com/vllm-project/vllm/pull/75767) | synthetic 拒采残差全 -inf 时 argmax 退化写出 token 0 | var→`INF-2718` |
| `INF-3000` | [vllm #75787](https://github.com/vllm-project/vllm/issues/75787)（[#75825](https://github.com/vllm-project/vllm/pull/75825)） | FP8 LoRA 多切片硬编码 e4m3 指针损坏 e5m2 权重 |  |
| `INF-3001` | [vllm #75872](https://github.com/vllm-project/vllm/issues/75872) | FP8 LoRA 1D per-token a_scale 被当标量，全批复用 a_scale[0] |  |
| `INF-3002` | [vllm #75883](https://github.com/vllm-project/vllm/pull/75883) | KV 加载失败 recompute 回退仍用被跳过未加载的块，输出错 |  |
| `INF-3003` | [vllm #75836](https://github.com/vllm-project/vllm/pull/75836) | KDA 门控指针步长 p_a+=HV（应 HV*K）多 token 读错行 |  |
| `INF-3004` | [vllm #75839](https://github.com/vllm-project/vllm/pull/75839) | triton_scaled_mm 忽略 scale_a/scale_b stride 致 99.8% 错值 | var→`INF-0748` |
| `INF-3005` | [sglang #59563](https://github.com/sgl-project/sglang/pull/59563) | DSA 在确定性模式下仍按 batch 切换内核/top-k 顺序，静默非确定 | var→`INF-0329` |
| `INF-3006` | [sglang #59621](https://github.com/sgl-project/sglang/issues/59621)（[#59625](https://github.com/sgl-project/sglang/pull/59625)） | DSA K cache 量化 1/y_s 无防护，零/次正规 tile 写成 +448 |  |
| `INF-3007` | [sglang #59633](https://github.com/sgl-project/sglang/issues/59633)（[#59639](https://github.com/sgl-project/sglang/pull/59639)） | SGLang UE8M0 端点码 0→0/255→+inf 而非 2^-127/NaN | var→`INF-2979` |
| `INF-3008` | [sglang #59674](https://github.com/sgl-project/sglang/pull/59674) | Phi3 LongRoPE positions>k 差一，边界长度用错长表 |  |
| `INF-3009` | [transformers #52265](https://github.com/huggingface/transformers/pull/52265) | DeepGEMM UE8M0 SM90 先展开报错、SM100 非 128 对齐 scale 错位 |  |
| `INF-3010` | [transformers #52266](https://github.com/huggingface/transformers/pull/52266) | FlexAttention sink 重归一前 LSE 降 dtype，FP16 溢出全 NaN |  |
| `INF-3011` | [triton #13344](https://github.com/triton-lang/triton/issues/13344)（[#13345](https://github.com/triton-lang/triton/pull/13345)） | triton_kernels swiglu clip 默认 NaN 模式把 NaN 裁成有限上限 |  |
| `INF-3012` | [tt-metal #70549](https://github.com/tenstorrent/tt-metal/issues/70549) | ttnn matmul/linear 接受 ROW_MAJOR 预分配输出写 tile 致 4035/4096 错 |  |
| `INF-3013` | [tt-metal #70550](https://github.com/tenstorrent/tt-metal/issues/70550) | moreh_softmax/abs_pow 预分配输出 shape 未校验，越界覆写邻张量 |  |
| `INF-3014` | [tt-metal #70565](https://github.com/tenstorrent/tt-metal/issues/70565) | ttnn floor_div bfloat16 标量倒数舍入致商差一（Quasar 更甚） | var→`INF-0122` |

关系回显核对：`INF-2982` → `TRN-1051`（HCCL OmniPipe AllReduce 尾分片耗尽后偏移提前，训练库同源）；`INF-2985` → `INF-2786`（arch35 向量数学算子次正规输入被冲零）；`INF-2999` → `INF-2718`（DSpark 概率采样零质量回退输出 token 0）；`INF-3004` → `INF-0748`（cutlass_scaled_mm 丢弃 leading stride 静默错值）；`INF-3005` → `INF-0329`（SGLang 确定性 flag 对量化+hybrid+drafter 静默失效）；`INF-3007` → `INF-2979`（UE8M0 code 255 解码为 +Inf 而非 NaN）；`INF-3014` → `INF-0122`（ttnn.floor_div 标量倒数舍入致整除输入差一）。标题均与预期一致。

## 4. 并入既有条目、补证据、回访与勘误

- **补证据与修复（2 条）：**
  - [vllm-ascend #27222](https://github.com/vllm-project/vllm-ascend/issues/27222) / [PR #27224](https://github.com/vllm-project/vllm-ascend/pull/27224) → `INF-2683`（K-only LoRA eager/ACLGraph 分歧）：非 2 次幂 scale 1.5 下差 0.065156，PR 对齐 BF16 舍入链并改 K_SPLIT=1，Fixes #24371/#27222；已补 evidence/note 与 `mitigation.fix`。
  - [vllm #75854](https://github.com/vllm-project/vllm/pull/75854)（Fixes #62969）→ `INF-2150`（EVS 视频剪枝 chunk 内 M-RoPE 错位）：携带原 placeholder start 锚定 slice，EVS 0.5/256 prefill cache miss/hit logprob gap 3.624→0，chunked/single 位置 0/10→10/10；已补 evidence/note 与 fix。
- **近 7 日条目源更新（delta 命中既有 16 URL）：** 7 条近 7 日新条目来源仍 open、无新根因/发布证据：`INF-2852` PR #26241/#26313、`INF-2962` #10110、`INF-2797` PR #25762、`INF-2883` PR #26535、`INF-2887` PR #26536、`INF-2923` #13253、`INF-2963` #3962。旧条目状态变化两个并在本轮补 note：`INF-0520`（#26431 与 PR #26432 于 2026-12-19T13:47Z closed，API 显示 #26432 merged=true，不自动证明已发布，维持）、`INF-2302`（#20391 于 2026-12-19T13:47Z closed，无合并/发布证据，维持）。其余命中 URL（`INF-2302/2414/2476/2757/2776/2797/2852/2883/2887/2923/2962/2963` 等）状态无新变化。
- **旧来源轮巡（2026-12-19 复核，3 条更早条目）：** `INF-0326` [sglang #35257](https://github.com/sgl-project/sglang/issues/35257) closed（2026-10-18）；`INF-0748` [vllm #55534](https://github.com/vllm-project/vllm/issues/55534) closed（2026-11-19）；`INF-0856` [vllm PR #55559](https://github.com/vllm-project/vllm/pull/55559) open。均无新根因/修复/发布证据，维持原判定。
- **勘误/转收录：** `INF-2982` 由 R.20.6 的留观项 `cann/hccl #1205` 经 PR !5014 补足根因/修复证据后转收录；`INF-2984` 与既有 `INF-2763`（B16 统计量尾块偏移）区分：本条是 5162 短行 padding 入方差与 Welford tileLength，非重复。

## 5. 拒收 / 留观

完整逐条记录见 `catalog/rejected.md` R.21（含完整规范 URL）、监控/参考/测试盲区见 `catalog/blindspots.md` IB.17。

- **训练域归口：** [cann/ops-math #6363](https://gitcode.com/cann/ops-math/issues/6363)（CdistBackward 梯度）、[cann/ops-nn #13288](https://gitcode.com/cann/ops-nn/issues/13288) / [!21042](https://gitcode.com/cann/ops-nn/merge_requests/21042)（ThresholdBackward）、[!21061](https://gitcode.com/cann/ops-nn/merge_requests/21061)（prelu_backward）、[!21045](https://gitcode.com/cann/ops-nn/merge_requests/21045) / [#13303](https://gitcode.com/cann/ops-nn/issues/13303)（InplaceApplyAddSign 优化器）、[!21065](https://gitcode.com/cann/ops-nn/merge_requests/21065)（InplaceApplyAdaMax）、[!21089](https://gitcode.com/cann/ops-nn/merge_requests/21089)/[!21092](https://gitcode.com/cann/ops-nn/merge_requests/21092)/[!21093](https://gitcode.com/cann/ops-nn/merge_requests/21093)/[!21033](https://gitcode.com/cann/ops-nn/merge_requests/21033)（grad 缺省属性/可选轴）、[Ascend/op-plugin !6645](https://gitcode.com/Ascend/op-plugin/merge_requests/6645)（GroupNorm grad_beta）归 training 域。
- **纯性能/配置语义/预期精度：** [vllm-ascend !27183](https://github.com/vllm-project/vllm-ascend/pull/27183)、[!27215](https://github.com/vllm-project/vllm-ascend/pull/27215)、[!27248](https://github.com/vllm-project/vllm-ascend/pull/27248)、[!27239](https://github.com/vllm-project/vllm-ascend/pull/27239)、[#27146](https://github.com/vllm-project/vllm-ascend/issues/27146)/[!27147](https://github.com/vllm-project/vllm-ascend/pull/27147)、[#27148](https://github.com/vllm-project/vllm-ascend/issues/27148)/[!27149](https://github.com/vllm-project/vllm-ascend/pull/27149)；[vllm #75717](https://github.com/vllm-project/vllm/issues/75717)/[#75718](https://github.com/vllm-project/vllm/pull/75718)（MTP 接受率、输出不变）；[sglang #59632](https://github.com/sgl-project/sglang/issues/59632)/[#59638](https://github.com/sgl-project/sglang/pull/59638)；[triton-ascend #3977](https://github.com/triton-lang/triton-ascend/issues/3977)/[#3976](https://github.com/triton-lang/triton-ascend/pull/3976)。
- **fail-loud/启动失败/挂起：** [vllm-ascend #27139](https://github.com/vllm-project/vllm-ascend/issues/27139)/[!27140](https://github.com/vllm-project/vllm-ascend/pull/27140)、[#27152](https://github.com/vllm-project/vllm-ascend/issues/27152)/[!27153](https://github.com/vllm-project/vllm-ascend/pull/27153)、[#27154](https://github.com/vllm-project/vllm-ascend/issues/27154)/[!27155](https://github.com/vllm-project/vllm-ascend/pull/27155)、[!27238](https://github.com/vllm-project/vllm-ascend/pull/27238)、[!27225](https://github.com/vllm-project/vllm-ascend/pull/27225)、[!27197](https://github.com/vllm-project/vllm-ascend/pull/27197)、[!27206](https://github.com/vllm-project/vllm-ascend/pull/27206)/[!27207](https://github.com/vllm-project/vllm-ascend/pull/27207)、[!27116](https://github.com/vllm-project/vllm-ascend/pull/27116)/[!27117](https://github.com/vllm-project/vllm-ascend/pull/27117)、[!27175](https://github.com/vllm-project/vllm-ascend/pull/27175)、[#27144](https://github.com/vllm-project/vllm-ascend/issues/27144)/[!27145](https://github.com/vllm-project/vllm-ascend/pull/27145)、[!27223](https://github.com/vllm-project/vllm-ascend/pull/27223)；[cann/ops-math #6373](https://gitcode.com/cann/ops-math/issues/6373)；[cann/ops-nn #13286](https://gitcode.com/cann/ops-nn/issues/13286)；[cann/runtime #2119](https://gitcode.com/cann/runtime/issues/2119)；[sglang #59601](https://github.com/sgl-project/sglang/issues/59601)/[#59670](https://github.com/sgl-project/sglang/issues/59670)/[#59733](https://github.com/sgl-project/sglang/issues/59733)；[vllm #75739](https://github.com/vllm-project/vllm/issues/75739)/[#75740](https://github.com/vllm-project/vllm/issues/75740)/[#75741](https://github.com/vllm-project/vllm/issues/75741)、[#75732](https://github.com/vllm-project/vllm/issues/75732)/[#75733](https://github.com/vllm-project/vllm/pull/75733)、[#75860](https://github.com/vllm-project/vllm/issues/75860)、[#75864](https://github.com/vllm-project/vllm/issues/75864)。
- **GIGO/文档/构建测试资产：** [cann/ops-math #6372](https://gitcode.com/cann/ops-math/issues/6372)/[!9705](https://gitcode.com/cann/ops-math/merge_requests/9705)、[cann/ops-nn #13307](https://gitcode.com/cann/ops-nn/issues/13307)/[!21084](https://gitcode.com/cann/ops-nn/merge_requests/21084)、[#13298](https://gitcode.com/cann/ops-nn/issues/13298)/[!21064](https://gitcode.com/cann/ops-nn/merge_requests/21064)、[#13300](https://gitcode.com/cann/ops-nn/issues/13300)/[!21069](https://gitcode.com/cann/ops-nn/merge_requests/21069)、[cann/ops-transformer #10122](https://gitcode.com/cann/ops-transformer/issues/10122)/[!20206](https://gitcode.com/cann/ops-transformer/merge_requests/20206)、[cann/hccl #1207](https://gitcode.com/cann/hccl/issues/1207)、[cann/hcomm #1754](https://gitcode.com/cann/hcomm/issues/1754)/[!7942](https://gitcode.com/cann/hcomm/merge_requests/7942)、[Ascend/pytorch !52097](https://gitcode.com/Ascend/pytorch/merge_requests/52097)、[cann/ops-transformer !20223](https://gitcode.com/cann/ops-transformer/merge_requests/20223)、[cann/runtime #2118](https://gitcode.com/cann/runtime/issues/2118)/[#2120](https://gitcode.com/cann/runtime/issues/2120)/[#2127](https://gitcode.com/cann/runtime/issues/2127)、[cann/hcomm #1747](https://gitcode.com/cann/hcomm/issues/1747)/[!7931](https://gitcode.com/cann/hcomm/merge_requests/7931)、[#1755](https://gitcode.com/cann/hcomm/issues/1755)/[!7943](https://gitcode.com/cann/hcomm/merge_requests/7943)、[Ascend/pytorch #7035](https://gitcode.com/Ascend/pytorch/issues/7035)、[cann/ops-nn #13306](https://gitcode.com/cann/ops-nn/issues/13306) 及 docs/示例批量（详见 R.21.5）。
- **留观：** [Ascend/pytorch #7032](https://gitcode.com/Ascend/pytorch/issues/7032)（950 Flex Attention 双流并发偶发 NaN，根因未定位）、[sglang #59561](https://github.com/sgl-project/sglang/issues/59561)（Phi-3 aiter 输出不连贯，根因未定位）、[sglang #59546](https://github.com/sgl-project/sglang/issues/59546)/[#59552](https://github.com/sgl-project/sglang/pull/59552)（RMSNorm fp32_residual）、[sglang #59608](https://github.com/sgl-project/sglang/pull/59608)、[vllm-ascend #27126](https://github.com/vllm-project/vllm-ascend/issues/27126)/[!27127](https://github.com/vllm-project/vllm-ascend/pull/27127)、[vllm #75786](https://github.com/vllm-project/vllm/issues/75786)、[TRT-LLM #24329](https://github.com/NVIDIA/TensorRT-LLM/pull/24329)/[#24344](https://github.com/NVIDIA/TensorRT-LLM/pull/24344)/[#24345](https://github.com/NVIDIA/TensorRT-LLM/pull/24345)、[sglang #59511](https://github.com/sgl-project/sglang/issues/59511)/[#59512](https://github.com/sgl-project/sglang/pull/59512)、[#59652](https://github.com/sgl-project/sglang/issues/59652)、[#59637](https://github.com/sgl-project/sglang/pull/59637)、[tt-metal #70547](https://github.com/tenstorrent/tt-metal/issues/70547)/[#70555](https://github.com/tenstorrent/tt-metal/issues/70555)/[#70556](https://github.com/tenstorrent/tt-metal/issues/70556)/[#70558](https://github.com/tenstorrent/tt-metal/issues/70558)（CV）、[vllm #75889](https://github.com/vllm-project/vllm/pull/75889)。
- **盲区 IB.17：** [cann/ops-math #6368](https://gitcode.com/cann/ops-math/issues/6368)（silent_check_v2 NaN/Inf 阈值校验绕过）、[cann/ops-nn #13301](https://gitcode.com/cann/ops-nn/issues/13301)/[#13302](https://gitcode.com/cann/ops-nn/issues/13302)（golden Promote/FP32 边界口径）、[cann/ops-transformer !20223](https://gitcode.com/cann/ops-transformer/merge_requests/20223)（tiling bool/graphStatus 假绿）、[Ascend/pytorch #7035](https://gitcode.com/Ascend/pytorch/issues/7035)、[cann/runtime #2127](https://gitcode.com/cann/runtime/issues/2127)/[#2120](https://gitcode.com/cann/runtime/issues/2120)、[cann/hcomm #1747](https://gitcode.com/cann/hcomm/issues/1747)/[!7931](https://gitcode.com/cann/hcomm/merge_requests/7931)/[#1755](https://gitcode.com/cann/hcomm/issues/1755)/[!7943](https://gitcode.com/cann/hcomm/merge_requests/7943)。

## 6. GitHub 七仓与 arXiv（原范围）

已认证：`gh_api.py` 从 profile `.env` 读取 `GITHUB_TOKEN`（未回显密钥），core 余量 5000；Search 请求间隔 2.5 秒，全部 HTTP 200。全部查询带 `created:>=2026-12-12`（`date -u -d '7 days ago' +%F`），按 created 降序，每页 100、`--max-pages 2`；kwA=`(silent OR wrong OR incorrect OR corruption OR mismatch OR NaN)`，kwB=`(\"KV cache\" OR quantization OR kernel OR SDC OR \"bit flip\" OR precision)`：

| 仓库 | 全量窗口 total / 实取（页） | kwA total / 实取 | kwB total / 实取 |
|---|---|---|---|
| vllm-project/vllm | 2136 / 200（2 页，未完） | 597 / 200（2 页，未完） | 1250 / 200（2 页，未完） |
| sgl-project/sglang | 2350 / 200（2 页，未完） | 696 / 200（2 页，未完） | 1450 / 200（2 页，未完） |
| huggingface/transformers | 245 / 200（2 页，未完） | 67 / 67（完整） | 63 / 63（完整） |
| NVIDIA/TensorRT-LLM | 502 / 200（2 页，未完） | 343 / 200（2 页，未完） | 341 / 200（2 页，未完） |
| triton-lang/triton | 107 / 107（完整） | 26 / 26（完整） | 59 / 59（完整） |
| tenstorrent/tt-metal | 1087 / 200（2 页，未完） | 377 / 200（2 页，未完） | 619 / 200（2 页，未完） |
| flashinfer-ai/flashinfer | 339 / 200（2 页，未完） | 150 / 150（完整，2 页） | 274 / 200（2 页，未完） |

三组查询去重 623 条窗口内新建条目（cursor 后）；对标题/关键词高信号候选读取 search item body 机制并写入 `INF-2998`–`INF-3014`（17 条）及更新 `INF-2683`、`INF-2150`。未覆盖：除 transformers/triton 的以上查询完全分页及 flashinfer kwA 外，其余全量/kw 结果只取前 200 条（2 页），未逐条判定；未逐一拉取全部候选评论；tt-metal 新 issue/PR 中大量 LLK/perf infra 与 CV 算子（conv/pool 等）仅标题筛除；sglang/vllm 中大量 docs/perf/feature/CI 仅标题级筛除。
- arXiv：3 组查询均有效返回。`"silent data corruption" AND "LLM inference"` 返回 1 篇（*Revisiting Cauchy-Schwarz Norm Bounds for SDC Detection in LLM Inference*）；`"KV cache" AND "bit flip"` 返回 3 篇（*From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block*、*Bit-Flip Vulnerability of Shared KV-Cache Blocks in LLM Serving Systems*、*CacheTrap*）；`"numerical correctness" AND LLM` 返回 15 篇但主题多为评测/其他领域（含 *Chat-First Data Analytics* 等）。仅标题/摘要检索，未新增论文类条目。

## 7. 视图、校验与 Git

- 本轮新写入 33 条（`INF-2982`–`INF-3014`，pending_audit）；修改既有 4 条（`INF-2683/2150/0520/2302`，补证据/修复/回访 note）；更新 `catalog/id_registry.tsv`、`catalog/rejected.md`（R.21）、`catalog/blindspots.md`（IB.17）。
- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate`：`ok: true`，entries 3014，patterns 250，errors 0，n_warnings 94（既有模式层/字段提示）；`stats`：3014 条目，pending_audit 35（2 旧 + 33 新）。
- 未覆盖/局限：1,735 条 delta 中窗口内新建 493 条候选仅做标题/关键词筛选与约 40 条正文审阅，未逐条评估；GitHub 七仓多数查询只取前 200 条；arXiv 仅摘要级；部分留观项缺任务级影响实测；监测签名/可注入性均未实测；`INF-0520/2302` 来源已 closed/merged 但未核实发布。
- Git：提交与远程核验在报告写定后执行，结果见本轮最终扫描摘要。

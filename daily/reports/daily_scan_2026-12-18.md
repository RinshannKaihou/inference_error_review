# 2026-12-18 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`2026-12-17T22:00:22Z` – `2026-12-18T23:00:22Z`（cursor `2026-12-17T23:00:22Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261218T230022978291-xojdam1e`，`generated_at=2026-12-18T23:00:22Z`，`registry_hash=2f6422d0…`。22/22 来源 `complete=true`、`failures=[]`；候选总数 76,919，`inference_delta.jsonl` 3,332 条，其中窗口内新建 1,182 条（326 issue + 856 PR/MR），新建且关键词命中 822 条。各仓 `since` 大多为 `2026-12-17T23:30:22Z`，Ascend/torchair 为 `2026-12-16T22:00:22Z`（沿用其采集节奏）。
- Git 前置：`/workspace/inference_error_review`，分支 `main`、上游 `origin/main`，`git status --porcelain -uall` 为空；`git fetch origin` 成功，`HEAD = origin/main = de978199782dd4a17510be819b797020a3af72e4`。通过，未做 pull/reset/force。
- 规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；全部编目写入经 `tools/catalog_tool.py`。
- 回访返工单：`rag_auto_sync.py list-todos --scope inference` 返回 0 个 open todo。

## 2. NPU 来源覆盖（22 源，逐仓账本）

| 来源 | delta issue | delta PR/MR | 窗口内新建 issue | 新建 PR | 关键词新建 | 状态 |
|---|---:|---:|---:|---:|---:|---|
| gitcode Ascend/pytorch | 67 | 218 | 26 | 56 | 61 | complete |
| gitcode Ascend/op-plugin | 12 | 38 | 7 | 9 | 11 | complete |
| gitcode Ascend/torchair | 13 | 111 | 2 | 4 | 2 | complete |
| gitcode cann/ops-transformer | 74 | 304 | 38 | 91 | 58 | complete |
| gitcode cann/ops-nn | 201 | 530 | 101 | 242 | 253 | complete |
| gitcode cann/ops-math | 74 | 260 | 41 | 75 | 77 | complete |
| gitcode cann/ge | 27 | 127 | 9 | 28 | 24 | complete |
| gitcode cann/runtime | 26 | 77 | 11 | 24 | 25 | complete |
| gitcode cann/hccl | 31 | 87 | 14 | 24 | 12 | complete |
| gitcode cann/hcomm | 36 | 109 | 10 | 24 | 24 | complete |
| gitcode mindspore/mindspore | 25 | 57 | 25 | 44 | 29 | complete |
| gitcode mindspore/mindformers | 0 | 24 | 0 | 2 | 2 | complete |
| gitcode Ascend/msprobe | 10 | 12 | 4 | 7 | 7 | complete |
| gitcode Ascend/mssanitizer | 1 | 7 | 0 | 4 | 1 | complete |
| gitcode Ascend/MindSpeed | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindSpeed-LLM | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindSpeed-RL | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindIE-LLM | 0 | 0 | 0 | 0 | 0 | complete |
| gitcode Ascend/msmodelslim | 15 | 25 | 3 | 4 | 3 | complete |
| github vllm-project/vllm-ascend | 70 | 595 | 29 | 205 | 219 | complete |
| github sgl-project/sgl-kernel-npu | 2 | 13 | 0 | 3 | 2 | complete |
| github triton-lang/triton-ascend | 17 | 37 | 6 | 10 | 12 | complete |

候选评估范围：1,182 条窗口内新建候选经标题/关键词筛选，对高信号及拟收录候选深读约 70 条正文（含 issue/PR 描述）；其余未逐条读正文，仅按标题/关键词与摘要判定，属于未覆盖范围。无 API 失败缺口。

## 3. 本日新写入条目（40 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 |
|---|---|---|
| `INF-2942` | [Ascend/op-plugin #920](https://gitcode.com/Ascend/op-plugin/issues/920)（[!6636](https://gitcode.com/Ascend/op-plugin/merge_requests/6636)） | mul_.Scalar opapi 未做内部重叠校验，expanded 写目标静默写两次（1→4.0） |
| `INF-2943` | [cann/ops-math #6342](https://gitcode.com/cann/ops-math/issues/6342) | InplaceFillScalar 复数标量填实数/整型 selfRef，返回成功静默写 0.0 |
| `INF-2944` | [cann/ops-math #6349](https://gitcode.com/cann/ops-math/issues/6349) | BatchNormStats eps 次正规被置 0，inv_std 变 +inf；var→`INF-2786` |
| `INF-2945` | [cann/ops-math #6357](https://gitcode.com/cann/ops-math/issues/6357) | PowTensorScalar 次正规底数 1e-38 取 -1 溢出 +inf；var→`INF-2786` |
| `INF-2946` | [cann/ops-math #6331](https://gitcode.com/cann/ops-math/issues/6331)（[!9629](https://gitcode.com/cann/ops-math/merge_requests/9629)） | DiagFlat 1 字节 dtype 单元素向前越界写 1 字节 0x00 |
| `INF-2947` | [cann/ops-nn #13198](https://gitcode.com/cann/ops-nn/issues/13198) | IndexFillTensor 0 维 self 负索引 -1 返回成功但未填充 |
| `INF-2948` | [cann/ops-nn #13217](https://gitcode.com/cann/ops-nn/issues/13217) | InplaceIndexCopy uint8 非零 storage_offset 视图写坏未覆盖位置 |
| `INF-2949` | [cann/ops-nn #13231](https://gitcode.com/cann/ops-nn/issues/13231) | scatter_add 标量 updates 缺 V→MTE3 同步，随机错值/NaN |
| `INF-2950` | [cann/ops-transformer #10080](https://gitcode.com/cann/ops-transformer/issues/10080)（[!20057](https://gitcode.com/cann/ops-transformer/merge_requests/20057)） | mhc_pre_sinkhorn tiny 路由 K 切分改变舍入顺序，1e-6 差翻转贪心 token |
| `INF-2951` | [cann/ops-math #6326](https://gitcode.com/cann/ops-math/issues/6326) | PowTensorScalar 整型 self×fp16/bf16 指数按 half 域计算，100^3 溢出 inf |
| `INF-2952` | [cann/ops-nn #13222](https://gitcode.com/cann/ops-nn/issues/13222) | InplaceIndexFill 多维 index 只按第 0 维长度填充，丢其余下标 |
| `INF-2953` | [cann/ops-nn #13250](https://gitcode.com/cann/ops-nn/issues/13250) | ForeachPowScalarAndTensor arch35 特殊底数 -inf/-0.0/次正规输出错值；var→`INF-2786` |
| `INF-2954` | [cann/ops-transformer #10089](https://gitcode.com/cann/ops-transformer/issues/10089)（[!20147](https://gitcode.com/cann/ops-transformer/merge_requests/20147)） | ApplyRotaryPosEmb 5162A interleave 尾块 vregLatterIn 未初始化随机错 |
| `INF-2955` | [triton-ascend #3963](https://github.com/triton-lang/triton-ascend/issues/3963) | SIMD masked gather 对 valid&~current 取反掩码在 A3 选错页（32/512 错） |
| `INF-2956` | [vllm-ascend #26910](https://github.com/vllm-project/vllm-ascend/issues/26910)（[#26912](https://github.com/vllm-project/vllm-ascend/pull/26912)） | MooncakeConnectorV1 按原始滑窗裁剪漏掉 MTP 额外保留的边界 KV 页 |
| `INF-2957` | [vllm-ascend #26969](https://github.com/vllm-project/vllm-ascend/pull/26969) | A3 AllToAllV unpermute 把 FP32 routing weights 先舍入 BF16，近邻权重抵消 |
| `INF-2958` | [vllm-ascend #26918](https://github.com/vllm-project/vllm-ascend/pull/26918) | GLM-5.2/5.3 MTP EPLB 漏载冗余 draft 专家权重，draft 接受率低 14.4pp |
| `INF-2959` | [vllm-ascend #26927](https://github.com/vllm-project/vllm-ascend/pull/26927) | HY4 Flash Mooncake 交接后 FlashMLA history 用错页大小，输出乱码 |
| `INF-2960` | [Ascend/pytorch #52015](https://gitcode.com/Ascend/pytorch/merge_requests/52015) | fold_sink_view 重建节点丢 kwargs，alpha/negative_slope 退化致精度漂移 |
| `INF-2961` | [cann/ops-transformer #10093](https://gitcode.com/cann/ops-transformer/issues/10093) | npu_fusion_attention 训练接口静默忽略 sink（BNSD/BSND/TND 输出差 0）；var→`INF-0823` |
| `INF-2962` | [cann/ops-transformer #10110](https://gitcode.com/cann/ops-transformer/issues/10110) | KvRmsNormRopeCache 非量化 PA cos/sin 广播未处理 S=1，读缓冲外数据出非有限值 |
| `INF-2963` | [triton-ascend #3962](https://github.com/triton-lang/triton-ascend/issues/3962) | libdevice div_rd/rcp_rd/sqrt_rd 向上错 1 ULP，sqrt_rn(7) 高 1 ULP；var→`INF-2847` |
| `INF-2964` | [vllm-ascend #26940](https://github.com/vllm-project/vllm-ascend/issues/26940)（[#27067](https://github.com/vllm-project/vllm-ascend/pull/27067)） | FlashComm1/SP padding 的 query 尾行 attention 输出未初始化 NaN |
| `INF-2965` | [vllm-ascend #26941](https://github.com/vllm-project/vllm-ascend/issues/26941)（[#26947](https://github.com/vllm-project/vllm-ascend/pull/26947)） | MC2 token_combine x_active_mask=0 行未清零，残留 1.7e38/NaN |
| `INF-2966` | [cann/ops-nn #13193](https://gitcode.com/cann/ops-nn/issues/13193)（[!20761](https://gitcode.com/cann/ops-nn/merge_requests/20761)） | TopKTopPSampleV2 A5 缺 MTE3→V 同步，采样落 padding 槽并写坏 logits_top_kp_select |
| `INF-2967` | [flashinfer #11043](https://github.com/flashinfer-ai/flashinfer/pull/11043) | b12x MXFP8 A16 GEMM SM120 个别 CTA 取错 UE8M0 scale，静默错值/garbage tokens |
| `INF-2968` | [flashinfer #11031](https://github.com/flashinfer-ai/flashinfer/pull/11031) | 单遍 LayerNorm E[x²]-E[x]² 抵消负方差，rsqrt NaN 污染整行；var→`INF-2441` |
| `INF-2969` | [sglang #59320](https://github.com/sgl-project/sglang/pull/59320)（[#59317](https://github.com/sgl-project/sglang/pull/59317)） | Gemma4 assistant 未加载 K/V 行污染在线 FP8 量化 Q scale，draft 接受率 0.4%→72.6% |
| `INF-2970` | [sglang #59321](https://github.com/sgl-project/sglang/pull/59321) | AITER MLA 缓存首个 FP8 KV scale，权重重载后仍用旧 scale 静默错值 |
| `INF-2971` | [sglang #59260](https://github.com/sgl-project/sglang/pull/59260) | DSA FP8 LiteTopK 线性项分裂抵消 + 无精确回退，静默 top-k 损坏/-1 空洞 |
| `INF-2972` | [vllm #75550](https://github.com/vllm-project/vllm/pull/75550) | MoE FP8 量化 H%128!=0 时 G 用 floor 致专家索引越界写、尾列漏算 |
| `INF-2973` | [vllm #75551](https://github.com/vllm-project/vllm/pull/75551)（[#75552](https://github.com/vllm-project/vllm/pull/75552)） | FP16 量化 clamp(1e-12) 下溢 0 致 scale inf/NaN 或反量化归零 |
| `INF-2974` | [vllm #75549](https://github.com/vllm-project/vllm/pull/75549) | silu_mul_token_quant FP16 |silu*up|≥65520 溢出 inf，整行量化变 0 |
| `INF-2975` | [vllm #75562](https://github.com/vllm-project/vllm/pull/75562) | rotary_embedding 忽略非可折叠 batch stride，转置视图 batch>0 读写错行 |
| `INF-2976` | [vllm #75633](https://github.com/vllm-project/vllm/pull/75633) | 动态 INT8 AZP 常量行 scale=0 除零，反量化重建为 0 而非原值 |
| `INF-2977` | [vllm #75645](https://github.com/vllm-project/vllm/pull/75645) | completion 批量 prompt 共用同一 KV transfer_id，NIXL P/D 配对串线 |
| `INF-2978` | [vllm #75681](https://github.com/vllm-project/vllm/pull/75681) | Muse Spark SM90 router K tile 选择改加法顺序，6381/8192 logits 不同致贪心翻转 |
| `INF-2979` | [TensorRT-LLM #24285](https://github.com/NVIDIA/TensorRT-LLM/pull/24285) | UE8M0 code 255 解码为 +Inf 而非 NaN（7 个 kernel 文件），code0 也错 |
| `INF-2980` | [TensorRT-LLM #24304](https://github.com/NVIDIA/TensorRT-LLM/pull/24304) | QK norm 在 original context length 下覆盖显式 YaRN scaling factor |
| `INF-2981` | [TensorRT-LLM #24316](https://github.com/NVIDIA/TensorRT-LLM/pull/24316) | Phi-3 滑窗 2047 未传给 PyTorch attention，后端 attend 全上下文；var→`INF-0800` |

关系回显核对：`INF-2944/2945/2953` → `INF-2786`（arch35 向量数学算子次正规输入被冲零）；`INF-2961` → `INF-0823`（vLLM Transformers 后端静默丢弃 attention sink）；`INF-2963` → `INF-2847`（triton-ascend A5 丢弃 div_rn/sqrt_rn 精度）；`INF-2968` → `INF-2441`（GroupNormSiluQuant rstd 整块 NaN）；`INF-2981` → `INF-0800`（SGLang CPU 后端忽略滑窗静默回退全局注意力）。标题均与预期一致。

## 4. 并入既有条目、补证据、回访与勘误

- **并入/补证据（11 个条目）：**
  - [cann/ops-math #6354](https://gitcode.com/cann/ops-math/issues/6354) → `INF-2310`（IsClose 大整数转 fp32 判等；新增 fp32 ±3.3e38 差值与阈值双溢出 inf 判等 4 例，34/38 失败）。
  - [cann/ops-nn #13253](https://gitcode.com/cann/ops-nn/issues/13253) → `INF-2923`（InplaceThreshold INT32 >2^24 同机制，原地改写透传值）。
  - [cann/ops-nn #13247](https://gitcode.com/cann/ops-nn/issues/13247) → `INF-2195`（FlatQuant/V2/V3 910B4 BF16 fp16 中间精度：小值行 quantScale=0、大值 +inf，下游 QuantMatmulV5 64 列全 NaN）。
  - [vllm-ascend #26885](https://github.com/vllm-project/vllm-ascend/pull/26885) / [#26886](https://github.com/vllm-project/vllm-ascend/pull/26886) → `INF-2831`（Kimi KDA 也改 FP32 record；BF16 把 decay 0.999 舍成 1.0）。
  - [cann/ops-nn !20813](https://gitcode.com/cann/ops-nn/merge_requests/20813) → `INF-2927`（group_norm/group_norm_silu arch35 Welford finalize 尾块边界 `<=`→`<`）。
  - [flashinfer #11020](https://github.com/flashinfer-ai/flashinfer/pull/11020) → `INF-2908`（三处注意力倒数守卫改 FLT_MIN 下界）。
  - [transformers #52249](https://github.com/huggingface/transformers/pull/52249) → `INF-2909`（WordPiece vocab 读取不再 strip 空白）；[#52261](https://github.com/huggingface/transformers/pull/52261) 方向相反（建议 strip），与 #52187 现象不符，未采信为证据。
  - [transformers #52255](https://github.com/huggingface/transformers/pull/52255) → `INF-2904`（T5Tokenizer vocab_file 读取恢复）。
  - [vllm-ascend #26952](https://github.com/vllm-project/vllm-ascend/issues/26952) / [#26953](https://github.com/vllm-project/vllm-ascend/pull/26953) → `INF-2851`（get 结果类型/长度校验）与 `INF-1393`（同步 hybrid 多组失败改为整请求失败）。
- **近 7 日条目源更新：** 168 条近 7 日条目中 18 个来源 URL 在有更新的 delta 里出现；状态变化已补回访 note：`INF-2804`（#13005 closed 2026-12-18T09:49Z）、`INF-2808`（!20059 merged 2026-12-18T02:40Z）、`INF-2886`（PR #26410 closed 2026-12-18T03:44Z，非 merged）、`INF-2855`（PR #1209 closed 2026-12-18T07:22Z，非 merged）、`INF-2927`（#13141 closed、!20738 merged）、`INF-2926`（#13106 closed 2026-12-18T01:42Z）；其余如 `INF-2935`、`INF-2880`、`INF-2883`、`INF-2900`、`INF-2878`、`INF-2848`、`INF-2923`、`INF-2901`、`INF-2882`、`INF-2825`、`INF-2820` 来源仍 open，无新根因/发布证据。
- **旧来源轮巡（2026-12-18 复核，3 条更早条目）：** `INF-0009` [triton #11047](https://github.com/triton-lang/triton/issues/11047) closed（2026-07-28）；`INF-0405` [sglang #32182](https://github.com/sgl-project/sglang/issues/32182) closed（2026-07-29）；`INF-0889` [transformers #47496](https://github.com/huggingface/transformers/issues/47496) closed（2026-07-30）。均无新根因/修复/发布证据，维持。
- **勘误/边界变更：** `INF-2310` 扩充到 fp32 极值溢出判等；`INF-2195` 扩充到 BF16 输入与 V2/V3 接口；`INF-2831` 原“Kimi 保持 BF16 ABI”更新为 Kimi 也改 FP32 record。无旧条目根因被撤回。

## 5. 拒收 / 留观

完整逐条记录见 `catalog/rejected.md` R.20（含完整规范 URL），监控/参考/评测盲区见 `catalog/blindspots.md` IB.16。

- **训练域归口：** [Ascend/op-plugin #917](https://gitcode.com/Ascend/op-plugin/issues/917)（pse 反向梯度）、[cann/ops-nn #13187](https://gitcode.com/cann/ops-nn/issues/13187)、[#13196](https://gitcode.com/cann/ops-nn/issues/13196)、[#13242](https://gitcode.com/cann/ops-nn/issues/13242)、[#13248](https://gitcode.com/cann/ops-nn/issues/13248)、[#13263](https://gitcode.com/cann/ops-nn/issues/13263)、[#13264](https://gitcode.com/cann/ops-nn/issues/13264)、[#13272](https://gitcode.com/cann/ops-nn/issues/13272)、[#13276](https://gitcode.com/cann/ops-nn/issues/13276)、[#20832](https://gitcode.com/cann/ops-nn/issues/20832)、[cann/ops-transformer #10112](https://gitcode.com/cann/ops-transformer/issues/10112)、[Ascend/op-plugin !6641](https://gitcode.com/Ascend/op-plugin/merge_requests/6641) 均归 training 域。
- **纯性能/配置语义/预期精度：** [vllm-ascend #26735](https://github.com/vllm-project/vllm-ascend/issues/26735)（沿用 R.19.2）、[#27076](https://github.com/vllm-project/vllm-ascend/pull/27076)、[#27087](https://github.com/vllm-project/vllm-ascend/pull/27087)、[Ascend/msprobe #1312](https://gitcode.com/Ascend/msprobe/merge_requests/1312)、[Ascend/pytorch #52050](https://gitcode.com/Ascend/pytorch/merge_requests/52050)、[cann/hcomm #1746](https://gitcode.com/cann/hcomm/issues/1746)、[Ascend/pytorch #7009](https://gitcode.com/Ascend/pytorch/issues/7009)、[cann/ops-math #6350](https://gitcode.com/cann/ops-math/issues/6350)、[cann/ops-nn #13234](https://gitcode.com/cann/ops-nn/issues/13234)、[#13236](https://gitcode.com/cann/ops-nn/issues/13236)、[#13261](https://gitcode.com/cann/ops-nn/issues/13261)、[#13267](https://gitcode.com/cann/ops-nn/issues/13267)、[#13271](https://gitcode.com/cann/ops-nn/issues/13271)、[#13274](https://gitcode.com/cann/ops-nn/issues/13274)、[#13273](https://gitcode.com/cann/ops-nn/issues/13273)。
- **fail-loud/启动失败/挂起：** [cann/ops-math #6339](https://gitcode.com/cann/ops-math/issues/6339)、[#6341](https://gitcode.com/cann/ops-math/issues/6341)、[#6347](https://gitcode.com/cann/ops-math/issues/6347)、[#6332](https://gitcode.com/cann/ops-math/issues/6332)、[#6334](https://gitcode.com/cann/ops-math/issues/6334)、[#6335](https://gitcode.com/cann/ops-math/issues/6335)；[cann/ops-nn #13201](https://gitcode.com/cann/ops-nn/issues/13201)、[#13212](https://gitcode.com/cann/ops-nn/issues/13212)、[#13224](https://gitcode.com/cann/ops-nn/issues/13224)、[#13249](https://gitcode.com/cann/ops-nn/issues/13249)、[#13254](https://gitcode.com/cann/ops-nn/issues/13254)；[cann/ops-transformer #10092](https://gitcode.com/cann/ops-transformer/issues/10092)、[#10107](https://gitcode.com/cann/ops-transformer/issues/10107)、[#10111](https://gitcode.com/cann/ops-transformer/issues/10111)、[#10113](https://gitcode.com/cann/ops-transformer/issues/10113)、[#10103](https://gitcode.com/cann/ops-transformer/issues/10103)、[#10104](https://gitcode.com/cann/ops-transformer/issues/10104)；[vllm-ascend #26948](https://github.com/vllm-project/vllm-ascend/issues/26948)、[#26883](https://github.com/vllm-project/vllm-ascend/issues/26883)、[#26887](https://github.com/vllm-project/vllm-ascend/issues/26887)、[#26920](https://github.com/vllm-project/vllm-ascend/issues/26920)、[#26970](https://github.com/vllm-project/vllm-ascend/issues/26970)、[#27027](https://github.com/vllm-project/vllm-ascend/issues/27027)、[#26959](https://github.com/vllm-project/vllm-ascend/issues/26959)、[#27025](https://github.com/vllm-project/vllm-ascend/pull/27025)、[#26894](https://github.com/vllm-project/vllm-ascend/pull/26894)、[#26945](https://github.com/vllm-project/vllm-ascend/pull/26945)；[triton-ascend #3967](https://github.com/triton-lang/triton-ascend/issues/3967)、[#3972](https://github.com/triton-lang/triton-ascend/issues/3972)、[#3974](https://github.com/triton-lang/triton-ascend/issues/3974)；[Ascend/torchair #1147](https://gitcode.com/Ascend/torchair/issues/1147)、[cann/ge #1134](https://gitcode.com/cann/ge/issues/1134)；[cann/hccl #1194](https://gitcode.com/cann/hccl/issues/1194)、[Ascend/msmodelslim #823](https://gitcode.com/Ascend/msmodelslim/issues/823)。
- **GIGO/文档/构建测试资产：** [cann/ops-math #6325](https://gitcode.com/cann/ops-math/issues/6325)；[cann/ops-nn #13279](https://gitcode.com/cann/ops-nn/issues/13279)–[#13285](https://gitcode.com/cann/ops-nn/issues/13285)（NaN 参数校验）、[#13200](https://gitcode.com/cann/ops-nn/issues/13200)、[#13221](https://gitcode.com/cann/ops-nn/issues/13221)；docs 及脚本假绿项详见 R.20.5。
- **留观：** [cann/ops-math #6336](https://gitcode.com/cann/ops-math/issues/6336)/[#6337](https://gitcode.com/cann/ops-math/issues/6337)、[#6338](https://gitcode.com/cann/ops-math/issues/6338)、[#9667](https://gitcode.com/cann/ops-math/merge_requests/9667)；[cann/ops-nn #13206](https://gitcode.com/cann/ops-nn/issues/13206)、[#13192](https://gitcode.com/cann/ops-nn/issues/13192)、[#13232](https://gitcode.com/cann/ops-nn/issues/13232)、[!20833](https://gitcode.com/cann/ops-nn/merge_requests/20833)、[!20962](https://gitcode.com/cann/ops-nn/merge_requests/20962)、[!20995](https://gitcode.com/cann/ops-nn/merge_requests/20995)、[!20837](https://gitcode.com/cann/ops-nn/merge_requests/20837)、[!20801](https://gitcode.com/cann/ops-nn/merge_requests/20801)、[!20830](https://gitcode.com/cann/ops-nn/merge_requests/20830)、[!20810](https://gitcode.com/cann/ops-nn/merge_requests/20810)、[!20811](https://gitcode.com/cann/ops-nn/merge_requests/20811)；[cann/ops-transformer #10086](https://gitcode.com/cann/ops-transformer/issues/10086)、[#10100](https://gitcode.com/cann/ops-transformer/issues/10100)、[#10098](https://gitcode.com/cann/ops-transformer/issues/10098)；[cann/hccl #1205](https://gitcode.com/cann/hccl/issues/1205)、[vllm-ascend #26944](https://github.com/vllm-project/vllm-ascend/pull/26944)、[#27046](https://github.com/vllm-project/vllm-ascend/issues/27046)、[vllm #75667](https://github.com/vllm-project/vllm/pull/75667)、[#75597](https://github.com/vllm-project/vllm/pull/75597)、[#75678](https://github.com/vllm-project/vllm/pull/75678)、[sglang #59348](https://github.com/sgl-project/sglang/pull/59348)、[mindspore #29936](https://atomgit.com/mindspore/mindspore/issues/29936)。
- **盲区 IB.16：** [Ascend/msprobe #769](https://gitcode.com/Ascend/msprobe/issues/769)、[Ascend/mssanitizer !561](https://gitcode.com/Ascend/mssanitizer/merge_requests/561)、[cann/ops-nn #13236](https://gitcode.com/cann/ops-nn/issues/13236)、[vllm-ascend #27087](https://github.com/vllm-project/vllm-ascend/pull/27087)。

## 6. GitHub 七仓与 arXiv（原范围）

已认证：`gh_api.py` 从 profile `.env` 读取 `GITHUB_TOKEN`（未回显密钥），core 余量 5000；Search 请求间隔 2.2 秒，全部 HTTP 200。全部查询带 `created:>=2026-12-11`（`date -u -d '7 days ago' +%F`），按 created 降序，每页 100、`--max-pages 2`；kwA=`(silent OR wrong OR incorrect OR corruption OR mismatch OR NaN)`，kwB=`("KV cache" OR quantization OR kernel OR SDC OR "bit flip" OR precision)`：

| 仓库 | 全量窗口 total / 实取（页） | kwA total / 实取 | kwB total / 实取 |
|---|---|---|---|
| vllm-project/vllm | 1826 / 200（2 页，未完） | 471 / 200（2 页，未完） | 1077 / 200（2 页，未完） |
| sgl-project/sglang | 2120 / 200（2 页，未完） | 581 / 200（2 页，未完） | 1306 / 200（2 页，未完） |
| huggingface/transformers | 224 / 200（2 页，未完） | 55 / 55（完整） | 59 / 59（完整） |
| NVIDIA/TensorRT-LLM | 517 / 200（2 页，未完） | 356 / 200（2 页，未完） | 358 / 200（2 页，未完） |
| triton-lang/triton | 74 / 74（完整） | 14 / 14（完整） | 36 / 36（完整） |
| tenstorrent/tt-metal | 803 / 200（2 页，未完） | 306 / 200（2 页，未完） | 476 / 200（2 页，未完） |
| flashinfer-ai/flashinfer | 286 / 200（2 页，未完） | 137 / 137（完整） | 241 / 200（2 页，未完） |

三组查询去重 2,432 条，其中 cursor 后新建 767 条；对标题/关键词高信号候选读取 search item body 机制并写入 `INF-2967`–`INF-2981` 及留观项。未覆盖：除 transformers/triton 的以上查询完全分页及 flashinfer kwA 外，其余全量/kw 结果只取前 200 条（2 页），未逐条判定；未逐一拉取全部候选评论；tt-metal 新 PR 主要是 LLK/非 LLM 路径，未逐条深读。
- arXiv：3 组查询均有效返回。`"silent data corruption" AND "LLM inference"` 返回 1 篇（*Revisiting Cauchy-Schwarz Norm Bounds for SDC Detection in LLM Inference*）；`"KV cache" AND "bit flip"` 返回 3 篇（*Bit-Flip Vulnerability of Shared KV-Cache Blocks in LLM Serving Systems*、*From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block*、*CacheTrap*）；`"numerical correctness" AND LLM` 返回 15 篇但主题多为评测/其他领域（含 1 篇 Huawei Ascend MoE/多模态 serving 实地研究，2026-07-09），仅标题/摘要检索，未新增论文类条目。

## 7. 视图、校验与 Git

- 本轮新写入 40 条（`INF-2942`–`INF-2981`，pending_audit）；修改既有 18 条（`INF-0009/0405/0889/1393/2195/2310/2804/2808/2831/2851/2855/2886/2904/2908/2909/2923/2926/2927`，均有补证据或回访 note）；更新 `catalog/id_registry.tsv`、`catalog/rejected.md`（R.20）、`catalog/blindspots.md`（IB.16）。
- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate`：`ok: true`，entries 2981，patterns 246，errors 0，n_warnings 90（既有模式层/字段提示）；`stats`：2981 条目，pending_audit 44（4 旧 + 40 新）。
- 未覆盖/局限：1,182 条窗口内新建候选仅做标题/关键词筛选与高信号正文审阅，未逐条评估；GitHub 七仓多数查询只取前 200 条；arXiv 仅摘要级；部分留观项缺任务级影响实测；未见任务的监测签名/可注入性均未实测。
- Git：提交与远程核验在报告写定后执行，结果见本轮最终扫描摘要。

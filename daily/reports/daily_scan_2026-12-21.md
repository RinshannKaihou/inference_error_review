# 2026-12-21 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`2026-12-20T22:00:22Z` – `2026-12-21T23:00:22Z`（cursor `2026-12-20T23:00:22Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261221T230022874290-6ky27n25`，`generated_at=2026-12-21T23:00:22Z`，`registry_hash=2f6422d00a3d93e14cefe3f2ae3eb409684dc34184969178ccdff1f581d8d94d`。`candidate_count=78,123`，`inference_delta.jsonl` 1,150 条（PR 977 / issue 173），其中窗口内新建 311 条（PR 262 / issue 49）。**批次 `complete=false`**：19 个 GitCode/AtomGit 源全部在 issues 第 1 页返回 `HTTP 429 Too Many Requests`（`fetched=0`、`validated_pages=0`、`incomplete`），采集器退出 2，入口 `fault_scan_npu_entry.py` 因此报 `CalledProcessError`。本轮未宣称完整扫描或无新发现；GitCode 侧只评估了共享缓存中截至 `2026-12-21T00:30:22Z` 的既有快照（delta 中 179 条，来自 00:30 共享批次），缺口见第 2、7 节与 R.23.6。GitHub 三源本轮直采完整：`vllm-project/vllm-ascend` 881、`sgl-project/sgl-kernel-npu` 41、`triton-lang/triton-ascend` 48，均 `complete=true`（窗口 `2026-12-20T23:30:22Z`–`2026-12-21T23:00:22Z`）。`Ascend/torchair` 消费水位仍停在 `2026-12-19T23:00:22Z`，其 delta 101 条均为既有项更新。
- Git 前置：`/workspace/inference_error_review`，分支 `main`、上游 `origin/main`，`git status --porcelain -uall` 为空；`git fetch origin main` 成功，`HEAD = origin/main = b9b68bcee07a96e78aaf985ea4c536104f134bd0`。未做 pull/reset/force。
- 规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；编目仅经 `tools/catalog_tool.py` 读写。
- 回访返工单：`rag_auto_sync.py list-todos --scope inference` 开始时 35 个 open（16 `topology_inversion` + 19 `weak_retrievability`，覆盖 34 个既有条目）；核对原 issue/原条目后经 `catalog_tool.py update` 全部修正并 `done-todo` 核销，结束复核为 0 个 open（详见第 4 节）。

## 2. NPU 来源覆盖（22 源，逐仓账本）

| 来源 | delta 条数 | 窗口内新建 | 状态 |
|---|---:|---:|---|
| gitcode Ascend/pytorch | 3 | 0 | **incomplete（429）** |
| gitcode Ascend/op-plugin | 0 | 0 | **incomplete（429）** |
| gitcode Ascend/torchair | 101 | 0 | **incomplete（429）；水位 2026-12-19** |
| gitcode cann/ops-transformer | 6 | 0 | **incomplete（429）** |
| gitcode cann/ops-nn | 36 | 22 | **incomplete（429）；缓存快照 00:30** |
| gitcode cann/ops-math | 17 | 11 | **incomplete（429）；缓存快照 00:30** |
| gitcode cann/ge | 0 | 0 | **incomplete（429）** |
| gitcode cann/runtime | 3 | 2 | **incomplete（429）；缓存快照 00:30** |
| gitcode cann/hccl | 9 | 0 | **incomplete（429）；缓存快照 00:30** |
| gitcode cann/hcomm | 4 | 0 | **incomplete（429）；缓存快照 00:30** |
| gitcode mindspore/mindspore | 0 | 0 | **incomplete（429）** |
| gitcode mindspore/mindformers | 0 | 0 | **incomplete（429）** |
| gitcode Ascend/msprobe | 0 | 0 | **incomplete（429）** |
| gitcode Ascend/mssanitizer | 0 | 0 | **incomplete（429）** |
| gitcode Ascend/MindSpeed | 0 | 0 | **incomplete（429，训练域）** |
| gitcode Ascend/MindSpeed-LLM | 0 | 0 | **incomplete（429，训练域）** |
| gitcode Ascend/MindSpeed-RL | 0 | 0 | **incomplete（429，训练域）** |
| gitcode Ascend/MindIE-LLM | 0 | 0 | **incomplete（429）** |
| gitcode Ascend/msmodelslim | 0 | 0 | **incomplete（429）** |
| github vllm-project/vllm-ascend | 882 | 240 | **complete** |
| github sgl-project/sgl-kernel-npu | 41 | 19 | **complete** |
| github triton-lang/triton-ascend | 48 | 17 | **complete** |

候选评估范围：窗口内新建 311 条对标题/关键词高信号候选深读约 60 条正文（含 issue/PR 描述、关键评论与关联修复 PR）；GitCode 缓存 delta 中深读 ops-nn/ops-math/runtime 的新建源码审计条目与修复 PR；其余候选仅按标题/关键词与批次索引判定，未逐条读正文，属未覆盖范围。GitCode 19 源本轮 429，未重新核验其页数与总量。

## 3. 本日新写入条目（35 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 | 关系 |
|---|---|---|---|
| `INF-3056` | [vllm-ascend #27424](https://github.com/vllm-project/vllm-ascend/issues/27424)（[#27549](https://github.com/vllm-project/vllm-ascend/pull/27549)） | EPLB 融合 checkpoint 冗余专家物理槽未加载权重，首个 token 起乱码 | var→`INF-2958` |
| `INF-3057` | [vllm-ascend #27557](https://github.com/vllm-project/vllm-ascend/issues/27557)（[#27559](https://github.com/vllm-project/vllm-ascend/pull/27559)） | inplace_partial_rotary_mul 广播路径固定 repeat 步长，rotary_dim<64 损坏注意力头 |  |
| `INF-3058` | [vllm-ascend #27377](https://github.com/vllm-project/vllm-ascend/pull/27377)（[#27416](https://github.com/vllm-project/vllm-ascend/pull/27416)） | 空 MLA prefill chunk 未写 LSE，合并残值致 Kimi-K3 连续 `!` |  |
| `INF-3059` | [vllm-ascend #27502](https://github.com/vllm-project/vllm-ascend/pull/27502)（[#27339](https://github.com/vllm-project/vllm-ascend/pull/27339)、[#27493](https://github.com/vllm-project/vllm-ascend/pull/27493)） | layerwise offload 共享 KV 缓冲时本地 prefix 命中超出可恢复范围，静默错 token |  |
| `INF-3060` | [vllm-ascend #27387](https://github.com/vllm-project/vllm-ascend/pull/27387) | 投机 verify 多 query tile 压缩 causal mask 行错配，logits 漂移 |  |
| `INF-3061` | [sgl-kernel-npu #1262](https://github.com/sgl-project/sgl-kernel-npu/issues/1262) | 量化 add/rmsnorm_bias 固定列块 extract_slice 越界 UB 过读 |  |
| `INF-3062` | [sgl-kernel-npu #1268](https://github.com/sgl-project/sgl-kernel-npu/issues/1268) | alloc_extend 字节偏移误作 int64 下标，seq_lens/last_loc 越出 input_que 损坏 out_indices |  |
| `INF-3063` | [sgl-kernel-npu #1254](https://github.com/sgl-project/sgl-kernel-npu/pull/1254) | fused Lightning Indexer >128K TopK 驱逐保护 raw/tagged 阈值错配 |  |
| `INF-3064` | [triton-ascend #3983](https://github.com/triton-lang/triton-ascend/issues/3983) | al.parallel 在 num_stages=1/multibuffer=False 时重复第二切片 |  |
| `INF-3065` | [triton-ascend #3991](https://github.com/triton-lang/triton-ascend/issues/3991) | TritonToLinalg 丢弃 consume_token 非零 offset，读到缓冲区开头/其他 peer 数据 |  |
| `INF-3066` | [ops-nn #13347](https://gitcode.com/cann/ops-nn/issues/13347)（[!21141](https://gitcode.com/cann/ops-nn/merge_requests/21141)） | softplus FP32 ubDataNumber 被覆盖 + 空闲核越界 + 缺 PIPE_V 屏障 |  |
| `INF-3067` | [ops-nn #13356](https://gitcode.com/cann/ops-nn/issues/13356)（[!21150](https://gitcode.com/cann/ops-nn/merge_requests/21150)） | relu_v3 TQue 深度失配、缺 PIPE_V 屏障、1 核 block_dim 归零 |  |
| `INF-3068` | [ops-math #6387](https://gitcode.com/cann/ops-math/issues/6387)（[!9734](https://gitcode.com/cann/ops-math/merge_requests/9734)） | floor_div 用 DTYPE_X1 宏误分派 + 空张量 CopyIn(-1) 越界 + 缺屏障 |  |
| `INF-3069` | [ops-math #6388](https://gitcode.com/cann/ops-math/issues/6388)（[!9735](https://gitcode.com/cann/ops-math/merge_requests/9735)） | erf 末核判断恒真致 GM 越界、tileNum=0 回绕、尾核长度错 |  |
| `INF-3070` | [ops-math #6391](https://gitcode.com/cann/ops-math/issues/6391)（[!9738](https://gitcode.com/cann/ops-math/merge_requests/9738)） | asinh 空闲核 uint64 下溢 + 16 位长度截断 + 13 处缺 PIPE_V 屏障 |  |
| `INF-3071` | [vllm #76519](https://github.com/vllm-project/vllm/issues/76519) | sparse_nccl 更新按 checkpoint 序写 CuTe-DSL 交错 w13，99.9% 元素损坏 | cross→`TRN-1050` |
| `INF-3072` | [vllm #76568](https://github.com/vllm-project/vllm/issues/76568) | muse_glimmer 工具解析器把 type:string 参数解码为数字/布尔/null | var→`INF-2271` |
| `INF-3073` | [sgl-kernel-npu #1263](https://github.com/sgl-project/sgl-kernel-npu/issues/1263)（[#1264](https://github.com/sgl-project/sgl-kernel-npu/pull/1264)） | sgemmv_expand 多切片 blockDim 少算，尾部 LoRA slice 漏写 | var→`INF-2828` |
| `INF-3074` | [vllm #76454](https://github.com/vllm-project/vllm/issues/76454)（[#76461](https://github.com/vllm-project/vllm/pull/76461)） | TritonAttention 重绑 KV 后沿用旧 scale 缓存，新 KV scale 全零 |  |
| `INF-3075` | [vllm #76380](https://github.com/vllm-project/vllm/issues/76380)（[#76473](https://github.com/vllm-project/vllm/pull/76473)） | remap_topk_to_local 只钳负索引，越界 expert id 静默路由到 expert 0 |  |
| `INF-3076` | [vllm #76403](https://github.com/vllm-project/vllm/issues/76403) 等 | vLLM Triton 包装层未校验非连续/转置视图，多个算子静默错值 |  |
| `INF-3077` | [TRT-LLM #24389](https://github.com/NVIDIA/TensorRT-LLM/issues/24389)（[#24396](https://github.com/NVIDIA/TensorRT-LLM/pull/24396)） | Phi-3 VANILLA 路径丢 position_ids，unfused RoPE 未执行 |  |
| `INF-3078` | [TRT-LLM #24390](https://github.com/NVIDIA/TensorRT-LLM/issues/24390)（[#24397](https://github.com/NVIDIA/TensorRT-LLM/pull/24397)） | StarCoder2 MLP 忽略 hidden_act，使用精确 GELU 而非 tanh 近似 |  |
| `INF-3079` | [TRT-LLM #24442](https://github.com/NVIDIA/TensorRT-LLM/issues/24442)（[#24444](https://github.com/NVIDIA/TensorRT-LLM/pull/24444)） | RocketKV KT cache min/max 归约把零填充计入 partial page |  |
| `INF-3080` | [flashinfer #11172](https://github.com/flashinfer-ai/flashinfer/issues/11172) | FlashInfer attention 接受非 64 倍数 head_dim 并静默大错（96/160） |  |
| `INF-3081` | [flashinfer #11164](https://github.com/flashinfer-ai/flashinfer/pull/11164) | FlashInfer Cascade/MLA/FMHA/MoE 六处 GPU 同步缺失致错值或停顿 |  |
| `INF-3082` | [triton #13365](https://github.com/triton-lang/triton/issues/13365)（[#13367](https://github.com/triton-lang/triton/issues/13367)） | dot_scaled f8E5M2 scale 被误按 E8M0 位编码处理 |  |
| `INF-3083` | [triton #13368](https://github.com/triton-lang/triton/issues/13368) | dot_scaled num_ctas=2 的 B scale 按 split-K 而非 split-N 分布 |  |
| `INF-3084` | [sglang #60145](https://github.com/sgl-project/sglang/issues/60145)（[#60131](https://github.com/sgl-project/sglang/pull/60131)） | SAIL Kimi K3 加载器静默跳过 MXFP4 专家权重却报成功 |  |
| `INF-3085` | [sglang #60083](https://github.com/sgl-project/sglang/issues/60083) | PD staging fan-out 重试重复 RDMA 写已释放槽位，跨请求 KV 污染 |  |
| `INF-3086` | [sglang #60038](https://github.com/sgl-project/sglang/issues/60038) | 默认 flashinfer 后端非 2 次幂 head_dim（80/96）输出 NaN logits |  |
| `INF-3087` | [sglang #60059](https://github.com/sgl-project/sglang/issues/60059)（[#60079](https://github.com/sgl-project/sglang/pull/60079)） | ggml_dequantize int64 元素数收窄与 32 位块偏移回绕 |  |
| `INF-3088` | [sglang #60159](https://github.com/sgl-project/sglang/issues/60159)（[#60185](https://github.com/sgl-project/sglang/pull/60185)、[#60169](https://github.com/sgl-project/sglang/pull/60169)） | pooler 在 BF16 内归一化，embedding 非单位长度 |  |
| `INF-3089` | [transformers #52294](https://github.com/huggingface/transformers/pull/52294) | prompt lookup 首次接受草稿时 hidden states/attentions 与生成 token 错位 |  |
| `INF-3090` | [sglang #60041](https://github.com/sgl-project/sglang/issues/60041)（[#60067](https://github.com/sgl-project/sglang/pull/60067)） | renorm_triton top-p 边界多保留 token，top_k=-1 语义偏离 | var→`INF-1114` |

关系回显核对：`INF-3056` → `INF-2958`（GLM MTP EPLB 漏载冗余 draft 专家权重，同“EPLB 冗余专家槽位未加载”机制，触发差为融合 checkpoint 主模型）；`INF-3071` → `TRN-1050`（verl sparse_nccl 遇 CuTe-DSL 写坏 w13，同机制跨库）；`INF-3072` → `INF-2271`（vLLM 三工具解析器对非纯 string schema 参数做 JSON 解码，触发差为 muse_glimmer 对精确 string 也解码）；`INF-3073` → `INF-2828`（sgemmv_shrink 多切片 blockDim 少算漏写尾行，触发差为 expand 侧 B 投影）；`INF-3090` → `INF-1114`（vLLM CPU triton top-p 丢弃应保留 token，同 top-p 边界包含性 off-by-one，触发差为 SGLang renorm_triton 反向多留且叠加 top_k=-1）。目标标题均与预期一致。

## 4. 并入既有条目、补证据、返工与回访

- **返工单核销（35 → 0）：** 16 个 `topology_inversion` 按物理因果重排 `effect.objects`（如 `INF-0823` → 隐状态/输出内容，`INF-3028` → 模型权重/隐状态/输出内容，`INF-3027` → 模型权重/输出分布/输出内容，`INF-3051` → 数值结果/输出内容）；19 个 `weak_retrievability` 按原 issue 证据在 `effect.detail` 补入用户侧口语症状词（如 `INF-3051` 补“低精度 NVFP4 MoE 开确定性开关后多次输出仍不同”，`INF-3029` 补“多卡分段预填充命中缓存后输出悄悄错”，`INF-3047` 补“PD 分离加投机解码后结果悄悄错”）；均经 `catalog_tool.py update` 写入并 `rag_auto_sync.py done-todo` 核销，工具回显 `ok: true`。
- **补证据/并入既有（不占新号，5+1 条）：**
  - [vllm-ascend #27434](https://github.com/vllm-project/vllm-ascend/pull/27434) → `INF-2784`（融合 top-p 并列边界截断与三套采样后端同机制）。
  - [TRT-LLM #24445](https://github.com/NVIDIA/TensorRT-LLM/issues/24445) / [#24446](https://github.com/NVIDIA/TensorRT-LLM/pull/24446)、[#24447](https://github.com/NVIDIA/TensorRT-LLM/issues/24447) / [#24448](https://github.com/NVIDIA/TensorRT-LLM/pull/24448)、[#24449](https://github.com/NVIDIA/TensorRT-LLM/issues/24449) / [#24450](https://github.com/NVIDIA/TensorRT-LLM/pull/24450) → `INF-3051`（确定性开关在 GLM-5.2 8×B300、DeepSeek-V4.1、Rubin MegaMoE 路由/内核选择上仍被忽略）。
  - [vllm #76474](https://github.com/vllm-project/vllm/pull/76474) → `INF-3007`（UE8M0 端点码 0x00/0xFF 解码）。
  - [flashinfer #11173](https://github.com/flashinfer-ai/flashinfer/pull/11173) → `INF-2907`（SM90 CuTe-DSL per_token_group_quant 三类异常值缺陷）。
  - [TRT-LLM #24388](https://github.com/NVIDIA/TensorRT-LLM/issues/24388) / [#24413](https://github.com/NVIDIA/TensorRT-LLM/pull/24413) → `INF-0887`（Unfused YaRN 对 HF 权重用相邻通道配对而非 split-half）。
  - [sglang #60169](https://github.com/sgl-project/sglang/pull/60169) → `INF-3088`（同一 embedding 归一化修复的另一 PR）。
- **旧来源回访（3 条，2026-12-21 复核）：** `INF-0386` [vllm #57130](https://github.com/vllm-project/vllm/issues/57130) 仍 open（2026-09-16 创建，updated 2026-09-17，无新评论/修复证据，维持）；`INF-1016` [sglang #43149](https://github.com/sgl-project/sglang/issues/43149) 于 2026-12-09 被 `github-actions[bot]` 以 inactivity 自动关闭（2 条评论，新增为第三方 Badgr 回放，无根因/修复/发布证据；close≠修复，维持原判定并已写 note）；`INF-2741` [flashinfer #10476](https://github.com/flashinfer-ai/flashinfer/issues/10476) 仍 open（2026-12-07 创建/updated，无新评论，维持）。
- **来源勘误：** 除 `INF-1016` 来源自动关闭状态说明外，无根因更正或报告者撤回；`INF-3051` 的 deterministic flag 忽略问题在本轮新增多模型/多路由证据，未改原判定。

## 5. 拒收 / 留观 / 盲区

完整逐条记录见 `catalog/rejected.md` R.23（含全部规范 URL）与 `catalog/blindspots.md` IB.19。要点：

- **训练域归口（不在本库新建）：** [ops-nn #13348](https://gitcode.com/cann/ops-nn/issues/13348)、[#13349](https://gitcode.com/cann/ops-nn/issues/13349)、[#13350](https://gitcode.com/cann/ops-nn/issues/13350)、[#13351](https://gitcode.com/cann/ops-nn/issues/13351)、[#13355](https://gitcode.com/cann/ops-nn/issues/13355)、[#13357](https://gitcode.com/cann/ops-nn/issues/13357)、[ops-math #6389](https://gitcode.com/cann/ops-math/issues/6389) 及 tt-metal #70971–#70979 的 tt-train SDPA/softmax 反向低精度批归 training。
- **fail-loud/崩溃/挂起/资源泄漏：** vllm #76429、#76406–#76425 空张量 IMA 批、#76427、#76447、#76501；vllm-ascend #27432、#27550/#27551、#27342；sglang #60034、#60036、#60037、#60039、#60060、#60165、#60276/#60277；triton-ascend #3995 等。
- **留观（根因/影响未闭合或未深读）：** [vllm-ascend #27414](https://github.com/vllm-project/vllm-ascend/issues/27414)（static kernel 贪心重复/无 EOS，根因未定位）、[#27402](https://github.com/vllm-project/vllm-ascend/pull/27402)、[#27498](https://github.com/vllm-project/vllm-ascend/pull/27498)、[#27565](https://github.com/vllm-project/vllm-ascend/pull/27565)、[#27575](https://github.com/vllm-project/vllm-ascend/pull/27575)；[vllm #76501](https://github.com/vllm-project/vllm/issues/76501)、[#76556](https://github.com/vllm-project/vllm/pull/76556)、[#76428](https://github.com/vllm-project/vllm/issues/76428)、[#76337](https://github.com/vllm-project/vllm/issues/76337)；[sglang #60130](https://github.com/sgl-project/sglang/issues/60130)、[#60035](https://github.com/sgl-project/sglang/issues/60035)、[#60042](https://github.com/sgl-project/sglang/issues/60042)；[triton #13361](https://github.com/triton-lang/triton/issues/13361)–[#13363](https://github.com/triton-lang/triton/issues/13363)、[#13370](https://github.com/triton-lang/triton/issues/13370)；[tt-metal #70749](https://github.com/tenstorrent/tt-metal/issues/70749)、[#70817](https://github.com/tenstorrent/tt-metal/issues/70817)、[#70958](https://github.com/tenstorrent/tt-metal/issues/70958) 等，详见 R.23.5。
- **测试/构建盲区 IB.19：** [ops-nn #13354](https://gitcode.com/cann/ops-nn/issues/13354)（依赖版本比较 9.2==9.2.1 静默放行）、[runtime #2134](https://gitcode.com/cann/runtime/issues/2134)（stub 生成器 fail-open）、[tt-metal #70818](https://github.com/tenstorrent/tt-metal/issues/70818)（comp_pcc 次正规值假绿）、[sglang #60145](https://github.com/sgl-project/sglang/issues/60145)（test double 掩盖缺陷）、[vllm #76519](https://github.com/vllm-project/vllm/issues/76519)（拒绝保护只覆盖 use_load_plan 路径）。

## 6. GitHub 七仓与 arXiv（原范围）

已认证：`gh_api.py` 从 profile `.env` 读取 `GITHUB_TOKEN`（未回显密钥），core 余量 5000；Search 请求间隔 2.2 秒，全部 HTTP 200。全部查询带 `created:>=2026-12-14`（`date -u -d '7 days ago' +%F`），按 created 降序，每页 100、`--max-pages 2`；kwA=`(silent OR wrong OR incorrect OR corruption OR mismatch OR NaN)`，kwB=`("KV cache" OR quantization OR kernel OR SDC OR "bit flip" OR precision)`。每组实际发出 1–2 页并逐条核对 `HTTP 200` 与 `has_more`：

| 仓库 | 全量窗口 total / 实取（页） | kwA total / 实取 | kwB total / 实取 |
|---|---|---|---|
| vllm-project/vllm | 2467 / 200（2 页，未完） | 767 / 200（2 页，未完） | 1538 / 200（2 页，未完） |
| sgl-project/sglang | 2497 / 200（2 页，未完） | 760 / 200（2 页，未完） | 1563 / 200（2 页，未完） |
| huggingface/transformers | 242 / 200（2 页，未完） | 61 / 61（完整） | 61 / 61（完整） |
| NVIDIA/TensorRT-LLM | 568 / 200（2 页，未完） | 377 / 200（2 页，未完） | 393 / 200（2 页，未完） |
| triton-lang/triton | 115 / 115（完整） | 28 / 28（完整） | 57 / 57（完整） |
| tenstorrent/tt-metal | 1350 / 200（2 页，未完） | 448 / 200（2 页，未完） | 717 / 200（2 页，未完） |
| flashinfer-ai/flashinfer | 366 / 200（2 页，未完） | 165 / 165（完整） | 295 / 200（2 页，未完） |

三组查询去重后窗口内新建（created≥2026-12-20T23:00:22Z）986 条：vllm 329、sglang 287、tt-metal 220、TRT-LLM 80、flashinfer 33、transformers 19、triton 18。按标题/关键词筛选并对高信号候选深读约 35 条正文，写入 `INF-3071`–`INF-3090` 中 19 条 GitHub 七仓条目（余下 16 条来自 NPU 来源），并更新 `INF-2784/3051/3007/2907/0887`。未覆盖：vllm/sglang/TRT-LLM/tt-metal/flashinfer 多数查询只取前 200 条（2 页）且 `has_more=true`，未逐条判定；大量 docs/perf/CI/refactor/CV/diffusion 仅标题筛除；部分候选只按索引/标题判定。

- arXiv：3 组查询均有效返回。`"silent data corruption" AND "LLM inference"` 返回 1 篇（*Revisiting Cauchy-Schwarz Norm Bounds for SDC Detection in LLM Inference*）；`"KV cache" AND "bit flip"` 返回 3 篇（*From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block*、*Bit-Flip Vulnerability of Shared KV-Cache Blocks in LLM Serving Systems*、*CacheTrap*）；`"numerical correctness" AND LLM` 返回 8 篇但主题多为评测/其他领域。仅标题/摘要检索，未新增论文类条目。

## 7. 视图、校验与 Git

- 本轮新写入 35 条（`INF-3056`–`INF-3090`，均 `pending_audit`）；修改既有 39 条（34 条返工 + `INF-0887/1016/2784/2907/3007` 等证据/note 更新）；更新 `catalog/id_registry.tsv`、`catalog/rejected.md`（R.23）、`catalog/blindspots.md`（IB.19）。
- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate`：`ok: true`，entries 3090，patterns 257，errors 0，warnings 101（既有模式层/字段提示）；`stats`：3090 条目，pending_audit 38（3 旧 + 35 新）。
- 未覆盖/局限：NPU 19 个 GitCode 源本轮 429（`complete=false`），仅评估共享缓存截至 `2026-12-21T00:30:22Z` 的 179 条 delta；`Ascend/torchair` 水位 2026-12-19，101 条仅更新未见新窗口条目；GitHub 三源本轮完整，GitHub 七仓 Search 多数查询只取前 200 条；窗口内新建 311 条 NPU 候选仅深读约 60 条；arXiv 仅摘要级；部分留观项缺任务级影响实测；监测签名/可注入性均未实测；修复 PR 多 open，未核实发布。
- Git：提交与远程核验在报告写定后执行，结果见本轮最终扫描摘要。

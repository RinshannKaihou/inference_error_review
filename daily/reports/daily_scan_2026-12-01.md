# 推理故障每日扫描 — 2026-12-01（UTC）

## 1. 窗口与批次

- 扫描窗口：`2026-11-30T22:00:12Z` → `2026-12-01T23:00:12Z`（cursor `2026-11-30T23:00:12Z`；共享批次 `batch-20261201T230012793281-cdw_8v5m`）。
- 批次完整性：`complete: false`。采集器选择 22 个源、21 个 `complete: true`；唯一失败为 **`cann/ops-nn` 的 `pulls` 分页**：`pagination totals changed during traversal`，`page 3`、`validated_pages 2/20`、`total_count 1911`、`total_page 20`。该仓 PR 只有前 2 页被验证，后续 18 页未覆盖；issues 12/12 完整。其余 21 源 issues/pulls 的分页账本均 `incomplete: null`。
- 采集器因上述失败退出码 2，前置入口 `fault_scan_npu_entry.py` 随之退出 1；但批次与候选索引已落盘，本轮按“部分失败 + 已知缺口”继续评估，不宣称完整扫描。
- 推理 delta：**5,721 条**（2,564 issue + 3,157 PR，覆盖 19 个有推理候选的仓库）；其中 3,489 条带关键词命中。
- Git 前置检查：当前分支 `main`、`git status --porcelain -uall` 为空、`git fetch origin main` 成功、`HEAD = origin/main = 05e9240afe85b6cee9b7bd5a06c07043ab36e10b`，`git ls-remote origin refs/heads/main` 同 SHA。

## 2. NPU 新增来源（19 个推理路由源）

逐仓 delta（issue + PR）：

| 仓库 | 合计 | 仓库 | 合计 |
|---|---:|---|---:|
| cann/ops-nn | 1,351 | cann/ops-transformer | 867 |
| cann/runtime | 691 | vllm-project/vllm-ascend | 681 |
| cann/ops-math | 507 | cann/hcomm | 415 |
| Ascend/pytorch | 401 | cann/ge | 209 |
| cann/hccl | 127 | Ascend/torchair | 122 |
| triton-lang/triton-ascend | 119 | Ascend/op-plugin | 86 |
| mindspore/mindspore | 37 | Ascend/msmodelslim | 29 |
| sgl-project/sgl-kernel-npu | 25 | Ascend/mssanitizer | 24 |
| Ascend/msprobe | 19 | mindspore/mindformers | 10 |
| Ascend/MindIE-LLM | 1 |  |  |

- 分页账本：22 源中 21 源 issues/pulls 的 `validated_pages = total_page`（如 ops-nn issues 12/12、ops-transformer issues 4/4 + pulls 6/6、vllm-ascend issues 7/7）；**cann/ops-nn pulls 仅 2/20**，是唯一缺口。
- 评估路径：5,721 条 delta → 3,489 条有关键词 → 去除文档/支持矩阵/CI/性能噪音后 376 条强标题信号 → 深读正文约 25 条 → 新增 12 条 NPU 条目、6 条旧条目补证据（INF-1692、INF-2160 及 GitHub 4 条）、1 条来源更正记录，另将监控工具盲区与测试资产假绿写入 `catalog/blindspots.md`。PR 仍以标题级分类为主，未逐条读正文。

## 3. GitHub 常规 7 仓

- 认证：`gh_api.py` 从 profile `.env` 读取 `GITHUB_TOKEN`，Search 请求均 `authenticated: true`，2 秒间隔；结束时 search remaining 12–29。
- `cutoff=2026-11-24`（`date -u -d '7 days ago'`）。21/21 组查询 HTTP 200、`per_page=100`、`--max-pages 2`，全部 `pages_fetched=1`、`complete=true`、`has_more=false`。

| 仓库 | correctness | silent/wrong/corrupt | NaN/precision/accuracy | 合计（含重复） |
|---|---:|---:|---:|---:|
| vllm-project/vllm | 19 | 84 | 36 | 139 |
| sgl-project/sglang | 9 | 35 | 18 | 62 |
| huggingface/transformers | 2 | 17 | 6 | 25 |
| NVIDIA/TensorRT-LLM | 1 | 7 | 5 | 13 |
| triton-lang/triton | 0 | 11 | 3 | 14 |
| tenstorrent/tt-metal | 3 | 33 | 24 | 60 |
| flashinfer-ai/flashinfer | 3 | 18 | 8 | 29 |

- 去重后 **283 个 issue**；按标题/摘要筛出 77 条强信号，深读约 14 条正文；新增 4 条 GitHub 条目（vllm #69781、跨栈 stride 族、FlashInfer #10041、Triton #12956），并向 4 条既有条目补同机制证据（INF-0820、INF-0633、INF-0800、INF-0874）。其余高信号候选多为单行标题级分类，未逐条核验正文。

## 4. arXiv

| 查询 | HTTP | 有效 entry | 结论 |
|---|---:|---:|---|
| `"silent data corruption" AND "large language model"` | 403 | 0 | `export.arxiv.org` API 拒绝请求，未取得正文 |
| `"bit flip" AND inference` | 403 | 0 | 同上 |
| `"KV cache" AND corruption` | 403 | 0 | 同上 |

三次均使用 `curl -fsSL`（含 `-A`、`--noproxy '*'` 变体）仍返回 403 HTML。**arXiv 本轮未覆盖**，不能写“无新发现”；补查窗口留待下一轮。

## 5. 写入条目（16 条，pending_audit）

| 编号 | 来源 | 判定 | 机制要点 |
|---|---|---|---|
| INF-2662 | [ops-nn#10898](https://gitcode.com/cann/ops-nn/issues/10898) | 新 | Renorm 128 分块模板 sliceCount=128 时约一半列完全未缩放，最大偏差 0.859478，两段 rc=0 |
| INF-2663 | [vllm-ascend#23792](https://github.com/vllm-project/vllm-ascend/issues/23792) | 新（var INF-1811） | PIECEWISE 图重放不派发 Python-only 自定义算子，原地输出保持零初始化，输出确定性错误且 prefill 反快 2.9× |
| INF-2664 | [ops-nn#11001](https://gitcode.com/cann/ops-nn/issues/11001) | 新 | GroupedQuantMax 跨核合并 amax 偶发返回次大值（200 次中 47 次，16%–29%），y 正确、rc=0 |
| INF-2665 | [ops-nn#10823](https://gitcode.com/cann/ops-nn/issues/10823) | 新 | InplaceRenorm p=inf、多片、接近 fp32 上限时整片输出 0；单片正确 |
| INF-2666 | [ops-nn#10532](https://gitcode.com/cann/ops-nn/issues/10532) | 新 | Addmv int8/uint8 配 out=int32 被接受，整数乘加按 8 位回绕（2400→96） |
| INF-2667 | [ops-nn#9902](https://gitcode.com/cann/ops-nn/issues/9902) | 新（var INF-2652） | AddLayerNorm bias dtype 越表未校验，kernel 按 x dtype 重解释 bias 字节，512/512 元素错 |
| INF-2668 | [pytorch#6328](https://gitcode.com/Ascend/pytorch/issues/6328) / [!50127](https://gitcode.com/Ascend/pytorch/merge_requests/50127) | 新 | TE 把 aten.ldexp 下沉到 CANN triton 的 libdevice.ldexp，8192/8192 元素错、max_abs 483.7 |
| INF-2669 | [pytorch#6581](https://gitcode.com/Ascend/pytorch/issues/6581) | 新 | copy_ 对 view 目标换绑存储，基张量保持不变；视图回读正确、buf 回读仍旧值 |
| INF-2670 | [ops-transformer#9174](https://gitcode.com/cann/ops-transformer/issues/9174) | 新 | attn_epilogue MM2 尾块 Fixpipe 按整 tile 写 gm_out，T 非 base_m 倍数时约 90% 取值越界 |
| INF-2671 | [vllm#69781](https://github.com/vllm-project/vllm/issues/69781) | 新 | 多线程 safetensors 加载使 TP 各 rank 层序不同，逐层 all_reduce(MAX) 把不同层 amax 合并，weight_scale 错误 |
| INF-2672 | [op-plugin#780](https://gitcode.com/Ascend/op-plugin/issues/780) | 新（var INF-1503） | torch.ge 的 CPU 0 维标量分支误用 aclnnLessScalar，self>=other 丢等号 |
| INF-2673 | [pytorch#6579](https://gitcode.com/Ascend/pytorch/issues/6579) | 新 | TE 的 c10d *_out 未插入 wait_tensor，下游在 HCCL 完成前读输出，2 rank 实测 2.00390625 应为 12.0 |
| INF-2674 | [vllm#70375](https://github.com/vllm-project/vllm/issues/70375) / [#70377](https://github.com/vllm-project/vllm/issues/70377) / [#70382](https://github.com/vllm-project/vllm/issues/70382) / [#70758](https://github.com/vllm-project/vllm/issues/70758)、[sglang#53582](https://github.com/sgl-project/sglang/issues/53582) / [#53583](https://github.com/sgl-project/sglang/issues/53583)、[TensorRT-LLM#22992](https://github.com/NVIDIA/TensorRT-LLM/issues/22992)、[FlashInfer#10092](https://github.com/flashinfer-ai/flashinfer/issues/10092) / [#10176](https://github.com/flashinfer-ai/flashinfer/issues/10176) / [#10177](https://github.com/flashinfer-ai/flashinfer/issues/10177) | 新（多源同机制） | 多框架自定义 kernel 直接 data_ptr + 打包偏移，不检查 is_contiguous/stride，非连续切片错值并越界写；统一方向为 stride 索引或 TORCH_CHECK |
| INF-2675 | [FlashInfer#10041](https://github.com/flashinfer-ai/flashinfer/issues/10041) | 新 | SM107 mm_fp4 在 epilogue 前把 alpha 舍入到输出 dtype，fp16 下 alpha<2^-25 全 0、≥65520 全 inf |
| INF-2676 | [triton#12956](https://github.com/triton-lang/triton/issues/12956) | 新 | Triton flatten=True 用 signed i32 算 ub-lb，超 INT32_MAX 回绕，嵌套循环静默执行 0 次 |
| INF-2677 | [op-plugin#458](https://gitcode.com/Ascend/op-plugin/issues/458) | 新（var INF-2323） | GRU fp32 在 CANN 未发布 aclnnGRU 时静默回退 fp16-only DynamicGRUV2，精度极差/异步失败无输出 |

关系回显核对：INF-2663→INF-1811（图模式静默改用 built-in 算子）、INF-2667→INF-2652（AddLayerNorm 短 bias 越界读）、INF-2672→INF-1503（950 比较/max-min 混合输入 dtype 推导错）、INF-2677→INF-2323（310P3 fp32 GEMM/conv 静默按 fp16），标题均一致。

## 6. 补充证据、来源更正与回访

### 6.1 同机制补证据

- **INF-1692（动态 shape argmax 返回 tile 内局部下标）**：追加 [pytorch#6298](https://gitcode.com/Ascend/pytorch/issues/6298)（f32 512×4096：dim=0 索引错 4047/4096、dim=1 错 501/512，回代取值成功率极低）与 [!50215](https://gitcode.com/Ascend/pytorch/merge_requests/50215)（改为 `npu_max_with_index`/`npu_min_with_index`，绕过 `tl.reduce` 元组返回 lane 下标，并修 int64 哨兵降级 int32 的并列问题；open）。`mitigation.fix` 已更新，合入/发布未核实。
- **INF-2160（Addcmul 标量 value=NaN 判为 1）**：追加 [ops-nn#10901](https://gitcode.com/cann/ops-nn/issues/10901)（Addmm(950) FMM 路径 alpha 或 beta=NaN 时两段 rc=0、输出等于 `mat1@mat2+self`，NaN 被当 1.0；#7340 只修了 aclnnGemm 非 950 分支）。
- **INF-0820（SGLang mamba radix cache 缓存错误位置 SSM 状态）**：追加 [vllm#70066](https://github.com/vllm-project/vllm/issues/70066)（vLLM Mamba prefix caching 在 preemption 后把 block state 缓存在错误位置；closed，关闭说明/修复发布未核实）。
- **INF-0633（SGLang host 层缓存命中后 hybrid GDN 答非所问）**：追加 [vllm#70632](https://github.com/vllm-project/vllm/issues/70632)（OffloadingConnector `sync_load_budget_bytes>0` 时同步加载 CPU tier 前缀，Qwen3.5-0.8B 32 token 仅 1/1/0 与重算一致，async 与重整全对；open）。
- **INF-0800（SGLang CPU 后端忽略滑窗）**：追加 [sglang#54291](https://github.com/sgl-project/sglang/issues/54291)（flex_attention GPU 后端不读 `layer.sliding_window_size`，Gemma-3-4B 8/8 超差、最大 logprob 差 18.922 nats）；同时将该条 `effect.objects` 按物理因果改为 `隐状态→数值结果→输出内容`。
- **INF-0874（gfx1151 分页注意力静默忽略 ALiBi）**：追加 [vllm#70952](https://github.com/vllm-project/vllm/issues/70952)（TurboQuant/UltraQuant 存储 `alibi_slopes` 后不转发，BLOOM 12/12 提示超差、最大 13.0 nats）与 [sglang#54290](https://github.com/sgl-project/sglang/issues/54290)（BaichuanAttention 仅在 NPU 分支传 slopes，Baichuan2-13B 8/8 超差、最大 15.375 nats）。

### 6.2 来源更正与旧来源回访

- [ops-nn#9885](https://gitcode.com/cann/ops-nn/issues/9885)（INF-2652 来源）：**closed（2026-12-01T03:06Z）**；关闭说明、修复 MR !16776 与发布版本未核实，不据此判定已修复；INF-2652 `mitigation.fix` 已改为“closed，合入/发布未核实”。
- [triton-ascend#2530](https://github.com/triton-lang/triton-ascend/issues/2530)（INF-1441 来源）：仍 open，2026-12-01T01:02Z 有更新；无关闭或修复证据，原条目维持。
- [ops-math#3894](https://gitcode.com/cann/ops-math/issues/3894)（INF-2160 来源）：closed（2026-10-31），机制与标题仍支持原条目；修复发布未核实。
- [ops-transformer#8994](https://gitcode.com/cann/ops-transformer/issues/8994)：仍为撤单/closed（2026-11-30），INF-2645 退役记录维持。

### 6.3 返工单

`rag_auto_sync.py list-todos --scope inference` 本轮有 2 条，均核对原 issue 后处理并核销：

- INF-2658：`effect.objects` 由 `输出分布/数值结果/输出内容` 改为 `数值结果/输出分布/输出内容`（fp8 downcast 先改数值，再体现为 logprob 分布与生成 token）；`done-todo --id todo-00fc758efc`。
- INF-2654：`effect.objects` 由 `隐状态/模型权重/输出内容` 改为 `模型权重/隐状态/输出内容`（校准错误先固化进量化权重，再影响激活与输出）；`done-todo --id todo-3d720769a1`。
- 复核后 `list-todos` 返回 `count: 0`。

## 7. 拒绝 / 留观候选

### 7.1 纯训练域（本库不新建 `INF-*`）

- [ops-nn#10029](https://gitcode.com/cann/ops-nn/issues/10029)（ConvTbcBackward 空 Tensor 分支 gradBias 常量）、[#11047](https://gitcode.com/cann/ops-nn/issues/11047)（cross_entropy_loss_grad 全 ignored 时 NaN）、[#10992](https://gitcode.com/cann/ops-nn/issues/10992)（SoftplusBackward beta×self∈(88.7,threshold] 输出 NaN）、[#10877](https://gitcode.com/cann/ops-nn/issues/10877)（SwigluGroup 反向 weight 梯度多乘一次）、[#10455](https://gitcode.com/cann/ops-nn/issues/10455)（EluGradV2 超 2^32 元素当空张量）。
- [pytorch#6313](https://gitcode.com/Ascend/pytorch/issues/6313)（kl_div `log_target=True` 前向静默 0.0，蒸馏/RLHF 训练 loss）、[#6354](https://gitcode.com/Ascend/pytorch/issues/6354)（F.pad replicate 反向梯度错且不确定）、[#6327](https://gitcode.com/Ascend/pytorch/issues/6327)（关闭 jit_compile 后 GroupNorm 反向全零）、[#6594](https://gitcode.com/Ascend/pytorch/issues/6594)（NpuFusedAdamW 优化器）。
- [ops-transformer#7810](https://gitcode.com/cann/ops-transformer/issues/7810)（SparseFlashAttentionGradV2 dKeyOut 丢 dV）、[#9141](https://gitcode.com/cann/ops-transformer/issues/9141)（MhcSinkhornBackward）、[#9091](https://gitcode.com/cann/ops-transformer/issues/9091)（block_sparse_attention_grad）。归训练库/训练域。

### 7.2 纯报错/崩溃（fail-loud，不占静默故障编号）

- [op-plugin#592](https://gitcode.com/Ascend/op-plugin/issues/592)：index_select 越界索引触发设备 assert 507035 并毒化上下文。
- [ops-nn#11013](https://gitcode.com/cann/ops-nn/issues/11013)（gather_v2 OPTIONAL 属性空指针）、[#11041](https://gitcode.com/cann/ops-nn/issues/11041)（group_norm_silu null deref）、[#10998](https://gitcode.com/cann/ops-nn/issues/10998)（Index aivec340）、[#11016](https://gitcode.com/cann/ops-nn/issues/11016)（ForeachLog10 tiling 栈越界）。
- [vllm#70718](https://github.com/vllm-project/vllm/issues/70718)（SM120 sparse MLA illegal-address/memcheck）、[#70762](https://github.com/vllm-project/vllm/issues/70762)（flash_attn_varlen block_table 宽度未校验，非法地址崩溃）、[flashinfer#10018](https://github.com/flashinfer-ai/flashinfer/issues/10018)（零 head SIGFPE）。
- [hccl#1084](https://gitcode.com/cann/hccl/issues/1084)：dynamic_cast 失败缺错误分支静默返回 HCCL_SUCCESS——**沿用 2026-11-30 留观判定**，无运行复现/维护者确认。

### 7.3 契约外非法输入（GIGO）

- [op-plugin#777](https://gitcode.com/Ascend/op-plugin/issues/777)：addbmm batch1/batch2 batch 数不一致，CPU 直接 RuntimeError，NPU 静默错值；属调用方违反 PyTorch 契约。
- [ops-nn#10933](https://gitcode.com/cann/ops-nn/issues/10933)（TfScatterAdd 越界索引 FP32 静默跳过）、[#11011](https://gitcode.com/cann/ops-nn/issues/11011)（AddRmsNormCast 非法 rstd shape 越界写）、[#10900](https://gitcode.com/cann/ops-nn/issues/10900)（MatmulWeightNz 3 维 out 放行）。
- [ops-transformer#8744](https://gitcode.com/cann/ops-transformer/issues/8744)（Skv=0 未拦截）、[#8388](https://gitcode.com/cann/ops-transformer/issues/8388)（BSASelectBlockMask 输出 shape 偏小）。
- [vllm#70098](https://github.com/vllm-project/vllm/issues/70098)（Rust 前端无 reasoning config 时接受 thinking_token_budget）。

### 7.4 纯性能/配置语义（输出无损或更精确）

- [ops-nn#8809](https://gitcode.com/cann/ops-nn/issues/8809)：LayerNormWithImplMode 的 implMode 在 V4 分流形态静默失效，但 mode2 输出与 mode0 位级一致，属配置/性能语义不生效；已写入 `catalog/rejected.md`。
- [triton#12966](https://github.com/triton-lang/triton/issues/12966)：AMD `eviction_policy` 被忽略，输出无损。
- [torchair#1066](https://gitcode.com/Ascend/torchair/issues/1066)：bf16-mixed 图不命中 FX 融合 pass，未融合路径数值仍正确，仅性能受影响。

### 7.5 文档/测试资产缺陷

- [ops-transformer#9191](https://gitcode.com/cann/ops-transformer/issues/9191)：RoPE interleave 公式只错在文档，golden 与 kernel 的通道顺序正确。
- [ops-transformer#18039](https://gitcode.com/cann/ops-transformer/merge_requests/18039)：masked_causal_conv1d 样例按 8 位读取半精度输出；[#6060](https://gitcode.com/cann/ops-transformer/issues/6060) 精度汇总把无效 CSV 记为通过。
- [ops-nn#9358](https://gitcode.com/cann/ops-nn/issues/9358)、[#10720](https://gitcode.com/cann/ops-nn/issues/10720)、[#10722](https://gitcode.com/cann/ops-nn/issues/10722)、[#10761](https://gitcode.com/cann/ops-nn/issues/10761)、[#10719](https://gitcode.com/cann/ops-nn/issues/10719)：UT/比较脚本不比较、忽略长度或超阈值失败。
- 以上均已汇总到 `catalog/blindspots.md` IB.3。

### 7.6 留观（未定位根因、证据不足或未逐条深读）

- NPU 算子/工具：[ops-nn#10896](https://gitcode.com/cann/ops-nn/issues/10896)（Renorm p=96 eps 域过度缩放 33%）、[#10932](https://gitcode.com/cann/ops-nn/issues/10932)（UniqueDim valueOut 容量不足越界写 24B）、[#10765](https://gitcode.com/cann/ops-nn/issues/10765)（EmbeddingRenorm 极大 norm 清零整行）、[#10978](https://gitcode.com/cann/ops-nn/issues/10978)（TQBMM HIFP8/MX dtype 校验）、[#10911](https://gitcode.com/cann/ops-nn/issues/10911)（RmsNormQuantV2 缓存元素/字节混用）。
- NPU attention/KV：[ops-transformer#8805](https://gitcode.com/cann/ops-transformer/issues/8805)（ScatterPaKvCache Rope 压缩路径合法窗口越界，sanitizer 检出、未观察错值）、[#8754](https://gitcode.com/cann/ops-transformer/issues/8754)（DenseLightningIndexerSoftmaxLseV2 lse_out 双 AIV 写）、[#9128](https://gitcode.com/cann/ops-transformer/issues/9128)（FlashAttentionScore PREFIX 越界/UB 复用）、[#8362](https://gitcode.com/cann/ops-transformer/issues/8362)（SparseFlashAttention 尾块掩码 WAW/WAR）、[#18025](https://gitcode.com/cann/ops-transformer/merge_requests/18025)（PA key/key_rope 物理页间距，PR 正文无复现）、[#17998](https://gitcode.com/cann/ops-transformer/merge_requests/17998)（BSA select block mask kernel 修复）。
- vllm-ascend：[#23985](https://github.com/vllm-project/vllm-ascend/issues/23985)（Mooncake Store 同 KV key 不同 TP rank 读回不一致，部分 rank 全零；根因未定位）、[#23916](https://github.com/vllm-project/vllm-ascend/issues/23916)（MultiConnector 给未选中 connector 传空 blocks，KV 复用风险；closed、代码审计）、[#24008](https://github.com/vllm-project/vllm-ascend/issues/24008)（量化 PWAL 重建 Parameter，ACLGraph 复用风险）。
- vLLM：[#70417](https://github.com/vllm-project/vllm/issues/70417)（MTP draft-input shift kernel warp 竞态）、[#70628](https://github.com/vllm-project/vllm/issues/70628)（NemotronH LoRA 静默不生效，closed）、[#70648](https://github.com/vllm-project/vllm/issues/70648)（NVFP4 MoE input_global_scale=0 全 NaN）、[#70740](https://github.com/vllm-project/vllm/issues/70740)（PP + torch.compile 改变 greedy token）、[#70761](https://github.com/vllm-project/vllm/issues/70761)（KV 写算子不校验 slot_mapping 上界）、[#71026](https://github.com/vllm-project/vllm/issues/71026)（Qwen3.8 hybrid GDN 在 sm120 输出恒定乱码）。
- SGLang：[#53085](https://github.com/sgl-project/sglang/issues/53085)（GLM5Next NVFP4 shared 输出损坏）、[#54017](https://github.com/sgl-project/sglang/issues/54017)（Gemma-3 多模态双向图像注意力被 Triton chunked prefill 破坏）、[#53618](https://github.com/sgl-project/sglang/issues/53618)（TRT-LLM dense LoRA shrink columns NaN）、[#54085](https://github.com/sgl-project/sglang/issues/54085)（HiSparse + DSV4 错值/非法访存）、[#54114](https://github.com/sgl-project/sglang/issues/54114)（图像绑定到错误 tool call）。
- 其他栈：[transformers#51561](https://github.com/huggingface/transformers/issues/51561)（Flash Attention 忽略 mask overlay）、[TensorRT-LLM#22996](https://github.com/TensorRT-LLM/issues/22996)（mergeAttnWithSoftmax 软统计竞态）、[triton#12971](https://github.com/triton-lang/triton/issues/12971)（MMAv5 LoopPeeling i32 下溢执行 9 次）、[triton#12969](https://github.com/triton-lang/triton/issues/12969)（float64→bf16 rtz 误编译）、[flashinfer#10037](https://github.com/flashinfer-ai/flashinfer/issues/10037)（chain_speculative_sampling 计数器损坏）、[flashinfer#10184](https://github.com/flashinfer-ai/flashinfer/issues/10184)（NVFP4 MoE 未传 stream 致 FP4 码错）。
- tt-metal 一组：[#67021](https://github.com/tenstorrent/tt-metal/issues/67021)（uint8 二值算子全 255）、[#67023](https://github.com/tenstorrent/tt-metal/issues/67023)（单行 shard 的 split/slice/pad/transpose/gather 错值）、[#67031](https://github.com/tenstorrent/tt-metal/issues/67031)（where 广播损坏 1024 元素）、[#67038](https://github.com/tenstorrent/tt-metal/issues/67038)（ROW_MAJOR NdShardSpec transpose/permute 错值）、[#67203](https://github.com/tenstorrent/tt-metal/issues/67203)（group_norm gamma/beta 通道数错）、[#67266](https://github.com/tenstorrent/tt-metal/issues/67266)（fast tilize 低 16 位垃圾）、[#67316](https://github.com/tenstorrent/tt-metal/issues/67316)（broadcast BF16 丢 NaN/-0）、[#67719](https://github.com/tenstorrent/tt-metal/issues/67719)（permute 把 NaN 变 inf、-0 变 0）。

## 8. 未覆盖范围与口径

- **cann/ops-nn pulls 只验证 2/20 页**：后续 18 页未拉取，可能漏掉该仓近期 PR；其 issues 12/12 完整。不能宣称 NPU 全量覆盖。
- 5,721 条 delta 中仅约 25 条深读正文；376 条强标题信号里其余只做标题/摘要级分类；3,157 条 PR 绝大多数只做标题级分类。未判定候选仍在共享批次中，保留补查范围。
- GitHub 7 仓 283 个去重 issue 中仅约 14 条深读、4 条入库、4 条补证据；其余 70 余条强信号只做标题级分类。多条 strided/offset 缺陷已合并为 INF-2674 一个机制条目，未逐条单独占号。
- arXiv 3 个查询全部 403，未取得正文；本轮 arXiv 覆盖为零，不是“无新发现”。
- 未对混淆矩阵做断言：本轮所有新条目均为 `documented`，未做本地复现或源码级因果闭合验证；`verified` 未升级。

## 9. 校验与统计

- `tools/catalog_tool.py build`：ok，生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `tools/catalog_tool.py validate`：`ok: true`，entries 2,677，patterns 215，errors 0，warnings 59（既有），pending_audit 16。
- 编目总数：2,677（active 2,586、merged 15、retired 60、pending_audit 16）。

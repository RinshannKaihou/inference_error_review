# 2026-12-20 推理故障每日扫描

## 1. 窗口、批次与前置

- 扫描窗口：`2026-12-19T22:00:22Z` – `2026-12-20T23:00:22Z`（cursor `2026-12-19T23:00:22Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261220T230022920045-jgmh8u9o`，`generated_at=2026-12-20T23:00:22Z`，`registry_hash=2f6422d0…`。`candidate_count=77,798`，`inference_delta.jsonl` 1,579 条（issue 715 / PR 864），其中窗口内新建 363 条（142 issue + 221 PR/MR），新建且关键词命中 263 条。**批次 `complete=false`**：`Ascend/torchair` pulls 第 2 页因 `pagination totals changed during traversal` 未取全（`fetched=101`，`total_count=101`，`total_page=2`，`incomplete`），采集器退出 2，前置入口 `fault_scan_npu_entry.py` 因此报 `CalledProcessError`；其余 21/22 来源 `complete=true`，无其它 failures。该失败不等于无候选，`torchair` 101 条候选按已取页评估，缺口在本文第 7 节与 R.22.7 记录。
- Git 前置：`/workspace/inference_error_review`，分支 `main`、上游 `origin/main`，`git status --porcelain -uall` 为空；`git fetch origin main` 成功，`HEAD = origin/main = e30f8f53ce0a1d95f1e2ee57c664fa9d761aedac`。未做 pull/reset/force。
- 规范：已读 `daily_scan.prompt.md`、`NPU_SCAN.md`、`catalog/SCHEMA.md`、`catalog/vocab.yaml`；编目仅经 `tools/catalog_tool.py` 读写。
- 回访返工单：`rag_auto_sync.py list-todos --scope inference` 返回 0 个 open todo。

## 2. NPU 来源覆盖（22 源，逐仓账本）

| 来源 | delta issue | delta PR/MR | 窗口内新建 issue | 新建 PR | 关键词新建 | 状态 |
|---|---:|---:|---:|---:|---:|---|
| gitcode Ascend/pytorch | 3 | 43 | 1 | 6 | 6 | complete |
| gitcode Ascend/op-plugin | 0 | 4 | 0 | 0 | 0 | complete |
| gitcode Ascend/torchair | 1 | 103 | 1 | 3 | 2 | **incomplete（pulls page 2）** |
| gitcode cann/ops-transformer | 11 | 73 | 7 | 19 | 14 | complete |
| gitcode cann/ops-nn | 48 | 204 | 39 | 47 | 57 | complete |
| gitcode cann/ops-math | 17 | 92 | 13 | 18 | 17 | complete |
| gitcode cann/ge | 18 | 1 | 1 | 0 | 0 | complete |
| gitcode cann/runtime | 7 | 11 | 6 | 6 | 10 | complete |
| gitcode cann/hccl | 182 | 51 | 6 | 7 | 5 | complete |
| gitcode cann/hcomm | 349 | 41 | 7 | 8 | 10 | complete |
| gitcode mindspore/mindspore | 42 | 52 | 38 | 37 | 57 | complete |
| gitcode mindspore/mindformers | 2 | 3 | 0 | 0 | 0 | complete |
| gitcode Ascend/msprobe | 1 | 0 | 0 | 0 | 0 | complete |
| gitcode Ascend/mssanitizer | 0 | 0 | 0 | 0 | 0 | complete |
| gitcode Ascend/MindSpeed | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindSpeed-LLM | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindSpeed-RL | 0 | 0 | 0 | 0 | 0 | complete（训练域） |
| gitcode Ascend/MindIE-LLM | 0 | 0 | 0 | 0 | 0 | complete |
| gitcode Ascend/msmodelslim | 0 | 2 | 0 | 1 | 1 | complete |
| github vllm-project/vllm-ascend | 34 | 163 | 23 | 64 | 79 | complete |
| github sgl-project/sgl-kernel-npu | 0 | 10 | 0 | 5 | 5 | complete |
| github triton-lang/triton-ascend | 0 | 11 | 0 | 0 | 0 | complete |

候选评估范围：363 条窗口内新建候选经标题/关键词筛选，对高信号及拟收录候选深读约 90 条正文（含 issue/PR 描述、关键评论与关联修复 PR），另对 `inference_delta` 中命中既有条目的来源做状态核对；其余候选仅按标题/关键词与批次索引判定，未逐条读正文，属未覆盖范围。`Ascend/torchair` pulls 第 2 页未取全，该仓 101 条候选未完整评估；其余 21 源完整采集。

## 3. 本日新写入条目（41 条，均 pending_audit）

| 编号 | 来源 | 机制摘要 | 关系 |
|---|---|---|---|
| `INF-3015` | [cann/ops-math #6384](https://gitcode.com/cann/ops-math/issues/6384)（[!9731](https://gitcode.com/cann/ops-math/merge_requests/9731)） | log_add_exp 缺同步屏障与空闲核防护 |  |
| `INF-3016` | [vllm-ascend #27274](https://github.com/vllm-project/vllm-ascend/issues/27274)（[#27277](https://github.com/vllm-project/vllm-ascend/pull/27277)） | batch-invariant addmm beta=0 传播 NaN |  |
| `INF-3017` | [vllm #76011](https://github.com/vllm-project/vllm/issues/76011) | rms_norm_per_block_quant 除零返回错 scales |  |
| `INF-3018` | [vllm #76030](https://github.com/vllm-project/vllm/pull/76030) | 未融合 sigmoid grouped top-k 重归一化 NaN |  |
| `INF-3019` | [sglang #59932](https://github.com/sgl-project/sglang/pull/59932) | KVFP4 量化把 FP16/BF16 小块冲成零 |  |
| `INF-3020` | [sglang #59968](https://github.com/sgl-project/sglang/pull/59968) | Qwen3-VL rerank 小概率标签下溢成 0/1 |  |
| `INF-3021` | [transformers #52285](https://github.com/huggingface/transformers/pull/52285) | Min-P 采样在 softmax 下溢后屏蔽有限候选 |  |
| `INF-3022` | [flashinfer #11130](https://github.com/flashinfer-ai/flashinfer/pull/11130) | Hopper FA3 ragged V 尾行跨请求 NaN 污染 | var→`INF-1323` |
| `INF-3023` | [sglang #59771](https://github.com/sgl-project/sglang/pull/59771) | MiniMax M3 工具参数大整数被舍入 |  |
| `INF-3024` | [cann/ops-transformer #10127](https://gitcode.com/cann/ops-transformer/issues/10127)（[!20227](https://gitcode.com/cann/ops-transformer/merge_requests/20227)） | AlltoAllMatmul 非连续输出静默错写 | var→`INF-2521` |
| `INF-3025` | [vllm-ascend #27272](https://github.com/vllm-project/vllm-ascend/issues/27272)（[#27276](https://github.com/vllm-project/vllm-ascend/pull/27276)） | batch-invariant matmul 丢弃广播批次 |  |
| `INF-3026` | [mindspore #29963](https://atomgit.com/mindspore/mindspore/issues/29963) | PyNative 异步 NonZero 视图长度未回填 |  |
| `INF-3027` | [vllm #75902](https://github.com/vllm-project/vllm/pull/75902) | Kimi K3 DCP 特化解码重载后沿用旧 W_UV |  |
| `INF-3028` | [vllm #76004](https://github.com/vllm-project/vllm/pull/76004) | Qwen3 MoE 忽略 o_proj attention_bias |  |
| `INF-3029` | [sglang #59890](https://github.com/sgl-project/sglang/pull/59890) | Triton DCP 前缀扩展只读部分 KV 头 |  |
| `INF-3030` | [triton #13346](https://github.com/triton-lang/triton/pull/13346) | Triton copied MMA 操作数共享内存竞争 |  |
| `INF-3031` | [TRT-LLM #24366](https://github.com/NVIDIA/TensorRT-LLM/issues/24366)（[#24375](https://github.com/NVIDIA/TensorRT-LLM/pull/24375)） | rocket sparse attention 掩码 q_values 未清零 |  |
| `INF-3032` | [tt-metal #70704](https://github.com/tenstorrent/tt-metal/pull/70704) | ttnn.index_fill 末列分片行步长错 |  |
| `INF-3033` | [tt-metal #70597](https://github.com/tenstorrent/tt-metal/pull/70597) | to_layout 高度分片跨矩阵 padding 行错位 |  |
| `INF-3034` | [tt-metal #70650](https://github.com/tenstorrent/tt-metal/pull/70650) | 极小 top-p 舍入为零后首 token 越出核 | var→`INF-2593` |
| `INF-3035` | [sglang #59945](https://github.com/sgl-project/sglang/pull/59945) | DeepSeek-V3 流式 tool call 丢前导文本 | var→`INF-1035` |
| `INF-3036` | [sglang #59833](https://github.com/sgl-project/sglang/pull/59833) | top_k=1 采样 logprob 忽略 temperature | var→`INF-1050` |
| `INF-3037` | [sglang #59931](https://github.com/sgl-project/sglang/pull/59931) | FP4→FP8 转换未守 E8M0 scale 下界 |  |
| `INF-3038` | [vllm-ascend #27270](https://github.com/vllm-project/vllm-ascend/issues/27270)（[#27271](https://github.com/vllm-project/vllm-ascend/pull/27271)） | Entropy Verify 下溢接受零概率草稿 | var→`INF-1833` |
| `INF-3039` | [vllm-ascend #27304](https://github.com/vllm-project/vllm-ascend/issues/27304)（[#27305](https://github.com/vllm-project/vllm-ascend/pull/27305)） | MoE LoRA DP>1 错配 AllGather 槽位 | var→`INF-1433` |
| `INF-3040` | [vllm-ascend #27282](https://github.com/vllm-project/vllm-ascend/issues/27282)（[#27283](https://github.com/vllm-project/vllm-ascend/pull/27283)） | 共享专家 W4A8 误走 A8_INT_FUSED |  |
| `INF-3041` | [vllm-ascend #27268](https://github.com/vllm-project/vllm-ascend/issues/27268)（[#27269](https://github.com/vllm-project/vllm-ascend/pull/27269)） | MRv2 EPLB 冗余专家 AllGather 错路由 | var→`INF-0354` |
| `INF-3042` | [vllm-ascend #27280](https://github.com/vllm-project/vllm-ascend/issues/27280)（[#27281](https://github.com/vllm-project/vllm-ascend/pull/27281)） | swap_blocks_impl 块索引上界差一越界 | var→`INF-2742` |
| `INF-3043` | [vllm #76056](https://github.com/vllm-project/vllm/issues/76056)（[#76064](https://github.com/vllm-project/vllm/pull/76064)） | 非门控 MoE 3D LoRA 丢弃一半 up 更新 |  |
| `INF-3044` | [sglang #59826](https://github.com/sgl-project/sglang/pull/59826) | SM120 NVFP4 KV 滑窗层读取垃圾 |  |
| `INF-3045` | [sglang #59911](https://github.com/sgl-project/sglang/issues/59911)（[#59912](https://github.com/sgl-project/sglang/pull/59912)） | 零宽 stop_regex 命中隐藏 token 删可见输出 |  |
| `INF-3046` | [sglang #59946](https://github.com/sgl-project/sglang/pull/59946) | 混合步转 extend 读取陈旧 Engram 历史 |  |
| `INF-3047` | [sglang #59919](https://github.com/sgl-project/sglang/pull/59919) | PD 分离 aux 行按错误 stride 写覆盖 |  |
| `INF-3048` | [triton #13347](https://github.com/triton-lang/triton/issues/13347)（[#13349](https://github.com/triton-lang/triton/pull/13349)） | triton_kernels compaction 非连续输入越界错值 |  |
| `INF-3049` | [transformers #52275](https://github.com/huggingface/transformers/pull/52275) | QuantizedCache batch 重排不更新量化状态 |  |
| `INF-3050` | [TRT-LLM #24363](https://github.com/NVIDIA/TensorRT-LLM/pull/24363) | FMHA v2 自定义掩码漏掉对角前 KV tile |  |
| `INF-3051` | [TRT-LLM #24354](https://github.com/NVIDIA/TensorRT-LLM/issues/24354)（[#24355](https://github.com/NVIDIA/TensorRT-LLM/pull/24355)） | FORCE_DETERMINISTIC 对 GLM-5.2 NVFP4 静默失效 | var→`INF-0329` |
| `INF-3052` | [sglang #59923](https://github.com/sgl-project/sglang/pull/59923) | PP 投机长度张量过早释放致行损坏 |  |
| `INF-3053` | [vllm #76028](https://github.com/vllm-project/vllm/pull/76028) | NVFP4 padded block scales 未裁剪致反量化错 |  |
| `INF-3054` | [vllm #75979](https://github.com/vllm-project/vllm/pull/75979) | FlashInfer CUTLASS MoE 重复乘路由权重 |  |
| `INF-3055` | [vllm #75945](https://github.com/vllm-project/vllm/issues/75945)（[#75959](https://github.com/vllm-project/vllm/pull/75959)） | RDNA3 W4A16 线性层把行 padding 当激活 |  |

关系回显核对：`INF-3022` → `INF-1323`（FA3 varlen 分页 KV 路径上批内序列互相干扰（Hopper））；`INF-3024` → `INF-2521`（自动生成 aclnn 出参 stride 静默半写）；`INF-3034` → `INF-2593`（FlashInfer top_k/top_p 零阈值静默返回 token 0）；`INF-3035` → `INF-1035`（SGLang MiMo 流式 tool call 解析静默丢文本）；`INF-3036` → `INF-1050`（vLLM V1 Sampler 混批致其他请求 logprob 变 -inf）；`INF-3038` → `INF-1833`（v2 拒绝采样硬编码 u=0 致随机采样恒接受草稿）；`INF-3039` → `INF-1433`（vLLM DP>1 MoE-LoRA 以本机 LoRA 态算全部 token）；`INF-3041` → `INF-0354`（SGLang EPLB 逐 rank 逻辑→物理映射不一致致精度静默下降）；`INF-3042` → `INF-2742`（vLLM KV 写/搬运算子缺 slot 上界致静默越界）；`INF-3051` → `INF-0329`（SGLang 确定性 flag 对量化+hybrid+drafter 静默失效）。标题均与预期一致。

## 4. 并入既有条目、补证据、回访与勘误

- **补证据与修复（3 条）：**
  - [vllm PR #76045](https://github.com/vllm-project/vllm/pull/76045) → `INF-2752`（TRITON_ATTN 滑窗误乘 null block V scale）：PR 补 `SLIDING_WINDOW` 下 `MASK_V_IN_LOAD` 路径掩码并同时清零 per-token-head V scale（int8/fp8/int4），对应原 issue #71781；已补 evidence、note 与 `mitigation.fix`。
  - [vllm PR #76029](https://github.com/vllm-project/vllm/pull/76029) → `INF-3007`（SGLang UE8M0 端点码 0/255 解码错）：vLLM 同机制 PR 用 FP32 位型给出 2^-127 与 quiet NaN，256 码与 PyTorch 对齐；已补 evidence/note。
  - [vllm PR #75938](https://github.com/vllm-project/vllm/pull/75938) → `INF-3001`（FP8 LoRA 1D 激活 scale 被全批复用）：修复 #75872，1D 多元素 `a_scale` 取 `stride(0)`，2D 路径不变，新增 1D/2D 精确对比测试；已补 evidence、note 与 `mitigation.fix`。
- **近 7 日条目源更新：** 昨日新增 `INF-2982`–`INF-3014` 中仅 `INF-2984`（cann/ops-nn !21056）与 `INF-2985`（!21072）在 delta 中更新，状态仍 `open`（updated 2026-12-20T18:44Z），无新根因/发布证据；其余来源未出现在本轮 delta，状态无新变化。
- **旧来源轮巡（2026-12-20 复核，3 条更早条目）：** `INF-2742` [vllm #70761](https://github.com/vllm-project/vllm/issues/70761) open（2026-11-30 创建，updated 2026-11-30，无新修复/发布证据，维持）；`INF-2752` [vllm #71781](https://github.com/vllm-project/vllm/issues/71781) open（updated 2026-12-09；本轮见 PR #76045，已补证据，未核实发布）；`INF-1323` [Dao-AILab/flash-attention #1570](https://github.com/Dao-AILab/flash-attention/issues/1570) closed（2025-04-02，旧关闭无新修复/发布证据，维持）。
- **勘误/转收录：** `INF-3015` 由 cann/ops-math #6384 源码审计与 PR !9731 收录；`INF-3016/3017/3018/3019/3020/3021` 等在首轮长度校验失败后经缩短字段重交成功（均为本轮同一批，不是补录旧条目）。`INF-3024` 与既有 `INF-2521` 区分：本条是 AlltoAllMatmul/量化族在 950/960 的输出连续性校验缺口，`INF-2521` 是自动生成 aclnn 出参 stride 半写，按 var 关联。`INF-3055` 为今日新增第 41 条（RDNA3 W4A16 非连续激活）。

## 5. 拒收 / 留观

完整逐条记录见 `catalog/rejected.md` R.22（含完整规范 URL）、监控/参考/测试盲区见 `catalog/blindspots.md` IB.18。

- **训练域归口：** [cann/ops-nn #13346](https://gitcode.com/cann/ops-nn/issues/13346) / [!21140](https://gitcode.com/cann/ops-nn/merge_requests/21140)、[#13345](https://gitcode.com/cann/ops-nn/issues/13345)、[#13336](https://gitcode.com/cann/ops-nn/issues/13336)、[#13338](https://gitcode.com/cann/ops-nn/issues/13338) / [!21130](https://gitcode.com/cann/ops-nn/merge_requests/21130)、[#13310](https://gitcode.com/cann/ops-nn/issues/13310) / [!21094](https://gitcode.com/cann/ops-nn/merge_requests/21094)、[cann/ops-transformer #10128](https://gitcode.com/cann/ops-transformer/issues/10128) / [!20229](https://gitcode.com/cann/ops-transformer/merge_requests/20229) / [!20230](https://gitcode.com/cann/ops-transformer/merge_requests/20230)、mindspore 反向/优化器/稀疏 Tensor 批、tt-metal GRPO/embedding 梯度/prod_bw 归 training 域。
- **纯性能/配置/基准：** vllm #75906/#76050/#76060/#75939/#75962、sglang #59838/#59842/#59947/#59832、vllm-ascend #27284/#27322/#27288/#27296/#27303/#27258/#27309/#27256/#27255/#27287/#27290/#27320/#27298/#27295/#27306、torchair #1148/!4342、ops-nn #13340/#13341、msmodelslim !1359 等，详见 R.22.3。
- **fail-loud/崩溃/挂起/GIGO：** ops-math #6385/#6375/#6376/#6377、ops-nn #13329/#13343/#13344/#13339/#13328/#13320、ops-transformer #10130/!20237/!20225、hccl !5021/!5023、hcomm #1757/#1762、runtime #2132/#2133/#2128、vllm-ascend #27285/#27310/#27319/#27321/#27299/#27301/#27267、sglang #59867/#59891/#59892/#59893/#59851/#59908/#59888/#59843/#59936/#59940、vllm #76009/#76010/#76024/#75969/#76023/#76061/#75984/#75911、TRT-LLM #24348-#24350/#24374/#24381/#24372/#24368/#24371/#24377、flashinfer #11141/#11126/#11128/#11134、triton #13348/#13351-#13353/#13357/#13358、transformers #52277/#52282/#52287/#52288、tt-metal #70685/#70700/#70701/#70668 等，详见 R.22.4/R.22.5。
- **留观：** cann/ops-math #6385、cann/ops-nn #13339、cann/ops-transformer !20225、vllm-ascend #27286/#27332、sglang #59779/#59933/#59937/#59939/#59940、vllm #75932/#75972/#75988/#75989/#75968、TRT-LLM #24359/#24361、flashinfer #11121/#11122、triton #13359、tt-metal #70599/#70690/#70686/#70688/#70698、Ascend/pytorch !52104/!52107 等，详见 R.22.6。
- **盲区 IB.18：** ops-nn #13310/#13308/#13309/#13332/#13315-#13325、ops-transformer #10128/!20229/!20230、hcomm #1757/!7945/#1762、runtime #2132/#2133/#2128、vllm-ascend #27284、vllm #75962、TRT-LLM #24359/#24361、flashinfer #11121/#11122、tt-metal #70682 等。

## 6. GitHub 七仓与 arXiv（原范围）

已认证：`gh_api.py` 从 profile `.env` 读取 `GITHUB_TOKEN`（未回显密钥），core 余量 5000；Search 请求间隔 2.2 秒，全部 HTTP 200。全部查询带 `created:>=2026-12-13`（`date -u -d '7 days ago' +%F`），按 created 降序，每页 100、`--max-pages 2`；kwA=`(silent OR wrong OR incorrect OR corruption OR mismatch OR NaN)`，kwB=`(\"KV cache\" OR quantization OR kernel OR SDC OR \"bit flip\" OR precision)`：

| 仓库 | 全量窗口 total / 实取（页） | kwA total / 实取 | kwB total / 实取 |
|---|---|---|---|
| vllm-project/vllm | 2127 / 200（2 页，未完） | 604 / 200（2 页，未完） | 1267 / 200（2 页，未完） |
| sgl-project/sglang | 2389 / 200（2 页，未完） | 724 / 200（2 页，未完） | 1479 / 200（2 页，未完） |
| huggingface/transformers | 246 / 200（2 页，未完） | 68 / 68（完整） | 62 / 62（完整） |
| NVIDIA/TensorRT-LLM | 522 / 200（2 页，未完） | 346 / 200（2 页，未完） | 351 / 200（2 页，未完） |
| triton-lang/triton | 110 / 110（完整） | 28 / 28（完整） | 60 / 60（完整） |
| tenstorrent/tt-metal | 1144 / 200（2 页，未完） | 399 / 200（2 页，未完） | 606 / 200（2 页，未完） |
| flashinfer-ai/flashinfer | 357 / 200（2 页，未完） | 159 / 159（完整） | 289 / 200（2 页，未完） |

三组查询去重后窗口内新建（created≥2026-12-19T23:00:22Z）602 条：sglang 202、vllm 167、tt-metal 135、TRT-LLM 36、flashinfer 31、transformers 17、triton 14。对标题/关键词高信号候选读取 search item body 机制并写入 `INF-3017`–`INF-3023`、`INF-3027`、`INF-3028`、`INF-3030`、`INF-3031`、`INF-3033`、`INF-3035`、`INF-3036`、`INF-3043`–`INF-3055` 等 31 条及更新 `INF-2752`、`INF-3007`、`INF-3001`；NPU 候选另写入 `INF-3015/3016/3024/3025/3026/3038`–`INF-3042` 等 10 条。未覆盖：除 transformers/triton 的以上查询完全分页及 flashinfer kwA 外，其余全量/kw 结果只取前 200 条（2 页），未逐条判定；未逐一拉取全部候选评论；tt-metal 新 issue/PR 中大量 LLK/perf infra 与 CV/diffusion 算子仅标题筛除；sglang/vllm 中大量 docs/perf/feature/CI 仅标题级筛除；NPU `Ascend/torchair` pulls 第 2 页未取全（见第 2 节）。
- arXiv：3 组查询均有效返回。`\"silent data corruption\" AND \"LLM inference\"` 返回 1 篇（*Revisiting Cauchy-Schwarz Norm Bounds for SDC Detection in LLM Inference*）；`\"KV cache\" AND \"bit flip\"` 返回 3 篇（*From Token Changes to Task Failures: Bit Flips in a Shared KV-Cache Block*、*Bit-Flip Vulnerability of Shared KV-Cache Blocks in LLM Serving Systems*、*CacheTrap*）；`\"numerical correctness\" AND LLM` 返回 5 篇但主题多为评测/其他领域。仅标题/摘要检索，未新增论文类条目。

## 7. 视图、校验与 Git

- 本轮新写入 41 条（`INF-3015`–`INF-3055`，pending_audit）；修改既有 3 条（`INF-2752/3007/3001`，补证据/修复/回访 note）；更新 `catalog/id_registry.tsv`、`catalog/rejected.md`（R.22）、`catalog/blindspots.md`（IB.18）。
- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate`：`ok: true`，entries 3055，patterns 251，errors 0，n_warnings 95（既有模式层/字段提示）；`stats`：3055 条目，pending_audit 43（2 旧 + 41 新）。
- 未覆盖/局限：NPU 批次 `Ascend/torchair` pulls 第 2 页分页失败（`fetched=101`，`total_count=101`，`total_page=2`，incomplete），该仓 101 条候选未完整评估；363 条 NPU 窗口内新建候选仅标题/关键词筛选与约 90 条正文审阅，未逐条评估；GitHub 七仓多数查询只取前 200 条；arXiv 仅摘要级；部分留观项缺任务级影响实测；监测签名/可注入性均未实测；`INF-2752/3007/3001` 修复 PR 均 open，未核实发布。
- Git：提交与远程核验在报告写定后执行，结果见本轮最终扫描摘要。

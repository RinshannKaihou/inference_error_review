# 推理故障每日扫描 2026-12-03

## 1. 窗口与结论

- 扫描窗口：`2026-12-02T22:00:12Z` – `2026-12-03T23:00:12Z`（NPU 增量 cursor `2026-12-02T23:00:12Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261203T230012852233-bpoijbnw`，`generated_at=2026-12-03T23:00:12Z`，22 个来源全部 `complete=true`，`failures=[]`，逐仓合计 fetched **4826** 条。
- 候选：`inference.jsonl` 59,647 条；`inference_delta.jsonl` **4762** 条，其中窗口内新建 **1448** 条（issue 339、PR 1109），旧条目更新 3314 条。
- GitHub 7 仓两组合并去重 **385** 个唯一 issue，其中窗口内新建 **59** 条；arXiv 4 组查询均返回有效 Atom，窗口内无新相关论文。
- 本轮新写入 **16 条** `pending_audit`：`INF-2692`–`INF-2707`；补充 2 条既有条目证据、回访 4 个旧来源、核销 2 条 RAG 返工单。
- 有效覆盖与未覆盖范围见第 3–5、9 节；不能把本轮表述为“22 仓逐条评估”或“GitHub 全量扫描”。

## 2. Git 前置

- 分支 `main`，`git status --porcelain -uall` 为空；`HEAD=c620e024c8e37a369da0757a7dc27d0e36634f19`，`git fetch origin main` 正常，`origin/main` 同 SHA。无存量脏文件、无暂存变更、无本地待推提交。未执行 pull/reset/push --force。

## 3. NPU 共享批次覆盖

22 个来源全部完成（`complete=true`），无失败来源。逐仓 fetched：

`cann/ops-nn` 993、`cann/ops-transformer` 781、`vllm-project/vllm-ascend` 643、`Ascend/pytorch` 595、`cann/ops-math` 506、`cann/hcomm` 262、`cann/hccl` 163、`cann/runtime` 141、`Ascend/torchair` 134、`cann/ge` 119、`triton-lang/triton-ascend` 114、`Ascend/op-plugin` 86、`mindspore/mindspore` 61、`Ascend/msmodelslim` 48、`Ascend/msprobe` 39、`sgl-project/sgl-kernel-npu` 36、`mindspore/mindformers` 16、`Ascend/mssanitizer` 16、`Ascend/MindIE-LLM` 9、`Ascend/MindSpeed` 42、`Ascend/MindSpeed-LLM` 21、`Ascend/MindSpeed-RL` 3（训练 scope 来源本轮只做路由核对，不重复评估）。

- 增量 4762 条中窗口内新建 1448 条逐条做了标题分类；标题含精度/错值/静默/NaN/溢出/越界/量化/KV/竞争等关键词的 1342 条进入二级筛选，剔除 docs/错误码/UT/构建/纯性能后约 180 条，对 16 条做了正文/源码/探针深读（`cann/ge#1024`、`Ascend/torchair#1088`、`vllm-ascend#24517`、`cann/ops-transformer#9287`/`#9289`/`#9291`、`cann/ops-nn#11861`/`#11876`/`#11883`/`#11891`、`cann/ops-math#5699`/`#5680`/`#5723`、`Ascend/pytorch#6621`/`#6634`、`Ascend/msprobe#744`）。
- 其余约 1160 条高信号候选只做标题/摘要分类；3314 条旧条目更新只做标题级变化核对，未逐条读正文，不能据此宣称“旧来源已全部复核”。
- 增量中 `cann/ops-nn` 的单日 89 条文档反馈（#11816–#11843 连续编号）、`cann/ops-math` 的 31/109 处文档扫描、`cann/runtime` 的文档/错误码合同提交均按规则不占静默故障编号。

## 4. GitHub 7 仓查询账本（已认证，Search ≥2 秒间隔）

Cutoff `2026-11-26`；`gh_api.py` 从 profile `.env` 读取 token，未回显。查询均带 `created:>=2026-11-26`，`is:issue`，per_page=100。

| 仓库 | A 组 `wrong OR incorrect OR precision OR NaN` | B 组 `silent OR corrupt OR mismatch OR "KV cache"` | 分页/完整性 |
|---|---:|---:|---|
| vllm-project/vllm | 71 | 156 | A 1 页、B 2 页，均完整 |
| sgl-project/sglang | 38 | 65 | 1 页完整 |
| huggingface/transformers | 16 | 33 | 1 页完整 |
| NVIDIA/TensorRT-LLM | 8 | 10 | 1 页完整 |
| triton-lang/triton | 11 | 11 | 1 页完整 |
| tenstorrent/tt-metal | 33 | 13 | 1 页完整 |
| flashinfer-ai/flashinfer | 16 | 14 | 1 页完整 |

- A 组合计 193、B 组合计 302，跨组去重 385；窗口内新建 59 条，逐条标题分类后用 12 条做正文深读（`vllm#71494`、`#71499`、`#71610`、`#71539`、`#71588`、`flashinfer#10324`、`#10331`、`transformers#51659`、`#51698`、`tt-metal#68203`、`sglang#54928`、`triton#13059`）。
- 本轮 GitHub 只检索 issue，未单独跑 PR 查询；PR 侧覆盖以 NPU 批次和既有条目回访为准，这是明确缺口。

## 5. arXiv

4 组查询（SDC+LLM、KV cache+corruption、bit flip+inference、numerical correctness+transformer）均 `curl -fsSL` 返回有效 Atom。窗口内无新提交：最相关的仍是 [BlockJack 2611.25945](http://arxiv.org/abs/2611.25945)（2026-11-24，paged KV 地址翻译跨租户重定向，已在昨日报告记录为线索）与 [KVGuard 2611.06138](http://arxiv.org/abs/2611.06138)（2026-11-04，KV 安全检查器）。SDC 方向最新为 2610.18557/2609.19743，均早于窗口且已在既有结论/方法条目覆盖。本轮不因 arXiv 新建条目。

## 6. 新增条目（16 条，均 `pending_audit`）

| 编号 | 来源 | 判定要点 |
|---|---|---|
| `INF-2692` | [cann/ge #1024](https://gitcode.com/cann/ge/issues/1024) | `OpFormatDtypeJudge::FilterDiffFormatIndex` 对 origin format=ND 直接 return，AiCPU 固定 NHWC 写、输出按 ND 解释；resize_bilinear_v2 int16 输出声明 ND 只写前 H 个元素，NCHW 对照正确，两段 rc=0 |
| `INF-2693` | [Ascend/torchair #1088](https://gitcode.com/Ascend/torchair/issues/1088) | `lt.Scalar` 把标量向下 Cast 到 self.dtype；int64 `[1] < 1.5` 图模式 False、eager True；`lt.Tensor` 声明 I8×F32 却不补 Cast；`var:INF-1503` |
| `INF-2694` | [cann/ops-nn #11876](https://gitcode.com/cann/ops-nn/issues/11876) | WQBMM M>64 用 float epsilon 判等省略反量化；x2 全 0、offset=1e-8、scale=1e8 时 1040 个输出全 0（应 16），11 组中 6 组错，两段 rc=0 |
| `INF-2695` | [cann/ops-math #5699](https://gitcode.com/cann/ops-math/issues/5699) | ViewCopy 连续分支把 INT32 视图 offset 8 当 INT4 元素下发，实际按 4 字节写；RmsNormQuantV3 输出应写 8~71 实际 1~64，视图外 1~7 被改写；非连续 stride 对照正确 |
| `INF-2696` | [vllm-ascend #24517](https://github.com/vllm-project/vllm-ascend/issues/24517) | fla_npu GDN prefill 的 packed v/o 元素偏移超 2^31 后 32 位下标回绕；T_pad=349952 时尾部 o max_abs_diff=0.445312、final_state 0.115944，原生算子 0 |
| `INF-2697` | [cann/ops-transformer #9291](https://gitcode.com/cann/ops-transformer/issues/9291) | qfa/qfmla 非 TND、未传 seqused 时不校验 max_seqlen 与 shape；偏大时 actMSize 无符号下溢约 43 亿导致越界/hang，偏小时部分 S 行永不计算、结果静默缺失 |
| `INF-2698` | [cann/ops-transformer #9289](https://gitcode.com/cann/ops-transformer/issues/9289) | A5 128 rank MC2 Dispatch：接收端看到就绪标志后首次仍读到旧返回槽位（应 4 读 3），Combine 按旧槽位回传后消费端卡住；16 机 probe 复现，单次回放可能通过 |
| `INF-2699` | [cann/ops-nn #11891](https://gitcode.com/cann/ops-nn/issues/11891) | unique_consecutive 多核 kernel 已算 GetUserWorkspace 却仍把原始 workspace 传入 Init，跨核计数落系统保留区；arch35 预留 16MB，可致结果异常/hang；`var:INF-1632` |
| `INF-2700` | [Ascend/pytorch #6621](https://gitcode.com/Ascend/pytorch/issues/6621) | triton_experimental Conv3d 的原地 bias epilogue 单次调用重复执行；bias=1 时误差为 bias 整数倍（中位 9、最大 19），maxdiff 1.9~81；bias=0 或 inplace_buffers=False 正确 |
| `INF-2701` | [Ascend/pytorch #6634](https://gitcode.com/Ascend/pytorch/issues/6634) | FXRT `g_bin_handles` 以 BinData 地址为 key，图释放后地址复用命中旧 aclrtBinHandle；12 图交替执行输出错/失败，诊断记录同址 4 种不同二进制；`var:INF-2225` |
| `INF-2702` | [vllm #71494](https://github.com/vllm-project/vllm/issues/71494) | FlashInferMetadataBuilder 的 paged_kv_indptr 从 pinned staging buffer non_blocking H2D，next build 的 cumsum 重写同一前缀，GPU 收到撕裂 indptr；#57214 移除 seq_lens.cpu() 后暴露；`var:INF-2600` |
| `INF-2703` | [cann/ops-math #5723](https://gitcode.com/cann/ops-math/issues/5723) | Transpose TilingKey=10012 用整型 make_char4/short4/int4 做位级打包，浮点 T 走数值 cast；depth_to_space/space_to_depth/confusion_transpose_d 非整型 binary_equal mismatch、精度 0%；PR #8608 未核实合入 |
| `INF-2704` | [transformers #51698](https://github.com/huggingface/transformers/issues/51698) | generate 5.24+ 用 `cache=` 传 KV，远程代码模型 forward 仍收 past_key_values、cache 落入 **kwargs 丢弃；每步从位置 0 重算，无报错无 warning，5.23 正常 |
| `INF-2705` | [flashinfer #10324](https://github.com/flashinfer-ai/flashinfer/issues/10324) | sampling.cuh OnlineSoftmax 用 `isinf(block_max)` 判空块而非 `-inf`，+inf chunk 被跳过，返回 +inf/未归一化概率；有限 logits 正常 |
| `INF-2706` | [transformers #51659](https://github.com/huggingface/transformers/issues/51659) | flex_attention mask_mod 闭包捕获 StaticLayer.cumulative_length 张量本身，延迟求值时 update 已 add_(kv_length)，多看见一个全零 slot；22B Mistral 每位置 top-1 变、logit 差 11–21 |
| `INF-2707` | [triton #13059](https://github.com/triton-lang/triton/issues/13059) | gfx950 上三层嵌套 runtime-bound tl.range + 内层 tl.dot，num_stages>=2 软件流水产出错误结果；stages=1 时 max_abs≈0.5（bf16 舍入）、stages=2/3 约 220，无 crash/NaN |

`effect.objects` 均按物理因果直接度排序：数值结果/隐状态/KV状态/跨请求数据在前，输出内容/可用性在后。

## 7. 补充、更正与旧来源回访

- `INF-2690`（SoftmaxV2 const 编译 fp16 非末轴精度错）：新增证据 [cann/ops-nn #11861](https://gitcode.com/cann/ops-nn/issues/11861)。该单独立报告同一现象（const 199/200、binary 200/200、根因默认 VF 融合），与 PR !18266 修复范围一致，不另占号。
- `INF-2566`（vLLM ALiBi 模型在 FlashInfer+FP8 KV 下丢偏置）：新增证据 [flashinfer #10331](https://github.com/flashinfer-ai/flashinfer/issues/10331)，把触发面从“vLLM 后端选择 + FP8 KV”扩大到 trtllm-gen/fa3/cutlass/fmha_v2 的 prefill/decode wrapper 接受 `pos_encoding_mode=ALIBI/ROPE_LLAMA` 后静默丢弃；`effect.detail` 已同步补充，原条目证据未删。
- 旧来源回访 4 条：
  - `INF-2630` 来源 [cann/ops-transformer #8951](https://gitcode.com/cann/ops-transformer/issues/8951) 已 `closed`（updated 2026-12-01），未见修复 PR，closed 不等于已修复。
  - `INF-2582` 来源 [#7648](https://gitcode.com/cann/ops-transformer/issues/7648) 仍 `open`（updated 2026-11-28），无维护者确认。
  - `INF-2153` 来源 [cann/ops-transformer #6533](https://gitcode.com/cann/ops-transformer/issues/6533) 已 `closed`（updated 2026-11-11），未见修复 PR，closed 不等于已修复。
  - `INF-2600` 来源 [vllm-ascend #22798](https://github.com/vllm-project/vllm-ascend/issues/22798) 已 `closed`（closed_at 2026-11-26T12:06:50Z），未见公开修复 PR/发布版本核验。
- RAG 返工单 2 条已核销：`INF-2680`（动态批处理空序列 / 量化缩放因子 / 脏值）与 `INF-2685`（数学函数 / 空值 / 无穷 / 异常角度 / 不报错），`done-todo` 均返回 `ok: true`。修改限于 `effect.detail` 与 notes，未改原始证据。

## 8. 拒收 / 留观

完整 URL 清单见 `catalog/rejected.md` R.7；本节只列主项：

- **留观：** [cann/ops-transformer #9287](https://gitcode.com/cann/ops-transformer/issues/9287)（KvRmsNormRopeCache V2 未知秩 InferShape 静态推演，无上板/UT）、[cann/ops-math #5680](https://gitcode.com/cann/ops-math/issues/5680)（DepthToSpace 仅约 1% 输出非零，根因未定位）、[vllm #71499](https://github.com/vllm-project/vllm/issues/71499)（greedy 输出随 batch 混 n>1/repetition_penalty 漂移，根因未定位）、[sglang #54928](https://github.com/sgl-project/sglang/issues/54928)（NPU logprob 走 CUDA-only 分支，结果从 correct-by-luck 到崩溃不等）、[cann/ops-nn #11873](https://gitcode.com/cann/ops-nn/issues/11873)/[#11874](https://gitcode.com/cann/ops-nn/issues/11874)（AddRmsNorm RFullLoad 行循环截断，未读正文）、[cann/ops-nn #11883](https://gitcode.com/cann/ops-nn/issues/11883)（nonzero -c 流水精度，正文为空）。
- **拒收：** [vllm #71588](https://github.com/vllm-project/vllm/issues/71588)（tuning bucket/evict 策略，纯性能）、[tt-metal #68203](https://github.com/tenstorrent/tt-metal/issues/68203)（当前输出正确，属未来隐患）、[cann/ops-nn #11888](https://gitcode.com/cann/ops-nn/issues/11888)（tqbmm 超时）、[vllm-ascend #24434](https://github.com/vllm-project/vllm-ascend/issues/24434)/[#24487](https://github.com/vllm-project/vllm-ascend/issues/24487)（加载/执行期明确失败）。
- **训练域归口：** [cann/ops-nn #11929](https://gitcode.com/cann/ops-nn/issues/11929)、[#11856](https://gitcode.com/cann/ops-nn/issues/11856)、[#11905](https://gitcode.com/cann/ops-nn/issues/11905)、[#11928](https://gitcode.com/cann/ops-nn/issues/11928) 均属纯反向/优化器，本库不新建 `INF-*`。
- **监控盲区：** [Ascend/msprobe #744](https://gitcode.com/Ascend/msprobe/issues/744)（precision=high BF16 mean/norm 丢失）、[#743](https://gitcode.com/Ascend/msprobe/issues/743)、[#741](https://gitcode.com/Ascend/msprobe/issues/741) 记入 `catalog/blindspots.md` IB.5，不转述为模型计算损坏。

## 9. 未覆盖范围与缺口

- NPU 22 仓 API 采集完整，但 4762 条增量中仅约 180 条做二级筛选、16 条深读；其余高信号候选只按标题/摘要判定，未读正文。
- 3314 条旧条目更新只做标题级变化核对，未逐条回访；`cann/ops-nn` 单日 89 条文档反馈等批量提交按规则跳过。
- GitHub 仅检索 issue（`is:issue`），未单独跑 PR 搜索；A/B 两组合并 385 条中 59 条为窗口内新建，12 条深读，其余按标题/摘要分类。
- 深读候选受 Search API 30 次/分钟限制，本轮未出现额度耗尽；所有请求均带 7 日 cutoff，分页完整。
- 本轮未对训练库做独立扫描；跨库仅在拟新建条目前用 `training_error_review/tools/catalog_tool.py find '<URL>'` 查重（均 0 命中），未发现需标 `cross` 的同源同机制条目。

## 10. 编目与校验

- 新写入 16 条后：`entries=2707`，`pending_audit=18`（含昨日 2 条待审计）。
- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate` 返回 `"ok": true`，`n_errors=0`，`n_warnings=65`（既有模式/留观告警，未新增错误）。

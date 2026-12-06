# 推理故障每日扫描 2026-12-06

## 1. 窗口与结论

- 扫描窗口：`2026-12-05T22:00:12Z` – `2026-12-06T23:00:12Z`（NPU 增量 cursor `2026-12-05T23:00:12Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261206T230012603388-xi288gwj`，`generated_at=2026-12-06T23:00:12Z`，22 个来源全部 `complete=true`，`failures=[]`，逐仓合计 fetched **1169** 条。
- 候选：`inference.jsonl` 61,660 条；`inference_delta.jsonl` **1163** 条（窗口内新建 **186** 条：issue 62、PR 124；旧条目更新 **977** 条）。
- 新建 **7 条** `pending_audit`：`INF-2725`–`INF-2731`；补充 4 条既有条目证据/回访、回访 1 条已收条目状态、回访 1 个旧 issue 状态。
- 有效覆盖与未覆盖范围见第 3–5、9 节；本轮不能表述为“22 仓逐条评估”或“GitHub 全量扫描”。

## 2. Git 前置

- 分支 `main`，`git status --porcelain -uall` 为空；`HEAD` 与 `origin/main` 均为 `27acfc2b55dce213e7bba5cb15848665ee0d7c92`；`git fetch origin main` 正常。无存量脏文件、无暂存变更、无本地待推提交。
- 未执行 pull/reset/push --force。本轮提交与远程核验结果见最终摘要（报告随提交写入，无法包含自身 commit ID）。

## 3. NPU 共享批次覆盖

22 个来源全部完成（`complete=true`），无失败来源。逐仓 fetched：

`cann/ops-nn` 292、`vllm-project/vllm-ascend` 169、`Ascend/pytorch` 151、`cann/ops-math` 119、`cann/ops-transformer` 114、`Ascend/torchair` 86、`cann/hcomm` 53、`mindspore/mindspore` 33、`Ascend/op-plugin` 32、`cann/hccl` 27、`triton-lang/triton-ascend` 24、`cann/ge` 20、`cann/runtime` 13、`Ascend/msmodelslim` 13、`sgl-project/sgl-kernel-npu` 8、`Ascend/MindSpeed-LLM` 5、`mindspore/mindformers` 3、`Ascend/MindSpeed` 3、`Ascend/msprobe` 2、`Ascend/mssanitizer` 2、`Ascend/MindSpeed-RL` 0、`Ascend/MindIE-LLM` 0。

- 1163 条增量与 1169 条 fetched 的差额来自同一 key 去重（同仓 issue/PR 在两分组重复出现），不是漏采。
- 窗口内新建 186 条（issue 62、PR 124），其中标题/摘要含精度、错值、静默、NaN、溢出、越界、量化、KV、竞争等关键词的 **106 条**（issue 31、PR 75）进入二级筛选；剔除 docs/错误码/UT/构建/纯性能/训练反向后，对约 20 条做正文/源码/PR 状态深读（`Ascend/pytorch#6663`、`#6661`、`#6660`；`vllm-ascend#24808`、`#24812`、`#24783`、`#24788`、`#24797`、`#24810`、`#24791`、`#24781`；`triton-ascend#3716`、`#3717`、`#3711`；`cann/ops-nn#18910`、`#18902`；`cann/ops-math#5787`；`Ascend/op-plugin#6443`、`#6445`；`Ascend/msmodelslim#1297`；`Ascend/pytorch#51073`）。
- 其余高信号候选只做标题/摘要分类；977 条旧条目更新只做标题级变化核对，未逐条读正文，不能据此宣称“旧来源已全部复核”。

## 4. GitHub 7 仓查询账本（已认证，Search ≥2 秒间隔）

Cutoff `2026-11-29`；`gh_api.py` 从 profile `.env` 读取 token，未回显。查询均带 `repo:<repo> is:issue created:>=2026-11-29`、per_page=100。

| 仓库 | A 组 `wrong OR incorrect OR precision OR NaN OR silent OR corrupt` | B 组 `mismatch OR "KV cache" OR quantization OR accuracy OR overflow` | 分页/完整性 |
|---|---:|---:|---|
| vllm-project/vllm | 81 | 149 | A 1 页、B 2 页，均 `complete=true` |
| sgl-project/sglang | 49 | 74 | 1 页完整 |
| huggingface/transformers | 27 | 21 | 1 页完整 |
| NVIDIA/TensorRT-LLM | 8 | 9 | 1 页完整 |
| triton-lang/triton | 4 | 2 | 1 页完整 |
| tenstorrent/tt-metal | 32 | 24 | 1 页完整 |
| flashinfer-ai/flashinfer | 23 | 18 | 1 页完整 |

- A 组合计 224、B 组合计 297，跨组去重 **416** 个唯一 issue；窗口内新建 **44** 条。逐条标题分类后对 5 条做正文深读（`vllm#72241`、`#72193`、`#72201`、`#72166`；`sglang#55799`、`#55813`；`flashinfer#10455`、`#10447`；`tt-metal#68618`，共 9 条正文，其中 3 条只作拒收/留观）。
- 本轮 GitHub 仍只检索 issue，未单独跑 PR 查询；PR 侧覆盖以 NPU 批次和既有条目回访为准，这是明确缺口。所有 Search 请求 `complete=true`、`has_more=false`。

## 5. arXiv

4 组查询均以 `curl -fsSL` 返回有效 Atom（8–10 条）：`"silent data corruption"+LLM`、`"KV cache"+corruption`、`"bit flip"+inference`、`"numerical correctness"+transformer`。窗口内无新提交：最新相关仍为 [BlockJack 2611.31892](http://arxiv.org/abs/2611.31892)（2026-11-24，KV 页地址翻译攻击）、[BridgeHammer 2611.41343](http://arxiv.org/abs/2611.41343)（2026-11-25）、[KVGuard 2611.06138](http://arxiv.org/abs/2611.06138)（2026-11-04）与 SDC 方向 [2610.33475](http://arxiv.org/abs/2610.33475)、[2610.18557](http://arxiv.org/abs/2610.18557)，均已被现有结论/方法条目覆盖。本轮不因 arXiv 新建条目。

## 6. 新增条目（7 条，均 `pending_audit`）

| 编号 | 来源 | 判定要点 |
|---|---|---|
| `INF-2725` | [vllm #72241](https://github.com/vllm-project/vllm/issues/72241) | compressed-tensors `HadamardTransform` 用类级 `scaled_data_ptrs`（按 `data_ptr`）记录已归一化权重且从不清空；direct/layerwise `reload_weights` 原地覆写同地址后仍被判已归一化，跳过 `1/sqrt(N)`（N=4096 时 64 倍）。服务正常启动、权重统计正常，变换后激活/量化输出整体错值。 |
| `INF-2726` | [vllm #72193](https://github.com/vllm-project/vllm/issues/72193) | `OffloadingConnector` + 滑窗 KV：运行中 `reset_prefix_cache(reset_connector=True)` 把 store 进度回卷到 chunk 0，但不刷新旧进度前的滑窗块 ID，下一步把已释放/复用块按本请求键写入 CPU 层；后续前缀命中加载错 KV，重复 fence 时 `KeyError: 1`。 |
| `INF-2727` | [sglang #55799](https://github.com/sgl-project/sglang/issues/55799) | DeepSeek-V4.1 全量 decode CUDA graph 的 `forward_normal_dual_stream` 未转发 `skip_shared_experts=True`，路由行又算一次共享专家，返回后再加 `S_local`，共享贡献计两次；8×H800 长生成逐步漂移为破碎英文/多语种乱码/�。`var` → `INF-2639`。 |
| `INF-2728` | [sglang #55813](https://github.com/sgl-project/sglang/issues/55813) | QSA `qsa_fast_topk` 的 JIT `fast_topk` 用 `atomicAdd` 分配输出槽位、并按到达序决定 k-th tie 入选；同一 prompt 5 次，4k/32k 上下文 mean\|Δlogprob\| 0.045/0.15，仅 50%/6.7% 位置逐位一致，MoE 路由翻转后长生成可换 token。`var` → `INF-0326`。 |
| `INF-2729` | [vllm-ascend #24808](https://github.com/vllm-project/vllm-ascend/issues/24808) | BF16 融合 MC2 分支漏传 `x_active_mask`，空闲 DP rank 的 dummy 行进入 EP collective，dummy embedding 又复用上一请求缓冲；A3 双机 DP4/TP8/EP32 上 DP3 前序请求 World→Hello 使 DP1 同一贪心请求 29 个 token ID 不变而 29 个 logprob 全变，max\|Δ\|=0.415。 |
| `INF-2730` | [vllm-ascend #24699](https://github.com/vllm-project/vllm-ascend/issues/24699) · [PR #24788](https://github.com/vllm-project/vllm-ascend/pull/24788) | DFlash2 + APC：warm 请求 ≥~3.5k token 接受率从 65–80% 掉到恰好 0%（cold 正常，17–26k agentic 请求持续 0%），输出文本不变。issue 归因于 `SlidingWindowManager` 把 null 块计入 `hit_length`（4×896=3584）→ 跳过 target forward；PR 归因于非因果滑窗 FIA 缺 mask 读未写块→NaN，A/B 接受率恢复 39.9–100%。两说并列，未由维护者确认。 |
| `INF-2731` | [Ascend/pytorch #6660](https://gitcode.com/Ascend/pytorch/issues/6660) | 310P3（CANN 9.2.1、torch_npu 2.10.0.post7）`topk(sorted=True)` 把 -inf 换成 dtype 最小有限值（-3.4e38/-65504）并返回越界索引：`[2,-inf,-3,-inf]` 取 3 返回 indices `[0,2,4]`，全 -inf 长度 3 返回 `[3,4,5]`；上游 Qwen4 MoE 的 `top_scores == -inf` 判定因此失效，无效 group 可变成越界 KV 位置。 |

`effect.objects` 均按物理因果直接度排序：模型权重/KV状态/数值结果在前，输出分布/输出内容在后。`INF-2727`、`INF-2728` 的 `var` 目标经工具回显核对，分别为“SGLang 双流 MoE 共享分支读到被覆盖输入”“SGLang DSA top-k v2 tie bin 溢出静默丢弃真实候选”。

## 7. 补充、更正与旧来源回访

- `INF-1690`（fp64 静默降为 fp32）：新增证据 [Ascend/pytorch #6663](https://gitcode.com/Ascend/pytorch/issues/6663)（open，A3/CANN 8.5.0/torch_npu 2.11.0）。同一 `ToKernelNpu.cpp:40` 警告下，`.to(torch.float64)`/`.double()` 直接返回 float32（dtype 静默降级）；标量/full/H2D 的 double 值按 fp32 舍入但 dtype 仍显示 float64；设备侧直接创建的 fp64 张量可正常运算。原条目聚焦 cholesky 降精度，本条补充 dtype 迁移入口。
- `INF-2614`（FlashInfer merge_state 不校验 dtype）：新增证据 [flashinfer #10455](https://github.com/flashinfer-ai/flashinfer/issues/10455)（open，0.7.6.post1 与 main e50e8b05）。同一 `merge_state_in_place` 缺陷：`s` 为 fp16/bf16 时 `s.to(float32)` 生成临时张量，内核写入临时副本后丢弃，就地更新完全丢失；strided mask 视图还会跳过部分序列。
- `INF-2648`（clamp int8 越界标量环绕）：新增证据 [Ascend/op-plugin !6443](https://gitcode.com/Ascend/op-plugin/merge_requests/6443)（open，A2）。此前 !6397 把 PyTorch 2.15 才生效的整型标量规则套到所有版本；!6443 按 torch 版本门控，2.1–2.14 恢复 overflow 报错与 uint8 负边界补码语义，2.15+ 保留新规则。
- `INF-2720`：来源 issue 已 **closed**（updated 2026-12-06T01:47），此前记录的修复 PR !18657 为 merged；closed 与修复合并一致，发布版本未核实。
- `INF-0839`：来源 [sglang #36807](https://github.com/sgl-project/sglang/issues/36807) 已 **closed completed**（updated 2026-11-06），与已记录修复 PR #38144 一致；合入版本未核实。
- `INF-2610`：来源 [vllm-ascend #23399](https://github.com/vllm-project/vllm-ascend/issues/23399) 仍 **open**（updated 2026-11-26），无新评论或修复 PR，维持原判定。
- 回访范围：近 7 日新增 9 条（`INF-2716`–`INF-2724`）引用的来源中，`INF-2720` 的 issue 状态变化；`INF-2716` 的修复 PR #24779 仍 open（updated 2026-12-06T02:15），`INF-2718` 的 #24719 仍 open，`INF-2721`/`INF-2722` 的 GitCode PR 仍 open，状态未变。其余旧条目未逐一回访，见第 9 节。

## 8. 拒收 / 留观

完整 URL 清单见 `catalog/rejected.md` R.10；本节只列主项：

- **留观：** [Ascend/pytorch #6661](https://gitcode.com/Ascend/pytorch/issues/6661)（310P3 FP16 `torch.mm` 固定输入 100 次出现两种 1-ulp 输出，deterministic_level 1/2 均未消除；报告者明确未定位 atomic/split-K/tiling 根因）、[vllm-ascend #24810](https://github.com/vllm-project/vllm-ascend/pull/24810)（QSA 行偏移 int32 回绕，新增用例只验证大偏移可写对，未见线上错值）、[msmodelslim #1297](https://gitcode.com/Ascend/msmodelslim/merge_requests/1297)（HiF4 导出丢 bias、单分组 scale 广播成 [32,32]，已有产物需重导出，无精度实测）、[vllm #72201](https://github.com/vllm-project/vllm/issues/72201)（vLLM 外构造的 Transformers 模块跳过 forward hooks，未给错值实测）、[flashinfer #10447](https://github.com/flashinfer-ai/flashinfer/issues/10447)（CUTLASS fused MoE 改 tile 后 decode KL 1.9e-3 超 1e-3 门限，根因未定）。
- **fail-loud：** [vllm-ascend #24785](https://github.com/vllm-project/vllm-ascend/issues/24785)（static kernel 确定性死锁）、[#24812](https://github.com/vllm-project/vllm-ascend/issues/24812)（Hybrid GDN FULL 图 padding 行数不匹配 RuntimeError）、[#24783](https://github.com/vllm-project/vllm-ascend/pull/24783)（npugraph_ex 缓存签名不匹配致 EngineCore 初始化崩溃）、[Ascend/op-plugin #821](https://gitcode.com/Ascend/op-plugin/issues/821)（inverse 奇异矩阵 aicpu 507018 且毒化设备上下文）、[vllm #72141](https://github.com/vllm-project/vllm/issues/72141)（FP8 KV + decode CP 启动崩溃）、[cann/ops-nn #18910](https://gitcode.com/cann/ops-nn/merge_requests/18910)（gather_elements_v2 负 dim 按 uint64 读成 1.8e19，host 越界）。
- **GIGO：** [cann/ops-math #5787](https://gitcode.com/cann/ops-math/issues/5787)（InplaceDivs 实型 × 复数标量写回实部，文档禁止组合）、[vllm #72166](https://github.com/vllm-project/vllm/issues/72166)（布尔 false 当整型 logprobs 传入，HTTP 200 静默开启）。
- **纯性能/配置：** [vllm-ascend #24797](https://github.com/vllm-project/vllm-ascend/pull/24797)（KDA 在 PCP+DCP 下 prefix 命中结构性全 miss，只多算）、[triton-ascend #3717](https://github.com/triton-lang/triton-ascend/pull/3717)（BlockAuto VV merge 选择，纯性能）、[cann/ops-nn #12065](https://gitcode.com/cann/ops-nn/issues/12065)（BatchMatMulV3 32 核 tiling 慢于 28 核）。
- **训练域归口：** [triton-ascend #3716](https://github.com/triton-lang/triton-ascend/pull/3716)（ssbuffer prologue token 失步，`simplicial_bwd_kv2q` 反向读到脏数据；纯训练反向 kernel）、[cann/ops-nn #12062](https://gitcode.com/cann/ops-nn/issues/12062) / [PR !18914](https://gitcode.com/cann/ops-nn/merge_requests/18914)（LayerNormBackward dtype）、[cann/ops-transformer !18728](https://gitcode.com/cann/ops-transformer/merge_requests/18728)（fag_grad SIGSEGV），本库不新建 `INF-*`。
- **测试/工具盲区：** [cann/ops-math #5792](https://gitcode.com/cann/ops-math/issues/5792)（UT runner 加载失败仍退出 0）、[cann/ops-transformer #9415](https://gitcode.com/cann/ops-transformer/issues/9415)（convert_yaml 失败返回 0）、[cann/ops-nn !18904](https://gitcode.com/cann/ops-nn/merge_requests/18904)（CrossEntropyLoss UT 未校验元素数）、[vllm-ascend #24781](https://github.com/vllm-project/vllm-ascend/pull/24781)（spec_acceptance 阈值可反转、接受率可 >1），已记入 `catalog/blindspots.md` IB.7。
- **沿用/并入：** [Ascend/op-plugin !6443](https://gitcode.com/Ascend/op-plugin/merge_requests/6443) 并入 `INF-2648`；[flashinfer #10455](https://github.com/flashinfer-ai/flashinfer/issues/10455) 并入 `INF-2614`；[Ascend/pytorch #6663](https://gitcode.com/Ascend/pytorch/issues/6663) 并入 `INF-1690`。

## 9. 未覆盖范围与缺口

- NPU 22 仓 API 采集完整，但 186 条窗口内新建中仅 106 条高信号进入二级筛选、约 20 条深读；其余高信号候选只按标题/摘要判定，未读正文。
- 186 条新建中 124 条是 PR；PR 侧大多只做标题分类，未逐条查 CI/合并状态，也未对每个 merged PR 反查其修复的 issue。
- 977 条旧条目更新只做标题级变化核对，未逐条回访；`cann/ops-nn`、`cann/ops-math` 的批量文档/错误码/UT 提交按规则跳过。
- GitHub 仅检索 issue（`is:issue`），未单独跑 PR 搜索；416 条唯一 issue 中 44 条窗口内新建，深读 5 条，其余按标题/摘要分类。
- `cann/ops-nn` #18902（quant SyncAll kernel type/batch scheduling）、`cann/ops-transformer` #18722（rope_quant_kvcache 指针/秩校验）、`sglang` #55810（release/resume memory 静态缓冲）等仅按标题判定，未读正文，属本轮剩余候选。
- 本轮未对训练库做独立扫描；跨库仅在拟新建条目前用 `training_error_review/tools/catalog_tool.py find '<URL>'` 查重（7 条均 0 命中），未发现需标 `cross` 的同源同机制条目。
- 所有 GitHub Search 请求均带 7 日 cutoff，分页完整（vllm B 组 2 页，其余 1 页）；未出现 Search 额度耗尽，未使用长 sleep。RAG 返工单：`rag_auto_sync.py list-todos --scope inference` 返回 `count=0`，无待处理工单。

## 10. 编目与校验

- 新写入 7 条后：`entries=2731`，`pending_audit=8`（含 2026-12-03 的 1 条待审计）。
- `python3 tools/catalog_tool.py build` 生成 `views/CATALOG.zh.md`、`views/fault_catalog.csv`、`views/fault_catalog.xlsx`。
- `python3 tools/catalog_tool.py validate` 返回 `"ok": true`，`n_errors=0`，`n_warnings=69`（既有模式/留观告警，未新增错误），`patterns=225`。

# 推理故障每日扫描 2026-12-02

## 1. 窗口与结论

- 扫描窗口：`2026-12-01T22:00:12Z` – `2026-12-02T23:00:12Z`（NPU 增量水位 cursor `2026-12-01T23:00:12Z`）。
- NPU 共享批次：`/root/.hermes/profiles/third/cache/fault_scan_sources/batch-20261202T230012802448-eom5xqfc`，`generated_at=2026-12-02T23:00:12Z`，22 个来源全部 `complete=true`，`failures=[]`，逐仓合计 fetched 6446 条。
- 候选：`inference.jsonl` 58165 条；`inference_delta.jsonl` 6539 条，其中窗口内新建 1868 条、旧条目更新 4671 条。
- GitHub 侧 7 仓 7 日窗口（`created:>=2026-11-25`）检索到 2594 个唯一 issue/PR；arXiv 4 组查询均返回有效论文。
- 本轮新写入 **14 条** `pending_audit`：`INF-2678`–`INF-2691`；补充 4 条既有条目证据/修复状态、3 条旧来源回访、2 条 RAG 返工单核销。
- 有效覆盖与缺口见第 3–5、9 节；不能把本轮表述为“NPU/GitHub 全量逐条评估”。

## 2. Git 前置

- 分支 `main`，`git status --porcelain -uall` 为空；`HEAD=750d1a911a700f8d3f7548b9a9c645b6b2c24ae6`，`git ls-remote origin refs/heads/main` 同 SHA。无存量脏文件、无待推提交、fetch 正常。

## 3. NPU 共享批次覆盖

22 个来源全部完成，无失败来源。逐仓 fetched：`cann/ops-nn` 2332、`cann/runtime` 917、`vllm-project/vllm-ascend` 690、`cann/ops-transformer` 606、`Ascend/pytorch` 494、`cann/ops-math` 332、`cann/ge` 209、`cann/hcomm` 201、`Ascend/torchair` 131、`cann/hccl` 114、`mindspore/mindspore` 92、`Ascend/op-plugin` 89、`Ascend/msprobe` 28、`Ascend/msmodelslim` 27、`sgl-project/sgl-kernel-npu` 27、`Ascend/MindSpeed` 23、`Ascend/mssanitizer` 21、`Ascend/MindSpeed-LLM` 15、`mindspore/mindformers` 11、`Ascend/MindSpeed-RL` 3、`Ascend/MindIE-LLM` 1、`triton-lang/triton-ascend` 83。

- 增量 6539 条中，窗口内新建 1868 条逐条做了标题分类；标题含精度/错值/静默/越界/NaN/Inf/量化/KV/竞争等关键词的 526 条进入二级筛选，剔除 docs/错误码/纯性能后 208 条；对约 20 条做了正文/探针/源码锚点深读。
- 其余 4500 余条旧条目更新只做标题级变化核对；未逐条读正文，不能据此宣称“旧来源已全部复核”。
- 增量里绝大多数 `cann/runtime` 条目是文档/错误码合同批量提交（单日 400+），按规则不占静默故障编号。

## 4. GitHub 7 仓查询账本（已认证，Search ≥2 秒间隔）

Cutoff `2026-11-25`；`gh_api.py` 从 profile `.env` 读取 token，未回显。

| 查询组 | 仓库 | total_count | 实际取回 | 分页/完整性 |
|---|---|---:|---:|---|
| A `(wrong OR incorrect OR precision OR NaN)` | vllm-project/vllm | 296 | 296 | 3 页完整 |
| A | sgl-project/sglang | 294 | 294 | 3 页完整 |
| A | huggingface/transformers | 68 | 68 | 1 页完整 |
| A | NVIDIA/TensorRT-LLM | 191 | 191 | 2 页完整 |
| A | triton-lang/triton | 23 | 23 | 1 页完整 |
| A | tenstorrent/tt-metal | 197 | 197 | 2 页完整 |
| A | flashinfer-ai/flashinfer | 110 | 110 | 2 页完整 |
| B `(silent OR corrupt OR mismatch)` | vllm / sglang | 345 / 278 | 345 / 278 | 各 4/3 页完整 |
| B `(silent OR corrupt OR mismatch OR KV)` | transformers / TRT-LLM / triton / tt-metal / flashinfer | 106 / 230 / 23 / 188 / 139 | 同左 | 均完整 |
| C `("KV cache" OR quantiz)` | vllm / sglang | 501 / 452 | 501 / 452 | 6/6 与 6/6 页完整 |

- A/B/C 三组合并去重 2594 个唯一条目；按“silent/wrong/incorrect/corrupt/precision/NaN/mismatch/KV cache/overflow/misalign 等”标题强信号筛出 260 条，逐条与编目/RAG 比对后深读约 12 条。
- 已确认同机制、只补证据不另占号的：`vllm#70675`（→`INF-2656`）、`vllm#70636`（→`INF-1459`）、`vllm#70758`（→`INF-2674`）、`vllm#70952`（→`INF-0874`）、`sglang#54016`（→`INF-2658`）、`vllm#70632`（→`INF-0633`）。
- 其余 248 条强标题候选只做标题/摘要级分类，未逐条读正文；其中 docs/功能请求/纯性能项按规则不逐条展开。

## 5. arXiv

4 组查询（SDC+LLM、KV corruption、bit flip+inference、numerical correctness+transformer）均返回有效 Atom；窗口内最相关的是 **BlockJack**（[2611.25945](http://arxiv.org/abs/2611.25945)，2026-11-24）：通过破坏 vLLM paged KV 的 block-table 项把某请求的 KV 读重定向到另一租户，属需要故障注入的跨租户地址翻译攻击。该文是威胁模型论文、无具体版本复现，本轮只作线索记录，不新建 `INF-*`。SDC 方向的新论文（`2610.18557`、`2609.19743`）均早于窗口且已在既有结论/方法条目覆盖。

## 6. 新增条目（14 条，均 `pending_audit`）

| 编号 | 来源 | 判定要点 |
|---|---|---|
| `INF-2678` | [cann/ops-nn #11752](https://gitcode.com/cann/ops-nn/issues/11752) | WQBMMV3 per_group + weight 转置视图时 antiquantScale 按 `(n,gc)` 读取，ND 恒 192、ND_T 输出 128/128/256/256，两段 rc=0；A2/A3 双机复现 |
| `INF-2679` | [cann/ops-nn #11740](https://gitcode.com/cann/ops-nn/issues/11740) | TransposeQuantBatchMatMul 在 M%128≠0 且 K≥256 时尾块行错值（fp64 误差 14508.3）且 5 次执行哈希互异；偶发 507015 |
| `INF-2680` | [cann/ops-nn #11793](https://gitcode.com/cann/ops-nn/issues/11793) | AddRmsNormDynamicQuantV2 空输入 `[B,0]` 早退不写 `[B]` 的 scale1Out/scale2Out，0x5A/0x3C 哨兵均未覆盖；`var:INF-1794` |
| `INF-2681` | [cann/ops-nn #11702](https://gitcode.com/cann/ops-nn/issues/11702) | DynamicMxQuant `scale_alg=0` 把 E8M0 字节 0（2^-127）当零 scale，2^-119 输入块 Y 全 0 而 scale 字节与 golden 相同；`var:INF-0778` |
| `INF-2682` | [cann/ops-transformer !18240](https://gitcode.com/cann/ops-transformer/merge_requests/18240) | bsa_select_block_mask 尾块直方图幻影计数致掩码边界塌缩、by>bx UB 越界、非方阵写穿 workspace 72B；PR open |
| `INF-2683` | [vllm-ascend #24371](https://github.com/vllm-project/vllm-ascend/issues/24371) | K-only LoRA eager 与 ACLGraph raw logprob 第 2 位置差 0.052887（trained fixture 0.432461），packed QKV Triton 舍入顺序不同；维护者未确认预期 |
| `INF-2684` | [vllm-ascend #24377](https://github.com/vllm-project/vllm-ascend/issues/24377) | Mooncake layerwise 发送失败提前 `batch_get_end` 关闭在途 GET 会话，恢复的 copy 被二次拒绝；CPU fixture 复现；`var:INF-1920` |
| `INF-2685` | [triton-ascend #3596](https://github.com/triton-lang/triton-ascend/issues/3596) | libdevice.atan2 fp16/bf16 把 NaN 吞成 ±π/2，(±inf,±inf) 返回 NaN；fp32 正常；修复 PR #3597 open |
| `INF-2686` | [cann/ops-nn #11746](https://gitcode.com/cann/ops-nn/issues/11746) | QuantMatmulReduceSum batch≥2 逐 batch 先 bf16 舍入再累加，最小例 0.333333→0.25；batch≥2 用例 28.8% 超容差、batch=1 为 0 |
| `INF-2687` | [vllm #71370](https://github.com/vllm-project/vllm/issues/71370) | moeTopK 哨兵 `{key=0,value=-1.f}` 在 prob+bias≤-1 时胜出，剩余 top-k 槽位静默路由到 expert 0；非 2 幂/行 stride 路径 |
| `INF-2688` | [tt-metal #67887](https://github.com/tenstorrent/tt-metal/issues/67887) | close_device 不清用户 L1，重开设备首个 kernel 读上一进程残留：RUN1 PASS、RUN2–5 max_abs=11 PCC=-1；TT_METAL_CLEAR_L1=1 恢复 |
| `INF-2689` | [transformers #51561](https://github.com/huggingface/transformers/issues/51561) | Flash Attention 的 `flash_attention_mask` 只返回 padding mask，or/and overlay 被静默丢弃；已致 Gemma3 双向图像 mask、MoonshineStreaming 滑窗错输出 |
| `INF-2690` | [cann/ops-nn !18266](https://gitcode.com/cann/ops-nn/merge_requests/18266) | softmax_v2 静态 const 编译默认 VF 融合，fp16 非末轴精度 199/200；binary 200/200，关闭融合后 200/200；PR WIP |
| `INF-2691` | [cann/ops-nn #11751](https://gitcode.com/cann/ops-nn/issues/11751) | TransposeBatchMatMul cubeMathType=3（USE_HF32）+ permX2=[0,2,1] 输出偏差 89.2（批量 644~729），改 cube=0/1/2 正常；A2/A3 双机 |

`effect.objects` 均按物理因果直接度排序：数值结果/隐状态/KV状态在前，输出内容/测试判定在后。

## 7. 补充、更正与旧来源回访

- `INF-2194`（MatmulEmuSplitWeight 混合布局静默算错）：新增证据 [#11711](https://gitcode.com/cann/ops-nn/issues/11711)。该单证明修复 PR [!13498](https://gitcode.com/cann/ops-nn/merge_requests/13498)（merged 2026-11-19）对 `wHigh` permute 视图 + `wLow` 连续仍无效（master 65cf852d 复现，偏差 7.07e-3，反推等于按 `wLow^T` 计算）；`mitigation.fix` 已改为“仅覆盖部分组合，无有效修复”。
- `INF-2611`（triton-ascend libdevice 次正规归零）：新增证据 [#3598](https://github.com/triton-lang/triton-ascend/issues/3598)，补 fp16/bf16 sinh/cosh 的 FTZ、有限输出过早溢出为 inf、返回 fp32 三个入口差异；与 #3322 上游根因一致。
- `INF-1861`（MatmulWeightNz 非标 stride 转置误判）：新增证据 [#11741](https://gitcode.com/cann/ops-nn/issues/11741)，`CheckWeightNzStorageShape` 仍只比元素乘积，storage 轴划分与 view 不一致但元素数相同时 rc=0、max|diff|=10.95。
- `INF-2441`（GroupNormSiluQuant rstd NaN）：新增证据 [sglang #54779](https://github.com/sgl-project/sglang/issues/54779)，SGLang Triton `group_norm_silu` 的同型 one-pass 方差抵消机制（常数/平移 fp32 输入 NaN + 大幅精度误差）。
- 旧来源回访 3 条：`INF-2573` 来源 [#8925](https://gitcode.com/cann/ops-nn/issues/8925) 已 closed、无修复 PR，closed 不等于修复；`INF-2262` 来源 [#20157](https://github.com/vllm-project/vllm-ascend/issues/20157) 仍 open，无维护者确认；`INF-2581` 来源 [#7646](https://gitcode.com/cann/ops-transformer/issues/7646)/[#7637](https://gitcode.com/cann/ops-transformer/issues/7637) 均 closed、无修复 PR。
- RAG 返工单 2 条已核销：`INF-2667` 补“融合归一化 / bias 类型不一致 / 输出整块偏”表象词；`INF-2670` 补“长序列 attention / 尾部越界 / 脏行脏写”表象词，并记录来源 #9174 已 closed、无修复 PR。`done-todo` 均返回 `ok: true`。

## 8. 拒收 / 留观（完整 URL 见 `catalog/rejected.md` R.6）

- **训练域归口（不新建 `INF-*`）**：ops-nn #11755、#11687、#11754、#11804/#18365、#18195/#11677，ops-math !8506（tanh_grad）。
- **fail-loud 崩溃/资源错误**：ops-transformer #9217、hcomm #1581、ge #1019、ge !6586、ops-nn #11772、ops-math !8504。
- **契约外非法输入（GIGO）**：ops-math #5626（Range NaN）、ops-nn #11747（QuantMatmulReduceSum dims）、ops-math #5617（Sign rank>8）、ops-nn #11783（文档示例）。
- **构建/测试/文档资产**：ops-transformer #9207、runtime #2018、runtime #2020、ops-math #5649/!8473。
- **留观（证据不足/仅静态分析）**：ops-transformer #9213（仅 racecheck 告警）、ops-math #5634（sort_v2 tiling 白盒，未上板）、op-plugin #793（Meta 构图期）、ops-nn !18213（host 溢出防护，未给静默错值）。
- **观测盲区**：msprobe #736/#735/#734 的修复进展记入 `catalog/blindspots.md` IB.3；本批新增 ops-nn #11794/#11699/#11757、ops-math #5635 到 IB.4。

## 9. 未覆盖范围

- NPU 增量 6539 条中仅约 20 条深读正文；526 条关键词命中里 208 条做了二级筛选，其余 318 条只按标题归类；4500 余条旧条目更新未逐条读正文。
- GitHub 2594 个唯一条目中 260 条强标题候选，仅约 12 条深读；其余只做标题/摘要判定，未逐条核对评论与修复 PR。
- `cann/runtime` 的 400+ 文档错误码批量提交未逐条评估；`cann/ops-nn` 的 loss/反向类 PR 按训练域归口，未在本库逐条确认。
- arXiv 仅做 4 组关键词检索，未做全量订阅扫描。

## 10. 编目与校验

- 新增 14 条、补充 4 条、回访 3 条；`catalog_tool.py build` → `views/CATALOG.zh.md`、`fault_catalog.csv`、`fault_catalog.xlsx` 生成成功。
- `catalog_tool.py validate`：`ok: true`，2691 条，218 个模式，0 error，62 warning，`pending_audit=16`。
- 总条数 2691（active 2600 / pending_audit 16 / merged 15 / retired 60）。

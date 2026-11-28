# 推理故障每日扫描 — 2026-11-28（UTC）

## 1. 窗口与批次

- 扫描窗口：`2026-11-27T22:00:12Z` → `2026-11-28T23:00:12Z`（cursor `2026-11-27T23:00:12Z`，共享批次 `batch-20261128T230012599726-lohqn6c5`）。
- 批次完整性：`complete: true`，22/22 源 `complete: true`，`failures: []`，`candidate_count 50,336`，`delta_count 4,480`（1,686 issue + 2,794 PR）。
- Git 前置检查：`main`、`git status --porcelain -uall` 为空、`git fetch origin main` 成功、`HEAD = origin/main = 09eb7e71`。

## 2. NPU 新增来源（19 个 inference 路由源）

逐仓 delta（issue/PR）：

| 仓库 | 合计 | 仓库 | 合计 |
|---|---:|---|---:|
| cann/ops-nn | 1,813 | cann/ops-transformer | 745 |
| vllm-project/vllm-ascend | 470 | Ascend/pytorch | 326 |
| cann/ops-math | 231 | cann/hcomm | 201 |
| cann/runtime | 129 | cann/hccl | 124 |
| cann/ge | 111 | Ascend/torchair | 95 |
| triton-lang/triton-ascend | 94 | Ascend/op-plugin | 44 |
| sgl-project/sgl-kernel-npu | 30 | Ascend/msmodelslim | 27 |
| mindspore/mindformers | 14 | mindspore/mindspore | 9 |
| Ascend/mssanitizer | 9 | Ascend/msprobe | 8 |
| Ascend/MindSpeed / MindSpeed-LLM / MindSpeed-RL / MindIE-LLM | 0 | | |

- 分页账本：全部 22 源 `incomplete: null`，issues/pulls 的 `validated_pages = total_page`（如 ops-nn issues 10/10、pulls 9/9；ops-transformer 4/4、5/5；vllm-ascend issues 5/5）。
- 评估路径：4,480 条 delta → 1,686 条 issue 按关键词（精度/静默/错值/NaN/溢出/mismatch 等）筛出 509 条 → 读标题与正文约 40 条 → 深读 12 条，采纳 6 条。2,794 条 PR 只做标题级分类（多为 CleanCode、错误码整改、性能优化、测试工具）。
- 未评估候选全部保留在批次 `inference_delta.jsonl`，本轮未逐条读正文，不能据此宣称“无新发现”。

## 3. GitHub 常规 7 仓

- 认证：`gh_api.py` 从 profile `.env` 读取 `GITHUB_TOKEN`，`/rate_limit` 返回 `authenticated: true`（core 5,000、search 30/30）。Search 间隔 ≥2.2 秒。
- `cutoff=2026-11-21`（`date -u -d '7 days ago'`），21/21 组 HTTP 200、`per_page=100`、`--max-pages 2`，均 `pages_fetched=1`、`complete=true`、无分页缺口。

| 仓库 | correctness | silent/corrupt/wrong | NaN/precision/accuracy | 合计 |
|---|---:|---:|---:|---:|
| vllm-project/vllm | 16 | 77 | 32 | 125 |
| sgl-project/sglang | 9 | 32 | 23 | 64 |
| huggingface/transformers | 3 | 12 | 4 | 19 |
| NVIDIA/TensorRT-LLM | 1 | 5 | 3 | 9 |
| triton-lang/triton | 1 | 12 | 3 | 16 |
| tenstorrent/tt-metal | 2 | 39 | 22 | 63 |
| flashinfer-ai/flashinfer | 7 | 19 | 7 | 33 |

去重后 **279 个 issue**。深读正文 16 条（`/repos/.../issues/N`，core 配额），采纳 9 条。

## 4. arXiv

| 查询 | HTTP | 有效 entry | 结论 |
|---|---:|---:|---|
| `"silent data corruption" AND "large language model"` | 200 | 6 | 最新 2610.18557v3（SDC 检测界）、2610.33475（架构综述），均已收录/既往留观 |
| `"bit flip" AND inference` | 200 | 10 | 2611.34684 BridgeHammer（CPU-iGPU 共享内存 Rowhammer 后门，攻击类）、2611.34630（bit-slice 加速器） |
| `"KV cache" AND corruption` | 200 | 8 | 新增 [2611.25945 BlockJack](https://arxiv.org/abs/2611.25945v1)（跨租户分页 KV 地址翻译重定向攻击）、2611.31892（持久 KV 性能类） |

- 本轮无新增自然发生的静默故障论文。BlockJack 属蓄意攻击（跨租户页表重定向），非自然缺陷，未占 `INF-*`；若后续需要“外部攻击”类覆盖，可单独立项。

## 5. 写入条目（16 条，pending_audit）

| 编号 | 来源 | 判定 | 机制要点 |
|---|---|---|---|
| INF-2631 | [vllm#70538](https://github.com/vllm-project/vllm/issues/70538) | 新 | DFlash2 概率草稿缺 nonfinite/req_state 守卫，采样请求输出崩成数百个 token 0（`!`） |
| INF-2632 | [vllm#69269](https://github.com/vllm-project/vllm/issues/69269) | 新（var INF-0486） | HF3FS 未实现 `handle_preemptions`，抢占后异步保存把他人 KV 存进原请求 hash |
| INF-2633 | [triton#12990](https://github.com/triton-lang/triton/issues/12990) | 新 | `CombineDotAddI` 把 int32 加法折进 int8 饱和 MMA，溢出钳在 INT32_MAX |
| INF-2634 | [tt-metal#66781](https://github.com/tenstorrent/tt-metal/issues/66781) | 新（var INF-0248） | ROW_MAJOR dense-W 归约仍走 FPU/tf32，fp32 sum/mean 只剩约 12 位 |
| INF-2635 | [vllm#69199](https://github.com/vllm-project/vllm/issues/69199) | 新（var INF-0756） | SM89 上 Triton fp32→e4m3 先截 fp16 再取偶，FP8 KV 偏一档 |
| INF-2636 | [vllm#69130](https://github.com/vllm-project/vllm/issues/69130) | 新 | `merge_attn_states` 头切片后缀按整头步长索引，读相邻 token |
| INF-2637 | [vllm#70064](https://github.com/vllm-project/vllm/issues/70064) | 新 | GDN ReplaySSM 把单 token 续跑块当 decode，ring 未 flush 就被下一块重置 |
| INF-2638 | [vllm#70240](https://github.com/vllm-project/vllm/issues/70240) | 新 | Falcon rotary/ALiBi 分支漏传 `cache_config`，`--kv-cache-dtype` 静默不生效 |
| INF-2639 | [sglang#51990](https://github.com/sgl-project/sglang/issues/51990) | 新 | 双流 MoE 共享分支读的 hidden_states 被 inplace 路由分支跨流覆盖 |
| INF-2640 | [triton#12970](https://github.com/triton-lang/triton/issues/12970) | 新 | AMD `scaleArg` 对 bf16/fp16 直接返回，E8M0 scale 被 DCE |
| INF-2641 | [flashinfer#10042](https://github.com/flashinfer-ai/flashinfer/issues/10042) | 新 | NvFP4 MoE GEMM1 scale 描述符按 16 补齐，H%256≠0 时 token>0 错行 |
| INF-2642 | [transformers#51120](https://github.com/huggingface/transformers/issues/51120) | 新 | pipeline collate 把 `(num_rope_axes,batch,seq)` 的轴当 batch |
| INF-2643 | [vllm-ascend#23685](https://github.com/vllm-project/vllm-ascend/issues/23685) | 新 | KimiLinear attn_res 的 block_residual 未初始化，多块预填充第二块起 NaN |
| INF-2644 | [ops-nn#10470](https://gitcode.com/cann/ops-nn/issues/10470) | 新 | ApplyTopKTopP p-only 路径 UB 标量读后无 S→MTE2 同步，mssanitizer 4 次 WAR |
| INF-2645 | [ops-transformer#8994](https://gitcode.com/cann/ops-transformer/issues/8994) | 新 | MoeDistributeCombineAddRmsNormV2 K=1 时首槽位回寄丢失，token 0 错 |
| INF-2646 | [ops-math#5394](https://gitcode.com/cann/ops-math/issues/5394) | 新（var INF-1690，cross TRN-0446） | DivMods mode=0/1 把 fp64/int64 降到 fp32，nan/inf/符号翻转 |

关系回显核对：INF-2632→INF-0486（Mooncake 抢占在飞 store）、INF-2634→INF-0248（ttnn.prod TF32）、INF-2635→INF-0756（flashinfer fp8 双舍入）、INF-2646→INF-1690（fp64 静默降精度）/TRN-0446（DivMod 降级），标题均一致。

## 6. 补充证据与回访

- **INF-1445** += [vllm#70528](https://github.com/vllm-project/vllm/issues/70528)：同一 per-rank Inductor 归约选择（#61053）在 TP=2+DFlash2 下使两 rank 接受不同草稿、KV 长度失步、输出乱码；属加证据，不另占号。
- **INF-2254** += [ops-transformer#8978](https://gitcode.com/cann/ops-transformer/issues/8978)：该机制的修复单，A2/A3、CANN 9.3.0 复现（LSE 均 16777216 时 1.5 变 3），与 #6872 同机制不同来源。
- **INF-1398**（[vllm-ascend#19065](https://github.com/vllm-project/vllm-ascend/issues/19065)）：issue 已于 2026-11-28T12:15Z 关闭，维护者确认关联修复 PR（编号未在评论给出，发布状态未核实）。
- **INF-2444**（[vllm-ascend#21166](https://github.com/vllm-project/vllm-ascend/issues/21166)）：仍 open，仅 stale 机器人提示，无新根因。
- **INF-1432**（[triton-ascend#2457](https://github.com/triton-lang/triton-ascend/issues/2457)）：仍 open，维护者把上游指向 AscendNPU-IR#718；末条为 stale 提示，未给修复版本。
- **RAG 返工单**：`list-todos --scope inference` 1 条（`todo-88c8054d3f`，INF-2629 弱检索）。核对原 issue（sglang#53616）后在 `effect.detail` 补入“长提示/分块预填充续跑、输出数值整体偏大、生成质量静默变差、HTTP 200 无报错”，未超出原文证据；`done-todo` 返回 `ok: true`。

## 7. 留观 / 不收（完整 URL）

- 留观（读正文，证据不足以定静默影响）：[TRT-LLM#22996](https://github.com/NVIDIA/TensorRT-LLM/issues/22996)（`mergeAttnWithSoftmaxKernel` 原地统计量 WAR 竞争，PTX 符号执行报告、未在 GPU 观察到错值）；[ops-transformer#8961](https://gitcode.com/cann/ops-transformer/issues/8961)（KvRmsNormRopeCache BF16 FullNorm 分母 1 ULP 舍入，只给合成例、无任务影响证据）；[ops-transformer#8996](https://gitcode.com/cann/ops-transformer/issues/8996)（同算子 2–4% 死锁，属挂起类，待稳定复现）。
- 同机制/已收录，不另占号：[sglang#53615](https://github.com/sgl-project/sglang/issues/53615)=INF-2626；[flashinfer#9981](https://github.com/flashinfer-ai/flashinfer/issues/9981)=INF-2593；[vllm#70415](https://github.com/vllm-project/vllm/issues/70415)/[#70417](https://github.com/vllm-project/vllm/issues/70417)/[#70418](https://github.com/vllm-project/vllm/issues/70418)、[sglang#53617](https://github.com/sgl-project/sglang/issues/53617) 属 `_bias_kernel`/MTP shift/`_round_bf16` 族，11-27 日报已留观，本轮未见新证据。
- GIGO / 契约外：[ops-transformer#8986](https://gitcode.com/cann/ops-transformer/issues/8986)（`blockShapeY=4294967280` 触发 uint32 回绕）记入 `rejected.md` R.4；`aclnn*` 对 NaN prob、非法 dtype、空 dim 的少量契约外拒绝类（[ops-math#5364–#5369](https://gitcode.com/cann/ops-math/issues/5364)、[#5372](https://gitcode.com/cann/ops-math/issues/5372)/[#5376](https://gitcode.com/cann/ops-math/issues/5376)/[#5379](https://gitcode.com/cann/ops-math/issues/5379)、[ops-nn#10532](https://gitcode.com/cann/ops-nn/issues/10532)/[#10539](https://gitcode.com/cann/ops-nn/issues/10539)/[#10541](https://gitcode.com/cann/ops-nn/issues/10541)）不占号，其中空 tensor 不写出参族的可观测后果已在 11-27 批次覆盖。
- 纯训练域（归 training 库）：`cdist_grad` 精度批量失败（[ops-math#5358](https://gitcode.com/cann/ops-math/issues/5358)）、`group_norm_grad` Stage2Mode2 越界（[ops-nn#10516](https://gitcode.com/cann/ops-nn/issues/10516)）、`DynamicCV backward` FLA GDN/KDA 误编译（[triton-ascend#3171](https://github.com/triton-lang/triton-ascend/issues/3171)）——均为 `*_grad`/反向核，本轮不新建 `INF-*`。
- 测试资产假绿（记入 `blindspots.md` IB.1）：[ops-transformer#8969](https://gitcode.com/cann/ops-transformer/issues/8969)（`compare_two_way` 全 NaN 判通过）、[#8974](https://gitcode.com/cann/ops-transformer/issues/8974)（GroupedMatmulAdd FP16 golden 提前舍入）。

## 8. 未覆盖范围

- NPU：1,686 条 issue 中只有约 40 条读正文、12 条深读；余下 1,600+ 条仅标题/关键词分类，2,794 条 PR 仅标题分类。`cann/ops-nn` 的 CleanCode 批量单（#10571–#10604）、错误码整改单未逐条评估。
- GitHub：279 条唯一 issue 只有 16 条拉了正文/关键评论；`vllm._custom_ops` stride 族（#70375–#70383）、Mamba 状态族（#70066/#70408/#70425）、tt-metal LLK/tt-train 大片候选仍为标题级。
- arXiv：3 组短语查询各取 6/10/8 条，未覆盖全库；新论文只读标题/摘要。
- 全部 16 条为报告者自述 + 正文/源码定位（NPU 条目含 sanitizer、双卡 fixture、FX 复现），未在本地复现，`confidence: documented`；未外推到其他机型/版本。

## 9. 写入与校验

- 新增 16 条：**INF-2631–INF-2646**，均 `pending_audit`（编目 pending 合计 16），交 2026-11-29 02:00 UTC 审计。
- 更新 2 条（INF-1445、INF-2254 加证据+注记）、回访 3 条（INF-1398/2444/1432 加注记）、返工单 1 条核销。
- `blindspots.md` 新增 IB.1 一条；`rejected.md` 新增 R.4 一条。
- `catalog_tool.py build` 成功生成 `views/`（CATALOG.zh.md、fault_catalog.csv、fault_catalog.xlsx）。
- `catalog_tool.py validate` 返回 `ok: true`：entries **2646**、patterns **213**、errors 0、warnings 57、pending_audit 16。
- Git：提交 `016e084`（`daily scan 2026-11-28: inference`）承载本次全部条目与日报；其后仅修正本节文字的文档提交不改变内容。每次 `git push origin HEAD:main` 均成功，推送后 `git ls-remote origin refs/heads/main` 与本地 `HEAD` 相同、`git status` 干净（最终 SHA 见 `git log -1`）。
- `git diff --cached --check` 对 Markdown/源码/条目 YAML 为 0 问题；`catalog/id_registry.tsv` 的新增行带工具固定写入的行尾制表符（该文件全部新式行皆如此，属工具格式，未手改）。
- 消费水位：`collect.py mark-consumed --scope inference --until 2026-11-28T23:00:12Z` 返回 `complete: true`，cursor `2026-11-27T23:00:12Z → 2026-11-28T23:00:12Z`。

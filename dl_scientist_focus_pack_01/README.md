# Deep Learning Scientist Focus Pack 01

这组题是下一组学习计划，专门补你刚点名的几个主题：

- ViT
- RoPE
- einops tensor layout / pack-rearrange fluency
- FlashAttention
- tensor parallel
- FSDP
- Transfusion
- data loader
- parallel processing

为什么现在做这组：

- `practice-review-log.md` 里已经暴露出几个稳定薄弱点：`shape contract`、`broadcast/mask`、`gather/scatter`、`dtype/device`、以及系统题里的边界条件。
- 现有题库已经有基础版 `RoPE`、基础 data loader、distributed sampler、collective cost、KV cache、MoE router、以及 timed mock 里的 blockwise attention / vocab parallel CE / ZeRO-FSDP memory estimator。
- 下一组不应该重复这些基础题，而应该把相同风险迁移到更贴近面试现场的新场景里。

## 建议顺序

0. `00_einops_pattern_warmup.py` 15-20 min
1. `01_vit_patchify_einops_style.py` 25-35 min
2. `02_vit_2d_rope.py` 35-45 min
3. `03_packed_multimodal_dataloader.py` 35-45 min
4. `04_flash_attention_varlen.py` 50-65 min
5. `05_tensor_parallel_swiglu.py` 40-50 min
6. `06_fsdp_flat_param_sharding.py` 40-50 min
7. `07_transfusion_segment_masks.py` 35-45 min
8. `08_pipeline_parallel_schedule.py` 35-45 min

## 这组题的设计意图

- `00` 先把 `einops` 的四个高频原语过一遍：`rearrange / repeat / reduce / einsum`。
- `01-02` 先把视觉 token layout 和 vision-side positional encoding 做扎实。
- 这组题默认可以直接依赖 `einops`，尤其是 `01`，建议优先用 `rearrange` 写到位，而不是手搓多段 `view/permute`.
- `03-04` 把 `einops.pack/unpack`、packed batch、`cu_seqlens`、varlen attention 串起来，避免只会写 padding 版。
- `05-06` 进入并行训练核心：tensor parallel 的本地算子语义，以及 FSDP flat parameter / shard 思维。
- `07` 用 Transfusion 风格 mask 逼你处理混合 segment 的 attention contract。
- `08` 把并行系统问题拉回调度层，练 pipeline / bubble / stage occupancy。

## 每题做完后统一自查

- shape 是否和题面完全一致
- dtype / device 是否被无意中改掉
- mask 语义是否真的符合 contract，而不只是样例通过
- 有没有 leaf tensor inplace、错误广播、或 silently wrong gather/scatter
- 是否有一个最小 reference 可以对拍

## 建议节奏

- 第 1 天：`00-02`
- 第 2 天：`03`
- 第 3 天：`04`
- 第 4 天：`05-06`
- 第 5 天：`07-08`

如果你想把这组做成 mock round，推荐顺序是 `04 -> 05 -> 07 -> 06 -> 08`。

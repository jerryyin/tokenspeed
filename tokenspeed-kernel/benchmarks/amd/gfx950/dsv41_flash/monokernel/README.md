# DeepSeek V4.1 decode monokernel launch benches

Standalone single-GPU benches of the DeepSeek V4.1 gfx950 decode monokernel
launches (`tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/`). Like
`../../muse_spark/monokernel/`, they time a persistent launch directly rather
than through the JSON benchmark harness: a launch needs the mailbox scratch and
a step tag per launch.

- `k1_bench.py`: the K1 launch of an SWA layer (mHC seam + attention front,
  `k1.k1_kernel`) against the regular kernels it replaces, both as CUDA graph
  replays with layer weights rotating, after a bit-for-bit check of one layer;
  `--trace` adds each stage's span from one traced launch; `--world 2` takes
  a TP2 rank's 32 heads. Enablement numbers for iteration, not claims. Its
  docstring shows how to run it.
- `k2_bench.py`: the K2 launches at TP4 (`--part attn` and `--part
  moe-chained` also at TP2, `--world 2`) against the regular kernels they
  replace, as CUDA graph replays with layer inputs rotating, after a
  bit-for-bit check of one layer: `--part attn` runs the chained
  attention -> `wo_a` -> `wo_b` -> in-kernel all-reduce -> FFN mHC seam launch
  on `--world` GPUs (one process a rank, Iris all-reduce on the regular side),
  `--part shared` the shared-expert launch on one GPU, `--part moe` the
  stand-alone MoE launches (router -> shared expert -> routed experts with
  the shared join and the in-kernel MoE all-reduce) on `--world` GPUs
  against the regular MoE block (router, shared expert, routed MXFP4 MoE,
  `torch.add`, Iris all-reduce), with each part timed alone, `--trace`
  spans of the experts launch and its tile / prefetch probes;
  `--part moe-chained` the served K2 with the MoE chained
  (`attn_wo_plan(moe=True)`) against the step-4 K2 followed by the regular
  MoE block on `--world` GPUs (`chained_saving_us` per layer, layer 0 bit for bit
  first, `--trace` spans of the chained launch). Inputs and
  references are the GPU tests' own. Enablement numbers, not claims.
  `--att-dispatch` prints the dispatch ordinals of the launches to trace
  with ATT (`--part attn`, `moe`, and `moe-chained`, whose `attn_wo_kernel`
  ordinals count the chained build alone: rocprofv3 counts per code object,
  and the step-4 K2 is another build); `att_experts_stages.json` is the experts launch's stage rules
  for the toolkit's `profiling/att_analyze.py --stages`, and `att_k2_stages.json`
  the K2 attention launch's (`attn_wo_kernel`: attention split and combine,
  wo_a with its quant, wo_b with its sum, the peer puts and reduce, the FFN
  seam; mailbox polls are sync). `--summarize
  FILE...` tabulates its JSON lines without a GPU; `--summarize-trace
  FILE... [--trace-stages NAME...] [--trace-origin STAGE]` tabulates their
  `--trace` stamps per stage (medians over the runs of the first and last
  wave's START, READY and END, the START-to-READY and READY-to-END spans and
  the stage's window), also without a GPU. Its docstring shows how to run it.
- `k2i_bench.py`: the K2i launch (an index source's score and selection,
  `k2i.k2i_kernel`) against the regular gfx950 index path after the query
  projection (pack, scorer, split select, block maxima and block select) on
  one GPU, for Full, candidate-source and Reindex layers at `--contexts`
  (110k and 380k by default) and `--rows` (1, 6, 12), as CUDA graph replays
  with `--layers` index layers rotating, after an exact check of layer 0's
  selections; `--trace` adds K2i's per-stage spans. Inputs are the GPU
  test's. Enablement numbers, not claims. Its docstring shows how to run it.
- `decode_step_bench.py`: the served decode round at TP4 (or `--tp 2`) on
  the checkpoint,
  one headless engine with and one without `--decode-monokernel` (built with
  `test/runtime/test_deepseek_v41_monokernel_decode.py`'s `engine_args`),
  timed from the driver's per-chunk receive times (`WireDriver`'s
  `Completion.chunk_times`); `--summarize FILE...` tabulates its JSON lines
  without a GPU. Enablement numbers, not claims. Its docstring shows how to
  run it.

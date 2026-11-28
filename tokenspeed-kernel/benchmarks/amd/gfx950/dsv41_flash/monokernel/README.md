# DeepSeek V4.1 decode monokernel launch benches

Standalone single-GPU benches of the DeepSeek V4.1 gfx950 decode monokernel
launches (`tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/`). Like
`../../muse_spark/monokernel/`, they time a persistent launch directly rather
than through the JSON benchmark harness: a launch needs the mailbox scratch and
a step tag per launch.

- `k1_bench.py`: the K1 launch of an SWA layer (mHC seam + attention front,
  `k1.k1_kernel`) against the regular kernels it replaces, both as CUDA graph
  replays with layer weights rotating, after a bit-for-bit check of one layer;
  `--trace` adds each stage's span from one traced launch. Enablement numbers
  for iteration, not claims. Its docstring shows how to run it.

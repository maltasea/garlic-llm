# Task: Faster decoding

  id: RKR8IVd10101  
  status: open  

## Goal
More tokens/s from the API server on the PS4 Pro. Measured 2026-11-14 (server-only app, 400-token reply, streamed):
37–38 tok/s at T=0 and T=0.7 (MTP head on, K=2, Pro mode). Rough ceiling: 4.07 GB of weights per verify pass at
the Pro's ~218 GB/s ≈ 53 passes/s, × ~1.6 tokens kept per pass ≈ 85 tok/s (estimate, not measured).

Already done: frame throttle while answering (26 → 29), Pro mode via param.sfo ATTRIBUTE 0x00800000 (29 → 33), no
frames while answering, one GPU submission less per cycle, spinning instead of sleeping on the GPU (→ 37–38).
Measured (the log's spec line per request): GPU 41.6 ms per verify + 4.2 ms per draft, 1.75–1.8 tokens per cycle, GPU
busy 99 % of the decode.
Tried, no gain: K=3, theta 0.3 / 0.7 / 0.9, sleeping 100 or 1000 µs between GPU checks (`/data/garlic_tune.txt`
"<K> <theta> <wait_us>", read before every request: no restart needed).

## Plan
1. **Kernels for 36 CUs.** A verify pass moves ~98 GB/s of the ~218 the Pro has: the product kernels are the limit.
   Measured 2026-11-26 (swar tune lines, 4B shapes, n=1): a plain flat read of the same weights reaches ~142 GB/s
   (18432x2560 0.166 ms, 2560x9216 0.083, 10240x2560 0.092); the SWAR kernels move 130–139 GB/s (weights + scales),
   so they are at 92–97 % of that. Prefetching the next block (two register sets) gave nothing. The gap to 98 GB/s per
   pass is outside the products (other kernels, gaps between dispatches); ~218 is not reachable with this read.
   Per kernel (2026-11-27, qwen3.5-4b, 197 verify passes of 3 tokens, 27.6 ms each; `/data/garlic_prof.txt` present =
   a time per kernel in the log after each request): products 19.4 ms (122 GB/s: gate/up 6.7 at 127, the 2560-row
   ones split-K 4 5.6 at 109, lm_head 3.1 at 117, in-proj 3.1 at 136); spec_accept 2.4 ms (one group of 256 over the
   vocabulary); delta_rows_v 2.2 (32 groups); rmsnorm 0.8 + quant_x8 1.1 (130 dispatches); the rest ~1.6 ms in ~300
   small dispatches (~2.5 µs each at least). Candidates: spec_accept over many groups (~2 ms), the 2560-row and
   lm_head products to ~140 GB/s (~2 ms), rmsnorm and quant_x8 in one kernel (~1 ms).
   Done 2026-11-27: spec_accept over 64 groups (accept_max / _sum / _draw, then one thread decides): 2.4-2.8 ms ->
   0.08-0.21 ms; same decisions as the old kernel in 776 passes (T=0 and 0.7, both run side by side). qwen3.5-4b T=0:
   GPU 27.8 -> 25.7 ms per cycle, ~61 -> 69.5 tokens/s streamed (Garlic LLM 1.22).
   Tried 2026-11-27, no gain (Garlic LLM 1.23 test build, not kept): more waves and splits for the products (w16_s2,
   w16_s4, w8_s8, w16_s8). The tune picks w8_s8 for the 2560-row ones at 3 tokens (0.120 vs 0.130 ms), but in the
   verify pass they stay at 5.6 ms (sum_split 0.23 -> 0.40); 69.9 tokens/s. Wave count is not what holds the 3-token
   products at ~109 GB/s (1 token: ~140).
   Done 2026-11-27: rmsnorm and silu_mul write the products' int8 input themselves (rmsnorm_x8, silu_mul_x8: 97
   quant_x8 dispatches fewer per pass, the same bits: T=0 text identical to the old path in the same load). Verify pass
   25.3 -> 24.5 ms, 70.3 tokens/s (Garlic LLM 1.25). Left after it: delta_rows_v 2.2 ms on 32 groups.
   Tried 2026-11-27, no gain (Garlic LLM 1.26 test build, not kept; diff in wrk/kern/delta_split.diff): delta_rows_v
   over 4 groups per head (128 groups, the output norm in a second kernel): right (largest difference 5.7e-6 of values
   up to 25.8) but still 2.2 ms per pass, 47 us per dispatch. Not the group count: each token waits on ~28 group
   barriers (four 128-wide sums). Contract tests of the gate: 12/12 pass on 1.26 (2026-11-27, qwen3.5-4b; no 9B on
   the console).
   Kept 2026-11-27 (Garlic LLM 1.27): delta_rows_s, one wave per group, 2 per head (64 groups), thread = one state
   column with all 128 rows in registers, q / k by scalar loads (no sums across threads, only wave barriers), the
   output norm and quant_x8 in delta_norm_x8. Same output (largest difference 1.5e-5 of values up to 29, old kernel
   side by side). delta 2.2 -> 2.0 ms per pass, verify 24.5 -> 24.0 ms, 72.2 tokens/s in the engine (66.5 streamed,
   another text). Still ~42 us per dispatch: not the barriers; likely the 2 MB state read with 64 waves (unchecked).
   The next app build to install must be 1.28 or later (the console has 1.27).

## Gate
`/usr/bin/python3` speed script (streamed, 400 tokens, T=0 and T=0.7, three runs after a warm-up) beats the numbers
above; the contract tests in `wrk/openflow/.../project/tests` still pass.

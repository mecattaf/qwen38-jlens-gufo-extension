# Hardware and memory

Target: AMD Strix Halo, gfx1151, unified memory (the GPU and the CPU draw on the same pool). Label for every figure here:
**derived** (arithmetic from file sizes and the plan) or **assumed**; nothing in this file is measured on the device yet.

## Memory estimate (plan section 1.7)

| Part | Q8 (UD-Q8_K_XL) | Q4 (UD-Q4_K_XL) | Source |
| --- | --- | --- | --- |
| Base weights on the device | 29.30 GiB | 16.45 GiB | file sizes 31.46 GB and 17.66 GB, derived |
| Lens J, 63 x 5120 x 5120 binary16 | 3.08 GiB | 3.08 GiB | derived (uploaded lazily, all 63 resident by default) |
| Unembedding W_U, 248,320 x 5120 binary16 | 2.37 GiB | 2.37 GiB | derived |
| Readout scratch (256-row chunk: logits 0.24 GiB, hi/lo halves, y) | about 0.5 GiB | about 0.5 GiB | derived |
| Core runner arena and KV for a 512-token private executor | about 1 GiB | about 1 GiB | assumed |
| Device total | **about 36 GiB** | **about 23.5 GiB** | derived |

On the host side: the head is dequantized once to binary16 and held on the host as well (2.54 GB measured on the Q4 file,
cpu-tested), the lens file is memory-mapped (3.3 GB of page cache), and the pinned capture is 1.29 MB per token for 63 layers
(512 tokens: 0.66 GiB). On a unified-memory host these draw on the same pool, so plan for about 42 GiB (Q8) or 30 GiB (Q4) in
total [derived]. The host copy of the head could be freed after the device upload; it is not yet.

The kit memory preflight asks for MemAvailable; declare the real peak (about 45 GiB for Q8) and the production model must be
unloaded.

## Time estimate

| Step | Estimate | Source |
| --- | --- | --- |
| Head load (Q6_K to binary16) | 30 s cold over NFS, 1.2 s warm | measured on the Q4 file, cpu-tested |
| Base load | order of minutes over NFS (one hard drive on the file server) | assumed |
| Residual capture, all 64 layers | 13 prefill passes: about 2.5 s for 32 tokens, about 16.5 s for 512 tokens | derived from the repo's pass-cost formula (host change notes) |
| Readout of 2,016 rows (63 layers x 32 positions + anchor) | order of 1 to 3 s | assumed; two binary16 GEMMs per row |

One pass taps at most 5 layers because the executor's decode feature buffer holds five rows (`kMaxTargetLayerTaps`). A request
for a few layers (for example `[30,45,62,63]`) is one pass. A single-pass multi-layer capture is offered as a follow-up in the
host change.

## Lane and device rules

GPU jobs only through the kit (`docs/RECIPES.md`); the production model always wins; GPU and NPU jobs never run together.
CPU-only work over 16 GiB (the bf16 reference capture) uses the CPU lane.

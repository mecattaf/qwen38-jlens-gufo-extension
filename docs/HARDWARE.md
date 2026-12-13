# Hardware, memory and speed

Target: AMD Strix Halo, gfx1151, unified memory: the GPU and the CPU draw on the same pool. The figures below were
**measured** on 2026-12-13 (Linux 7.4-rc6, Gufo 0.41.0 and the patched v0.41.0 host) unless a row says **derived**. The kit
jobs are named; their files are under [evidence/](evidence/).

The CPU lane of the shared host was busy during every device job, so speed figures carry that load. Memory figures do not
depend on it.

## Memory (kit job `qwen38-lens-all-20261213T025956Z`)

GTT is the kernel's `mem_info_gtt_used` counter for the whole device, sampled by the job; 17 MB were in use before each step.
RSS is the server process's `VmHWM`.

| | Q8 (UD-Q8_K_XL), patched | Q4 (UD-Q4_K_XL), patched | Q4, stock host (anchor only) |
| --- | --- | --- | --- |
| GTT when the server is ready (base, unembedding, runner) | 34.57 GB | 20.77 GB | 20.77 GB |
| GTT after the 8 all-layer requests (all 63 lens matrices resident) | **38.77 GB** | **24.97 GB** | 21.52 GB (no lens matrix is uploaded) |
| Server peak RSS (host side: binary16 head copy, mapped lens pages, buffers) | 6.46 GB | 6.41 GB | 4.34 GB |
| `gufo decide` peak RSS | 6.34 GB | 6.30 GB | 4.39 GB |
| Loader's own report at load (`gpu_device_used_mib`) | 41,904 MiB | 28,744 MiB | 28,744 MiB |

The derived plan figure was about 36 GiB on the device for Q8 and 23.5 GiB for Q4. The measured GTT peaks are 36.1 GiB and
23.3 GiB. The lens matrices (63 x 50 MiB binary16) upload lazily, on the first request that needs each layer.

## Speed

| Measurement | Q8 | Q4 | Source |
| --- | --- | --- | --- |
| Server load, page cache warm (`load_completed elapsed_ms`) | 2.6 s | 3.8 s (patched), 2.5 s (stock) | serve logs, same job |
| One request, every layer (63 lens layers plus the anchor) and every position, 18 to 30 tokens, top 32 | mean **3.02 s** (2.74 to 3.26) | mean 3.08 s (2.72 to 3.95) | `timings.json`, same job |
| Rows per second over the 8 requests (12,352 rows) | **511** | 502 | same |
| Anchor-only request, every position, stock host | n/a | mean 0.27 s | same, `q4-stock` |
| Device readout alone (G1 probe), reference activations, 1,152 to 1,920 rows per prompt | 0.69 to 1.59 s per prompt once the lens is resident (the first prompt took 34 s while the lens was read in) | n/a | `qwen38-lens-small-20261213T022023Z`, `g1-probe.log` |
| `EncodeHiddenStates` for all 64 layers (13 prompt passes), 18 to 30 tokens, no lens | 2.8 to 3.1 s per prompt | 2.6 to 3.1 s per prompt | `qwen38-lens-g2-20261213T043145Z`, `*/capture.log` |
| First lens request in a process with the lens file not in the page cache | 40.4 s (lens read over the network inside the job) | 3.9 s (lens cached) | `decide.err`, same job |

The patched host captures at most 5 decoder layers per prompt pass. A request for all 64 layers therefore runs 13 passes, and
that dominates the 3 s per request. Asking for a few layers (for example `[30,45,62,63]`, one pass) is the fast path; it was
not timed separately. The host pull request offers a single-pass capture as a follow-up.

## Host change test (kit job `qwen38-lens-host-test-20261213T022347Z`)

`qwen_text_hidden_states_test` on the Q4 GGUF took about 200 s on the device, model load included. Peak GTT was 25.8 GB,
with two runners (contexts 4,096 and 8,192) and a session on the same weights.

## Lane and device rules

GPU jobs only through the kit ([RECIPES.md](RECIPES.md)). The production model always wins, and GPU and NPU jobs never run
together. Before a device job, read the weights once outside the lane (`cat <files> > /dev/null`): a job that reads them over
the network holds the GPU idle (deviation 5 in [STATUS.md](STATUS.md)).

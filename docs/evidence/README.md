# Device evidence, 2026-12-13

These are copies of the kit job files from the GPU host (AMD Strix Halo, gfx1151, Linux 7.4-rc6). Each directory is named
after its kit job (`$K/out/qwen38-lens-<name>`). Paths inside the files use the notation of [../RECIPES.md](../RECIPES.md):
`$K` is the kit, `$W` the work root, `$R` this extension's scratch, `$L` the weights directory. Large outputs (the full
served readouts, 37 MB each, and the activation arrays) stay on the GPU host; `served-excerpt.json` holds one prompt's last
position, top 5.

Every job has `status.json` (rc, peak GTT, minimum MemAvailable), `job.log`, `kernel.txt` (the kit's kernel-log scan, which
found no amdgpu reset, timeout or fault line) and `overlap`. `overlap` marks that the CPU lane was busy during the job:
parity results are unaffected, speed figures carry that load.

| Directory | Steps | What to read |
| --- | --- | --- |
| `small-20261213T022023Z` | device readout test; gate G1 | `hip-readout_hip_readout_test.log`; `g1-run_g1-compare.json` (recomputed off the lane from the job's `g1-readout.json` after the compare.py key fix, [STATUS](../STATUS.md) deviation 2); `g1-probe.log` |
| `host-test-20261213T022347Z` | the host change's Qwen HIP test (gufo-org/gufo#2001 on v0.41.0) | `host_test.log` |
| `all-20261213T025956Z` | Q8 and Q4 on the patched host, Q4 on the stock host | per part: `env.txt`, `timings.json`, `g3-compare.json`, `decide.out` (`gufo decide`: info and one lens request), `serve.log`, `readout.info.json`, `diagnose-extensions.json`; `q4-stock/stock-source-layer.json`. `summary.txt` reports rc=1 for the two patched parts: their G2 capture failed with the first capture tool ([STATUS](../STATUS.md) deviation 1). Their serve and G3 results are complete |
| `g2-20261213T043145Z` | gate G2, Q8 and Q4 | `q8/g2-compare.json`, `q4/g2-compare.json` (`g2_activations.mean_cosine_per_layer`; the file also rescored G3 from the earlier serve readout); `*/capture.log` (per-prompt encode time) |
| `url-smoke-20261213T044419Z` | install by URL of the published commit, then one GPU request per host | `*/install.log`, `*/diagnose-extensions.json` (run off the lane on the same stores), `*/lens.json`, `summary.txt` |
| `g2-20261213T034252Z` | gate G2, second capture attempt | `q8-capture.log`, `q4-capture.log`: the tool stopped at provider registration before any GPU work ([STATUS](../STATUS.md), "Gate G2") |

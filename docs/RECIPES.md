# Recipes: stage, build, test and run on the GPU host

Every command runs on the GPU host (gfx1151) unless it says otherwise. Notation:

```sh
W=/var/tmp/extension-tests            # work root on the GPU host (never /tmp: it is emptied at boot)
K=$W/gpu-kit                         # the job kit (gpu_job.sh, payloads/, out/)
R=$W/qwen38-jlens                    # this extension's scratch
I=$R/int                             # staging, builds, module stores
L=/opt/models/weights               # weights, read over NFS; never copy them
RT=runtime-test                      # the runtime-isolation wrapper (a private /run/user tree); on the host's PATH
```

Rules that apply to every step: stop if `$K/STOP` exists; builds one at a time under `flock -w 3600 $W/locks/build.lock`
(`-j24`, `MemoryMax=32G`, `df -h /nix` at least 40 GB free first); CPU tests under `$W/locks/ref.lock` (`MemoryMax=16G`);
GPU jobs only through the kit, one at a time, in the background; exit 75 or 76 from the kit means retry in a few minutes.
Nothing in this file may touch the production model service.

Weights on the Library (all present): `$L/gufoext-qwen38-27b-jacobian-lens/Qwen3.8-27B_jacobian_lens.pt`,
`$L/gufoext-qwen38-27b-ud-q8-k-xl-gguf/Qwen3.8-27B-UD-Q8_K_XL.gguf`, `$L/gufoext-qwen38-27b-ud-q4-k-xl-gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf`,
and for the reference only `$L/gufoext-qwen38-27b-bf16`.
Reference data (captured on the CPU lane, kept): `$R/ref/` (`h_fp32/<prompt>.npy`, `reference_readout.json`,
`final_logits_top32.json`, `MANIFEST.json`); how it was made: [EVALUATION.md](EVALUATION.md).

## 1. Stage and build (off the device lane)

Stage the checkout (from the machine that holds it; the staged copy is plain files, the clean clone below is the git route):

```sh
rsync -a --delete --exclude .git ./ <gpu-host>:$I/src/
```

Both hosts are built from one tree. The in-tree build needs the manifest key `gguf:qwen27` renamed in the staged copy only
(core's own `qwen` extension owns it; the SDK route keeps the real key); `tools/dev/build.sh` does the rename.

```sh
# in-tree builds of main against stock v0.41.0 and against v0.41.0-hidden-layers, CPU tests' binaries, the HIP test,
# the G1 probe; then SDK installs from a clean clone into two empty stores
REPO_URL=https://github.com/mecattaf/qwen38-jlens-gufo-extension \
  setsid nohup bash $I/src/tools/dev/locked-build.sh > $I/logs/locked-build.log 2>&1 < /dev/null &
```

`VARIANTS="stock hs"` (default), `SDK_INSTALL=0` skips the install, `DO_BUILD=0` skips the in-tree build.

| Result | Path |
| --- | --- |
| stock host, SDK | `$W/sdk/gufo-0.41.0/bin/gufo`, SDK `$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk` (set `GUFO_SDK_DIR` to it) |
| patched host, SDK | `$W/sdk/gufo-0.41.0-hslayers/bin/gufo`, SDK `$W/sdk/gufo-0.41.0-hslayers-sdk/lib/gufo/sdk` |
| module store, stock | `$I/modules-stock/store` (with `HOME=$I/modules-stock/home`, `GUFO_EXTENSIONS_DIR=$I/modules-stock/store`) |
| module store, patched | `$I/modules-hslayers/store` (with `HOME=$I/modules-hslayers/home`, `GUFO_EXTENSIONS_DIR=$I/modules-hslayers/store`) |
| in-tree test and tool binaries, patched host | `$I/build-hs/extensions/build/qwen38_jlens/build/` (`qwen38_jlens_hip_readout_test`, `jlens_readout_probe`, the CPU tests) |
| in-tree binaries, stock host | `$I/build-stock/extensions/build/qwen38_jlens/build/` |
| the host change's Qwen HIP test (patched host tree) | `$R/host/build-v041/tests/models/qwen/qwen_text_hidden_states_test` |
| the G2 capture (patched host tree, see below) | `$R/host/build-v041/tests/models/qwen/qwen_hidden_states_dump` |

G2 capture tool. A standalone program cannot reach the in-tree Qwen text provider: nothing registers it outside a Gufo host,
and an external extension may not link the Qwen module. So `tools/host/qwen_hidden_states_dump.cpp` is built inside the
patched Gufo checkout, as one more Qwen HIP test executable. Add it locally, never to the pull request:

```sh
cp tools/host/qwen_hidden_states_dump.cpp $R/host/v041/tests/models/qwen/hip/
# in $R/host/v041/tests/models/qwen/CMakeLists.txt, after add_qwen_hip_test(qwen_text_hidden_states_test ...):
#   add_qwen_hip_test(qwen_hidden_states_dump tests/models/qwen/hip/qwen_hidden_states_dump.cpp "hip;gpu;qwen;external-model;manual")
cmake --build $R/host/build-v041 --target qwen_hidden_states_dump     # inside the checked dev shell, under build.lock
```

One SDK install by hand (one empty store):

```sh
M=$I/modules-hslayers; mkdir -p $M/home $M/store
$RT -- env HOME=$M/home GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-hslayers-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$M/store \
  $W/sdk/gufo-0.41.0-hslayers/bin/gufo extension install <clean clone of main> --yes
```

CPU tests (both builds, no GPU visible, 15 tests each; the model-backed ones read the Library files configured in `build.sh`):

```sh
bash $I/src/tools/dev/ctest.sh        # waits for ref.lock; logs in $I/logs/ctest-{stock,hs}.log
```

The tokenizer, head and real-file tests need `$R/tok/tokenizer.json` (the checkpoint's tokenizer) and `$R/qs/ref/qwen_head_q4.json`
(written by `tests/tools/qwen_head_reference.py` from the Q4 GGUF); `tests/tools/qwen_make_prompts.py` writes the interim prompt fixture.

## 2. Kit invocation form

```sh
cd $W
$RT --allow-gpu /dev/dri/renderD128 -- env WAIT=3600 [VAR=value ...] \
  bash --noprofile --norc $K/gpu_job.sh <step-id> $K/payloads/<step-id>.sh <max_seconds> <need_GiB>
```

Launch in the background and wait for the completion notice; a foreground call is cut after ten minutes and takes the job down.
Output: `$K/out/<step-id>-<utc>/{job.log,mem.tsv,status.json,kernel.txt,...}` plus what the payload writes. If `<out>/overlap`
exists the CPU lane was busy: parity is unaffected, speed numbers are not clean.

The payloads live in this repository under `tools/payloads/`; place them (copy, keep the names):

```sh
install -m 755 $I/src/tools/payloads/*.sh $K/payloads/
```

## 3. Hardware steps 1 to 8 (plan section 4; lane budget 75 minutes)

In the table, `...` stands for `$RT --allow-gpu /dev/dri/renderD128 -- env WAIT=3600`. Any `VAR=value` pairs follow
`WAIT=3600` and come before `bash --noprofile --norc $K/gpu_job.sh`. The 2026-12-13 run used three combined jobs to save lane
acquisitions; the single-step payloads remain for reruns.

| Steps | Id | Command | Passes when |
| --- | --- | --- | --- |
| 1 | (off lane) | section 1 above | both in-tree builds, both installs and the two ctest runs pass |
| 2, 4 | `qwen38-lens-small` | `... bash --noprofile --norc $K/gpu_job.sh qwen38-lens-small $K/payloads/qwen38-lens-small.sh 1200 16` | `hip-readout/hip_readout_test.log` ends in PASS (within 1e-3 of the double-precision reference). `g1-run/g1-compare.json`: top-1 >= 0.99, mean top-10 Jaccard >= 0.97, mean abs delta logprob of the reference top-1 <= 0.05 nat (all layers, all positions) |
| 3 | `qwen38-lens-host-test` | `... bash --noprofile --norc $K/gpu_job.sh qwen38-lens-host-test $K/payloads/qwen38-lens-host-test.sh 900 28` | `host_test.log` ends in "Qwen hidden-state checks passed." |
| 5 to 8 | `qwen38-lens-all` | `... MODSUFFIX=-v2 bash --noprofile --norc $K/gpu_job.sh qwen38-lens-all $K/payloads/qwen38-lens-all.sh 4200 42` | per part (`q8-hs`, `q4-hs`, `q4-stock`): `env.txt` (load, GTT, RSS), `timings.json`, `g3-compare.json` (G3), `decide.out` (`gufo decide`: info and one lens request), `stock-source-layer.json` (stock: the documented error). `MODSUFFIX` selects the module stores `modules-*-v2` |
| G2 | `qwen38-lens-g2` | `... READOUT_BASE=$K/out/<qwen38-lens-all dir> bash --noprofile --norc $K/gpu_job.sh qwen38-lens-g2 $K/payloads/qwen38-lens-g2.sh 1500 34` | `<q>/g2-compare.json`: mean cosine per layer, Q8 >= 0.98 at every layer |

Single-step forms: `qwen38-lens-hip-readout.sh` (300 s, 8 GiB), `qwen38-lens-g1.sh` (900 s, 16 GiB; `LAYERS=0,21,42,62,63
PROMPT_LIMIT=4` is the cut-line form), and `qwen38-lens-serve.sh` with `HOSTKIND=hs|stock QUANT=q8|q4 [DO_G2=0]`. For Q8 use
2400 s and 42 GiB; for Q4 use 1800 s and 28 GiB.

Gates and where they come from: [EVALUATION.md](EVALUATION.md). G2 passes at mean cosine >= 0.98 at every layer for Q8 (`g2-compare.json`);
G3 over layers 16 to 62: Q8 top-1 >= 0.85, mean top-10 Jaccard >= 0.70, anchor (layer 63) top-1 against the model's own final top-1 >= 0.95.
Relaxing a gate is allowed only with the measured numbers and the gate used stated in the registry pull request.

The compare invocations, by hand (all `python3 -I`, standard library plus numpy; the reference venv is `$W/venv/python/bin/python3`):

```sh
python3 -I tools/eval/compare.py --ref $R/ref --readout <out>/g1-readout.json                      # G1 (step 4)
python3 -I tools/eval/compare.py --ref $R/ref --readout <out>/readout.jsonl                        # G3 (steps 5, 7)
python3 -I tools/eval/compare.py --ref $R/ref --readout <out>/readout.jsonl --acts <out>/acts      # G2 + G3
```

Serving by hand (patched host, Q8), for debugging only (inside the kit for GPU use):

```sh
export HOME=$I/modules-hslayers/home GUFO_EXTENSIONS_DIR=$I/modules-hslayers/store GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-hslayers-sdk/lib/gufo/sdk
$W/sdk/gufo-0.41.0-hslayers/bin/gufo serve decision --model $L/gufoext-qwen38-27b-ud-q8-k-xl-gguf/Qwen3.8-27B-UD-Q8_K_XL.gguf \
  --lens $L/gufoext-qwen38-27b-jacobian-lens/Qwen3.8-27B_jacobian_lens.pt --host 127.0.0.1 --port 18771
python3 -I tools/eval/serve_prompts.py --url http://127.0.0.1:18771 --prompts tests/fixtures/prompts.json --out readout.jsonl --timings timings.json
```

## 4. After the hardware steps

Fill the measured numbers into README, QUALITY and STATUS (relabel `written`/`assumed` claims that ran as `measured`), publish
from a fresh single-commit history if `git log` names internal hosts or paths (STATUS says whether it does), tag `v0.1.0`, make
the repository public, compute the digest on a clean clone, write `extensions/qwen38_jlens.json` from `registry/qwen38_jlens.json`,
regenerate `index.json`, run `tools/registry.py check` and `verify qwen38_jlens`, and open one registry pull request that states the
host dependency (with the host PR link), the stock fallback, the measured gates and what was not run.

Install by URL, after the repository is public: `tools/dev/url-install.sh <commit>` installs the published commit into two
empty stores (patched and stock host) off the lane. Then `... bash --noprofile --norc $K/gpu_job.sh qwen38-url-smoke
$K/payloads/qwen38-url-smoke.sh 900 28` serves each store on the Q4 model and answers one lens request (patched: layers
20, 45, 62 and 63; stock: the anchor).

## 5. Regenerating fixtures

```sh
python3 -I tools/fixtures/make_synthetic_lens.py             # tests/fixtures/*.pt (numpy only)
build/qwen38_jlens_core_contract_test --write-golden         # rewrites tests/golden/ after a deliberate contract change
python3 -I tools/reference/make_prompts.py                   # prompts.json (needs the checkpoint's tokenizer files)
```

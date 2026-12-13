# Recipes: jlens-core (CPU only)

All commands run on compute-host under the locks from the night rules. `$SDK` is
`/var/tmp/extension-tests/sdk/gufo-0.41.0-sdk/lib/gufo/sdk`.

## Regenerate the fixtures (any host with numpy)

    python3 -I tools/fixtures/make_synthetic_lens.py          # writes tests/fixtures/
    build/jlens_contract_test --write-golden                   # rewrites tests/golden/ after a deliberate contract change

## Build and run the CPU tests

    flock -w 3600 /var/tmp/extension-tests/locks/build.lock systemd-run --user --scope -q -p MemoryMax=32G -- \
      bash -c 'cmake -S tests -B build -G Ninja -DJLENS_SDK_INCLUDE_DIRS="$SDK/include;$SDK/public-include" && cmake --build build -j24'
    flock -w 3600 /var/tmp/extension-tests/locks/ref.lock systemd-run --user --scope -q -p MemoryMax=16G -- \
      ~/.local/bin/runtime-test -- ctest --test-dir build --output-on-failure

The scripted form is `/tmp/extension-work/results/jlens-core-build.sh [lens.pt]`.

## Real-file check (3.3 GB, read over NFS, two storages hashed)

    build/jlens_real_file_test /opt/models/weights/gufoext-qwen38-27b-jacobian-lens/Qwen3.8-27B_jacobian_lens.pt --expect 63 5120

Measured on compute-host (2026-12-13): 63 layers (0..62), d_model 5120, n_prompts 1000,
sha256 of `data/0` ffffe7356181828c08715aaa8575644d733ad3160e914540faaad6b0bc9b4a2f,
of `data/62` 760acbc78512294b482f44ed486d5c076bf743f03279721259ac6480b4ed75e6.

It prints the layer count, d_model, n_prompts and the sha256 of the first and
last storages (`data/0` and `data/62`); the hashes can be compared with the
git-lfs `sha256` of the file's entries only through the archive, so they are
recorded in the results file instead of `models.lock.json` (which pins the
whole file).

## Using the sources from the extension

`src/jlens/{pt_reader,lens,contract}.cpp` belong in the provider target;
`readout_ref.cpp` belongs in test targets only. Includes are `"src/jlens/..."`
relative to the repository root; the only gufo header is `<gufo/ext/json.hpp>`.

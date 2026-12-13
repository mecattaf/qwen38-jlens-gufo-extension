# SPDX-License-Identifier: Apache-2.0
"""Write the synthetic jacobian-lens fixtures used by the jlens-core tests.

Run:  python3 -I tools/fixtures/make_synthetic_lens.py [OUT_DIR]
(default OUT_DIR is tests/fixtures next to this repo's tools/ directory).

Needs numpy only. torch is not installed on the build hosts, so the `.pt`
files are hand-built archives that follow what torch.save writes: a zip of
stored entries named `<name>/data.pkl`, `<name>/byteorder`,
`<name>/data/<key>`, `<name>/version`, `<name>/.format_version`,
`<name>/.storage_alignment`, storages aligned to 64 bytes through a local
extra field, and a pickle (protocol 2) holding
{"J": {layer: torch._utils._rebuild_tensor_v2(...)}, "n_prompts", "source_layers", "d_model"}.

Outputs are deterministic and committed:
  lens_synth.pt          d=16, layers 0..2, zip32
  lens_synth_zip64.pt    the same lens with a forced zip64 archive and memo
                         indices above 255 (LONG_BINPUT / LONG_BINGET)
  lens_synth_single.pt   one layer; SETITEM / APPEND forms
  synth_case.json        the lens matrices, head (vocab 50), activations and
                         the numpy readout the C++ reference must match
  neg_*.pt, neg_cases.json   files the reader must refuse, with the message
                         fragment each refusal must contain
"""
import json
import os
import struct
import sys
import zlib

import numpy as np

D = 16
VOCAB = 50
LAYERS = [0, 1, 2]
ANCHOR = 3
EPS = 1e-6
N_PROMPTS = 7
TOP_K = 50


# ---- pickle emitter (protocol 2, the opcodes torch.save uses) ----------------
class Pk:
    def __init__(self, memo_start=0, compact=False):
        self.b = bytearray(b"\x80\x02")
        self.next = memo_start
        self.globals = {}
        self.compact = compact

    def put(self):
        i = self.next
        self.next += 1
        self.b += (b"q" + bytes([i])) if i < 256 else (b"r" + struct.pack("<I", i))

    def get(self, i):
        self.b += (b"h" + bytes([i])) if i < 256 else (b"j" + struct.pack("<I", i))

    def int(self, v):
        if 0 <= v < 256:
            self.b += b"K" + bytes([v])
        elif 0 <= v < 65536:
            self.b += b"M" + struct.pack("<H", v)
        else:
            self.b += b"J" + struct.pack("<i", v)

    def str(self, s, memo=True):
        e = s.encode()
        self.b += b"X" + struct.pack("<I", len(e)) + e
        if memo:
            self.put()

    def glob(self, mod, name):
        key = (mod, name)
        if key in self.globals:
            self.get(self.globals[key])
            return
        self.globals[key] = self.next
        self.b += b"c" + mod.encode() + b"\n" + name.encode() + b"\n"
        self.put()

    def tuple_ints(self, vals):
        for v in vals:
            self.int(v)
        self.b += {1: b"\x85", 2: b"\x86", 3: b"\x87"}.get(len(vals), b"t")
        if len(vals) > 3:
            raise ValueError("only short tuples are used")
        self.put()

    def false(self):
        self.b += b"\x89"

    def true(self):
        self.b += b"\x88"

    def tensor(self, storage_glob, key, numel, shape, stride, offset=0):
        self.glob("torch._utils", "_rebuild_tensor_v2")
        self.b += b"("  # MARK for the argument tuple
        self.b += b"("  # MARK for the persistent id tuple
        self.str("storage")
        self.glob(*storage_glob)
        self.str(key)
        self.str("cpu")
        self.b += b"J" + struct.pack("<i", numel)
        self.b += b"t"
        self.put()
        self.b += b"Q"  # BINPERSID
        self.int(offset)
        self.tuple_ints(shape)
        self.tuple_ints(stride)
        self.false()
        self.glob("collections", "OrderedDict")
        self.b += b")R"
        self.put()
        self.b += b"t"
        self.put()
        self.b += b"R"
        self.put()

    def dict_start(self):
        self.b += b"}"
        self.put()

    def list_ints(self, vals):
        self.b += b"]"
        self.put()
        if self.compact and len(vals) == 1:
            self.int(vals[0])
            self.b += b"a"
        else:
            self.b += b"("
            for v in vals:
                self.int(v)
            self.b += b"e"

    def stop(self):
        self.b += b"."
        return bytes(self.b)


def build_pickle(tensors, source_layers, d_model, n_prompts, memo_start=0, compact=False,
                 extra_int=None):
    """tensors: {layer: dict(key, numel, shape, stride, offset, glob)}"""
    p = Pk(memo_start, compact)
    p.dict_start()
    p.b += b"("
    p.str("J")
    p.dict_start()
    if compact and len(tensors) == 1:
        (layer, t), = tensors.items()
        p.int(layer)
        p.tensor(t["glob"], t["key"], t["numel"], t["shape"], t["stride"], t["offset"])
        p.b += b"s"
    else:
        p.b += b"("
        for layer, t in tensors.items():
            p.int(layer)
            p.tensor(t["glob"], t["key"], t["numel"], t["shape"], t["stride"], t["offset"])
        p.b += b"u"
    p.str("n_prompts")
    if extra_int == "long1":
        p.b += b"\x8a\x01" + bytes([n_prompts])  # LONG1: not in the allowed set
    else:
        p.int(n_prompts)
    p.str("source_layers")
    p.list_ints(source_layers)
    p.str("d_model")
    p.int(d_model)
    p.b += b"u"
    return p.stop()


# ---- zip writer (stored or deflated entries, optional forced zip64) ----------
def zip_bytes(entries, zip64=False):
    """entries: list of (name, data, method). Deterministic, no timestamps."""
    out = bytearray()
    central = []
    for name, data, method in entries:
        nb = name.encode()
        comp = data
        if method == 8:
            c = zlib.compressobj(9, zlib.DEFLATED, -15)
            comp = c.compress(data) + c.flush()
        crc = zlib.crc32(data) & 0xFFFFFFFF
        off = len(out)
        z64 = b""
        if zip64:
            z64 = struct.pack("<HHQQ", 1, 16, len(data), len(comp))
        # torch aligns the data to 64 bytes through a padding extra field
        base = off + 30 + len(nb) + len(z64)
        pad = (-(base + 4)) % 64
        extra = z64 + b"FB" + struct.pack("<H", pad) + b"Z" * pad
        sizes = (0xFFFFFFFF, 0xFFFFFFFF) if zip64 else (len(comp), len(data))
        out += struct.pack("<IHHHHHIIIHH", 0x04034B50, 45 if zip64 else 20, 0, method, 0, 0x21,
                           crc, sizes[0], sizes[1], len(nb), len(extra))
        out += nb + extra + comp
        central.append((nb, method, crc, len(comp), len(data), off))
    cd_off = len(out)
    for nb, method, crc, csize, usize, off in central:
        if zip64:
            x = struct.pack("<HHQQQ", 1, 24, usize, csize, off)
            fields = (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
        else:
            x = b""
            fields = (csize, usize, off)
        out += struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 45 if zip64 else 20, 45 if zip64 else 20,
                           0, method, 0, 0x21, crc, fields[0], fields[1], len(nb), len(x), 0, 0, 0,
                           0, fields[2])
        out += nb + x
    cd_size = len(out) - cd_off
    n = len(central)
    if zip64:
        e64 = len(out)
        out += struct.pack("<IQHHIIQQQQ", 0x06064B50, 44, 45, 45, 0, 0, n, n, cd_size, cd_off)
        out += struct.pack("<IIQI", 0x07064B50, 0, e64, 1)
        out += struct.pack("<IHHHHIIH", 0x06054B50, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFFFFFF,
                           0xFFFFFFFF, 0)
    else:
        out += struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, n, n, cd_size, cd_off, 0)
    return bytes(out)


def pt_archive(name, pkl, storages, zip64=False, byteorder=b"little", compress=()):
    """storages: {key: bytes}; compress: keys stored deflated."""
    e = [(f"{name}/data.pkl", pkl, 0), (f"{name}/.format_version", b"1", 0),
         (f"{name}/.storage_alignment", b"64", 0), (f"{name}/byteorder", byteorder, 0)]
    for k, v in storages.items():
        e.append((f"{name}/data/{k}", v, 8 if k in compress else 0))
    e += [(f"{name}/version", b"3\n", 0), (f"{name}/.data/serialization_id", b"0" * 40, 0)]
    return zip_bytes(e, zip64)


# ---- the numpy reference -------------------------------------------------------
def f16_bits(a):
    return a.astype("<f2").view("<u2")


def readout(Jf, head, h, layers, positions, scale, cap, anchor):
    """Float64 reference in plan 1.6 order. Returns rows sorted by logit."""
    rows = []
    for li, layer in enumerate(layers):
        for pos in positions:
            x = h[pos, li].astype(np.float64)
            y = x if layer == anchor else Jf[layer].astype(np.float64) @ x
            y = y / np.sqrt(np.mean(y * y) + head["eps"]) * head["norm_weight"].astype(np.float64)
            y = y * scale
            z = head["U"].astype(np.float64) @ y
            if cap > 0:
                z = cap * np.tanh(z / cap)
            m = z.max()
            lse = m + np.log(np.exp(z - m).sum())
            order = np.argsort(-z, kind="stable")[:TOP_K]
            rows.append({"layer": layer, "position": pos, "ids": [int(i) for i in order],
                         "logits": [float(z[i]) for i in order],
                         "logprobs": [float(z[i] - lse) for i in order]})
    return rows


def make_case(seed):
    rng = np.random.default_rng(seed)
    J = {l: f16_bits((rng.standard_normal((D, D)) / np.sqrt(D)).astype(np.float16)) for l in LAYERS}
    Jf = {l: J[l].view("<f2").astype(np.float32) for l in LAYERS}
    U = f16_bits((rng.standard_normal((VOCAB, D)) * 0.7).astype(np.float16))
    head = {"norm_weight": (1 + 0.1 * rng.standard_normal(D)).astype(np.float32),
            "U": U.view("<f2").astype(np.float32), "eps": EPS}
    all_layers = LAYERS + [ANCHOR]
    rows_n = 5
    h = (rng.standard_normal((rows_n, len(all_layers), D)) * np.array([1, 2, 3, 4])[None, :, None]
         ).astype(np.float32)
    cases = []
    for name, layers, positions, scale, cap in [
            ("plain", all_layers, [1, 4], 1.0, 0.0),
            ("scaled_softcap", [3, 1], [0, 2, 4], 0.7, 30.0)]:
        # activation columns follow `layers` order
        idx = [all_layers.index(l) for l in layers]
        hc = h[:, idx, :]
        rows = readout(Jf, head, hc, layers, positions, scale, cap, ANCHOR)
        cases.append({"name": name, "layers": layers, "positions": positions,
                      "output_scale": scale, "logit_softcap": cap,
                      "h": [[[float(v) for v in vec] for vec in tok] for tok in hc], "rows": rows})
    return J, U, head, cases


def min_gap(cases):
    g = 1e9
    for c in cases:
        for r in c["rows"]:
            g = min(g, float(np.min(-np.diff(r["logits"]))))
    return g


def tensor_spec(key, shape=(D, D), stride=(D, 1), offset=0, numel=None, glob=("torch", "HalfStorage")):
    return {"key": key, "numel": D * D if numel is None else numel, "shape": shape, "stride": stride,
            "offset": offset, "glob": glob}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "..", "tests", "fixtures")
    os.makedirs(out, exist_ok=True)
    seed = 20261213
    while True:
        J, U, head, cases = make_case(seed)
        if min_gap(cases) > 1e-4:
            break
        seed += 1
    storages = {str(l): J[l].tobytes() for l in LAYERS}
    specs = {l: tensor_spec(str(l)) for l in LAYERS}

    def write(name, data):
        with open(os.path.join(out, name), "wb") as f:
            f.write(data)

    pkl = build_pickle(specs, LAYERS, D, N_PROMPTS)
    write("lens_synth.pt", pt_archive("lens_synth", pkl, storages))
    pkl64 = build_pickle(specs, LAYERS, D, N_PROMPTS, memo_start=250)
    write("lens_synth_zip64.pt", pt_archive("lens_synth_zip64", pkl64, storages, zip64=True))
    one = {2: tensor_spec("0")}
    write("lens_synth_single.pt", pt_archive(
        "lens_synth_single", build_pickle(one, [2], D, N_PROMPTS, compact=True), {"0": J[2].tobytes()}))

    case = {"d_model": D, "vocab": VOCAB, "source_layers": LAYERS, "anchor_layer": ANCHOR,
            "n_prompts": N_PROMPTS, "norm_eps": EPS, "seed": seed,
            "norm_weight": [float(v) for v in head["norm_weight"]],
            "unembed_f16_bits": [int(v) for v in U.reshape(-1)],
            "J_f16_bits": {str(l): [int(v) for v in J[l].reshape(-1)] for l in LAYERS},
            "cases": cases}
    with open(os.path.join(out, "synth_case.json"), "w") as f:
        json.dump(case, f, separators=(",", ":"))
        f.write("\n")

    # ---- files the reader must refuse -------------------------------------
    neg = []

    def bad(name, data, contains):
        write(name, data)
        neg.append({"file": name, "contains": contains})

    def base_pkl(**kw):
        return build_pickle(kw.pop("specs", specs), kw.pop("layers", LAYERS), D, N_PROMPTS, **kw)

    n = "neg"
    evil = base_pkl().replace(b"torch._utils\n_rebuild_tensor_v2", b"os\nsystem", 1)
    bad("neg_unknown_global.pt", pt_archive(n, evil, storages), "global 'os.system' is not allowed")
    bad("neg_compressed.pt", pt_archive(n, base_pkl(), storages, compress=("1",)), "is compressed")
    fspecs = dict(specs)
    fspecs[1] = tensor_spec("1", glob=("torch", "FloatStorage"))
    bad("neg_wrong_dtype.pt", pt_archive(n, base_pkl(specs=fspecs), storages),
        "torch.FloatStorage")
    short = dict(storages)
    short["1"] = storages["1"][:100]
    bad("neg_truncated_storage.pt", pt_archive(n, base_pkl(), short), "has 100 bytes, expected 512")
    good = pt_archive(n, base_pkl(), storages)
    bad("neg_truncated_file.pt", good[: len(good) * 6 // 10], "end of central directory not found")
    sq = dict(specs)
    sq[1] = tensor_spec("1", shape=(D, D // 2), stride=(D // 2, 1), numel=D * D // 2)
    bad("neg_not_square.pt", pt_archive(n, base_pkl(specs=sq), storages), "shape is not (16, 16)")
    st = dict(specs)
    st[1] = tensor_spec("1", stride=(1, D))
    bad("neg_stride.pt", pt_archive(n, base_pkl(specs=st), storages), "not contiguous")
    off = dict(specs)
    off[1] = tensor_spec("1", offset=16)
    bad("neg_offset.pt", pt_archive(n, base_pkl(specs=off), storages), "offset 16")
    miss = {l: specs[l] for l in (0, 1)}
    bad("neg_missing_layer.pt", pt_archive(n, base_pkl(specs=miss), storages),
        "source layer 2 has no matrix")
    bad("neg_big_endian.pt", pt_archive(n, base_pkl(), storages, byteorder=b"big"),
        "only little-endian")
    bad("neg_bad_opcode.pt", pt_archive(n, base_pkl(extra_int="long1"), storages),
        "opcode 0x8a is not supported")
    bad("neg_not_a_zip.pt", b"this is not a zip archive at all, only text\n" * 3,
        "end of central directory not found")
    with open(os.path.join(out, "neg_cases.json"), "w") as f:
        json.dump(neg, f, indent=1)
        f.write("\n")
    print(f"wrote fixtures to {out} (seed {seed}, min logit gap {min_gap(cases):.3g})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Writes a metadata-only GGUF (no tensors) that the core Qwen provider's
# gguf probe accepts: general.architecture=qwen35, embedding_length=5120.
# Used by the scaffold lookup test; it holds no weights and cannot be run.
import struct, sys

def s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b

def kv_str(k, v):
    return s(k) + struct.pack("<I", 8) + s(v)

def kv_u32(k, v):
    return s(k) + struct.pack("<I", 4) + struct.pack("<I", v)

kvs = [kv_str("general.architecture", "qwen35"),
       kv_str("general.name", "scaffold-probe"),
       kv_u32("qwen35.embedding_length", 5120)]
with open(sys.argv[1], "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)))
    for kv in kvs:
        f.write(kv)
    f.write(b"\0" * 32)  # alignment padding

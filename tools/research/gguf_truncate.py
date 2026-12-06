#!/usr/bin/env python3
"""Write the first N blocks of a published GGUF, with its embedding, final norm and head, using range requests.

Only the header and the kept tensors are downloaded, so a 32 GB GGUF can be benchmarked on a machine
with less disk or memory. Timing two depths (for example 6 and 3 blocks) with llama-bench separates
the cost of one block from the fixed cost of the embedding and head:

    python3 tools/research/gguf_truncate.py ggml-org/Qwen3-30B-A3B-Instruct-2507-Q8_0-GGUF \\
        c44c6e74a5f720e4f933d6e6fba8aa0b8f4e8a1d qwen3-30b-a3b-instruct-2507-q8_0.gguf 6 /tmp/trunc6.gguf
    taskset -c 0,1 llama-bench -m /tmp/trunc6.gguf -t 2 -p 0 -n 64

Tensor bytes are copied unchanged; only the tensor count, the `<arch>.block_count` value and the tensor
offsets are rewritten.
"""
import argparse
import struct
import sys

GGUF_MAGIC = b"GGUF"
# GGUF metadata value types: size in bytes for fixed-size types.
FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FORMATS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9


class RangeReader:
    """Reads a remote file with HTTP range requests through the Hugging Face client session."""

    def __init__(self, url, chunk=8 << 20):
        from huggingface_hub.utils import get_session
        self.url, self.session, self.chunk = url, get_session(), chunk
        self.buffer_start, self.buffer = 0, b""

    def fetch(self, start, length):
        response = self.session.get(self.url, headers={"Range": f"bytes={start}-{start + length - 1}"},
                                    follow_redirects=True, timeout=120)
        if response.status_code != 206:
            raise RuntimeError(f"range request answered {response.status_code}")
        if len(response.content) != length:
            raise RuntimeError(f"asked for {length} bytes, got {len(response.content)}")
        return response.content

    def read(self, offset, length):
        end = offset + length
        if not (self.buffer_start <= offset and end <= self.buffer_start + len(self.buffer)):
            self.buffer_start, self.buffer = offset, self.fetch(offset, max(length, self.chunk))
        return self.buffer[offset - self.buffer_start:end - self.buffer_start]


class Cursor:
    def __init__(self, reader, offset=0):
        self.reader, self.offset = reader, offset

    def take(self, n):
        data = self.reader.read(self.offset, n)
        self.offset += n
        return data

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64()).decode()

    def value(self, kind):
        if kind in FIXED:
            return struct.unpack(FORMATS[kind], self.take(FIXED[kind]))[0]
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            inner, count = self.u32(), self.u64()
            if inner in FIXED:
                self.take(FIXED[inner] * count)
                return None
            for _ in range(count):
                self.value(inner)
            return None
        raise ValueError(f"unknown GGUF value type {kind}")


def parse(reader):
    cur = Cursor(reader)
    if cur.take(4) != GGUF_MAGIC:
        raise ValueError("not a GGUF file")
    version, n_tensors, n_kv = cur.u32(), cur.u64(), cur.u64()
    kv_start = cur.offset
    meta, block_count_at = {}, None
    for _ in range(n_kv):
        key = cur.string()
        kind = cur.u32()
        at = cur.offset
        meta[key] = cur.value(kind)
        if key.endswith(".block_count"):
            block_count_at = (at, kind)
    kv_end = cur.offset
    tensors = []
    for _ in range(n_tensors):
        name = cur.string()
        dims = [cur.u64() for _ in range(cur.u32())]
        kind, offset = cur.u32(), cur.u64()
        tensors.append({"name": name, "dims": dims, "type": kind, "offset": offset})
    alignment = int(meta.get("general.alignment") or 32)
    data_start = -(-cur.offset // alignment) * alignment
    return {"version": version, "kv_start": kv_start, "kv_end": kv_end, "meta": meta,
            "block_count_at": block_count_at, "tensors": tensors, "alignment": alignment,
            "data_start": data_start}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo")
    parser.add_argument("revision", help="commit hash")
    parser.add_argument("filename")
    parser.add_argument("blocks", type=int)
    parser.add_argument("out")
    args = parser.parse_args(argv)
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    url = hf_hub_url(args.repo, args.filename, revision=args.revision)
    size = get_hf_file_metadata(url).size
    reader = RangeReader(url)
    info = parse(reader)
    arch = info["meta"].get("general.architecture")
    total = info["meta"].get(f"{arch}.block_count")
    if args.blocks > total:
        parser.error(f"the model has {total} blocks")
    ordered = sorted(info["tensors"], key=lambda t: t["offset"])
    ends = [t["offset"] for t in ordered[1:]] + [size - info["data_start"]]
    for tensor, end in zip(ordered, ends):
        tensor["span"] = end - tensor["offset"]  # data plus alignment padding, a multiple of the alignment

    def keep(name):
        return not name.startswith("blk.") or int(name.split(".")[1]) < args.blocks
    kept = [t for t in ordered if keep(t["name"])]

    kv = bytearray(reader.fetch(info["kv_start"], info["kv_end"] - info["kv_start"]))
    at, kind = info["block_count_at"]
    fmt = {4: "<I", 5: "<i", 10: "<Q", 11: "<q"}[kind]
    struct.pack_into(fmt, kv, at - info["kv_start"], args.blocks)
    infos, offset = bytearray(), 0
    for tensor in kept:
        name = tensor["name"].encode()
        infos += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(tensor["dims"]))
        infos += b"".join(struct.pack("<Q", d) for d in tensor["dims"])
        infos += struct.pack("<IQ", tensor["type"], offset)
        offset += tensor["span"]
    head = GGUF_MAGIC + struct.pack("<IQQ", info["version"], len(kept), len(info["meta"])) + bytes(kv) + bytes(infos)
    pad = (-len(head)) % info["alignment"]
    copied = 0
    with open(args.out, "wb") as out:
        out.write(head + b"\0" * pad)
        for tensor in kept:
            start = info["data_start"] + tensor["offset"]
            remaining, position = tensor["span"], start
            while remaining:
                n = min(remaining, 256 << 20)
                out.write(reader.fetch(position, n))
                position += n
                remaining -= n
            copied += tensor["span"]
    print(f"{args.out}: {len(kept)} of {len(info['tensors'])} tensors, {args.blocks} of {total} blocks, "
          f"{copied / 1e9:.2f} GB copied from {args.repo}@{args.revision[:7]}", file=sys.stderr)


if __name__ == "__main__":
    main()

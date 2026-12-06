#!/usr/bin/env python3
"""Write the first N decoder layers of a pinned Hub checkpoint, with its embedding, final norm and head.

A truncated checkpoint has exactly the per-layer compute of the full model, so timing it at two
depths (for example 6 and 3 layers) separates the cost of one layer from the fixed cost of the
embedding and head. That measures a model too large for this machine's disk or memory:

    python3 tools/research/truncate_checkpoint.py Qwen/Qwen3-30B-A3B-Instruct-2507 \
        0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe 6 /tmp/trunc6
    python3 LLAMA_CPP/convert_hf_to_gguf.py /tmp/trunc6 --outtype q8_0 --outfile /tmp/trunc6-q8_0.gguf
    taskset -c 0,1 llama-bench -m /tmp/trunc6-q8_0.gguf -t 2 -p 0 -n 64

Only the shard files holding the kept tensors are downloaded. Pass --cache-dir to keep them out of the
default Hugging Face cache, and delete that directory afterwards.
"""

import argparse
import json
from pathlib import Path
import shutil

AUX = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
       "merges.txt", "special_tokens_map.json", "chat_template.jinja")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo")
    parser.add_argument("revision", help="commit hash")
    parser.add_argument("layers", type=int)
    parser.add_argument("out")
    parser.add_argument("--cache-dir")
    args = parser.parse_args(argv)
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError
    from safetensors import safe_open
    from safetensors.torch import save_file

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        return hf_hub_download(args.repo, name, revision=args.revision, cache_dir=args.cache_dir)

    for name in AUX:
        try:
            shutil.copy(fetch(name), out / name)
        except EntryNotFoundError:
            pass
    config = json.loads((out / "config.json").read_text())
    if args.layers > config["num_hidden_layers"]:
        parser.error(f"the model has {config['num_hidden_layers']} layers")
    config["num_hidden_layers"] = args.layers
    if "max_window_layers" in config:
        config["max_window_layers"] = min(config["max_window_layers"], args.layers)
    if isinstance(config.get("layer_types"), list):
        config["layer_types"] = config["layer_types"][:args.layers]
    if isinstance(config.get("mlp_only_layers"), list):
        config["mlp_only_layers"] = [layer for layer in config["mlp_only_layers"] if layer < args.layers]
    (out / "config.json").write_text(json.dumps(config, indent=1))

    def keep(name):
        return not name.startswith("model.layers.") or int(name.split(".")[2]) < args.layers

    weight_map = json.loads(Path(fetch("model.safetensors.index.json")).read_text())["weight_map"]
    tensors = {}
    for file in sorted({f for name, f in weight_map.items() if keep(name)}):
        with safe_open(fetch(file), "pt") as handle:
            for name in handle.keys():
                if keep(name):
                    tensors[name] = handle.get_tensor(name).clone()
    save_file(tensors, out / "model.safetensors", metadata={"format": "pt", "source": f"{args.repo}@{args.revision}",
                                                            "layers": str(args.layers)})
    print(f"wrote {len(tensors)} tensors for layers 0-{args.layers} to {out}")


if __name__ == "__main__":
    main()

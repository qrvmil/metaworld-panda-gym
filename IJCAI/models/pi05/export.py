"""Stream the original OpenPI Orbax checkpoint into frozen BF16 tensors.
Reads one matrix family at a time. No random initialisation, no HF model download.
"""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import tensorstore as ts
import torch
from safetensors.torch import save_file


class Export:
    def __init__(self, path, dest):
        self.dest = dest
        dest.mkdir(exist_ok=True, parents=True)
        self.spec = dict(driver="ocdbt", base=path.resolve().as_uri() + "/")
        keys = {k.decode().split("/")[0] for k in ts.KvStore.open(self.spec).result().list().result()}
        self.suffix = ".value" if all(k.endswith(".value") for k in keys) else ""
        self.used = set()
        self.sizes = {}

    def fetch(self, name):
        key = "params." + name + self.suffix
        self.used.add(key)
        z = ts.open(dict(driver="zarr", kvstore=self.spec, path=key), open=True).result()
        a = ts.cast(z, ts.bfloat16).read().result()
        return torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16)

    def put(self, fname, d):
        path = self.dest / (fname + ".safetensors")
        tmp = path.with_suffix(".partial")
        save_file(d, tmp)
        tmp.replace(path)
        self.sizes[fname] = sum(v.numel() for v in d.values())
        print(fname, self.sizes[fname], flush=True)

    def run(self):
        def img(name):
            return self.fetch("PaliGemma.img." + name)

        def enc(name):
            return img("Transformer.encoderblock." + name)

        data = {
            "patch": img("embedding.kernel").permute(3, 2, 0, 1).contiguous(),
            "patch_b": img("embedding.bias"),
            "pos": img("pos_embedding"),
            "norm": img("Transformer.encoder_norm.scale"),
            "norm_b": img("Transformer.encoder_norm.bias"),
            "head": img("head.kernel").T.contiguous(),
            "head_b": img("head.bias"),
        }
        for j in (0, 1):
            data[f"n{j}"] = enc(f"LayerNorm_{j}.scale")
            data[f"n{j}_b"] = enc(f"LayerNorm_{j}.bias")
            data[f"f{j}"] = enc(f"MlpBlock_0.Dense_{j}.kernel").mT.contiguous()
            data[f"f{j}_b"] = enc(f"MlpBlock_0.Dense_{j}.bias")
        att = "MultiHeadDotProductAttention_0."
        for name in ("query", "key", "value", "out"):
            mat = enc(att + name + ".kernel")
            data[name] = mat.reshape(27, 1152, 1152).mT.contiguous()
            data[name + "_b"] = enc(att + name + ".bias").reshape(27, 1152)
        for key in ("", "_b"):
            data["qkv" + key] = torch.cat([data.pop(n + key) for n in ("query", "key", "value")], 1)
        self.put("vision", data)
        del data, mat
        gc.collect()
        ll = "PaliGemma.llm."
        self.put(
            "embedding",
            {
                "embed": self.fetch(ll + "embedder.input_embedding"),
                "final": self.fetch(ll + "final_norm.scale"),
            },
        )
        small = {}
        for lin in (
            "action_in_proj",
            "action_out_proj",
            "time_mlp_in",
            "time_mlp_out",
            ll + "final_norm_1.Dense_0",
        ):
            name = lin if not lin.startswith(ll) else "final"
            small[name] = self.fetch(lin + ".kernel").mT.contiguous()
            small[name + "_b"] = self.fetch(lin + ".bias")
        self.put("action_other", small)
        for group, ext, d in (("action", "_1", 1024), ("language", "", 2048)):

            def get(name):
                return self.fetch(ll + "layers." + name)

            def put(name, x):
                self.put(group + "_" + name, {name: x.contiguous()})

            put("q", get(f"attn.q_einsum{ext}.w").transpose(2, 3).reshape(18, 2048, d))
            put("kv", get(f"attn.kv_einsum{ext}.w").transpose(3, 4).reshape(18, 512, d))
            put("o", get(f"attn.attn_vec_einsum{ext}.w").reshape(18, 2048, d).mT)
            for name, kind in (("att", "pre_attention_norm"), ("mlp", "pre_ffw_norm")):
                if ext:
                    put(name, get(kind + ext + ".Dense_0.kernel").mT)
                    put(name + "_b", get(kind + ext + ".Dense_0.bias"))
                else:
                    put(name, get(kind + ".scale"))
            put("down", get(f"mlp{ext}.linear").mT)
            mlp = get(f"mlp{ext}.gating_einsum")
            for start in range(0, 18, 3):
                x = mlp[start : start + 3].mT.contiguous().view(3, -1, d)
                self.put(group + f"_up{start:02}", {"up": x})
                del x
            del mlp
            gc.collect()
        keys = {k.decode().split("/")[0] for k in ts.KvStore.open(self.spec).result().list().result()}
        assert self.used == keys, (keys - self.used, self.used - keys)
        meta = dict(source=self.spec, parameters=sum(self.sizes.values()), files=self.sizes)
        (self.dest / "export.json").write_text(json.dumps(meta, indent=2))
        print("complete", meta["parameters"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    Export(a.source, a.dest).run()

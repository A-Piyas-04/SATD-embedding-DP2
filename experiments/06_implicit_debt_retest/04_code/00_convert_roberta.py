"""Turn the RoBERTa-base weights inside spaCy's en_core_web_trf 3.8.0 (GitHub release, MIT) into a
Hugging Face RobertaModel. Needed because huggingface.co is not reachable from the experiment machine.
NOTE: spaCy continued training these weights on OntoNotes (tagging, parsing, NER), so this is
"RoBERTa-base (spaCy)", not the untouched original checkpoint.
Usage: python 00_convert_roberta.py <unzipped transformer/model file> <out dir>"""
import io, json, os, sys
import msgpack, torch
from transformers import RobertaConfig, RobertaModel
src, out = sys.argv[1:3]
o = msgpack.unpackb(open(src, "rb").read(), raw=False, strict_map_key=False)
shim = msgpack.unpackb(o["shims"][6][0], raw=False, strict_map_key=False)
sd = torch.load(io.BytesIO(shim["state"]), map_location="cpu", weights_only=True)
bpe = msgpack.unpackb(o["attrs"][3]["byte_bpe_processor"], raw=False, strict_map_key=False)
if isinstance(bpe, (bytes, bytearray)):
    bpe = msgpack.unpackb(bpe, raw=False, strict_map_key=False)
if "--peek" in sys.argv:
    for k, v in sd.items():
        if "layers." not in k or "layers.0." in k: print(k, tuple(v.shape))
    print({k: (type(v).__name__, len(v), str(v)[:150]) for k, v in bpe.items()}); sys.exit()
P = "curated_encoder." if any(k.startswith("curated_encoder.") for k in sd) else ""
new = {}
for k, v in sd.items():
    k = k[len(P):]
    if k.startswith("embeddings."):
        k = k.replace("inner.", "")
        if k.endswith("word_embeddings.weight") or k.endswith("token_type_embeddings.weight") or k.endswith("position_embeddings.weight"):
            new["embeddings." + k.split(".")[-2] + ".weight"] = v
        elif "layer_norm" in k: new["embeddings.LayerNorm." + k.split(".")[-1]] = v
        else: print("skip", k)
        continue
    i = k.split(".")[1]; r = ".".join(k.split(".")[2:]); b = f"encoder.layer.{i}."; end = r.split(".")[-1]
    if r.startswith("mha.input"):
        for n, c in zip(("query", "key", "value"), v.chunk(3, 0)): new[b + f"attention.self.{n}.{end}"] = c.clone()
    elif r.startswith("mha.output"): new[b + "attention.output.dense." + end] = v
    elif r.startswith("attn_output_layernorm"): new[b + "attention.output.LayerNorm." + end] = v
    elif r.startswith("ffn.intermediate"): new[b + "intermediate.dense." + end] = v
    elif r.startswith("ffn.output"): new[b + "output.dense." + end] = v
    elif r.startswith("ffn_output_layernorm"): new[b + "output.LayerNorm." + end] = v
    else: print("skip", k)
cfg = RobertaConfig(vocab_size=50265, max_position_embeddings=514, type_vocab_size=1, layer_norm_eps=1e-5)
m = RobertaModel(cfg, add_pooling_layer=False)
print("load:", m.load_state_dict(new, strict=False))
os.makedirs(out, exist_ok=True); m.save_pretrained(out)
json.dump(bpe["vocab"], open(f"{out}/vocab.json", "w"))
open(f"{out}/merges.txt", "w").write("#version: 0.2\n" + "\n".join(" ".join(x) for x in bpe["merges"]) + "\n")
json.dump({"tokenizer_class": "RobertaTokenizer", "model_max_length": 512}, open(f"{out}/tokenizer_config.json", "w"))

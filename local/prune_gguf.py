"""Physically prune routed experts from a Gemma 4 26B A4B GGUF with a UNIFORM per-layer mask.

    python local/prune_gguf.py <in.gguf> <mask.txt> <out.gguf>

The mask must remove the same number of experts from every layer (the engine and llama.cpp
carry one global expert_count). Per layer, the four expert-indexed tensors are sliced along
their expert axis (the slowest ggml axis, so each expert is a contiguous block even when quantised):
  blk.N.ffn_gate_up_exps.weight [n_embd, 2*n_ff_exp, E]
  blk.N.ffn_down_exps.weight    [n_ff_exp, n_embd, E]
  blk.N.ffn_gate_inp.weight     [n_embd, E]   (router)
  blk.N.ffn_down_exps.scale     [E]           (per-expert scale)
gemma4.expert_count is set to the kept count; everything else is copied byte for byte.
Writes <out.gguf> plus <out.gguf>.keep.json (kept original expert ids per layer).
"""
import json, re, sys
from collections import defaultdict
import numpy as np
import gguf
from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata  # noqa: F401 (reference impl)

EXPERT_T = re.compile(r"^blk\.(\d+)\.(ffn_gate_up_exps\.weight|ffn_down_exps\.weight|ffn_gate_inp\.weight|ffn_down_exps\.scale)$")


def main(src, mask, dst):
    r = gguf.GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    E = int(r.fields[f"{arch}.expert_count"].contents())
    L = int(r.fields[f"{arch}.block_count"].contents())
    drop = defaultdict(set)
    for line in open(mask):
        if line[:1].isdigit():
            l, e = map(int, line.split()); drop[l].add(e)
    counts = {len(drop[l]) for l in range(L)}
    if len(counts) != 1:
        sys.exit(f"mask is not uniform per layer: removed counts {sorted(counts)}")
    k = counts.pop(); E2 = E - k
    keep = {l: [e for e in range(E) if e not in drop[l]] for l in range(L)}
    print(f"{arch}: {L} layers, {E} -> {E2} experts per layer ({k} removed each, {k * L} total)")

    w = gguf.GGUFWriter(dst, arch=arch, endianess=r.endianess)
    for field in r.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        vt = field.types[0]; st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
        val = field.contents()
        if field.name == f"{arch}.expert_count":
            val = E2
        w.add_key_value(field.name, val, vt, sub_type=st)
    w.add_key_value("general.pruned_experts", f"{k} per layer removed (uniform mask {mask.replace(chr(92), '/').split('/')[-1]})",
                    gguf.GGUFValueType.STRING)

    plan, total = [], 0
    for t in r.tensors:                       # pass 1: tensor infos (no copies held)
        d = t.data
        m = EXPERT_T.match(t.name)
        if m:
            assert d.shape[0] == E, f"{t.name}: expected expert axis first in numpy order, got {d.shape}"
            idx = np.array(keep[int(m.group(1))])
            shape, nbytes = (E2,) + tuple(d.shape[1:]), d.nbytes // E * E2
        else:
            idx, shape, nbytes = None, d.shape, d.nbytes
        w.add_tensor_info(t.name, shape, d.dtype, nbytes, t.tensor_type)
        plan.append((t, idx)); total += nbytes
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for i, (t, idx) in enumerate(plan):       # pass 2: slice one tensor at a time and write it
        d = t.data if idx is None else np.ascontiguousarray(t.data[idx])
        w.write_tensor_data(d, tensor_endianess=r.endianess)
        del d
        if i % 100 == 0:
            print(f"  {i}/{len(plan)} tensors", flush=True)
    w.close()
    json.dump({str(l): keep[l] for l in range(L)}, open(dst + ".keep.json", "w"))
    print(f"wrote {dst} ({total / 1e9:.2f} GB of tensor data)")


if __name__ == "__main__":
    main(*sys.argv[1:4])

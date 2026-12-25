"""Make a memory-bounded copy of the pinned parent recorder."""

from pathlib import Path

source = Path("raw/step1_torch.py").read_text()


def edit(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


edit("dtype=torch.bfloat16).to(dev).eval()", "dtype=torch.bfloat16).eval()")
edit('["input_ids"].to(dev)', '["input_ids"]')
edit(
    "    T = ids[0]",
    """    # Only move the token rows the 704 prompts actually use to MPS.
    unique, remap = torch.unique(torch.cat(ids), return_inverse=True)
    small = model.model.embed_tokens.weight.detach()[unique]
    model.model.embed_tokens = torch.nn.Embedding.from_pretrained(small)
    model.lm_head = torch.nn.Identity()
    model.to(dev)
    ids = list(remap.reshape(len(ids),-1).to(dev).split(1))
    T = ids[0]""",
)
edit("logits = np.zeros((reps, len(ids), cfg.vocab_size), np.uint16)", "")
edit("logits[r, i] = bits(lg)", "del lg")
edit('np.save(out_dir / f"{build}_{ps}_logits.npy", logits)', "")
edit(
    'tails = np.zeros((len(ids), T, cfg.hidden_size), np.uint16) if ps == "rec" else None',
    """stream = open(out_dir / f"{build}_{ps}_tail.npy", "wb")
            np.lib.format.write_array_header_1_0(stream, dict(descr=np.dtype(np.uint16).str,
                fortran_order=False, shape=(len(ids),T,cfg.hidden_size)))""",
)
edit("tails[i] = bits(REC[0][0])", "stream.write(bits(REC[0][0]).tobytes())")
edit(
    'if tails is not None:\n                np.save(out_dir / f"{build}_{ps}_tail.npy", tails)',
    "stream.close()",
)
Path("recorder.py").write_text(source)

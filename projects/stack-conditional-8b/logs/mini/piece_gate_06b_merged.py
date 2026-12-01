# Recipe of the trained-tail fidelity check (data/piece_gate_06b.json merged_tail_eval), run 2026-12-01 ~11:20 PST:
# SC_MODEL=Qwen/Qwen3-0.6B SC_ROOT=/tmp/ss06; tail = load_tail(2); every 2-D q/k/v/o/gate/up/down weight += 2.0 * B @ A,
# A ~ 0.01 N(16, in), B ~ 0.01 N(out, 16), torch.Generator seed 0; saved as raw/runs/fake_merged.pt; then per stack:
#   stack.py --stack S --merged raw/runs/fake_merged.pt --passes plain --n 64 --out fullm   (whole graph)
#   sstack.py eval --stack S --ckpts base:0 fake:8192 --final 8192 --split train          (eval path)
# and compare the logit sha lists.

"""Tiny pre-LN transformer with a FROZEN public embedding table E and a secret input rotation R.

Token t enters the residual stream as x0 = R e_t (row form: E[t] @ R.T). E is a fixed random
Gaussian table (public seed), R is a Haar-random orthogonal key, the output head W_U is untied
and trained. Positions use RoPE, so no position table sits in the residual basis.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def public_table(vocab, d, seed=1234):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(vocab, d, generator=g) / math.sqrt(d)  # rows have norm ~1


def haar_orthogonal(d, seed):
    """Haar-random orthogonal matrix (Mezzadri 2007: QR of a Gaussian with sign fix)."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    Q, Rr = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(Rr)).unsqueeze(0)
    return Q.float()


def rope(x, base=10000.0):
    # x: (B, H, T, Dh)
    B, H, T, Dh = x.shape
    half = Dh // 2
    freq = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * freq[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        sh = lambda z: z.view(B, T, self.n_head, D // self.n_head).transpose(1, 2)
        q, k, v = rope(sh(q)), rope(sh(k)), sh(v)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        x = x + self.out(F.gelu(self.fc(self.ln2(x))))
        return x


class KeyedLM(nn.Module):
    def __init__(self, vocab, d, n_layer, table_seed=1234, tied=True, learnedE=False, out_bias=False):
        super().__init__()
        self.tied = tied
        if learnedE:  # boundary arm: the table is trained (and stored); init = the same public draw
            self.E = nn.Parameter(public_table(vocab, d, table_seed))
        else:
            self.register_buffer("E", public_table(vocab, d, table_seed))  # frozen, public
        self.blocks = nn.ModuleList([Block(d, max(2, d // 64)) for _ in range(n_layer)])
        self.lnf = nn.LayerNorm(d)
        # tied: logits = LN(h) @ E^T with the same PLAIN public table (no stored matrix in the R basis)
        self.head = None if tied else nn.Linear(d, vocab, bias=False)
        # optional learned per-token output bias (vocab-sized; lives in no d-dim basis, so it cannot carry R)
        self.out_bias = nn.Parameter(torch.zeros(vocab)) if out_bias else None
        for n, p in self.named_parameters():
            if n == "E":
                continue
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02 / (math.sqrt(2 * n_layer) if n.endswith(("proj.weight", "out.weight")) else 1))
            elif n.endswith("bias"):
                nn.init.zeros_(p)

    def forward_embeds(self, x):
        for b in self.blocks:
            x = b(x)
        h = self.lnf(x)
        lg = h @ self.E.T if self.tied else self.head(h)
        return lg + self.out_bias if self.out_bias is not None else lg

    def forward(self, idx, R):
        """idx (B,T) tokens; R (d,d) one key, or (K,d,d) with B divisible by K (group k uses R[k])."""
        e = self.E[idx]  # (B,T,d)
        if R.dim() == 2:
            x = e @ R.T
        else:
            K = R.shape[0]
            B, T, d = e.shape
            x = torch.einsum("kbtd,ked->kbte", e.view(K, B // K, T, d), R).reshape(B, T, d)
        return self.forward_embeds(x)


def forward_table(model, idx, T):
    """idx (B,T) tokens; T (V,d) one keyed table, or (K,V,d) with B divisible by K (group k uses T[k])."""
    if T.dim() == 2:
        return model.forward_embeds(T[idx])
    K, V, d = T.shape
    B, L = idx.shape
    x = T[torch.arange(K, device=idx.device)[:, None], idx.reshape(K, (B // K) * L)]  # (K, B/K*L, d)
    return model.forward_embeds(x.reshape(B, L, d))

"""
Quantum-inspired transformer block for qAIR-v2 (Track A, ProsQA).

Pipeline (per block):
  input embedding (real)
   -> [1] quantum encoding   : real vector -> normalised complex state  (this IS the superposition)
   -> [2] rotation gates     : learned unitary U = exp(A - A^H) per head
   -> [3] entangle/interfere : complex attention, Born-normalised (replaces softmax);
                               complex values are summed, so opposite phases cancel
   -> [4] amplitudes         : the resulting complex state
   -> [5] measurement        : soft measurement back to the real residual stream
  Final output head collapses with the Born rule: p(y) = |<y|psi>|^2 / sum.

Everything is classically simulated with complex tensors: it scales like normal
attention (no 2^n blow-up), so it is "quantum-inspired", not quantum hardware.

Ablation flags:
  use_phase=False   -> only the *encoding* psi is real and non-negative. This does NOT
                       remove destructive interference: the complex rotation gates
                       (Uq, Uk, Uv) put phases back, so a_ij = <q_i|k_j> is still complex.
                       The phase Linear is kept (it gets zero gradient) so the parameter
                       count is unchanged. Not part of the experiment matrix; the real
                       "no interference" ablation (A1, coefficients |a_ij|) is added in
                       Phase 3 (see CLAUDE.md section 6).
  use_unitary=False -> plain complex linear map instead of a unitary rotation
  norm="softmax"    -> standard softmax over |scores| (classical control)
  born_head=False   -> plain Linear output head. NOT yet parameter-matched to BornHead;
                       the matched head arrives in Phase 3.

Parameter counts must use real degrees of freedom (qair.utils.params.count_real_params):
BornHead.basis is a complex parameter, which `numel()` counts only once.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantumEncoding(nn.Module):
    """[1] Real embedding -> complex state psi = r * e^{i theta}, unit norm per head."""

    def __init__(self, d_model, n_heads, use_phase=True):
        super().__init__()
        self.h, self.dh = n_heads, d_model // n_heads
        self.use_phase = use_phase
        self.mag = nn.Linear(d_model, d_model)
        self.phase = nn.Linear(d_model, d_model)            # always built: keeps ablations parameter-matched

    def forward(self, x):                                   # x: (B, T, D) real
        B, T, _ = x.shape
        r = F.softplus(self.mag(x))                         # non-negative magnitudes
        theta = math.pi * torch.tanh(self.phase(x))
        if not self.use_phase:
            theta = theta * 0.0                             # real encoding only; rotations re-add phase
        psi = torch.polar(r, theta).view(B, T, self.h, self.dh)
        return psi / psi.abs().pow(2).sum(-1, keepdim=True).clamp_min(1e-12).sqrt()  # (B,T,H,dh)


class RotationGate(nn.Module):
    """[2] Learned unitary per head: U = exp(A - A^H) (skew-Hermitian generator)."""

    def __init__(self, n_heads, d_head, use_unitary=True):
        super().__init__()
        self.use_unitary = use_unitary
        self.re = nn.Parameter(torch.randn(n_heads, d_head, d_head) * 0.02)
        self.im = nn.Parameter(torch.randn(n_heads, d_head, d_head) * 0.02)

    def matrix(self):
        A = torch.complex(self.re, self.im)
        if self.use_unitary:
            return torch.linalg.matrix_exp(A - A.conj().transpose(-1, -2))
        return torch.eye(A.shape[-1], dtype=A.dtype, device=A.device) + A

    def forward(self, psi):                                 # psi: (B,T,H,dh) complex
        return torch.einsum("hij,bthj->bthi", self.matrix(), psi)


class InterferenceAttention(nn.Module):
    """[2]+[3]+[4] Rotations into q/k/v, then complex attention.

    Coefficients a_ij = <q_i|k_j> stay complex. They are normalised so that
    sum_j |a_ij|^2 = 1 (Born normalisation) instead of softmax, and values are
    combined with their phases, so contradicting branches can cancel.
    """

    def __init__(self, d_model, n_heads, use_phase=True, use_unitary=True, norm="born", causal=True):
        super().__init__()
        self.h, self.dh, self.norm, self.causal = n_heads, d_model // n_heads, norm, causal
        self.encode = QuantumEncoding(d_model, n_heads, use_phase)
        self.Uq = RotationGate(n_heads, self.dh, use_unitary)
        self.Uk = RotationGate(n_heads, self.dh, use_unitary)
        self.Uv = RotationGate(n_heads, self.dh, use_unitary)
        self.measure = nn.Linear(2 * d_model, d_model)      # [5] soft measurement: [Re, Im] -> real

    def forward(self, x):
        B, T, D = x.shape
        psi = self.encode(x)                                # superposition
        q, k, v = self.Uq(psi), self.Uk(psi), self.Uv(psi)  # rotation gates
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))    # (B,H,T,dh)

        a = torch.einsum("bhid,bhjd->bhij", q, k.conj())    # complex overlaps <q_i|k_j>
        mask = None
        if self.causal:
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            a = a.masked_fill(~mask, 0)

        if self.norm == "born":                             # replaces softmax
            a = a / a.abs().pow(2).sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        else:                                               # classical control: softmax on |a|
            s = (a.abs() * math.sqrt(self.dh))
            if mask is not None:
                s = s.masked_fill(~mask, float("-inf"))
            a = torch.softmax(s, -1).to(v.dtype)

        out = torch.einsum("bhij,bhjd->bhid", a, v)         # entangle/interfere -> amplitudes
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.measure(torch.cat([out.real, out.imag], -1))  # measurement to real stream


class QuantumBlock(nn.Module):
    """Drop-in replacement for a GPT-2 block (pre-LN, residual, MLP)."""

    def __init__(self, d_model, n_heads, **kw):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = InterferenceAttention(d_model, n_heads, **kw)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class BornHead(nn.Module):
    """[6] Collapse: p(y) = |<y|psi>|^2 / sum_y. Train with NLL on log p; sample/argmax only at inference."""

    def __init__(self, d_model, vocab):
        super().__init__()
        self.to_psi = nn.Linear(d_model, 2 * d_model)
        self.basis = nn.Parameter(torch.randn(vocab, d_model, dtype=torch.cfloat) * 0.02)

    def forward(self, x):                                   # returns log-probabilities
        re, im = self.to_psi(x).chunk(2, -1)
        psi = torch.complex(re, im)
        amp = torch.einsum("btd,vd->btv", psi, self.basis.conj())
        p = amp.abs().pow(2)
        return torch.log(p / p.sum(-1, keepdim=True).clamp_min(1e-12) + 1e-12)


class QuantumGPT(nn.Module):
    def __init__(self, vocab, d_model=256, n_heads=4, n_layers=4, max_len=512, born_head=True, **kw):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, d_model), nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([QuantumBlock(d_model, n_heads, **kw) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.head = BornHead(d_model, vocab) if born_head else nn.Linear(d_model, vocab)
        self.born_head = born_head

    def forward(self, idx, targets=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        out = self.head(self.ln(x))
        logp = out if self.born_head else F.log_softmax(out, -1)
        loss = None if targets is None else F.nll_loss(logp.view(-1, logp.size(-1)), targets.view(-1), ignore_index=-100)
        return logp, loss


if __name__ == "__main__":
    from qair.utils.params import count_real_params  # params = real degrees of freedom

    torch.manual_seed(0)
    V, B, T = 100, 2, 16
    idx = torch.randint(0, V, (B, T))
    for cfg in [dict(), dict(use_phase=False), dict(use_unitary=False), dict(norm="softmax")]:
        m = QuantumGPT(V, d_model=64, n_heads=4, n_layers=2, **cfg)
        logp, loss = m(idx, idx)
        loss.backward()
        U = m.blocks[0].attn.Uq.matrix()
        unit_err = (U @ U.conj().transpose(-1, -2) - torch.eye(U.shape[-1])).abs().max().item()
        print(f"{str(cfg):28s} loss={loss.item():.3f}  probs_sum={logp.exp().sum(-1).mean():.4f}  "
              f"unitary_err={unit_err:.1e}  params={count_real_params(m):,}")
    # causality check: changing a future token must not change earlier outputs
    m = QuantumGPT(V, d_model=64, n_heads=4, n_layers=2).eval()
    a, _ = m(idx); idx2 = idx.clone(); idx2[:, -1] = (idx2[:, -1] + 1) % V; b, _ = m(idx2)
    print("causal OK:", torch.allclose(a[:, :-1], b[:, :-1], atol=1e-5))

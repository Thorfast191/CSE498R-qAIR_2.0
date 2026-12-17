"""
Quantum-inspired transformer block for qAIR-v2 (Track A, ProsQA).

Pipeline (per block):
  input embedding (real)
   -> [1] quantum encoding   : real vector -> normalised complex state  (this IS the superposition):
                               psi = unit(W_r x + i W_i x) per head ("linear", the main model since
                               2026-12-13), or psi = softplus(.) e^{i pi tanh(.)} ("polar", as first
                               specified; it failed the retrieval pre-flight, CLAUDE.md section 12)
   -> [2] rotation gates     : a learned unitary per head for q, k and v: a parameterised circuit
                               (RY, RZ, CNOT chain; qair.layers.circuit) or a dense U = exp(A - A^H)
   -> [3] entangle/interfere : complex overlaps a_ij, per-head sharpness beta, Born normalisation
                               sum_j |c_ij|^2 = 1 (replaces softmax); complex values are summed,
                               so opposite phases cancel. "Entanglement" here means non-separable
                               complex mixing across positions, not tensor-product entanglement.
   -> [4] amplitudes         : the resulting complex state
   -> [5] measurement        : soft measurement back to the real residual stream: unnormalised
                               Pauli-Z expectations (Z_i, Z_iZ_j) plus ||psi||^2 per head, or [Re, Im]
  Main models use the softmax baseline's head (`born_head=False`, decision D2); `BornHead`
  collapses with the Born rule p(y) = |<y|psi>|^2 / sum as an optional P3 variant.

Everything is classically simulated with complex tensors: it scales like normal attention
(no 2^n blow-up), so it is "quantum-inspired", not quantum hardware. "Qubits" means that a
head of size 2^n is read as n qubits; every gate is an exact 2^n x 2^n matrix.

Settings of InterferenceAttention (CLAUDE.md section 6; defaults = the Phase 0 block, the
experiments set every one explicitly through qair.models.quantum_gpt):
  encoding="linear"|"polar" -> the encoding in [1] (same parameter count)
  gate_type="circuit"|"dense" -> Q1-circuit (main model) vs Q1-dense
  coeff_phase=False -> A1: coefficients |a| (Born(|a|)). The values stay complex, so A1
                       still interferes through them; it removes the coefficient phases only.
  mixing="incoherent" -> A8: read out the classical mixture sum_j |c_ij|^2 |v_j><v_j| instead
                       of the superposition sum_j c_ij |v_j>: every interference (cross) term
                       is dropped, as a dephasing channel would. Same parameters as Q1.
  readout="pauli"|"reim", pauli_order=2|"full" -> the measurement in [5]
  early_collapse=True -> A7: top-1 basis collapse per head after the layer (straight-through)
  norm="softmax"    -> A3: softmax(beta * sqrt(d_head) * |a|) (classical normalisation)
  use_unitary=False -> A2 (dense gates only): plain complex linear map instead of a unitary
  use_phase=False   -> only the *encoding* psi is real and non-negative. This does NOT
                       remove destructive interference: the complex rotation gates
                       (Uq, Uk, Uv) put phases back, so a_ij = <q_i|k_j> is still complex.
                       The phase Linear is kept (it gets zero gradient) so the parameter
                       count is unchanged. Not part of the experiment matrix.
  born_head=False (QuantumGPT only) -> softmax baseline's head (default for every model,
                       decision D2; A4 superseded). `born_head=True` enables `BornHead` (P3).

Parameter counts must use real degrees of freedom (qair.utils.params.count_real_params).
Every parameter here is stored as a real tensor (complex numbers as separate re/im parts).
"""
import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from qair.layers.circuit import CircuitGate
from qair.layers.collapse import collapse_top1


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


class LinearComplexEncoding(nn.Module):
    """[1] Real embedding -> complex state psi = W_r x + i W_i x, unit norm per head.

    Same parameter count as QuantumEncoding (two d x d Linear layers). Unlike the polar
    form, magnitudes and phases are unconstrained linear functions of x. Adopted on
    2026-12-13 (amendment A-1): with it, Born interference attention passes the retrieval
    pre-flight, while the polar encoding does not (CLAUDE.md section 12). With
    use_phase=False the imaginary part is zero (a real encoding; W_i is kept, so the
    parameter count is unchanged, and gets zero gradient).
    """

    def __init__(self, d_model, n_heads, use_phase=True):
        super().__init__()
        self.h, self.dh = n_heads, d_model // n_heads
        self.use_phase = use_phase
        self.re = nn.Linear(d_model, d_model)
        self.im = nn.Linear(d_model, d_model)
        for layer in (self.re, self.im):                    # normal(0, 0.02), as the skeleton's Linears
            nn.init.normal_(layer.weight, mean=0.0, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, x):                                   # x: (B, T, D) real
        B, T, _ = x.shape
        imag = self.im(x) if self.use_phase else torch.zeros_like(x)
        psi = torch.complex(self.re(x), imag).view(B, T, self.h, self.dh)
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


SHARP_EPS = 1e-6   # in |a|^2 units: keeps log|a|^2 and the phase a/|a| finite at a = 0
BORN_EPS = 1e-12   # BornHead: log p.clamp_min(eps), which caps the loss at about 27.6


def pauli_z_strings(n_qubits: int, order: int | str = 2) -> torch.Tensor:
    """The Pauli-Z strings read out per head, as a (2^n, F) matrix of +-1 entries.

    Column s holds z_s(x) = prod_{i in s} (1 - 2 bit_i(x)) for basis state x (qubit 0 =
    most significant bit, as in qair.layers.circuit), so that for populations
    P_x = |psi_x|^2 the expectations <psi|Z_s|psi> (unnormalised) are P @ columns.
    order=2: Z_i for every qubit, Z_iZ_j for every pair i < j, and the identity (||psi||^2):
    n + n(n-1)/2 + 1 features (22 at n = 6). order="full": every Z-string, i.e. the whole
    computational-basis distribution (2^n features), the identity last.
    """
    if order not in (2, "full"):
        raise ValueError(f"pauli_order must be 2 or 'full', got {order!r}")
    x = torch.arange(2 ** n_qubits)
    z = torch.stack([1.0 - 2.0 * ((x >> (n_qubits - 1 - i)) & 1).float() for i in range(n_qubits)], -1)
    max_weight = 2 if order == 2 else n_qubits
    columns = [z[:, list(s)].prod(-1)
               for w in range(1, max_weight + 1) for s in itertools.combinations(range(n_qubits), w)]
    return torch.stack(columns + [torch.ones(2 ** n_qubits)], -1)


def coherent_mix(c: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Superposition out_i = sum_j c_ij v_j (Q1): amplitudes add, so phases can cancel.
    `c` is complex, or real for A1/A3; `v` is complex (B,H,T,dh)."""
    if c.is_complex():
        return c @ v
    return torch.complex(c @ v.real, c @ v.imag)


def incoherent_populations(c: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Basis populations of the mixture rho_i = sum_j |c_ij|^2 |v_j><v_j| (A8):
    (rho_i)_xx = sum_j |c_ij|^2 |v_jx|^2. These are the j = k terms of the coherent
    |sum_j c_ij v_jx|^2; every cross (interference) term is dropped."""
    weights = c.real ** 2 + c.imag ** 2 if c.is_complex() else c ** 2
    return weights @ (v.real ** 2 + v.imag ** 2)


class InterferenceAttention(nn.Module):
    """[1]-[5] Encoding, rotations into q/k/v, interference, amplitudes, measurement.

    Coefficients: a_ij = <k_j|q_i> (complex overlaps; |a| <= 1 since q, k are unit states).
    With per-head sharpness beta = exp(s) (s = 0 at initialisation), the coefficients are
        c_ij = a_ij |a_ij|^(beta - 1) / sqrt(sum_j |a_ij|^(2 beta))     (phase of a_ij kept)
    so sum_j |c_ij|^2 = 1: Born normalisation instead of softmax, with Born weights
    |c_ij|^2 = |a_ij|^(2 beta) / sum_j |a_ij|^(2 beta). Computed stably: first
    p = softmax_j(beta log(|a|^2 + eps)) (no underflow at large beta, no NaN at masked zeros),
    then c = sqrt(p) a / sqrt(|a|^2 + eps), renormalised exactly over j. Values are mixed with
    their phases, out_i = sum_j c_ij v_j, so contradicting branches can cancel. All of it
    runs in fp32 complex arithmetic, outside autocast.
    """

    def __init__(self, d_model: int, n_heads: int, use_phase: bool = True, use_unitary: bool = True,
                 norm: str = "born", causal: bool = True, *, gate_type: str = "dense",
                 circuit_layers: int = 4, coeff_phase: bool = True, mixing: str = "coherent",
                 readout: str = "reim", pauli_order: int | str = 2, early_collapse: bool = False,
                 dropout: float = 0.0, out_init_std: float | None = None, encoding: str = "polar") -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        self.h, self.dh, self.norm, self.causal = n_heads, d_model // n_heads, norm, causal
        self.n_qubits = self.dh.bit_length() - 1
        needs_qubits = gate_type == "circuit" or readout == "pauli"
        if needs_qubits and 2 ** self.n_qubits != self.dh:
            raise ValueError(f"d_head {self.dh} must be a power of 2 for circuit gates and the Pauli readout")
        checks = {
            f"unknown norm {norm!r}": norm not in ("born", "softmax"),
            f"unknown gate_type {gate_type!r}": gate_type not in ("circuit", "dense"),
            f"unknown mixing {mixing!r}": mixing not in ("coherent", "incoherent"),
            f"unknown readout {readout!r}": readout not in ("pauli", "reim"),
            f"unknown encoding {encoding!r}": encoding not in ("linear", "polar"),
            "use_unitary=False needs dense gates (circuit gates are unitary by construction)":
                not use_unitary and gate_type != "dense",
            "coeff_phase=False needs norm='born' (softmax weights are already real)":
                not coeff_phase and norm != "born",
            "incoherent mixing needs the Pauli readout and no early collapse":
                mixing == "incoherent" and (readout != "pauli" or early_collapse),
        }
        for message, bad in checks.items():
            if bad:
                raise ValueError(message)
        self.gate_type, self.coeff_phase, self.mixing, self.readout = gate_type, coeff_phase, mixing, readout
        self.pauli_order, self.early_collapse, self.dropout = pauli_order, early_collapse, dropout
        self.encoding = encoding

        encoder = LinearComplexEncoding if encoding == "linear" else QuantumEncoding
        self.encode = encoder(d_model, n_heads, use_phase)
        def gate() -> nn.Module:
            if gate_type == "circuit":
                return CircuitGate(n_heads, self.n_qubits, circuit_layers)
            return RotationGate(n_heads, self.dh, use_unitary)
        self.Uq, self.Uk, self.Uv = gate(), gate(), gate()
        self.log_sharpness = nn.Parameter(torch.zeros(n_heads))     # beta = exp(0) = 1
        if readout == "pauli":
            self.register_buffer("z_strings", pauli_z_strings(self.n_qubits, pauli_order), persistent=False)
            n_in = n_heads * self.z_strings.shape[1]
        else:
            n_in = 2 * d_model
        self.measure = nn.Linear(n_in, d_model)                     # [5] soft measurement -> real
        if out_init_std is not None:                                # residual projection, as in softmax_gpt
            nn.init.normal_(self.measure.weight, mean=0.0, std=out_init_std)
            nn.init.zeros_(self.measure.bias)
        self.record_stats = False                                   # set by qair.models.quantum_gpt
        self.record_mask: torch.Tensor | None = None                # optional (B, T) non-pad mask
        self.last_stats: dict[str, torch.Tensor] | None = None

    def sharpness(self) -> torch.Tensor:
        """Per-head beta = exp(s), always positive."""
        return self.log_sharpness.exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):  # complex ops in fp32
            return self.interfere(x.float())

    def interfere(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        psi = self.encode(x)                                        # superposition (B,T,H,dh)
        q, k, v = (g(psi).transpose(1, 2) for g in (self.Uq, self.Uk, self.Uv))  # (B,H,T,dh)
        a = q @ k.conj().transpose(-1, -2)                          # complex overlaps (B,H,T,T)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device)
        if self.causal:
            mask = mask.tril()
        c, log_p = self.coefficients(a, mask)
        if self.training and self.dropout > 0:
            # Scale surviving amplitudes by 1/sqrt(1-p) so expected Born norm E[sum_j |c_ij|^2] = 1
            # matches eval for both Q1 (coherent) and A8 (incoherent); distinct j != k cross-terms
            # scale by (1-p) in expectation (mild training dephasing).
            drop_mask = F.dropout(torch.ones_like(log_p), self.dropout, training=self.training)
            c = c * (drop_mask * math.sqrt(1.0 - self.dropout))

        if self.mixing == "incoherent":                             # A8: mixture, no cross terms
            populations = incoherent_populations(c, v)
            self.record(log_p, populations)
            return self.measure(self.pauli_features(populations))

        out = coherent_mix(c, v)                                    # entangle/interfere
        if self.early_collapse:                                     # A7
            out = collapse_top1(out)
        populations = out.real ** 2 + out.imag ** 2                 # |amplitude|^2, unnormalised
        self.record(log_p, populations)
        if self.readout == "pauli":
            return self.measure(self.pauli_features(populations))
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.measure(torch.cat([out.real, out.imag], -1))

    def coefficients(self, a: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Mixing coefficients c (complex, or real for A1/A3) and the log-weights log p."""
        beta = self.sharpness().view(1, -1, 1, 1)
        mag2 = a.real ** 2 + a.imag ** 2
        if self.norm == "born":                                     # replaces softmax
            logits = beta * torch.log(mag2 + SHARP_EPS)
            log_p = torch.log_softmax(logits.masked_fill(~mask, float("-inf")), -1)
            amplitude = torch.exp(0.5 * log_p)                      # |c_ij| = sqrt(p_ij)
            if not self.coeff_phase:                                # A1: Born(|a|)
                return amplitude, log_p
            c = amplitude * (a / torch.sqrt(mag2 + SHARP_EPS))      # phase kept
            norm2 = (c.real ** 2 + c.imag ** 2).sum(-1, keepdim=True)  # 1 up to O(eps / |a|^2)
            return c / torch.sqrt(norm2.clamp_min(1e-12)), log_p
        s = beta * math.sqrt(self.dh) * torch.sqrt(mag2 + SHARP_EPS)  # A3: smooth |a| avoids NaN grad at a = 0
        log_p = torch.log_softmax(s.masked_fill(~mask, float("-inf")), -1)
        return log_p.exp(), log_p

    def pauli_features(self, populations: torch.Tensor) -> torch.Tensor:
        """(B,H,T,2^n) populations -> (B,T,H*F) unnormalised Pauli-Z expectations."""
        B, H, T, _ = populations.shape
        return (populations @ self.z_strings).transpose(1, 2).reshape(B, T, -1)

    @torch.no_grad()
    def record(self, log_p: torch.Tensor, populations: torch.Tensor) -> None:
        """Keep per-head diagnostics of this forward pass when `record_stats` is set:
        beta, the mean attention entropy as a fraction of the uniform entropy (positions
        with at least 2 keys) and the mean ||out||^2 after mixing (the cancellation signal;
        1 for a mixture of unit states). When `record_mask` ((B, T) bool) is set, padded
        positions are excluded from both averages."""
        if not self.record_stats:
            return
        T = log_p.shape[-1]
        p = log_p.exp()
        entropy = -(p * log_p.clamp_min(-1e4)).sum(-1)               # (B,H,T)
        n2 = populations.sum(-1)                                     # (B,H,T)
        mask = None if self.record_mask is None else self.record_mask.to(device=log_p.device, dtype=p.dtype)
        if self.causal and T > 1:
            keys = torch.arange(1, T + 1, device=log_p.device, dtype=p.dtype)
            norm_ent = entropy[..., 1:] / keys[1:].log()
            if mask is None:
                frac = norm_ent.mean((0, 2))
            else:
                m = mask[:, None, 1:]
                frac = (norm_ent * m).sum((0, 2)) / m.sum((0, 2)).clamp_min(1.0)
        elif T > 1:
            norm_ent = entropy / math.log(T)
            if mask is None:
                frac = norm_ent.mean((0, 2))
            else:
                m = mask[:, None, :]
                frac = (norm_ent * m).sum((0, 2)) / m.sum((0, 2)).clamp_min(1.0)
        else:
            frac = torch.zeros(self.h)
        if mask is None:
            norm2 = n2.mean((0, 2))
        else:
            m_all = mask[:, None, :]
            norm2 = (n2 * m_all).sum((0, 2)) / m_all.sum((0, 2)).clamp_min(1.0)
        self.last_stats = {"beta": self.sharpness().detach().cpu(), "entropy_frac": frac.cpu(),
                           "norm2": norm2.cpu()}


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
    """[6] Collapse: p(y) = |<y|psi>|^2 / sum_y. Train with NLL on log p; sample/argmax only at inference.

    psi = to_psi(x) is a complex state (real and imaginary halves of one Linear). The basis
    vectors <y| are stored as two real tensors (basis_re, basis_im), so no complex
    parameter meets GradScaler or AdamW; the maths is that of one complex (V, d) basis.
    Runs in fp32 outside autocast. Log-probabilities are log p.clamp_min(eps) - log sum p.
    """

    def __init__(self, d_model, vocab):
        super().__init__()
        self.to_psi = nn.Linear(d_model, 2 * d_model)
        # Outcome vectors <y| of unit expected norm: complex normal entries with variance
        # 1/d (1/(2d) per real part). The first version used std 0.02 per entry (norm about
        # 0.02 sqrt(d), 0.16 at d = 64), which made the head fail the retrieval pre-flight
        # even on softmax attention; this scale passes it (decision D2, CLAUDE.md section 12).
        std = 1.0 / math.sqrt(2 * d_model)
        self.basis_re = nn.Parameter(torch.randn(vocab, d_model) * std)
        self.basis_im = nn.Parameter(torch.randn(vocab, d_model) * std)

    def forward(self, x):                                   # returns log-probabilities
        with torch.autocast(device_type=x.device.type, enabled=False):
            re, im = self.to_psi(x.float()).chunk(2, -1)
            # <y|psi> = sum_d conj(b_yd) psi_d, written out in real arithmetic
            amp_re = re @ self.basis_re.T + im @ self.basis_im.T
            amp_im = im @ self.basis_re.T - re @ self.basis_im.T
            p = amp_re ** 2 + amp_im ** 2
            return torch.log(p.clamp_min(BORN_EPS)) - torch.log(p.sum(-1, keepdim=True).clamp_min(BORN_EPS))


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

# qAIR-v2 — Quantum-Inspired Interference Attention for Multi-Path Reasoning

CSE499 capstone thesis (NSU), single student. You (Claude Code) are my engineering partner.
Read this whole file before any task. If an instruction here conflicts with something I say
in chat, ask me which one wins before you continue.

## 1. Research question

Chain-of-thought (CoT) reasons one step at a time. My hypothesis: if candidate reasoning
steps are held **in superposition** (complex amplitudes) and allowed to **interfere**, so that
compatible branches reinforce and contradictory branches cancel, a model can explore several
reasoning paths in parallel and reason better than sequential CoT at the same size.

**Track A (this repo, main contribution):** train small transformers **from scratch** (on
our own synthetic hypothesis suite, Stage B, then on ProsQA, Stage C), replacing softmax
attention with **interference attention**:
complex states, learned unitary rotations (main model: parameterised **circuit** gates;
dense unitaries as an upper-bound variant), Born-rule normalisation in place of softmax,
complex value mixing so phases can cancel, and Pauli expectations (soft measurements) read
back into the residual stream. The output head is the baselines' own softmax head (decision
D2, 2026-12-13: the Born-rule output head failed the retrieval pre-flight, section 12), so
the quantum and classical models differ in the attention only.

**Hypothesis, re-framed 2026-12-16** (pre-registered in section 7, "Stage B"). Two parts:
1. *Superposition* (motivation, from Coconut and Zhu et al.): a continuous state can hold
   several candidate answers or search frontiers at once. Cited, not claimed as ours.
2. *Interference* (the contribution): with complex amplitudes, evidence against a
   candidate can arrive with the opposite phase of the evidence for it, so contradicting
   evidence cancels that candidate before the single deferred collapse.

The claim is about **inductive bias** (what is learned, from how much data, and how), not
expressivity: a softmax transformer can also subtract, through signed values. Four lines
of evidence, each with a pre-registered test:
- *Advantage:* Q1 beats the parameter-matched softmax model A5 on tasks that need
  elimination.
- *Causality:* A8, the same model without interference, loses that advantage.
- *Mechanism:* cancellation is visible inside Q1 (the cancellation index rises with the
  amount to eliminate; partial decoherence at inference costs more where elimination is
  needed).
- *Dose-response:* the advantage grows with the amount of evidence to cancel.

Tasks where interference should not help (retrieval, composition) are controls with a
predicted equivalence. ProsQA alone cannot separate these (section 12, B1_zhu_sym), so it
is external validation, run last.

*Amended 2026-12-22 (amendment A-7, section 7), before any Q1 run on ProsQA:* Stage B
stopped after its calibration failed (section 12), so ProsQA is now the main experiment.
Two lines of evidence keep a pre-registered test, on ProsQA's rule-wrong problems:
- *advantage:* Q1 vs B1_zhu_sym (the same model with softmax attention), in place of A5;
- *causality:* Q1 vs A8.

*Mechanism* is reported descriptively (section 9). *Dose-response* and the retrieval
control are not tested. The thesis states these limits.

**Core claim: deferred measurement.** CoT collapses to one discrete token after every
step. Our model keeps only *soft* measurements (expectation values) inside the network and
collapses once, at the output. Training uses next-token NLL over the vocabulary; evaluation
collapses over the two answer candidates. Ablation A7
("early collapse") forces a hard collapse after every layer to test whether deferring
measurement is what matters.

**Related work this thesis must engage with:**
- Coconut (Hao et al., 2024): continuous latent chain-of-thought.
- Zhu et al., 2025, "Reasoning by Superposition": continuous thoughts encode several
  search frontiers at once.
- CoT2 (Gozeten et al., ICLR 2026).
- Rizvi-Martel et al., 2026, "Illusion of Superposition": COCONUT scores about the same on
  ProsQA without latent feedback. **This is the critique the experiments must answer.**
  Gains have to be traceable to interference, not to extra parameters or fine-tuning.
- Differential Transformer (Ye et al., 2024): classical subtractive attention (the
  difference of two softmax maps). A parameter-matched DiffAttn model is an exploratory
  Stage B control: if it matches Q1, the claim narrows from phase interference to
  cancellation in general.

## 2. Honesty rules for code, comments, logs and generated text

- Call it **quantum-inspired**. Everything is classically simulated with complex tensors.
  Never claim quantum speedup or quantum advantage.
- "Entanglement" here means **non-separable complex mixing across positions**, not true
  tensor-product entanglement. Say so wherever the word appears.
- "Qubits", "circuit" and "Pauli expectations" in the circuit-gate model are exact classical
  simulations: d_head = 2^n is *read as* n qubits, and the gates are 2^n × 2^n matrices.
  The PennyLane head in Q3 also runs on a simulator. Say so wherever these words appear.
- **Parameters are counted as real degrees of freedom** (a complex parameter counts as 2)
  in tests, tables and the thesis. Use `qair.utils.params.count_real_params`.
- Every ablation (A1–A7) must be **parameter-matched** (within ±1%, real DOF) to its
  reference model (section 7). Write a test that enforces this. B* and S* runs are
  intentionally not matched.
- Report mean ± std over **3 seeds** minimum. Never cherry-pick runs.
- If a result looks too good, check for data leakage between splits before reporting it.

## 3. Environment and workflow

- I write code locally in **VS Code**, push to **GitHub**, and train on **Google Colab
  (free T4, 16 GB, fp16 only, no bf16; sessions can drop at any time and last about 12 h max)**.
  Kaggle GPUs are a backup.
- Colab: mount Drive, `git clone` or `git pull` the repo, `pip install -e .`, then run modules
  with `python -m qair.<module>`. The notebook sets
  `QAIR_ROOT=/content/drive/MyDrive/<DRIVE_FOLDER>/<RUN_GROUP>` (cell 1 form fields; folder
  default `qAIR_2.0`, one run group per batch of runs, created if missing) and
  `QAIR_SCRATCH=/content/qair_local`.
  **Notebooks are thin drivers only. All logic lives in `src/`.**
- My local machine may have no GPU. Every component must run on CPU with a tiny config
  (seconds) for tests and smoke runs. **Never start long training runs locally.**
  Local env: `.venv` with Python 3.12 (matches Colab) and CPU-only torch.
  Device selection is CUDA if available, else CPU. Never MPS (patchy complex support) for
  a reported run. *Since 2026-12-22* `QAIR_DEVICE=mps` is opt-in, for smoke runs and analysis
  (e.g. `qair.analysis.dump_amplitudes`) on the M4 only. Two caveats: no test checks the
  complex ops on MPS against CPU, and MPS runs in fp32 while the T4 uses fp16 autocast.
- Google Drive layout. Paths come from config/env, never hard-coded:
  ```
  /content/drive/MyDrive/<DRIVE_FOLDER>/<RUN_GROUP>/   # e.g. qAIR_2.0/Zhu_Run_01
    raw/            # downloaded datasets (untouched)
    processed/      # cached preprocessed tensors, named by config hash
    checkpoints/    # <run_name>/{last.pt, prev.pt, best.pt, config.yaml}
    results/        # runs.jsonl, per-run metrics CSVs, figures
    hf_cache/       # HF_HOME (only needed later for Track B)
  ```
  Each run group has its own `results/runs.jsonl`, so `aggregate_results.py` (Phase 4) must
  read several groups. Existing groups: `Prototype_Run_B1_01`, `Full_Run_B1_01`,
  `Full_Run_B2_01`.
- At the start of a Colab run, copy the needed `processed/` file from Drive to `/content`
  (Drive I/O is slow). Write checkpoints and results back to Drive.
- Never commit data, checkpoints, results or secrets. Keep `.gitignore` up to date.

## 4. Repository layout (target)

```
qair-v2/
├── CLAUDE.md
├── pyproject.toml              # package "qair", src layout, pip install -e .
├── configs/
│   ├── base.yaml               # shared defaults
│   ├── data/prosqa.yaml
│   ├── model/{softmax_gpt,quantum_gpt}.yaml
│   ├── recipes/{zhu,zhu_sym,stage_b}.yaml  # shared training recipes (section 7)
│   └── experiments/            # one YAML per (model x ablation); seed set via CLI
│       └── stage_b/            # Stage B: {A5,Q1,A8}_{t1,t3}.yaml, smoke_t3.yaml
├── src/qair/
│   ├── config.py               # dataclasses + YAML loading + CLI overrides (key=value)
│   ├── paths.py                # resolves Drive vs local paths
│   ├── data/
│   │   ├── download.py         # fetch raw ProsQA (and later ProntoQA) into raw/
│   │   ├── tokenizer.py        # word-level vocab built from train split only
│   │   ├── preprocess.py       # raw -> tensors, cached by config hash
│   │   ├── symbolic.py         # symbolic graph encoding (Zhu et al. layout), from the cache
│   │   └── dataset.py          # Dataset + collate (padding, -100 label masking)
│   ├── layers/
│   │   ├── circuit.py          # RY/RZ/CNOT circuit unitaries (Kronecker products), PennyLane-checked
│   │   └── quantum_block.py    # ALREADY WRITTEN (see section 6). Extend, don't rewrite.
│   ├── models/
│   │   ├── skeleton.py         # shared GPT skeleton: embeddings, pre-LN blocks, MLP, head slot
│   │   ├── softmax_gpt.py      # standard GPT-2-style baseline, same skeleton
│   │   ├── quantum_gpt.py      # built from layers/quantum_block.py
│   │   └── registry.py         # build_model(cfg)
│   ├── baselines/
│   │   └── coconut.py          # B3 in Phase 3b (moved from Phase 5), B4 in Phase 5
│   ├── train.py                # training loop, checkpoint/resume, eval every N steps
│   ├── eval.py                 # test-set accuracy + per-difficulty breakdown
│   ├── report.py               # status, timing and final metrics of one run (read-only)
│   ├── bench.py                # times real training steps of an experiment (T4 benchmark)
│   ├── tasks/                  # Stage B synthetic tasks (section 7)
│   │   ├── core.py             # vocabulary, problems, slot/token encodings, nested splits
│   │   ├── retrieval.py        # T1
│   │   ├── elimination.py      # T3 (version 2); elimination_v1.py: the failed version 1
│   │   ├── audit.py            # shortcut audit: python -m qair.tasks.audit TASK
│   │   ├── data.py             # suites as datasets (per-epoch re-layout), K-candidate evaluation
│   │   ├── trainer.py          # the Stage B trainer (qair.train's Trainer with task hooks)
│   │   ├── frozen.py           # frozen tasks; refuses main and Q1 runs before the freeze
│   │   └── calibrate.py        # A5 calibration: plan / run / report (amendment A-5)
│   ├── analysis/
│   │   ├── probe_frontier.py   # Phase 6 mechanism analysis
│   │   └── interference.py
│   └── utils/{seed.py, ckpt.py, logging.py, hashing.py, params.py}
├── scripts/
│   ├── make_experiment_matrix.py   # writes all experiment YAMLs
│   ├── aggregate_results.py        # runs.jsonl -> mean±std tables (CSV + LaTeX)
│   ├── bench_qdevices.py           # PennyLane device benchmark (run on Colab T4)
│   └── preflight_retrieval.py      # CPU toy: can Born attention learn retrieval? (Phase 3a)
├── thesis_assets/tables/           # generated LaTeX tables that go into the thesis
├── notebooks/{colab_driver,kaggle_driver}.ipynb   # Colab: ProsQA runs, Stage B calibration (cells 8-12);
│                                                 # Kaggle: Stage B softmax runs (decision D6)
└── tests/                          # pytest, CPU only, the whole suite runs in < 60 s
```

## 5. Data: ProsQA (primary)

- Source: the ProsQA files released with Coconut (facebookresearch/coconut on GitHub, MIT
  licence), **pinned to commit `27273cb8cca4bb763c041a63b036d0c3b7cbbb48`**:
  `data/prosqa_{train,valid,test}.json`. The SHA-256 of each file is recorded in
  `configs/data/prosqa.yaml` and verified on every download.
  **Inspect the real files and print the schema and 2 examples before writing the
  preprocessing code. Don't assume field names.**
- Size: **17,886 train / 300 valid / 500 test** (checked against the real files at the
  pinned commit; this matches the Coconut paper). Assert these counts in code.
- Schema: `question` (str: facts, then "Is X a A or B?"), `answer` (str: "X is a A."),
  `steps` (list[str], 3–6 sentences), `idx_to_symbol` (list[str]: graph nodes, 14–28),
  `edges` (list of [u, v] meaning "u is a v", 15–63), `root` (entity node), `target`
  (answer node), `neg_target` (the other option's node).
- Inspection facts: the two options in the question are always {target, neg_target}; the
  gold answer is the first option 49.7% / 48.0% / 52.0% of the time (train/valid/test, so
  there's no order shortcut); no valid/test question appears in train; the train vocabulary
  has 62 word/punctuation types and valid/test contain no unseen tokens; the longest `cot`
  sequence is about 405 tokens, which fits max_len = 512.
- Each problem: a set of graph facts and rules, a question asking which of two concepts the
  entity is, gold reasoning steps, and the answer.
- Tokenisation: a **word-level vocab built from the train split only** (symbols, relation
  words, special tokens `<pad> <unk> <bos> <eos> <sep> <cot> </cot> <ans>`, with `<pad>` = 0).
  `<unk>` covers words never seen in train. `<sep>` is reserved and currently unused.
  Save the vocab with the processed cache.
- Two target formats, chosen by config **in `dataset.py`** (not in the cache):
  - `no_cot`: `<bos> question <ans> answer <eos>`
  - `cot`: `<bos> question <cot> steps </cot> <ans> answer <eos>`
  - Loss only on tokens after the question (labels = -100 elsewhere).
- Two input encodings, `data.format` (2026-12-11), also chosen **in `dataset.py`** from the
  same cache:
  - `text` (default): the ProsQA sentences above, with the train-split word vocabulary.
  - `symbolic`: Zhu et al.'s (2025) compact graph encoding, written by our own converter
    (`qair.data.symbolic`) from the cached graph, citing their code
    (github.com/Ber666/reasoning-by-superposition, commit 72d22af) but copying none of it.
    Each node is one token "0".."30" (its index in `idx_to_symbol`), with a fixed 42-token
    vocabulary (our 8 special tokens, 31 node tokens, `|`, `[Q]`, `[R]`):
    - prompt: `<bos> u v | u v | ... | u v [Q] c1 c2 [R] root` (edges "u is a v",
      the two candidates, the entity node)
    - `no_cot`: prompt `<ans> t <eos>`; `cot`: prompt `<cot> n1 ... nD </cot> <ans> t <eos>`,
      with n1 ... nD a shortest root→target path (D = `len(steps)` on every problem, checked)
    - Differences from their layout: `<bos>` for their leading `<eos>`, `<ans>` for `[A]`,
      and the `<cot>`/`</cot>` markers (they have none), kept so the protocol below and the
      forced-ending rate are the same in both encodings.
    - `data.reshuffle_each_epoch` (as their code does): training re-draws the edge order,
      the candidate order and the CoT path every epoch, as a pure function of
      (seed, epoch, example), so resume stays exact. Evaluation (and evaluating on train)
      always uses one fixed layout per example, with the candidates in question order.
    - `data.relabel_nodes` (default off): random distinct node ids per example. ProsQA's
      own numbering follows the graph's order, so "pick the larger id" scores about 58%;
      relabelling removes that leak.
    - Sequences: mean about 116 tokens (`no_cot`) / 121 (`cot`), max 201, vs about 225 for
      `text`.
- Metric (the same for **every** model): **restricted collapse** over the two candidates
  {target, neg_target}. At the answer's concept-token position, p is renormalised over the
  two candidate tokens and the larger one is the prediction. This is the reported accuracy,
  and shot sampling (section 6) is applied to it. Greedy exact match of the whole answer is
  logged as a secondary metric. Break both down by solution length (`len(steps)`) and
  graph size (nodes, edges).
  Protocol (confirmed):
  - `no_cot`: force the prefix `<entity> is a` after `<ans>`, then apply the 2-candidate
    collapse at the concept position.
  - `cot`: greedy generation up to `</cot>`. If there is no `</cot>` after 128 generated
    tokens, force `</cot>`. Then force `<ans> <entity> is a` and apply the same
    2-candidate collapse. Log the rate of forced endings per run.
  - `symbolic`: the same, except that the answer is the single node token right after
    `<ans>` (no forced prefix), so the collapse is read there.
- **Rule-based reference, in every evaluation block** (decided 2026-12-11). "Fewer
  parents": pick the candidate with fewer incoming edges (a tie counts as half right). It
  needs no reasoning and works in both encodings. Each block reports `rule_acc` (the rule's
  accuracy) and **`acc_rule_wrong`, the model's accuracy on the problems where the rule
  picks the wrong candidate: a headline metric in every report**, next to `acc`. A model
  that only counts parents scores 0 there. Its n is small, so always report it:

  | block (3-4 training hops) | n | rule_acc | n where the rule is wrong |
  |---|---|---|---|
  | valid (3-4) | 257 | 64.6% | 51 |
  | valid_ood (5-6) | 43 | 79.1% | **0** (`acc_rule_wrong` undefined) |
  | test (3-4) | 419 | 65.2% | 82 |
  | test_ood (5-6) | 81 | 71.6% | 7 |

  So the floor to beat is about 65%, not 50%, and the held-out 5-6-hop blocks are *easier*
  for the rule than the in-distribution ones.
  Secondary metrics added 2026-12-12, reported in every block next to `acc_rule_wrong`:
  - `acc_rule_tie`: accuracy where both candidates have the same number of parents, so
    the rule gives no signal (test 3-4: n = 128; valid 3-4: n = 80).
  - `acc_rule_not_right`: accuracy where the rule is wrong or tied (test n = 210, valid
    n = 131). Its larger n gives more power.
  
  The headline metric stays `acc_rule_wrong`.
- Cache: **one shared, format-independent cache** holding token-id segments (question,
  steps, answer), the two option token ids **in question order** plus which one is the
  answer, the concept-token index inside the answer, the graph (`idx_to_symbol`, `edges`,
  `root`, `target`, `neg_target`) and difficulty metadata, so every model uses the same
  vocab. Options are never stored target-first, so candidate order cannot leak the label:
  `processed/prosqa_<sha1(preprocess-config + raw file hashes + PREPROCESS_VERSION)[:10]>.pt`.
  Load it if present, otherwise build it. Write to a temp file, then `os.replace`.
- Preprocessing must report: split counts, vocab size, `<unk>` rates per split, sequence
  length percentiles per format, how often the gold answer is the *first* option in the
  question (shortcut check, should be about 50%), and questions duplicated across splits
  (leakage check).
- **ProntoQA is the second dataset (P2)**, built in Phase 7 with this same pipeline. It has
  negated rules, so it tests destructive interference (contradictions cancelling) more
  directly than ProsQA. Key comparison: the Q1 vs A1 gap on ProntoQA vs on ProsQA.
- Track B (frozen Qwen3.5-0.8B/2B with a reasoning head on StrategyQA/GSM8K) is future
  work. Don't build it unless I ask.

## 6. Model: interference attention (`src/qair/layers/quantum_block.py`)

This file is already written and tested (Phase 0). The pipeline below is the **target**
after Phase 3; items marked *(Phase 3)* are not implemented yet.
1. **Quantum encoding / superposition:** real input x becomes ψ = unit(W_r·x + i·W_i·x),
   unit-normalised per head and shared by q, k and v (`encoding=linear`; amendment A-1,
   approved 2026-12-13, section 12). The circuits U_q, U_k, U_v of item 2 are then the
   only role-specific parameters. The first form, ψ = r·e^{iθ} with r = softplus(·) and
   θ = π·tanh(·) (`encoding=polar`, the same parameter count), failed the retrieval
   pre-flight and is kept only for the record.
2. **Rotation gates:** a learned unitary per head, giving q, k, v. `gate_type` *(Phase 3)*:
   - `dense`: U = exp(A − Aᴴ) (the current implementation). Used by **Q1-dense**, the
     upper-bound variant.
   - `circuit`: n = log2(d_head) "qubits" (d_head must be a power of 2), L layers
     (default 4). Each layer applies RY then RZ on every qubit, then a CNOT chain
     CNOT(0,1), CNOT(1,2), …, CNOT(n−2,n−1). U is built from Kronecker products in
     PyTorch. Used by **Q1-circuit, the main model**. A test builds the same circuit in
     PennyLane (`default.qubit`) and checks that `qml.matrix(...)` equals our U to within
     1e-5 (same wire order and gate conventions).
3. **Interference / "entanglement":** complex overlaps a_ij = ⟨k_j|q_i⟩, causal mask,
   learnable per-head **sharpness** β *(Phase 3)*: a ← a·|a|^(β−1), then
   **Born normalisation** Σ_j|a_ij|² = 1 instead of softmax, then complex value mixing
   (phases can cancel). β is initialised to 1 and kept positive. Every attention variant
   gets the same per-head sharpness, including the softmax ones, where it acts as a
   learnable temperature: softmax(β·√dh·|a|) for A3, and softmax(β·q·k/√dh) for the
   softmax GPT baselines.
4. **Amplitudes:** the mixed complex state.
5. **Soft measurement** (no hard collapse inside the network) *(Phase 3)*. **Pauli readout
   for both Q1-circuit and Q1-dense**, so the two differ only in their gates. Per head, the
   *unnormalised* expectations ψᴴZ_iψ (n of them) and ψᴴZ_iZ_jψ for all pairs i < j,
   plus ‖ψ‖² as an explicit feature, so the cancellation signal (how much norm the
   interference removed) is kept. That gives n + n(n−1)/2 + 1 features per head (22 at
   d_head = 64), then a Linear layer into the real residual stream.
   The current [Re, Im] → Linear readout becomes an optional P3 variant (`readout=reim`).
6. **Collapse:**
   - **Training:** next-token NLL over the whole vocabulary, with the softmax baselines'
     own head for **every** model (decision D2, 2026-12-13; tied to the token embedding
     under `zhu_sym`). `BornHead`, p(y) = |⟨y|ψ⟩|² / Σ_y (`born_head=true`, outcome
     vectors initialised with unit expected norm), is kept as an optional P3 variant: it
     passed the retrieval pre-flight on 1 of 3 seeds (section 12).
   - **Evaluation, every model:** restricted collapse over the two candidates
     {target, neg_target}, p renormalised over the two (section 5). This is the reported
     accuracy.
   - **Eval-only shot sampling** *(Phase 3)*, applied to the restricted two-candidate
     distribution of every model: shots ∈ {1, 10, 100, 1000}, 5 repeats each. The
     prediction is the majority vote, with a seeded random tie-break for even shot counts.
     Report accuracy vs shots (mean ± std over the repeats).
   - **Q3's PennyLane head measures only the 2 candidates.**
7. **Latent think steps (Q1-think, P2; run only after the P1 results)** *(Phase 3 builds the
   hook, with K = 0 by default, which is identical to Q1)*:
   - K latent "think" positions between the question and `<ans>`. At each step, the
     final-layer state at the last position (its Pauli readout) is projected back as the
     next position's input embedding. No token is sampled and nothing collapses.
   - Loss on the answer only. K ∈ {0, 2, 4, 8}, with an optional Coconut-style curriculum.
     Report accuracy vs K, per difficulty.
   - Rationale: autoregressive decoding is repeated collapse; latent steps keep the
     reasoning in superposition until the single final measurement.

Ablation flags:
- `encoding ∈ {linear, polar}`: `linear` for every model (A-1); `polar` is not in the matrix.
- `gate_type ∈ {circuit, dense}`: Q1-circuit vs Q1-dense.
- `readout ∈ {pauli, reim}`: `pauli` everywhere by default; `reim` is the optional P3
  variant.
- `norm ∈ {born, softmax}`: A3.
- `coeff_phase`: complex coefficients a (Q1) vs |a| (A1 = Born(|a|)). The values v_j
  stay complex in A1, so A1 still interferes through them. It removes the coefficient
  phases only, not interference.
- `mixing ∈ {coherent, incoherent}` (decided 2026-12-12): A8, the **decoherent control**.
  - Incoherent mixing reads out a classical mixture of the values instead of their
    superposition: per head, the Pauli features of Σ_j |c_ij|² |v_j⟩⟨v_j|.
  - These are exactly the diagonal (j = k) terms of the coherent readout
    ⟨φ_i|O|φ_i⟩ = Σ_jk c_ij* c_ik ⟨v_j|O|v_k⟩. Every cross term, i.e. all
    interference, is dropped, as a dephasing channel would do.
  - A8 has the same parameters as Q1-circuit, so it is exactly matched. Q1 vs A8 asks
    whether interference itself helps.
- `pauli_order ∈ {2, full}` (decided 2026-12-12): `2` (default) gives Z_i, Z_iZ_j and ‖ψ‖².
  `full` gives all 2^n Z-strings, i.e. the whole computational-basis distribution from the
  same shots. A diagnostic flag only, used if Q1-circuit underperforms A5, to check
  whether the readout is the bottleneck.
- `use_unitary`: A2. Only meaningful for `gate_type=dense`, since circuit gates are
  unitary by construction.
- `born_head` (decision D2, 2026-12-13): `false` for every model, the softmax baselines'
  own head. `true` gives `BornHead`, an optional P3 variant. A4 (originally the
  DOF-matched softmax head for a Born-head Q1) is superseded; if a Born-head variant is
  run, its parameter matching must be designed first (it adds about 1.25M real DOF at the
  `zhu_sym` shape).
- `early_collapse` *(Phase 3)*: A7. After every layer, project each head's state onto its
  top-k basis states (k = 1), **renormalise** (as in a physical collapse) and **keep the
  phase**, with a straight-through estimator for the gradient. The same flag on the
  softmax GPT gives **A7c**, the classical twin (decided 2026-12-12): each head's output
  vector y becomes sign(y_k)·e_k for its largest-magnitude coordinate k (unit norm),
  straight-through. Collapse leaves any model only "which basis vector, which sign/phase",
  so A7 alone mostly measures that bottleneck. A7 vs A7c asks whether collapse hurts
  superposition more than it hurts classical attention.
- `use_phase`: kept in code, **not in the experiment matrix.** Setting it to False makes
  only the *encoding* real and non-negative. The complex rotation gates put phases back,
  so a_ij stays complex and interference is not removed. A1 is the real "no interference"
  ablation. It would also leave the phase Linear as dead, zero-gradient parameters, and it
  doesn't justify 3 seeds of T4 time.
- Q3 *(Phase 3)*: Q1-circuit with a PennyLane circuit output head (6 qubits,
  `StronglyEntanglingLayers`). The device is configurable; choose the default from
  `scripts/bench_qdevices.py` (Phase 4). The head has 2 outcomes, mapped to the options
  **in question order**, and is trained with a 2-way loss at the concept position.
  A6 (the classical twin) uses the same 2-way loss. Q3 is compared mainly against A6,
  not Q1.

Implementation notes:
- **Complex ops must run in fp32.** Wrap the quantum block in
  `torch.autocast(device_type=x.device.type, enabled=False)` (not hard-coded `"cuda"`, so the
  CPU tests exercise it) and cast its input to float32.
  AMP fp16 is fine for the MLP and embeddings only. Check that the loss has no NaN/inf
  under AMP on a CPU-simulated tiny run, plus one short GPU run.
- Each gate's U (`matrix_exp` or circuit product) is computed once per forward pass.
  Uq, Uk and Uv are three different matrices, so there is no repeated work to cache.
- Sharpness: parameterise β so it stays positive (β = exp(s), s initialised to 0).
  - Computed stably as p_ij = softmax_j(β·log(|a_ij|² + ε)), which is
    |a|^(2β) / Σ_j |a|^(2β) up to ε. The amplitudes are c_ij = √p_ij · a_ij / √(|a_ij|² + ε),
    with ε = 1e-6.
  - This is the same function as a·|a|^(β−1) normalised so that Σ_j|c_ij|² = 1, with no
    NaN at masked zeros and no underflow at large β.
- Dropout on the complex coefficients (decided 2026-12-12). The recipe's attention dropout
  (on softmax probabilities in the baselines) becomes dropout on c_ij, with the same p,
  before the values are mixed. Kept coefficients are scaled by 1/√(1−p), not 1/(1−p), so
  the expected Born norm Σ_j|c_ij|² is unchanged (2026-12-17, section 12).
- Every parameter is stored as a real tensor (BornHead basis as re/im, circuit angles real).
- Value mixing is linear, so Σ_j c_ij U_v ψ_j = U_v Σ_j c_ij ψ_j. U_v therefore also
  acts as a learned measurement basis for the Pauli readout. The readout itself sees only
  |ψ_x|², so phases reach it only through interference.
- Complex `nn.Parameter`s (`BornHead.basis`): if GradScaler, AdamW or gradient clipping
  mishandles complex gradients, store them as separate real and imaginary parameters, as
  `RotationGate` does. Same maths, so this fallback is pre-approved.
- `BornHead` log-probabilities: use log p.clamp_min(eps) − log Σp in place of
  log(p/Σp + 1e-12), which caps the loss at about 27.6.
- `softmax_gpt.py` must share embeddings, positional encoding, MLP, LayerNorm and the
  training code with `quantum_gpt.py`, so the **only** difference is the attention block
  and the head.

Resolved decisions (2026-12-08):
- Collapse happens at two stages: next-token NLL over the vocabulary in training, and the
  restricted two-candidate collapse at evaluation for every model. Q3's PennyLane head
  measures only the 2 candidates.
- Pauli readout uses unnormalised expectations plus ‖ψ‖² per head. Q1-dense uses the same
  Pauli readout; [Re, Im] is an optional P3 variant.
- A2 is for dense gates only. A5 is matched to the main model's real DOF (±1%), widening
  or narrowing the MLP as needed. The sharpness/temperature applies to every attention
  variant, softmax included. Q2 is P2.

- A7 renormalises after the top-1 projection and keeps the phase. Q3 and A6 use a 2-way
  loss at the concept position, with outcomes in question order; Q3 is compared with A6.
- Eval protocol confirmed (section 5). ProntoQA is a P2 dataset. Q1-think is P2, and
  Phase 3 builds its hook with K = 0 as the default.

- Q1-pause (P2) is the no-feedback control for Q1-think: same K, same compute, learned pause
  embeddings, no fed-back state. *Superseded 2026-12-12:* the primary step comparison is
  now Q1-think vs B3 (section 7), and Q1-pause is the secondary compute control.
- ProntoQA runs Q1-circuit, A1, B1 and A5 (3 seeds each); A7 is optional there.
- A7-int (P2, Phase 3 or later): A7's hard top-1 collapse after every layer (renormalised,
  phase kept), but the answer is a learned weighted combination of per-layer 2-candidate
  distributions (softmax-normalised layer weights, one small readout per layer). Log the
  learned layer weights. A7 itself stays unchanged as the clean P1 control. Key comparison:
  Q1-circuit vs A7-int (superposition vs combining many committed decisions, like CoT
  self-consistency voting).
- Initialisation: GPT-2 style (normal, std 0.02; residual output projections scaled by
  1/√(2·n_layers)) applies to the **shared skeleton only** (embeddings, MLPs). The
  attention modules and heads initialise themselves; quantum-specific parameters (phase
  layer, circuit angles, sharpness β) keep their own initialisation in Phase 3.

## 7. Experiment matrix

Order since 2026-12-16: **Stage B**, the synthetic hypothesis suite (pre-registered below),
then **Stage C**, ProsQA (the table and analysis that follow; 3 seeds each).

*Amended 2026-12-22 (A-7):* Stage B is stopped and Stage C (ProsQA) is the main experiment.
Only Q1-circuit and A8 are trained (3 seeds each), and A5 is not run. See "Amendment A-7"
under the Stage C analysis.

| ID | Model | Notes | Matched to | Priority |
|----|-------|-------|------------|----------|
| Q1-circuit | quantum GPT, circuit gates, Pauli readout, `no_cot` | **main model** | | P1 |
| B1 | softmax GPT, `no_cot` | direct-answer baseline (original recipe; memorised, see section 12) | | P1 |
| B1_zhu | softmax GPT, `no_cot`, Zhu et al. recipe (`configs/recipes/zhu.yaml`) | recipe check: can a baseline learn ProsQA from scratch at all? | | P1 |
| B2_zhu | softmax GPT, `cot`, Zhu et al. recipe | recipe check with explicit CoT | | P1 |
| B1_zhu_sym | softmax GPT, `no_cot`, symbolic encoding, Zhu et al. recipe as their code runs it (`configs/recipes/zhu_sym.yaml`) | **the official baseline** (3 seeds, 2026-12-16): test 3-4 67.7 ± 3.2%, close to but below the paper's ~75%; 43.5 ± 7.4% where the fewer-parents rule is wrong (section 12) | | P1 |
| B2_zhu_sym | softmax GPT, `cot` (shortest path of node ids), symbolic, `zhu_sym` recipe | the same with explicit CoT | | P1 |
| A5 | **parameter-matched classical**: softmax GPT with only the MLP hidden width resized (wider or narrower, as needed) to Q1-circuit's real-DOF count | **the key control** | Q1-circuit | P1 |
| A8 | Q1-circuit with `mixing=incoherent`: a classical mixture of the values instead of a superposition (all cross terms dropped) | **does interference itself help?** The mechanism control; Stage 1 | Q1-circuit (exact) | P1 |
| A1 | Q1-circuit with coefficients \|a\|: Born(\|a\|) | no phase in the attention coefficients (the values stay complex, so A1 still interferes through them) | Q1-circuit | P1 |
| A7 | Q1-circuit with `early_collapse` (top-1 basis projection per head after every layer, straight-through) | "collapse like CoT" control; run with A7c, after Stage 1 | Q1-circuit | P1 |
| A7c | A5 with `early_collapse` on each softmax head (largest coordinate, sign kept, unit norm, straight-through) | classical twin of A7: does collapse hurt superposition more than classical attention? | Q1-circuit | P1 |
| Q1-dense | quantum GPT, dense unitary gates, Pauli readout (same as Q1-circuit), `no_cot` | upper-bound variant; only the gates differ from Q1-circuit | | P2 |
| B2 | softmax GPT, `cot` | explicit CoT baseline (original recipe; memorised, see section 12) | | P2 |
| Q2 | quantum GPT (circuit), `cot` | quantum model with explicit CoT | | P2 |
| Q1-think | Q1-circuit with latent think steps (section 6, item 7), Coconut-style curriculum | **primary step comparison: Q1-think vs B3** (same curriculum, K and compute; only the attention differs). Phase 3b, run whatever Stage 1 shows | | P1 |
| B3 | softmax GPT with the same latent steps as Q1-think (Coconut-style continuous thought) | the classical side of the primary step comparison. Phase 3b (moved from Phase 5) | | P1 |
| Q1-pause | Q1-circuit with K learned pause embeddings, no fed-back state (same K, same compute) | secondary step control (compute without feedback) | Q1-think | P2 |
| A7-int | A7 whose answer combines the per-layer 2-candidate distributions with learned softmax layer weights (one small readout per layer) | "many committed decisions" (like self-consistency voting) vs superposition; log the layer weights | Q1-circuit | P2 |
| ProntoQA | the second dataset (negated rules): Q1-circuit, A1, B1, A5 (3 seeds each; A7 optional) | key comparison: the Q1 vs A1 gap on ProntoQA vs ProsQA | | P2 |
| Q1-dense-reim | Q1-dense with the [Re, Im] readout | optional readout variant (not an ablation, not matched) | | P3 |
| Q3 | Q1-circuit + PennyLane circuit output head (6 qubits, `StronglyEntanglingLayers`, simulated; 2-way loss) | hybrid circuit head; compared mainly against A6 | | P3 |
| A6 | Q3 with the PennyLane head replaced by a classical head (same 2-way loss) | classical twin of Q3 | Q3 | P3 |
| A2 | `use_unitary=False` | no unitary constraint (dense gates only) | Q1-dense | P3 |
| A3 | Q1-circuit with `norm=softmax`: softmax(β·√dh·\|a\|) | quantum encoding, classical normalisation | Q1-circuit | P3 |
| A4 | *superseded by decision D2 (2026-12-13)*: every model now has the softmax head. A Born-head variant (`born_head=true`) stays in code; its matching is designed if it is run | | | P3 |
| B4 | B3 without latent feedback | the "Illusion of Superposition" control | | P3 |
| S* | Q1-circuit sweeps: `n_qubits` ∈ {4, 5, 6} (d_head 16/32/64, with d_model = n_heads·d_head), layers ∈ {2, 4, 6} | scaling | | P3 |

Run P1 first, then P2, then P3. With A1 defined as Born(|a|), Q1 = Born(a), A1 = Born(|a|)
and A3 = softmax(β·√dh·|a|) form a clean set: Q1 vs A1 isolates phase, A1 vs A3 isolates
the normalisation. "Matched to" means within ±1% real DOF, enforced by a test.
A5 may need a *narrower* MLP than B1: Q1-circuit's attention has fewer parameters than
standard attention, so the exact width depends on the vocab size (computed in Phase 3).
A5 and A7c set `model.match_params_to: quantum_gpt`: their MLP width is computed when the
model is built, against Q1-circuit at the same shape (n_qubits, heads, layers, vocab), so it
stays matched at any n_qubits.

### Stage B: synthetic hypothesis suite (pre-registered 2026-12-16, before any Q1 run on it)

Scope: the minimum path is **T1 + T3**. T4 (multi-path graphs with dead ends) follows if
time allows; T2 (two-hop composition, a control) comes last. T4 and T2 get their specs and
predictions added here before they are built. Every task that is built is reported.

Common setup (every task, every model):
- **Generator** `qair.tasks` (our own code). A solver checks that every problem has
  exactly one correct candidate. The problems are a pure function of the generator
  version and the split seeds, so they are regenerated for every run (about 2 s) instead
  of cached; a fingerprint of every problem (`qair.tasks.core.fingerprint`) is logged with
  every run (decided 2026-12-16). It is frozen after calibration and never changed after a
  Q1 run: `qair.tasks.frozen` records the frozen fingerprint, lr, knobs and layout, and
  until then the trainer refuses every run except A5 calibration seeds and smoke runs.
- **Symbols:** a pool of 64 symbol tokens. Each problem draws distinct random symbols for
  its entities, properties and candidates, so no symbol has a fixed role. The relation
  tokens are fixed.
- **Input, one fact per position** (decision D3):
  - A position's embedding is E_s[s] + E_r[r] + E_o[o] plus a learned position. The three
    tables are over one vocabulary, so (a r b) ≠ (b r a).
  - Other items use the same three slots: query (e, QUERY, ·), candidate (c, CAND, ·),
    answer (·, ANS, ·), start (·, BOS, ·).
  - The same input layer for every model (shared skeleton). The head is tied to E_s.
  - Robustness check (descriptive): the token format `s r o |`.
- **Layout:** start, the facts in random order, the query, K candidates in random order,
  answer. The answer symbol is predicted at the answer position, with NLL over the
  vocabulary at that one position. Fixed sequence length within a task (T1: within each
  P, amendment A-6). T3's layout may change once, at calibration (amendment A-5).
- **Metric:** K-candidate restricted collapse (section 5's collapse with K candidates):
  p renormalised over the K candidates at the answer position, then argmax.
- **Splits:**
  - training sets of N ∈ {2k, 8k, 32k} problems, nested (2k ⊂ 8k ⊂ 32k);
  - the problems are fixed; the fact order and candidate order are re-drawn every epoch,
    as a pure function of (seed, epoch, example);
  - valid 2k (best checkpoint, early stopping), test as given per task, OOD sets
    descriptive;
  - every split from its own generator seeds, deduplicated within and across splits by
    exact content (the same facts, query and candidates, up to order; amendment A-3).
- **Models** (4 layers, 4 heads × 32, n_qubits 5, d_model 128): Q1-circuit (section 6:
  A-1 encoding, circuit gates, Pauli readout, the softmax head), A5 (MLP width matched,
  ±1% real DOF) and A8 (exact).
- **T3 extras** (exploratory, not in the Holm family), at N = 8k with 5 seeds each:
  - A1, A7 and A7c (as in the ProsQA matrix below);
  - B: softmax at the default MLP width (unmatched);
  - **DiffAttn** (decision D4), Differential attention (Ye et al., 2024):
    - each head attends with softmax(Q₁K₁ᵀ/√d) − λ·softmax(Q₂K₂ᵀ/√d) over V;
    - λ is re-parameterised and the per-head normalisation is scaled by (1 − λ_init), as
      in the paper;
    - the paper's layout: half as many heads, each with two 32-dimensional query/key
      halves and a 64-dimensional value;
    - MLP width matched to Q1 (±1% real DOF, tested).

    It is the classical cancellation control: if it matches Q1 on T3, the claim narrows
    from phase interference to cancellation in general.
- **Recipe**, the same for every model:
  - AdamW betas (0.9, 0.999), weight decay 0.01 on all parameters, dropout 0.1, tied
    head, tanh GELU, batch 64;
  - constant lr, chosen from {3e-4, 1e-3} on A5 only (calibration seeds);
  - at most 20k steps, evaluation every 500 steps, patience 10, best checkpoint on valid
    accuracy;
  - not stated in the pre-registration, fixed 2026-12-16 before calibration (as in
    `zhu_sym`): no gradient clipping, no warmup; 320 learned positions (the longest input
    is the token format with 18 extra T3 facts at K = 10: 319). All in
    `configs/recipes/stage_b.yaml`.
  - Calibration runs are evaluated at the end on valid only (`eval.final_splits=[valid]`),
    so the test sets stay unseen until the main runs.
- **Seeds:** 5 per (model, task, N) cell, from seed 0. Raised to 10 for T3 if A5's
  seed-to-seed SD at N = 8k (calibration) exceeds 3 points. Calibration seeds (900-902)
  are never reused.

Before any run:
- **Shortcut audit** (per task, reported), each on valid. The listed heuristics, a
  per-candidate logistic regression on surface features (mentions per relation, fact
  counts of linked properties, positions) and a 1-layer softmax model must stay within 3
  points of their stated floors (a floor stated as an upper bound: at most 3 points above
  it). If not, the generator is fixed before calibration. `python -m qair.tasks.audit
  TASK`; any setting chosen at calibration is re-audited before it is frozen.
- **Calibration** (A5 only; the criteria of amendment A-5 below). For T3, A5's valid
  accuracy at N = 8k must lie between chance + 20 points and 90%, and beat the best single
  heuristic at each d ≥ 1 by 10 points. T1 aims for A5 below 90% at N = 2k; if no P ≤ 64
  achieves it, T1 is reported as a ceiling control. Then the generators are frozen and
  their hash recorded here.

**T1, retrieval (control).**
- Facts (k HAS v): P per problem, with distinct keys and distinct values.
- P ∈ {8, 16, 32}, in equal shares, in every split.
- The query is one of the keys. K = 4 candidates: the answer and the values of 3 other
  facts in the problem.
- Chance 25%; every candidate appears exactly once. The 3 other candidates are drawn so
  that each has the answer's status as a key (each value is mentioned the same number of
  times; an audit fix, amendment A-4).
- Sequence: P + 7 positions (15 / 23 / 39), fixed within each P (amendment A-6).
- Test 5k (equal over P). OOD (descriptive): P = 64, 2k problems. Knob: P.

**T3, elimination (the main task), version 2** (amendment A-2; `qair.tasks.elimination`).
Version 1, as pre-registered in commit 3466f7b, failed the shortcut audit (section 12) and
is kept only as `qair.tasks.elimination_v1`, to reproduce that result.
- Roles:
  - the queried entity e and 2 distractor entities;
  - K = 8 candidates;
  - one property per evidence fact ("p FITS c" or "p EXCLUDES c"), each held by exactly
    one entity ("x HAS p"). A property held by e is a held property; every other property
    gets a random distractor holder (each distractor entity holds at least one).
- Relations HAS, FITS, EXCLUDES. Every candidate has exactly one FITS fact and one
  EXCLUDES fact, and every property carries exactly one evidence fact, so neither mention
  counts nor property statistics carry a signal. 32 facts per problem (16 HAS, 16
  evidence) at every d; 43 positions.
- Status of each candidate, by who holds the properties behind its two facts:

  | candidates | FITS property held by | EXCLUDES property held by | evidence |
  |---|---|---|---|
  | the answer | e | a distractor entity | supported |
  | **d decoys** | e | e | supported, then **cancelled** |
  | 2 excluded-only | a distractor entity | e | against |
  | 5 − d unsupported | a distractor entity | a distractor entity | none |

- **Dose d ∈ {0, 1, 2, 3}**, in equal shares in every split, at a fixed length.
- Floors per d (the audit's binding heuristics):
  - random, net mentions, mentioned last, ignore holders: 12.5%;
  - positive evidence only (supported by a held property): 1/(1+d) = 100 / 50 / 33 / 25%;
  - negative evidence only (not excluded by a held property): 1/(6−d) = 17 / 20 / 25 / 33%;
  - relation-blind count (exactly one of its two facts from a held property, ignoring
    FITS vs EXCLUDES): 33% at every d;
  - query-blind "different holders" (its two properties have different holders): at most
    33% (an upper bound; the value depends on the random holders).

  At d = 0 no elimination is needed (the control condition; "positive evidence only" is
  the full solution there); at d ≥ 1 both kinds of evidence are.
- Test 10k (2.5k per d). OOD (descriptive): K = 10 (2 excluded-only, 7 − d unsupported),
  d up to 5.
- Knob: m extra (property, evidence fact) pairs about non-candidate symbols, half held by
  e and half by distractor entities (m even, at most 18 with 64 symbols; each adds 2
  facts). The layout alternative of amendment A-5 makes the task easier.

**Amendments** (2026-12-16, after the shortcut audit, before any calibration run and
before any Q1 run on Stage B; approved 2026-12-16 as items A-E of the audit review.)
- **A-2 (T3 version 2).** Version 1 (K = 6, 3 held and 3 distractor properties, 18 facts,
  3 − d excluded-only) failed the audit: several facts shared a property, so the property
  statistics behind a candidate's facts depended on its status (logistic regression 35.9%,
  chance 16.7%), and the count of held facts, ignoring FITS vs EXCLUDES, scored 1/(4 − d),
  100% at d = 3. Equalising per-side fact counts with filler facts (22 facts) left 22.3%.
  Version 2 (above) passes. Its negative-only floor rises with d, by design.
- **A-3 (deduplication).** By exact content, not by structure up to renaming: every T1
  problem with the same P has the same structure, and T3 has only about 10³ structures per
  dose, so structural deduplication would empty the test sets. What is held out is new
  symbol bindings; the OOD sets give new structures.
- **A-4 (audit).** T3's binding heuristics add the relation-blind count and the
  query-blind "different holders" rule (an upper bound). The surface features add each
  linked property's FITS share and the candidate's list position. T1's generator fix: the
  answer was slightly more often also a key than the other candidates ("most mentioned"
  25.5%); the other candidates now match its key status (25.0%).
- **A-5 (calibration, T3).** The lr is chosen per task: the one of {3e-4, 1e-3} with the
  higher mean valid accuracy of A5 over seeds 900-902 at the calibration cell, where the
  criteria are then checked (means over the 3 seeds, valid):
  1. overall accuracy between chance + 20 points (32.5%) and 90%;
  2. at each d ≥ 1, at least 10 points above the best single heuristic at that d (as
     measured by the audit on valid; with the floors above: 60 / 43.3 / 43.3% at
     d = 1 / 2 / 3). At d = 0, "positive evidence only" is the full solution, so this
     criterion does not apply there.

  If criterion 1's lower bound or criterion 2 fails, every model's T3 runs switch to the
  blocked layout (start, query, the HAS facts, the evidence facts, each block in random
  order, then the candidates and answer), and A5 is calibrated again. If accuracy exceeds
  90%, m is raised over {6, 12, 18} until it passes. If no setting passes, stop and report
  before any Q1 run on T3: nothing else changes without a new amendment.
- **A-6 (T1 length).** T1's length is set by P, so it is fixed within each P.

Predictions. P1-P5 form one Holm family (α = 0.05); C1 is a separate equivalence test.

| ID | Prediction | Primary statistic | Supported if | Refuted if |
|---|---|---|---|---|
| C1 | T1: Q1 ≈ A5 (control) | final test accuracy at N = 32k, Q1 − A5 | the 90% CI lies within ±5 points (TOST) | it doesn't. Gate: if Q1 trails A5 by more than 10 points, stop and report before T3 |
| P1 | T3 advantage: Q1 > A5 | final test accuracy on d ≥ 1 at N = 8k, Q1 − A5 | the 95% CI is above 0 | the CI includes 0 or is below it |
| P2 | T3 causality: Q1 > A8 | the same, Q1 − A8 | the 95% CI is above 0 | the CI includes 0 or is below it |
| P3 | specificity: the gap is larger where elimination is needed | gap(Q1 − A5) at d = 3 minus at d = 0, N = 8k | the 95% CI is above 0, on accuracy and on log-odds | either CI includes 0. Not testable (and not counted as support) if A5 exceeds 95% at d = 0 |
| P4 | dose-response | OLS slope of gap(Q1 − A5) over d = 0..3, N = 8k | the 95% CI is above 0 | the CI includes 0 or is below it |
| P5 | mechanism (Q1, N = 8k) | (a) slope over d of the cancellation index; (b) the accuracy cost of partial decoherence (λ = 0.5) at d = 3 minus at d = 0 | both 95% CIs are above 0 | either CI includes 0 or is below it |

- Why final accuracy, and why these N:
  - Learning-curve areas (over log N) are reported for every model and task, but only
    descriptively. The CPU pre-flight showed Q1 learning retrieval more slowly than
    softmax (section 12).
  - C1 asks whether Q1 can retrieve at all, so it is tested at the largest N.
  - P1-P5 ask about an advantage, so they are tested at the calibration point (N = 8k),
    where A5 is between floor and ceiling; at 32k both could be at ceiling.
- P5 definitions:
  - Cancellation index: §9's definition, 1 − ‖Σ_j c_ij v_j‖ / Σ_j |c_ij|‖v_j‖, at the
    answer position, averaged over heads and layers.
  - Partial decoherence: every layer reads out λ·(coherent) + (1 − λ)·(incoherent)
    features (A8's readout), at evaluation only.
  - The curve over λ ∈ {0, 0.25, 0.5, 0.75, 1} is descriptive.
- Statistics:
  - The unit is a training seed.
  - Paired bootstrap: problems are resampled with replacement within each dose stratum
    (one draw shared by all models); seeds are resampled per model. 10,000 resamples,
    percentile intervals.
  - Seed-to-seed SD is reported. At 5 seeds with SD 3 points, the detectable difference
    is about 5 points.
  - Every run started is reported; no seed is dropped. No model is tuned: the lr chosen
    on A5 applies to all.
  - Effect sizes with their intervals are reported whatever the outcome.
- Exploratory, reported descriptively: the extras (A1, A7 vs A7c, B, DiffAttn), the OOD
  sets, the token format, and the learning curves (including whether the gap shrinks
  with N).

Runs (minimum path):

| block | models | N | seeds | runs |
|---|---|---|---|---|
| T1 | Q1, A5, A8 | 2k, 8k, 32k | 5 | 45 |
| T3 | Q1, A5, A8 | 2k, 8k, 32k | 5 (10 if A5's SD > 3) | 45 (90) |
| T3 extras | A1, A7, A7c, B, DiffAttn | 8k | 5 | 25 |
| token format | Q1, A5, A8 on T1 and T3 | 8k | 5 | 30 |
| calibration | A5 | 8k (T1: 2k) | 900-902 | about 12-30 |

Softmax runs go to Kaggle (decision D6); quantum runs go to Colab. The per-run time comes
from `qair.bench` on the synthetic configs, before the runs.
*Note 2026-12-16:* the A5 calibration runs on Colab Pro instead of Kaggle
(`notebooks/colab_driver.ipynb`, cells 8-12; run group `Stage_B_calibration_01`). Decision D6
is unchanged for the later softmax runs.

Order:
1. Build: generators and solver, the slot input, K-candidate evaluation, the analysis
   code (tested on fake results), DiffAttn, the Kaggle driver.
2. Shortcut audit, then calibration; freeze the generators.
3. Benchmark, then T1 (gate), then T3 and its extras, then analysis.
4. T4 (pre-registered first) if time allows.
5. Stage C (ProsQA; always runs), then Phase 3b, then T2 if time allows.

### Pre-registered analysis (Stage C, ProsQA; decided 2026-12-12, before the first Q1 run)

What the thesis claims is the **architecture**: interference attention (complex
superposition, unitary circuit gates, phase interference that can cancel contradicting
paths, one deferred Born-rule collapse) in place of softmax attention. Every comparison is
between models that differ **only** in the attention block and the head, all trained with
the validated `zhu_sym` recipe and data, unchanged.
- **Primary comparison:** Q1-circuit vs A5, on test (3-4 hops) accuracy on rule-wrong
  problems (`acc_rule_wrong`, n = 82).
- **Mechanism comparison:** Q1-circuit vs A8, on the same metric.
- **Success criterion:** the 95% confidence interval of the difference excludes 0. It
  comes from a paired bootstrap over problems × seeds:
  - resample the 82 problems with replacement (one draw shared by both models);
  - independently for each model, resample its 3 seeds with replacement;
  - the statistic is the difference of the mean accuracies; 10,000 resamples, percentile
    interval.
  
  No fixed threshold. The effect size (difference in points, with this interval) is
  always reported, whatever the outcome.
- Model selection is unchanged: best.pt on valid accuracy (3-4 hops), never on
  `acc_rule_wrong`. Every run started is reported; no seed is dropped.
- Secondary metrics are reported for every model, descriptively: `acc`, `acc_rule_tie`,
  `acc_rule_not_right`, the held-out 5-6-hop blocks (rule-wrong n = 7 on test, 0 on valid:
  too small to show reasoning), shots and exact match.
- No model is tuned. If a model cannot train under `zhu_sym`, any recipe change applies to
  every model, and the baselines are re-run.

**Amendment A-7** (2026-12-22, before any Q1-circuit or A8 run on ProsQA; no Q1 result
has been seen).

Why:
- Stage B's A5 calibration failed on both tasks (section 12, 2026-12-17).
- The compute left (about 50 Colab units, plus Kaggle's free T4) covers Q1-circuit and A8
  on ProsQA, but not a new classical baseline as well.

The changes:
- **Primary comparison: Q1-circuit vs B1_zhu_sym**, in place of A5. Same metric
  (`acc_rule_wrong`, test 3-4, n = 82) and same paired bootstrap. B1_zhu_sym's 3 finished
  seeds (`Zhu_Run_02`) are reused, not re-run.
  - B1_zhu_sym is the same model with softmax attention: the same skeleton, MLP width,
    head, recipe and data. Only the attention block differs (tested).
  - Q1-circuit has fewer real parameters (12,650,904 vs 14,602,776), so an advantage for
    Q1 cannot come from extra parameters. A5, matched within ±1%, would add one thing
    only: whether Q1 is better per parameter if the two tie. It is not run.
  - B1_zhu_sym's training code path is unchanged. Checked 2026-12-22: a tiny symbolic
    softmax model (`smoke_sym`, `no_cot`, 30 steps) gave identical losses, learning rates
    and gradient norms at B1_zhu_sym's commit (731d88c) and at the current code. A test
    pins its run name and config hash.
- Known differences from B1_zhu_sym, recorded rather than fixed (it has already run):
  1. B1_zhu_sym's per-head temperature was weight-decayed (decay on all parameters).
     Q1's sharpness β and circuit angles are exempt (2026-12-17, section 12). Over a run
     the decay moves the temperature toward 1 by about 1.7% (lr 1e-4 × decay 0.01 ×
     17,400 steps).
  2. Torch and CUDA versions differ by date. Every run logs them, and all are on T4s.
  3. Its results predate `acc_rule_tie` and `acc_rule_not_right`. These come from
     re-evaluating its best.pt, with no training.
- **Mechanism comparison unchanged:** Q1-circuit vs A8 (exactly matched), same metric and
  bootstrap. Both are trained at the current code on T4s (Colab or Kaggle), 3 seeds each.
  The Pauli readouts and the cancellation ratio (section 9) are reported descriptively.
- **Stage B is reported as attempted:** the pre-registration, the shortcut audit, the
  failed calibration and the T1 diagnosis (section 12). No Stage B run on Q1 took place;
  C1 and P1-P5 are not tested.
- **External references** are descriptive only, never in a statistical comparison, and
  in their own labelled tiers in `scripts/build_thesis_benchmark_table.py`:
  - published ProsQA results: pretrained and fine-tuned GPT-2 (124M), final-answer
    accuracy on all 500 test problems. A different model size, training and metric, so
    not comparable. Zhu et al.'s from-scratch models are the closest;
  - off-the-shelf instruct LLMs (Qwen2.5), with answers parsed from generated text.

### Step experiments (decided 2026-12-12, Phase 3b)

Latent steps are a setting that gives the attention more room to reason, not a new thesis.
- **Primary:** Q1-think vs B3. B3 is a softmax GPT with identical latent steps
  (Coconut-style continuous thought): the same curriculum, K and compute. Only the
  attention (and head) differ.
- **Secondary:** Q1-pause, the compute control.
- These run whatever Stage 1 shows.

### Run stages and compute budget (decided 2026-12-12)

*Updated 2026-12-16:* Stage B (above) now runs before the ProsQA runs below. Its own
compute comes from `qair.bench` on the synthetic configs. "Stage 1" below is now Stage C.

*Replaced 2026-12-22 (amendment A-7): there are no stages now.* The whole plan is one set
of ProsQA runs:
- Q1-circuit, 3 seeds on Colab: 7.27 h each on a T4 (`qair.bench`), about 44 of the
  roughly 50 units left. A T4 can't fit the batch of 256, so it uses
  `train.micro_batch_size=128`.
- A8, 3 seeds on Kaggle's free T4.
- Compared with B1_zhu_sym's 3 finished seeds.

The plan below is kept for the record.

Within about 200 Colab Pro units (about 100 T4-hours at roughly 2 units per hour; check
the rate in Colab), items 1-3 always fit:
1. B1_zhu_sym seeds 1 and 2: done (2026-12-16, section 12).
2. **Stage 1:**
   - the T4 benchmark (`python -m qair.bench`);
   - the Q1-circuit seed-0 prototype (the first 50 epochs of the real run, with
     `train.stop_after_steps=2900`, then resumed);
   - Q1-circuit, A5 and A8, 3 seeds each.
3. **The primary step comparison:** Q1-think vs B3, 3 seeds each (Phase 3b).
4. Whatever is left goes to A7 + A7c (fewer seeds if needed), then A1, Q1-dense,
   Q1-pause and B2_zhu_sym.

Estimate before the benchmark: items 1-3 take about 72 T4-hours, or about 83 hours with
15% for dropped sessions, which is about 166 units.
- If the benchmark shows a Q1 run takes 6 h or more, the softmax runs (B1 seeds, A5, B3)
  move to free GPU time (the Colab free tier, or a Kaggle T4), so items 1-3 still fit.
- All seeds of one model run on the same GPU type, and every run logs its GPU.

Original defaults (`configs/base.yaml`, used by B1 and B2; they memorised, see section 12):
n_qubits = 6 (so d_head = 64 and d_model = 256), heads = 4, layers = 4,
dropout = 0, AdamW lr = 3e-4 with betas (0.9, 0.95), warmup = 500 steps, then cosine decay
to 10% of the lr, weight decay = 0.1 on weight matrices and embeddings only, gradient
clipping 1.0. **Effective batch size 64 for every model**; models that don't fit in memory
use gradient accumulation (`train.micro_batch_size`), with the loss normalised over the
whole effective batch so accumulation is exact. At most 50 epochs, evaluation once per epoch,
early stopping on validation accuracy with patience 10 evaluations, ties broken by
validation loss (the valid set is small, so one example moves accuracy by about 0.3%).
Pick the best checkpoint on **valid**, report on **test** once.

### Training recipe (decided 2026-12-09)

- **The training setup is shared by all models.** Models differ only in the attention block
  and the head (section 6). Optimiser, lr schedule, epochs, hop filter, batch and model shape
  (layers, heads, width) are the same for every model in a comparison.
- **Phase 3 models use the same recipe as the winning baseline.** A recipe lives in one file
  under `configs/recipes/`, which every experiment using it includes through `_base_`
  (after its model file), so it cannot drift between models.
  **The winning recipe is `zhu_sym`** (2026-12-12; B1_zhu_sym, section 12), so every Phase 3
  model uses `configs/recipes/zhu_sym.yaml` and the symbolic data unchanged.
- Candidate recipes:
  - Original defaults above (`configs/base.yaml`): B1, B2. Memorised (section 12).
  - **Zhu et al. 2025** (`configs/recipes/zhu.yaml`): B1_zhu, B2_zhu. 2 layers, 12 heads ×
    64 = d_model 768, AdamW betas (0.9, 0.95), weight decay 0.01, **constant lr 1e-4, no
    warmup**, effective batch 64, `train_hops` 3-4, at most 300 epochs, patience off, a
    checkpoint every epoch. The 3-4-hop filter gives 14,785 / 257 / 419 problems
    (train / valid / test): exactly the counts of the paper's Table 4.
- Deviations from the paper (arXiv 2505.12514v3, section 5.1 and App. C):
  - The paper uses 8 heads at d_model 768. Our width rule (d_model = n_heads·2^n_qubits)
    needs a power-of-2 head size, so 12 × 64 keeps the width and changes the head count.
  - The paper doesn't state its batch size; we use 64 (as for every model).
  - The paper's "300 epochs" is stated for Coconut's multi-stage curriculum (25 epochs per
    stage); the CoT / no-CoT budget is not given separately. We give them 300.
  - Weight decay only on weight matrices and embeddings, as for every model here.
  - Tokens: the paper makes each graph node its own token; our word-level vocabulary
    (section 5) does the same (every symbol is one word).
  - Reference numbers: CoT and no-CoT reach about 75% (chance 50%; the fewer-parents rule
    alone scores about 65%, section 5), Coconut near-perfect; a 12-layer CoT model reaches 83%.
  - **`zhu_sym`** (`configs/recipes/zhu_sym.yaml`, decided 2026-12-11): B1_zhu_sym,
    B2_zhu_sym. `zhu.yaml` plus what Zhu et al.'s **code** does (read at commit 72d22af):
    symbolic encoding re-laid out every epoch; batch **256 per optimizer step** (128 per GPU
    × 2 GPUs under torchrun, gradients averaged; about 58 steps per epoch); dropout 0.1 on
    embeddings, attention and residual branches; AdamW betas **(0.9, 0.999)** (torch's
    default; the paper says 0.95); weight decay 0.01 on **all** parameters; no gradient
    clipping; output head tied to the token embedding with no bias; tanh-approximate GELU.
    Their data files are exactly our 3-4-hop problems (same counts, same order).
  - Deviations of `zhu_sym` from their code: 12 heads × 64 (they use 8 × 96; our width
    rule), fp16 autocast on the T4 (they train in fp32), the `<bos>`/`<ans>`/`<cot>` tokens
    above, 512 learned positions (they have 1024; sequences are at most 201), the loss
    averaged over the whole effective batch's answer tokens (theirs: per GPU, then averaged
    over the 2 GPUs; equal for `no_cot`, where every example has 3 loss tokens), and the
    metric: our 2-candidate collapse with `<ans>` forced, where they generate greedily
    (batch 1, up to 64 tokens) and compare the text after the last `[A]` with the target
    (our greedy exact match is the closest secondary metric). They pick the best
    checkpoint by hand on valid accuracy; we do it automatically (`best.pt`).
  - B1_zhu vs B1_zhu_sym changes 9 settings at once (encoding, re-layout, batch, dropout,
    betas, decay set, clipping, tied head, GELU form). Attribution runs: later, optional.
- **Hop filters and model selection.** `data.train_hops` filters training (before
  `train_subset`). `data.eval_hops` picks the hops evaluated (default all). Valid and test
  are each reported as two blocks: in-distribution (evaluated hops that were trained on:
  used for `best.pt`, early stopping and the headline test number) and held-out
  (`valid_ood` / `test_ood`: evaluated hops not trained on, e.g. 5-6, a length-generalisation
  test). With 3-4 training hops the held-out blocks are small (valid 43, test 81, so about
  ±5.5% standard error on test): always report their n.
- What a B1_zhu success would show: that this recipe trains. It would not show which of the
  changed settings mattered (layers, width, heads, lr, schedule, weight decay, hops, epochs).
  Attribution runs: later, optional.
- A5 at any recipe shape: its MLP width comes from `qair.models.registry.match_mlp_hidden`
  (tested within ±1% at 4 heads × 4 layers and at 12 heads × 2 layers).
- Expected T4 time of a 300-epoch Zhu-recipe run: about 4 h (B1_zhu) to 5 h (B2_zhu), so
  run with `train.max_minutes=170` and resume. The first epoch's log line gives the measured
  estimate. `zhu_sym` runs need about 0.53× B*_zhu's training compute per epoch (padded
  tokens 2.5M vs 4.6M) and a much shorter CoT generation at evaluation (about 5 tokens), so
  about 2 h each (B1_zhu_sym and B2_zhu_sym alike); re-laying out an epoch costs about
  0.3 s on CPU.

### User-adjustable settings (config keys and CLI overrides, validated)

| Key | Values | Default | Notes |
|-----|--------|---------|-------|
| `data.train_subset` | `full` or an integer | `full` | Stratified by number of steps, with a fixed subset seed, so every run and seed sees the same subset. Validation and test always stay full. |
| `train.max_epochs` | integer ≥ 1 | 50 | |
| `train.patience` | integer ≥ 1 or `off` | 10 | counted in evaluations |
| `seed` | integer ≥ 0 | 0 | |
| `model.n_qubits` | 3–7 | 6 | d_head = 2^n_qubits and d_model = n_heads·d_head for **all** models (B1/A5 included), so comparisons stay matched. A5's MLP width is recomputed for parameter matching at any n_qubits. In every run name. |
| `model.circuit_layers` | 1–8 | 4 | circuit gates only; ignored by the softmax models and left out of their run name and config hash |
| `model.think_steps` | 0, 2, 4, 8 | 0 | implemented in Phase 3; must be 0 for the softmax models and left out of their run name and config hash |
| `model.n_heads` | integer ≥ 1 | 4 (Zhu recipe: 12) | d_model = n_heads·2^n_qubits for every model. Hashed, not in the run name. |
| `model.n_layers` | integer ≥ 1 | 4 (Zhu recipe: 2) | Hashed, not in the run name. |
| `train.lr_schedule` | `cosine`, `constant` | `cosine` (Zhu recipe: `constant`) | Both start with `train.warmup_steps` of linear warmup (0 = none). Cosine decays to `min_lr_ratio`·lr. Hashed, not in the run name. |
| `train.weight_decay` | number ≥ 0 | 0.1 (Zhu recipe: 0.01) | On weight matrices and embeddings only. Hashed, not in the run name. |
| `data.train_hops` | `all`, a number, or `"lo-hi"` | `all` (Zhu recipe: `"3-4"`) | Hop = number of gold steps. Filters training, before `train_subset`. Hashed, not in the run name. |
| `data.eval_hops` | `all`, a number, or `"lo-hi"` | `all` | Hops evaluated on valid/test, reported as an in-distribution block (also trained on) and a held-out block (`*_ood`, not trained on). Must overlap `train_hops`. Hashed, not in the run name. |
| `data.format` | `text`, `symbolic` | `text` (`zhu_sym`: `symbolic`) | Input encoding (section 5). Not to be confused with `data.fmt` (`no_cot`/`cot`). Hashed, not in the run name. |
| `data.reshuffle_each_epoch` | bool | false (`zhu_sym`: true) | Symbolic only: new edge order, candidate order and CoT path every training epoch. Hashed. |
| `data.relabel_nodes` | bool | false | Symbolic only: random node ids per example (removes the node-index leak). Hashed. |
| `model.dropout` | [0, 1) | 0 (`zhu_sym`: 0.1) | Embeddings, attention and residual branches. Hashed. |
| `model.tie_embeddings` | bool | false (`zhu_sym`: true) | Softmax head = token embedding matrix, no bias. Hashed. |
| `model.activation` | `gelu`, `gelu_tanh` | `gelu` (`zhu_sym`: `gelu_tanh`) | MLP activation (shared skeleton). Hashed. |
| `train.betas` | two numbers | (0.9, 0.95) (`zhu_sym`: (0.9, 0.999)) | AdamW betas. Hashed. |
| `train.weight_decay_params` | `matrices`, `all` | `matrices` (`zhu_sym`: `all`) | Which parameters get weight decay. Hashed. |
| `train.grad_clip` | number > 0, or `null` | 1.0 (`zhu_sym`: `null`) | `null` = no clipping (the norm is still logged). Hashed. |
| `train.batch_size` | integer ≥ 1 | 64 (`zhu_sym`: 256) | Effective batch per optimizer step; `train.micro_batch_size` splits it (exact accumulation). Hashed. |
| `train.max_steps` | integer ≥ 1, or `null` | `null` (`stage_b`: 20000) | Also stop (status completed) at this many optimizer steps. When set, the run name shows `st{max_steps}` in place of `e{max_epochs}`. Hashed when set. |
| `data.task_knobs` | mapping | `{}` | Stage B only: generator knobs (T3: `{n_extra: m}`); the key `strata` replaces the in-distribution strata (T1's knob P). Hashed when set. |
| `data.layout` | `random`, `blocked` | `random` | Stage B only: amendment A-5's easier T3 layout (query first, then the HAS facts, then the evidence). Hashed when set. |
| `eval.final_splits` | subset of `valid`, `test`, `ood` | all three | Stage B only: the splits evaluated once with best.pt at the end (calibration: `[valid]`). Not hashed. |

In the Colab form (cell 3), blank fields keep the experiment config's value, so picking
B1_zhu with an untouched form reproduces `configs/experiments/B1_zhu.yaml` exactly (tested).

Run names include these settings plus a short config hash:
`{exp_id}_q{n_qubits}c{circuit_layers}k{think_steps}_n{train_subset}_e{max_epochs}p{patience}_{hash6}_s{seed}`.
Settings a model doesn't use are left out of its run name and config hash, so the softmax
models (B1, B2, A5) are named `{exp_id}_q{n_qubits}_n{train_subset}_e{max_epochs}p{patience}_{hash6}_s{seed}`
(e.g. `B1_q6_nfull_e50p10_<hash6>_s0`). With a step budget (`train.max_steps`, Stage B), the
`e{max_epochs}` part becomes `st{max_steps}` (e.g. `A5_t3_q5_n8000_st20000p10_<hash6>_s900`).
`n_qubits` is in every run name, since it sets the width of every model. Which model
ignores which settings is listed in one place,
`qair.config.UNUSED_MODEL_SETTINGS`; a model not listed there keeps them all.
The config hash covers everything that changes what is trained. It leaves out the seed
(which is in the name), paths, evaluation-only settings, session-only settings
(`max_minutes`, `stop_after_steps`, `log_every`, `micro_batch_size`, `ckpt_every`, `wandb`)
and the model settings the model ignores. So runs with different settings never share a
checkpoint folder, and re-running the same command resumes the same run.
The settings added on 2026-12-09 (heads, layers, lr schedule, weight decay, hops) are
covered by the hash but not spelled out in the run name, so existing run names stay valid;
the `exp_id` (e.g. `B1_zhu`) names the recipe. Keys added after the first runs are left out
of the hash while they hold their default (`qair.config.HASH_OMIT_IF_DEFAULT`; a default
always means the behaviour before the key existed), so adding a setting never renames an
existing run. A test pins the names of the two finished Drive runs
(`B1_q6_nfull_e50poff_41f185_s0`, `B2_q6_nfull_e50poff_8c8c18_s0`), and another the
default names of B1, B2, B1_zhu (`B1_zhu_q6_nfull_e300poff_4842b6_s0`, the finished Drive
run) and B2_zhu, all unchanged by the 2026-12-11 keys (`data.format`,
`data.reshuffle_each_epoch`, `data.relabel_nodes`, `model.tie_embeddings`,
`model.activation`, `train.weight_decay_params`, all in `HASH_OMIT_IF_DEFAULT`).

## 8. Training infrastructure requirements

- **Checkpointing** (`utils/ckpt.py`): save model, optimizer, scheduler, GradScaler, all RNG
  states (python, numpy, torch, cuda), global step, epoch, best metric, full resolved config
  and git commit hash.
  - Save every `ckpt_every` steps and at the end.
  - Write to `tmp` then `os.replace`. Keep `last.pt`, `prev.pt` and `best.pt`.
- **Auto-resume:** if `last.pt` exists for the run name, resume from it. A test must show
  that resumed training gives identical loss to uninterrupted training for a few steps on CPU.
  Mid-epoch resume needs a reproducible data order: shuffle each epoch with a generator
  seeded by (seed, epoch) and skip the batches already consumed.
- Run name: see "User-adjustable settings" in section 7 (settings, hash and seed in the
  name). The learning-rate schedule is a pure function of the global step, so the step
  is its whole state.
- **Logging:** append one JSON line per run with final metrics to `results/runs.jsonl`.
  Per-step CSV logging. W&B is optional and off by default (`wandb=false`).
- **Reproducibility:** `utils/seed.py` sets all seeds and cuDNN deterministic flags
  (plus `CUBLAS_WORKSPACE_CONFIG`, which deterministic CUDA needs).
  Log the seed, config hash, git hash, and the exact torch / CUDA / Python versions.
  The config hash excludes `seed` and `paths`, so all seeds of one experiment share it.
- `scripts/aggregate_results.py` turns runs.jsonl into mean ± std per experiment ID, written
  as CSV and as a LaTeX `booktabs` table I can paste into my thesis.

## 9. Mechanism analysis (Phase 6)

- `probe_frontier.py`: at each layer/position, measure the overlap between hidden states or
  complex amplitudes and node embeddings. Group nodes as frontier / reachable / optimal-path
  / unreachable, following Zhu et al.'s inner-product analysis.
  Question to answer: does the state hold several frontier nodes at once?
- `interference.py`: per head, compute the cancellation ratio
  1 − |Σ_j a_ij v_j| / Σ_j |a_ij v_j|.
  Compare correct and incorrect predictions, and Q1 against A1.
- Save figures as PDF (for LaTeX) and PNG.

## 10. Phases (do them in order; stop after each one for my review)

0. **Scaffold:** pyproject, layout, config system, paths, `.gitignore`, pytest setup.
   Move `quantum_block.py` into `src/qair/layers/` and turn its `__main__` checks into tests.
   Fix the wrong `use_phase` docstring. Add `count_real_params`.
1. **Data:** download (pinned commit + SHA-256), inspect and **pause for review**,
   tokenizer, preprocess with cache, dataset/collate, tests.
2. **Baseline:** `softmax_gpt.py` (with per-head temperature), `train.py`, `eval.py`
   (restricted two-candidate collapse with the section 5 protocol for every model, the
   forced-ending rate, greedy exact match, and eval-only shot sampling, which doesn't depend
   on the model), checkpoint/resume, the user-adjustable settings. Ends with the CPU smoke
   run (d_model = 64, 2 layers, trained and evaluated on the same 100 training examples,
   aiming for about 100%, run on CPU and timed), the resume-equivalence test,
   `colab_driver.ipynb` with a "Run settings" form (default B1) that prints the exact command
   before running it, time-per-epoch logging, and an estimate of the full B1 run time on a T4.
   - 2b (2026-12-09), **training recipe:** after B1/B2 memorised (section 12): the settings
     `n_layers`, `n_heads`, `lr_schedule`, `weight_decay`, `train_hops`, `eval_hops`; the
     Zhu-recipe configs B1_zhu/B2_zhu; held-out-hop evaluation blocks; the
     `DRIVE_FOLDER`/`RUN_GROUP` notebook fields and blank-means-config form fields.
   - 2c (2026-12-11), **symbolic input encoding:** after B1_zhu memorised (section 12): the
     reference-code investigation, `data.format`, `reshuffle_each_epoch`, `relabel_nodes`,
     the `zhu_sym` recipe settings (tied head, tanh GELU, decay set, optional clipping),
     B1_zhu_sym/B2_zhu_sym, the rule-based reference metrics, and `smoke_sym.yaml`.
3. **Quantum model:** all model changes in section 6. Split on 2026-12-12 into:
   - 3a, the P1 models:
     - `quantum_gpt.py` via the registry, and the fp32 autocast guard;
     - circuit gates, plus the PennyLane equivalence test;
     - per-head sharpness β;
     - the Pauli readout (unnormalised, plus ‖ψ‖², and the `pauli_order=full` diagnostic)
       for both gate types, plus the optional [Re, Im] variant;
     - the coefficient-phase flag (A1), incoherent mixing (A8), and early collapse (A7,
       plus A7c on the softmax GPT);
     - A5/A7c width matching and the parameter-match tests;
     - the tie and rule-not-right metrics;
     - the CPU pre-flight (`scripts/preflight_retrieval.py`: can Born attention learn
       retrieval?);
     - the T4 benchmark (`qair.bench`);
     - a CPU smoke run that overfits 100 training examples.
   - 3b, after or alongside Stage 1:
     - latent think steps for Q1-think and B3 (identical curriculum, K and compute);
     - Q1-pause;
     - A3, A7-int (A4 superseded by decision D2);
     - the Q3 PennyLane head (2 candidate outcomes) plus its classical twin A6.
   - Stage B (2026-12-16), the synthetic hypothesis suite (section 7):
     - `qair.tasks` generators and solvers (T1, T3; later T4, T2) and the shortcut audit
       (step 1, done 2026-12-16; amendments A-2 to A-6);
     - the slot input (done, step 1);
     - the K-candidate evaluation;
     - the analysis code;
     - DiffAttn;
     - a Kaggle driver.
4. **Colab:** `notebooks/colab_driver.ipynb`, `make_experiment_matrix.py` (P1/P2/P3 groups),
   `aggregate_results.py`, and a short README section "How to run on Colab".
   `scripts/bench_qdevices.py`, run on a Colab T4: compare `default.qubit` + torch +
   backprop (CUDA), `lightning.qubit` + adjoint and `lightning.gpu` + adjoint at
   4/6/10/16/20 qubits, batch 64, timing forward + backward. Pick the fastest device at 6
   qubits as Q3's default (it stays configurable), and write the results as a LaTeX table
   in `thesis_assets/tables/`.
5. **Coconut baselines:** B4 (B3 moved to Phase 3b on 2026-12-12).
6. **Mechanism analysis** scripts and figures.
7. **ProntoQA** (P2 dataset) through the Phase 1 pipeline, then (only when I ask) Track B.

## 11. How to work with me

- Before each phase, give a short plan: files to create, key decisions, open questions.
  Then implement.
- After each phase:
  - run `pytest -q` and the CPU smoke test, and show the output
  - summarise what changed and any deviations from this file
  - suggest a commit message
  - **Don't push unless I say so.**
- Ask before changing anything in sections 1, 2, 6 or 7, since those are thesis-level
  decisions.
- Prefer simple, readable code with type hints and docstrings. I'll defend this code in a viva.
- Add dependencies only when needed. Give them **lower-bound** pins in pyproject (exact pins
  would make `pip install -e .` replace Colab's CUDA torch): torch, numpy, pyyaml, tqdm,
  pytest, matplotlib (Phase 6), pennylane (Phase 3; dev/test and Q3), and wandb as an
  optional extra. Each run logs the exact versions instead.
- If something in this plan is technically wrong or there's a better way, say so directly.

## 12. Findings log

Results that changed the plan. Each entry states what was observed. It names a cause only
when an experiment has established it.

- **2026-12-09: B1 and B2 with the original recipe memorised the training set and stayed at
  chance on valid/test.**
  - Setup: the original section 7 defaults (4 layers, 4 heads, d_model 256, AdamW lr 3e-4,
    500 warmup steps then cosine decay to 10% over 50 epochs, weight decay 0.1, batch 64),
    full ProsQA (all hops), seed 0, patience off. Runs `B1_q6_nfull_e50poff_41f185_s0`
    (Drive group `Full_Run_B1_01`) and `B2_q6_nfull_e50poff_8c8c18_s0` (`Full_Run_B2_01`).
  - B1 (`no_cot`), best checkpoint (epoch 18): train 93%, valid 55.7%, test 53.2%.
  - B2 (`cot`), best checkpoint (epoch 32): train 83.1%, valid 56.3%, test 52.4%;
    0% forced endings.
  - Training loss went to about 0 while the validation LM loss rose from about epoch 12.
  - **Cause not established.** At epoch 12 the cosine lr was still about 2.7e-4 (90% of its
    peak), so the memorisation started before the decay had much effect. Candidate
    explanations: model shape, lr, weight decay, epoch budget or schedule. B1_zhu / B2_zhu
    test the Zhu et al. recipe as a whole, not any one of these settings.
  - One seed each; not a reported result. The configs and Drive results are kept.
- **2026-12-11: B1_zhu (natural-language format, Zhu recipe, 300 epochs): memorisation, no
  generalisation.**
  - Setup: `configs/experiments/B1_zhu.yaml` (2 layers, 12 heads × 64, constant lr 1e-4, no
    warmup, weight decay 0.01, batch 64, 3-4 hops, 300 epochs, patience off), seed 0, run
    `B1_zhu_q6_nfull_e300poff_4842b6_s0`.
  - Valid accuracy (3-4 hops, n = 257) stayed at 45-53% from epoch 94 to 293. The best was
    58.0% at epoch 93, within noise for n = 257 (one standard error ≈ 3.1 points).
  - Validation loss rose from 0.56 to about 0.85 while the training loss fell to about 0.001.
  - So the original recipe's failure (entry above) is not fixed by the Zhu training recipe
    alone. Suspected cause, not yet tested: the input format (Zhu et al. train on a compact
    symbolic graph encoding, not on sentences). One seed; not a reported result.
- **2026-12-11: Zhu et al.'s code differs from both our setup and their paper; a one-line
  rule scores about 65%.** (Read-only investigation of
  github.com/Ber666/reasoning-by-superposition at commit 72d22af; no run.)
  - Their data files are exactly our 3-4-hop problems, and our shortest-path layers
    reproduce their `neighbor_k` field on every problem.
  - Beyond the symbolic encoding, their code re-draws the edge order, the candidate order
    and the CoT path every epoch, and uses batch 256 per step, dropout 0.1 and AdamW betas
    (0.9, 0.999) (the paper says 0.95). Our B1_zhu had none of these. Which of them matters
    is not established; B1_zhu_sym / B2_zhu_sym test them together (section 7).
  - "Fewer parents" (pick the candidate with fewer incoming edges) scores 64.6% on valid
    3-4 hops and 65.2% on test 3-4 (71.6% on test 5-6). B1_zhu's best valid accuracy
    (58.0%) is below it. "Larger node index" scores about 58% in the symbolic numbering.
  - So `acc_rule_wrong` (accuracy where the rule fails) is now reported in every block
    and treated as a headline metric (section 5), and `data.relabel_nodes` exists to check
    the index leak.
- **2026-12-12: B1_zhu_sym is the validated baseline. It reaches the accuracy level Zhu et
  al. report, but is at chance on the problems where the fewer-parents rule is wrong.**
  - Setup: `configs/experiments/B1_zhu_sym.yaml` (the `zhu_sym` recipe, section 7), seed 0,
    run `B1_zhu_sym_q6_nfull_e300poff_3d7545_s0` (Drive group `Zhu_Run_02`), git 83f4a86,
    14,602,776 real parameters. T4: median 27.95 s per epoch, about 2.3 h for 300 epochs.
  - Best checkpoint (epoch 245 of 300, chosen on valid accuracy):

    | block | n | acc | fewer-parents rule | acc on rule-wrong problems (n) |
    |---|---|---|---|---|
    | valid 3-4 | 257 | 73.9% | 64.6% | 52.9% (51) |
    | valid_ood 5-6 | 43 | 74.4% | 79.1% | undefined (0) |
    | test 3-4 | 419 | 71.4% | 65.2% | **51.2% (82)**: 42/82, Wilson 95% CI 40.6-61.7% |
    | test_ood 5-6 | 81 | 72.8% | 71.6% | 28.6% (7) |

  - Test 3-4, split by what the rule does: 86.6% where the rule is right (n = 209), 51.2%
    where it is wrong (n = 82), 59.4% where it ties (n = 128). On the 291 problems without
    a tie, the model picks the rule's candidate 75.9% of the time.
  - Training curve (valid 3-4): accuracy on rule-wrong problems averaged 31% over epochs
    1-25 and 37% over 26-50, so early on the model mostly followed the rule. It rose slowly
    to about 50% (window means 51-55% over epochs 201-300). Valid accuracy rose from about
    64% to about 70%. Valid LM loss was lowest (about 0.22) around epochs 10-30 and rose to
    about 0.55, while the training loss fell to about 0.003.
  - Noise: over the last 40 epochs, valid rule-wrong accuracy (n = 51) moved between 39%
    and 61% from one checkpoint to the next. The 73.9% valid accuracy is the maximum over
    300 evaluations (mean over epochs 201-300: about 70%), so it is optimistic. Test was
    evaluated once.
  - Observed, cause not established: the baseline matches the paper's accuracy level (about
    75% for no-CoT), but its margin over the rule comes from problems where the rule is
    right or tied. Where the rule is wrong, it is at chance. So it has not learned the
    multi-hop reachability that ProsQA asks for. The central Phase 3 question is whether a
    model does better on these rule-wrong problems.
  - One seed. Seeds 1 and 2 have since run: see the 2026-12-16 entry for the 3-seed result.
- **2026-12-13: Q1 as first specified failed the CPU retrieval pre-flight. Two components
  caused it; amendment A-1 replaced one and decision D2 the other.**
  - Pre-flight (`scripts/preflight_retrieval.py`): one-hop recall over 16 (key, value)
    pairs, 563-token vocabulary (chance 6.25%), 2 layers, 4 heads × 16, 3,000 steps, log β
    limited to a real `zhu_sym` run's reach (1.74); pass = best accuracy ≥ 90%. CPU runs,
    not reported results.
  - Softmax GPT: 96.4 / 100 / 99.2% (3 seeds). Q1 as specified (polar encoding, Born head):
    17-25%. These did not fix it (all ≤ 34%): free or larger initial β, 4× the steps,
    d_head 64, dense gates, [Re, Im] or full-Pauli readout, separate q/k/v polar
    encodings, a per-key amplitude.
  - A ladder from softmax to Q1, one change at a time (scratch code), passed at every
    step of the attention as long as q, k, v came from linear maps: Born-power weights,
    amplitude mixing, complex unit states with complex coefficients and Pauli readout (all
    100%). It failed at two components:
    - the polar encoding (softplus magnitude, π·tanh phase): 40-90%;
    - the Born output head: 6.8% even on softmax attention. A sharpness exponent and
      dim ψ = V did not help.
  - A-1, the shared linear complex encoding (section 6, item 1), with the baselines' head,
    3 seeds each: Q1-circuit 100 / 100 / 99.8%, A8 100 / 100 / 99.9%, A1 100 / 99.9 / 100%.
    The polar encoding under the same conditions: 89.9 / 77.1 / 71.8%.
  - The Born head's failure tracked its initialisation (std 0.02 per entry, outcome
    vectors of norm about 0.16 at d = 64). With unit-norm outcome vectors it reached 98.6%
    on softmax attention (1 seed). On A-1 attention it passed on 1 of 3 seeds: Q1-circuit
    99.8 / 87.8 / 88.5%; A8 2 of 3 (one seed 57.5%); A1 3 of 3 by best accuracy, but one
    seed fell from 93.8% to 37.6% by the end. Under D2's rule, fixed before the run (the
    Born head stays only if Q1-circuit passes with it on 3 seeds), every model uses the
    softmax baselines' head.
  - Consequences: Q1-circuit has 12,650,904 real parameters at the `zhu_sym` shape (A5:
    12,650,786, MLP width 2,437; B1_zhu_sym: 14,602,776) and differs from B1_zhu_sym in the
    attention only (tested). The Born rule remains in the attention normalisation.
  - Q1 learned retrieval more slowly than softmax. It first reached 90% at step 1750 /
    2000 / 1750, against softmax's 1500 / 1250 / 1000 (A8: 1500 / 1500 / 1500; A1:
    1750 / 1500 / 1250). Its CPU time per run was about 3× softmax's (73-76 s vs 25-28 s;
    the GPU ratio is not yet measured). Cause not established. So Stage B's control C1
    tests final accuracy at the largest N, and learning-curve areas are descriptive
    (section 7).
  - Also observed, cause not established: a 2-layer softmax GPT did not learn the
    induction-style form of the task (key and value as separate tokens) at toy scale.
- **2026-12-16: B1_zhu_sym over 3 seeds, the official baseline. It is close to but below
  Zhu et al.'s ~75%, and below 50% on the problems where the fewer-parents rule is wrong.**
  - Runs `B1_zhu_sym_q6_nfull_e300poff_3d7545_s{0,1,2}` (Drive group `Zhu_Run_02`),
    300 epochs each, best checkpoint on valid accuracy.
  - All three seeds ran the same training code: git 83f4a86 for seed 0, 731d88c for
    seeds 1 and 2, with no change to `src/` or `configs/` between the two.

    | block | n | seed 0 | seed 1 | seed 2 | mean ± std |
    |---|---|---|---|---|---|
    | valid 3-4 | 257 | 73.9 | 72.4 | 73.5 | 73.3 ± 0.8 |
    | test 3-4 | 419 | 71.4 | 66.6 | 65.2 | 67.7 ± 3.2 |
    | test 3-4, rule wrong | 82 | 51.2 | 36.6 | 42.7 | **43.5 ± 7.4** |
    | test_ood 5-6 | 81 | 72.8 | 72.8 | 65.4 | 70.4 ± 4.3 |

    (Accuracy in %; std is the sample standard deviation over the 3 seeds, from the unrounded
    accuracies. Corrected 2026-12-22: the test 3-4 std was first given as 3.3, computed from
    the rounded per-seed values.)
  - The fewer-parents rule scores 65.2% on test 3-4. Seeds 1 and 2 score at that level
    (66.6% and 65.2%).
  - Test 3-4 accuracy is close to but below the ~75% Zhu et al. report for no-CoT.
  - Rule-wrong problems: with two candidates, a wrong answer there is the rule's
    candidate. So the mean of 43.5% means the model picked the rule's wrong candidate on
    56.5% of these problems: it follows the fewer-parents shortcut even when the rule is
    wrong.
    - It is below 50% in the mean; seed 0 is at 51.2%.
    - The 82 problems are the same in every seed, so whether it is reliably below chance
      has not been tested.
  - This is the official baseline for Stage C.
- **2026-12-16: T3 as first pre-registered failed the shortcut audit; version 2 passes
  (amendments A-2 to A-6, section 7).** No model had been trained on either task, apart
  from the audit's own 1-layer models.
  - Audit (`python -m qair.tasks.audit`): every check on the valid split (2,000 problems);
    the scorers and the 1-layer softmax model (3,000 steps) trained on the 8k training
    set; a check passes within 3 points of its floor.

    | check (valid accuracy, %) | T1 | T3 v1 | T3 v1, balanced | T3 v2 |
    |---|---|---|---|---|
    | chance | 25.0 | 16.7 | 16.7 | 12.5 |
    | logistic regression, surface features | 25.1 | **35.9** | **22.3** | 12.4 |
    | MLP, surface features (descriptive) | 24.1 | 38.4 | 29.4 | 11.6 |
    | 1-layer softmax model | 25.8 | 15.2 | 17.4 | 13.2 |
    | relation-blind count of held facts, d = 3 | | **100** | **100** | 33.3 |
    | verdict | pass | fail | fail | pass |

  - T3 v1's logistic regression scored 56.2 / 46.0 / 22.8 / 18.8% at d = 0 / 1 / 2 / 3.
    Cause (from the design, checked on the feature means by status): several evidence
    facts shared each property, and a decoy's or unsupported candidate's two facts had to
    use two different properties on the same side, so the statistics of a candidate's
    linked properties depended on its status. "Balanced" adds filler facts so each side
    has equal FITS and EXCLUDES counts (22 facts); it reduced the leak but did not
    remove it.
  - The relation-blind count (pick a candidate with exactly one fact from a held
    property) was not among the pre-registered heuristics. It was found while
    redesigning: in v1 it scores 1/(4 − d), so the highest dose was solvable without
    telling FITS from EXCLUDES. Version 2 holds it at 33% at every d.
  - Every v1 heuristic in the pre-registered list did match its floor, and the 1-layer
    model stayed at chance: only the surface-feature scorer detected the leak.
  - T1 passed both before and after a small generator fix (amendment A-4: "most
    mentioned" 25.5% before, 25.0% after). No problem was duplicated within or across
    splits in any task.
- **2026-12-17: Pre-GPU quantum bug fixes (before any Q1 run).** Fixed `CircuitGate` init to `Uniform[-π, π]` (breaking `U_kᴴ U_q ≈ I` symmetry lock), amplitude dropout scaling to `1/√(1−p)` (preserving expected Born norm), weight-decay exemption for `CircuitGate.angles` and `log_sharpness`, padding-masked `attention_stats`, and smooth `A3` `|a|` gradient guard.
- **2026-12-16: B2_zhu_sym (explicit CoT over node ids), seed 0, scored below B1_zhu_sym.**
  - Run `B2_zhu_sym_q6_nfull_e300poff_5c0d29_s0` (Drive group `Zhu_Run_02`), git 39beab3,
    300 epochs, best checkpoint at epoch 138.
  - Valid 3-4: 64.2% (rule-wrong 41.2%, n = 51).
  - Test 3-4: 55.4% (rule-wrong **34.1%**, 28/82; exact match 54.7%).
  - Test_ood 5-6: 55.6%.
  - 0% forced endings; a mean of 3.5 generated CoT tokens.
  - One seed; not a reported result. Cause not established.
- **2026-12-17: Stage B A5 calibration failed on both tasks.**
  - Setup: run group `Stage_B_calibration_01`, Colab T4, seeds 900-902, both lrs.
  - T1 (N = 2k; suite 30336ed38ff9): 25.3% at lr 3e-4 and 25.9% at lr 1e-3 (chance 25%).
    It passed the "below 90%" rule only because it sat at chance.
  - T3 (N = 8k; suite a3f0e7abd19d): 13.9% at both lrs (chance 12.5%), so criteria 1 and
    2 of A-5 failed.
  - Valid loss rose from about step 1000 while training loss fell: memorisation.
  - The generators were not frozen. No Q1 or A8 run took place on Stage B.
- **2026-12-17: T1 diagnosis (A5 only, seed 990, lr 1e-3, 20k steps, patience off).**
  - Runs: `qair.tasks.diagnose`, run group `Stage_B_diag_01` on Colab. Re-run on Kaggle
    (2026-12-21, commit f1353eb) with the same numbers for the slot and query-position
    conditions; the others again at chance (within 1.5 points).

    | condition | best valid / train acc (%) | valid ≥ 50% from step |
    |---|---|---|
    | slots, 2k (the calibration cell) | 26.2 / 98.2 | never |
    | slots, 8k | **95.6 / 100** | 17,000 |
    | slots, 32k | 26.9 / 44.4 (train 87.5 at the end) | never |
    | slots, new problems every epoch | 27.7 / 24.4 | never |
    | token format, 2k / 32k | 26.8 / 100; 26.7 / 51.6 | never |
    | shared slot symbols, 32k | 27.7 / 60.3 | never |
    | query at the answer position, 32k | **100 / 100** | 13,000 |
    | shared symbols + query at answer, 32k | 26.8 / 60.5 | never |

  - Observed: two conditions learned, 8k problems late and the query placed at the answer
    position. 32k problems in the same layout did not learn within 20k steps, so more
    data alone does not explain it. One seed. Cause not established.
- **2026-12-22: Q1-circuit on the M4 (MPS) is too slow to train; Stage B stopped (A-7).**
  - `qair.bench` on the M4 (MPS, fp32, micro-batch 32, `Stage_C_ProsQA_01`): 7.5 s per
    step, so about 36.6 h for 300 epochs. Throughput fell from 4,323 to 3,610 tokens/s
    over the first 40 steps (fanless).
  - That run stopped at step 40, with no checkpoint. Not a result.
  - Decision (amendment A-7, section 7): Stage B stops, and ProsQA is the main
    experiment. Q1-circuit and A8 are trained on T4s; Q1-circuit is compared with
    B1_zhu_sym (primary) and A8 (mechanism).
  - B1_zhu_sym's training code was checked unchanged (identical 30-step losses at 731d88c
    and the current code).

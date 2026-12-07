# qAIR-v2 — Quantum-Inspired Interference Attention for Multi-Path Reasoning

CSE499 capstone thesis (NSU), single student. You (Claude Code) are my engineering partner.
Read this whole file before any task. If an instruction here conflicts with something I say
in chat, ask me which one wins before you continue.

## 1. Research question

Chain-of-thought (CoT) reasons one step at a time. My hypothesis: if candidate reasoning
steps are held **in superposition** (complex amplitudes) and allowed to **interfere**, so that
compatible branches reinforce and contradictory branches cancel, a model can explore several
reasoning paths in parallel and reason better than sequential CoT at the same size.

**Track A (this repo, main contribution):** train small transformers **from scratch** on
ProsQA, replacing softmax attention with **interference attention**:
complex states, learned unitary rotations, Born-rule normalisation in place of softmax,
complex value mixing so phases can cancel, and a Born-rule output head.

**Related work this thesis must engage with:**
- Coconut (Hao et al., 2024): continuous latent chain-of-thought.
- Zhu et al., 2025, "Reasoning by Superposition": continuous thoughts encode several
  search frontiers at once.
- CoT2 (Gozeten et al., ICLR 2026).
- Rizvi-Martel et al., 2026, "Illusion of Superposition": COCONUT scores about the same on
  ProsQA without latent feedback. **This is the critique the experiments must answer.**
  Gains have to be traceable to interference, not to extra parameters or fine-tuning.

## 2. Honesty rules for code, comments, logs and generated text

- Call it **quantum-inspired**. Everything is classically simulated with complex tensors.
  Never claim quantum speedup or quantum advantage.
- "Entanglement" here means **non-separable complex mixing across positions**, not true
  tensor-product entanglement. Say so wherever the word appears.
- Every ablation must be **parameter-matched** (within ±1%) to the full model. Write a test
  that enforces this.
- Report mean ± std over **3 seeds** minimum. Never cherry-pick runs.
- If a result looks too good, check for data leakage between splits before reporting it.

## 3. Environment and workflow

- I write code locally in **VS Code**, push to **GitHub**, and train on **Google Colab
  (free T4, 16 GB, fp16 only, no bf16; sessions can drop at any time and last about 12 h max)**.
  Kaggle GPUs are a backup.
- Colab: mount Drive, `git clone` or `git pull` the repo, `pip install -e .`, then run modules
  with `python -m qair.<module>`.
  **Notebooks are thin drivers only. All logic lives in `src/`.**
- My local machine may have no GPU. Every component must run on CPU with a tiny config
  (seconds) for tests and smoke runs. **Never start long training runs locally.**
- Google Drive layout. Paths come from config/env, never hard-coded:
  ```
  /content/drive/MyDrive/qair/
    raw/            # downloaded datasets (untouched)
    processed/      # cached preprocessed tensors, named by config hash
    checkpoints/    # <run_name>/{last.pt, prev.pt, best.pt, config.yaml}
    results/        # runs.jsonl, per-run metrics CSVs, figures
    hf_cache/       # HF_HOME (only needed later for Track B)
  ```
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
│   └── experiments/            # one YAML per (model x ablation); seed set via CLI
├── src/qair/
│   ├── config.py               # dataclasses + YAML loading + CLI overrides (key=value)
│   ├── paths.py                # resolves Drive vs local paths
│   ├── data/
│   │   ├── download.py         # fetch raw ProsQA (and later ProntoQA) into raw/
│   │   ├── tokenizer.py        # word-level vocab built from train split only
│   │   ├── preprocess.py       # raw -> tensors, cached by config hash
│   │   └── dataset.py          # Dataset + collate (padding, -100 label masking)
│   ├── layers/
│   │   └── quantum_block.py    # ALREADY WRITTEN (see section 6). Extend, don't rewrite.
│   ├── models/
│   │   ├── softmax_gpt.py      # standard GPT-2-style baseline, same skeleton
│   │   ├── quantum_gpt.py      # built from layers/quantum_block.py
│   │   └── registry.py         # build_model(cfg)
│   ├── baselines/
│   │   └── coconut.py          # added in Phase 5
│   ├── train.py                # training loop, checkpoint/resume, eval every N steps
│   ├── eval.py                 # test-set accuracy + per-difficulty breakdown
│   ├── analysis/
│   │   ├── probe_frontier.py   # Phase 6 mechanism analysis
│   │   └── interference.py
│   └── utils/{seed.py, ckpt.py, logging.py, hashing.py}
├── scripts/
│   ├── make_experiment_matrix.py   # writes all experiment YAMLs
│   └── aggregate_results.py        # runs.jsonl -> mean±std tables (CSV + LaTeX)
├── notebooks/colab_driver.ipynb
└── tests/                          # pytest, CPU only, the whole suite runs in < 60 s
```

## 5. Data: ProsQA (primary)

- Source: the ProsQA files released with Coconut (facebookresearch/coconut on GitHub;
  expected `data/prosqa_{train,valid,test}.json`). **Inspect the real files and print the
  schema and 2 examples before writing the preprocessing code. Don't assume field names.**
- Expected size: about 14.8k train / 257 valid / 419 test. Assert the counts once you've
  checked them.
- Each problem: a set of graph facts and rules, a question asking which of two concepts the
  entity is, gold reasoning steps, and the answer.
- Tokenisation: a **word-level vocab built from the train split only** (symbols, relation
  words, special tokens `<pad> <bos> <eos> <sep> <cot> </cot> <ans>`). Save the vocab with
  the processed cache.
- Two target formats, chosen by config:
  - `no_cot`: `question <ans> answer`
  - `cot`: `question <cot> steps </cot> <ans> answer`
  - Loss only on tokens after the question (labels = -100 elsewhere).
- Metric: exact-match accuracy of the predicted answer. Also break it down by solution
  length and graph size (fields permitting).
- Cache: `processed/prosqa_<sha1(preprocess-config + raw file hashes)[:10]>.pt`.
  Load it if present, otherwise build it. Write to a temp file, then `os.replace`.
- Later (Phase 7, not now): ProntoQA. Track B (frozen Qwen3.5-0.8B/2B with a reasoning head
  on StrategyQA/GSM8K) is future work. Don't build it unless I ask.

## 6. Model: interference attention (`src/qair/layers/quantum_block.py`)

This file is already written and tested. Its pipeline:
1. **Quantum encoding / superposition:** real input becomes ψ = r·e^{iθ}, unit-normalised
   per head.
2. **Rotation gates:** a learned unitary U = exp(A − Aᴴ) per head, giving q, k, v.
3. **Interference / "entanglement":** complex overlaps a_ij = ⟨q_i|k_j⟩, causal mask,
   **Born normalisation** Σ_j|a_ij|² = 1 instead of softmax, then complex value mixing
   (phases can cancel).
4. **Amplitudes:** the mixed complex state.
5. **Soft measurement:** [Re, Im] goes through a Linear layer into the real residual stream.
   No hard collapse inside the network.
6. **Collapse:** `BornHead`, p(y) = |⟨y|ψ⟩|² / Σ. Train with NLL. Argmax/sampling only at
   inference.

Ablation flags (already implemented and parameter-matched):
`use_phase`, `use_unitary`, `norm ∈ {born, softmax}`, `born_head`.

Implementation notes:
- **Complex ops must run in fp32.** Wrap the quantum block in
  `torch.autocast(device_type="cuda", enabled=False)` and cast its input to float32.
  AMP fp16 is fine for the MLP and embeddings only. Check that the loss has no NaN/inf
  under AMP on a CPU-simulated tiny run, plus one short GPU run.
- `matrix_exp` is recomputed every forward pass. That's acceptable at d_head ≤ 64, but cache
  U per forward pass so q/k/v don't recompute it more than needed.
- `softmax_gpt.py` must share embeddings, positional encoding, MLP, LayerNorm and the
  training code with `quantum_gpt.py`, so the **only** difference is the attention block
  and the head.

## 7. Experiment matrix (all on ProsQA, 3 seeds each)

| ID | Model | Notes |
|----|-------|-------|
| B1 | softmax GPT, `no_cot` | direct-answer baseline |
| B2 | softmax GPT, `cot` | explicit CoT baseline |
| B3 | Coconut-style continuous thought | Phase 5; reimplement minimally or wrap official code |
| B4 | B3 without latent feedback | the "Illusion of Superposition" control |
| Q1 | quantum GPT, `no_cot` | **main model** |
| Q2 | quantum GPT, `cot` | |
| A1 | Q1 with `use_phase=False` | no destructive interference |
| A2 | Q1 with `use_unitary=False` | no unitary constraint |
| A3 | Q1 with `norm=softmax` | quantum encoding, classical normalisation |
| A4 | Q1 with `born_head=False` | softmax output head |
| A5 | **parameter-matched classical**: softmax GPT widened to Q1's parameter count | **the key control** |
| S* | Q1 sweeps: d_head ∈ {16, 32, 64}, layers ∈ {2, 4, 6} | scaling |

Defaults: d_model = 256, heads = 4, layers = 4, AdamW lr = 3e-4, warmup = 500 steps,
cosine decay, weight decay = 0.1, batch size as large as fits on a T4, gradient clipping 1.0.
Early stopping on validation accuracy. Pick the best checkpoint on **valid**, report on
**test** once.

## 8. Training infrastructure requirements

- **Checkpointing** (`utils/ckpt.py`): save model, optimizer, scheduler, GradScaler, all RNG
  states (python, numpy, torch, cuda), global step, epoch, best metric, full resolved config
  and git commit hash.
  - Save every `ckpt_every` steps and at the end.
  - Write to `tmp` then `os.replace`. Keep `last.pt`, `prev.pt` and `best.pt`.
- **Auto-resume:** if `last.pt` exists for the run name, resume from it. A test must show
  that resumed training gives identical loss to uninterrupted training for a few steps on CPU.
- Run name: `{exp_id}_s{seed}`.
- **Logging:** append one JSON line per run with final metrics to `results/runs.jsonl`.
  Per-step CSV logging. W&B is optional and off by default (`wandb=false`).
- **Reproducibility:** `utils/seed.py` sets all seeds and cuDNN deterministic flags.
  Log the seed, config hash and git hash.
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
1. **Data:** download, inspect, tokenizer, preprocess with cache, dataset/collate, tests.
2. **Baseline:** `softmax_gpt.py`, `train.py`, `eval.py`, checkpoint/resume, CPU smoke run
   (tiny config, overfit 32 examples to about 100%).
3. **Quantum model:** `quantum_gpt.py` via the registry, the fp32 autocast guard, the
   parameter-match test, and a CPU smoke run that also overfits 32 examples.
4. **Colab:** `notebooks/colab_driver.ipynb`, `make_experiment_matrix.py`,
   `aggregate_results.py`, and a short README section "How to run on Colab".
5. **Coconut baselines** B3/B4.
6. **Mechanism analysis** scripts and figures.
7. (Only when I ask) ProntoQA, then Track B.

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
- Add dependencies only when needed. Pin them in pyproject:
  torch, numpy, pyyaml, tqdm, pytest, matplotlib, and wandb as an optional extra.
- If something in this plan is technically wrong or there's a better way, say so directly.

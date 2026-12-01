# learnable-curvature

Code, saved results and figures for the learnable-curvature paper draft (Bentley Moon, 2026),
version 1.2.0. `python reproduce.py check` recomputes every number below from the saved runs. Claim
IDs (C31, M1 and so on) point to rows of [CLAIMS.md](CLAIMS.md).

**Lead result (C31, POSITIVE on one model with two seeds).** Every fourth attention layer of
SmolLM-1.7B was switched to cosine scoring and then healed with LoRA and distillation from the
unmodified model on 1M WikiText-2 tokens. The test gives the model a list of word-value pairs and asks
for the 4-digit value of one word. Checked near the healing length, recall after the switch looked
recovered, and just beyond that length it was still damaged. Healed on 256-token sequences, the
switched model recalled 0.68 from 32 pairs (about 300 tokens) against 0.72 for the same healing with
nothing switched, and 0.27 from 64 pairs (about 587 tokens) against 0.655. Healed on 512-token
sequences, it recalled 0.65 from 64 pairs against 0.655, and 0.335 from 100 pairs (about 911 tokens)
against 0.655. The unmodified model recalls 0.62 from 64 pairs and 0.65 from 100, so the drop at 100
pairs comes from the switched layers. Doubling the healing length moved the limit from between 300
and 587 tokens to between 587 and 911. Perplexity on 256-token windows rose 1.55 to 1.73% and did not
show the drop. A recall test run only near the healing length would have passed this model. One model
and one modification were tested; whether other model conversions behave this way is untested.

**The curvature claim and its controls.** In March 2026 each attention head of a small transformer was
given one trainable number, kappa (κ), described as the curvature of that head's representation
space. The controls run since then give these verdicts.

- κ is a per-head switch between three attention scoring rules: plain dot product, a dot product
  scaled up by the vectors' lengths (called "hyperbolic") and cosine similarity (called "spherical").
  No curved space is computed (M1, a definition).
- The gain comes from having cosine scoring in the model (C2, POSITIVE at one learning rate). Cosine
  scoring at a fixed scale is close to query-key normalisation (Henry et al., 2020), which is prior
  work. A random fixed assignment of rules to heads keeps all of the gain, so learning the assignment
  adds nothing (C3, ANTI).
- At d_model 96 with 3 layers and one constant learning rate (3·10⁻⁴), the switch beats plain
  dot-product attention by 2.41% perplexity on 4 of 4 paired seeds (C1). With each arm at its own best
  of five learning rates, the gap between all cosine and the dot product is +0.04% (C27, ANTI).

**Details at d_model 96 and 192.** Putting every head on the cosine rule from the first step, with
nothing learned, keeps all of the 2.41% gain, and putting every head on the length-scaled rule keeps
none of it. The position of the cosine head matters. One fixed cosine head in the first layer keeps
81 to 95% of the gain, and at 6 layers it improves on no curvature on all 4 seeds while learned
curvature does not. At twice the width (d_model 192, 4 heads) the same head mostly loses its gain
(-0.00% and +0.26% on 2 seeds, C26), so the one-head result is shown at d_model 96 only. In a trained
model the sign of κ alone carries the whole effect. In the learning-rate sweep (C27, 3 seeds each) the
gain at 3·10⁻⁴ reproduces (−2.33%). At each arm's best rate the dot product reaches 4.336 at 2.4·10⁻³
and all cosine 4.338 at 1.2·10⁻³, and at 4.8·10⁻³ the dot product is better by 1.7% on all 3 seeds.
Cosine scoring moves the best learning rate lower and makes runs more consistent across seeds (sd
0.002 against 0.032 at each arm's best). Learned κ and the 6-layer first-layer cosine head were not
swept.

**The cosine rule in pretrained models (C28-C31).** The same switch was made in Qwen2.5-1.5B (7 of 28
layers) and healed on 256-token sequences. Against the same healing with nothing switched, perplexity
rose 0.29% for Qwen and 1.73% for SmolLM (C28). Qwen recalled 0.535 from 64 pairs against 0.75 (C29).
Qwen was not healed on 512-token sequences.

## Reproduce

```bash
pip install -r requirements.txt
python reproduce.py check
```

`check` takes seconds and needs no download and no training. It confirms that every result file
matches the SHA-256 recorded when it was copied from the original run (`results/MANIFEST.json`),
rebuilds [CLAIMS.md](CLAIMS.md) from `results/` and fails if a single character differs, and
rebuilds every figure.

To go further than the saved runs:

| Command | What it does | Time |
|---|---|---|
| `python reproduce.py synthetic` | Re-runs the numpy toy (true Poincaré-ball and sphere distances) on seeds 42 and 0 to 9, and confirms the outputs equal the committed ones | about 6 min on 4 cores |
| `python scripts/get_data.py` | Downloads WikiText-2 and checks it is byte-identical to the corpus the runs used | 1 min |
| `python reproduce.py rerun --list` | Lists the d_model 96 runs that can be retrained from scratch | |
| `python reproduce.py rerun allsph_seed0` | Retrains one of them on CPU and compares its perplexity with the committed result | 1 to 1.5 h each |

The March language runs (the 4×2 and 8×4 models, the ablations, the sweep) can be retrained with
`src/learnable_curvature_transformer.py`, `src/random_kappa_ablation.py` and
`src/forced_geometry_suite.py`; their saved configs are inside each result file. They load
WikiText-2 through Hugging Face themselves.

## Layout

| Path | Contents |
|---|---|
| `CLAIMS.md` | Every claim, its number, the file it comes from, the control it faced, and its verdict. Generated; do not edit |
| `figures/` | Nine figures rebuilt from `results/`, with captions in `figures/CAPTIONS.md` |
| `paper/draft.md` | Working draft of the paper |
| `paper/SKELETON.md` | Section headings with the claims and numbers that belong under each |
| `results/` | The saved outputs of every run cited, copied unchanged, with provenance in `MANIFEST.json` |
| `src/learnable_curvature_transformer.py` | The model. `CurvatureDistance` is the scoring rule κ controls |
| `src/learnable_geometry.py` | The numpy toy with its own autograd engine |
| `src/random_kappa_ablation.py`, `src/forced_geometry_suite.py` | The March controls |
| `src/ternary/` | The d_model 96 runs (T0 to T3): continuous, zero, fixed-code, one-bit and ternary-weight arms |
| `src/mandel/` | The separate exact-distance attention model |
| `src/retrofit/exp_retrofit.py` | The cosine rule put into a pretrained model, healed by distillation (C28-C31) |
| `paper/preregistrations/` | The preregistrations for C28-C31, copied unchanged |
| `src/claims.py`, `src/make_figures.py` | Build CLAIMS.md and the figures |
| `scripts/get_data.py` | Corpus download |
| `tools/collect_results.py` | Maintainer tool that copied the results in; paths are the author's machine |

Changes made to copied scripts: file paths now point inside this repository, and the numpy toy
reads its seed from `LG_SEED` (default 42, as originally run). Nothing else was edited.
`src/retrofit/exp_retrofit.py` needs PyTorch, Transformers and PEFT and the cached Hugging Face models;
the runs used a WikiText-2 file with MD5 35b15569176735ed34ae61388bccef63.

## Not included

- The corpora (`scripts/get_data.py` fetches them).
- Model checkpoints. Claim C4's evaluations on the trained 8×4 model (`src/ternary/kappa_quantization.py`,
  `src/ternary/t0b_hard_branch.py`) need that checkpoint (9.7 MB). Point `LC_CKPT` at it if you have it.
- A run for d_model 128 with 1 layer (the standard arm crashed) and a finished d_model 128 with 3 layers.

## Citation

See [CITATION.cff](CITATION.cff). License: MIT.

# Every Wrong Answer Counts

<div align="center">
<img src="https://img.shields.io/badge/LLM-Benchmarking-blue.svg" alt="llm-benchmarking">
<img src="https://img.shields.io/badge/Psychometrics-E91E63.svg" alt="Psychometrics">
<img src="https://img.shields.io/badge/License-MIT-darkgrey.svg" alt="license-mit">
</div>

<div align="center">
| <a href="https://arxiv.org/abs/2608.02966">📃 Preprint</a> |
</div>

This is the official repository for the paper  **"Every Wrong Answer Counts: Distractor-Aware Psychometrics for Efficient LLM
Benchmarking"** by Xiao Fei, Yang Zhang, Sarah Almeida Carneiro, and Michalis Vazirgiannis. 

We're excited to share that our paper has been accepted to 🎉 **AAAI 2027** !

This repository covers the whole pipeline: collecting the option probabilities of LLMs on
multiple-choice benchmarks, fitting the LLM Nominal Response Model (LLM-NRM), and evaluating it on
held-out responses.

<p align="center"><img src="assets/fig1.png" width="360"></p>

*A real ARC-Challenge item with the response curves fitted by LLM-NRM. (a) "Saturn" is a plausible
distractor that reflects partial knowledge; "the Sun" is the key. (b) Binary scoring merges the
three wrong options into one "incorrect" outcome, while option-level modelling gives every option
its own curve over LLM ability. (c) Because the preferred wrong option changes with ability, the
identity of the wrong answer carries Fisher information that correctness alone does not.*

## The idea

A multiple-choice benchmark usually keeps one bit per question: did the model pick the keyed
option. But an LLM puts a probability on every option, and which wrong option it prefers is not
random. In the item above, weak models spread over "Pluto" and "the Moon", models with partial
knowledge are drawn to "Saturn", and strong models choose "the Sun". Scoring only right or wrong
throws this away.

We take the LLM's whole distribution over the options as its response, and model it with the
nominal response model (NRM) from psychometrics. Each LLM $j$ has an ability $\theta_j$, and each
option $k$ of item $i$ has its own discrimination $a_{ik}$ and intercept $c_{ik}$, so every option,
right or wrong, gets a curve that rises or falls with ability.

LLMs also differ in ways that are not ability, and the plain NRM would absorb these into
$\theta_j$. LLM-NRM gives each LLM three extra processes:

- **response sharpness** $s_j$: how concentrated its distributions are, whatever the ranking of the options;
- **positional bias** $\delta_{jk}$: its preference for a displayed position (A, B, C, ...) regardless of content;
- **guessing fallback**: on items that are hard relative to its ability, a gate $G_{ji}$ moves the
  response towards a per-LLM fallback pattern $\rho_{jk}$.

```math
u_{jik} = s_j\,(a_{ik}\theta_j + c_{ik} + \delta_{jk}), \qquad
G_{ji} = \sigma\big(w_0 - \kappa(\theta_j - \tilde b_i)\big), \qquad
P_{jik} = \mathrm{softmax}_k\big[(1 - G_{ji})\,u_{jik} + G_{ji}\,\rho_{jk}\big]
```

$\tilde b_i$ is a difficulty index computed in closed form from the option parameters of item $i$.
With $s_j = 1$, $\delta = 0$ and $G = 0$ the model is the classical NRM.

## Layout

```
inference/                  collect option log-probabilities
  benchmarks.csv            the 14 benchmarks: source, revision, split
  download_benchmarks.py    fetch them into data/benchmarks/
  prepare_benchmarks.py     de-duplicate, assign item ids, write items.jsonl
  download_models.py        fetch Hugging Face weights into models/
  run_local.py              run a list of open-weights models on the local GPUs
  run_openrouter.py         run one hosted model through OpenRouter
  run_deepseek.py           run one hosted model through the DeepSeek API
  core/                     prompt, option-letter tokens, run loop, transformers and vLLM backends
  api/                      API backends (top-k log-probs)
llmnrm/
  data.py                   response bank; random train/test split of (LLM, item) cells
  model.py                  the LLM-NRM response function
  fit.py                    fitting script
  metrics.py                held-out metrics for LLM-NRM and its ablations (Table 1)
requirements-inference.txt
requirements-fitting.txt
```

Everything the pipeline produces (`data/`, `models/`, `runs/`, `results/`) is git-ignored.

## Setup

Inference and fitting use separate environments (PyTorch + vLLM on one side, JAX on the other),
both with Python 3.11.

```bash
conda create -n ewac-infer python=3.11 -y
conda run -n ewac-infer pip install -r requirements-inference.txt    # transformers, vLLM, API clients

conda create -n ewac-fit python=3.11 -y
conda run -n ewac-fit pip install -r requirements-fitting.txt        # JAX, optax
```

All commands below are run from the repository root.

## Pipeline

**1. Benchmarks** (inference env). GPQA is gated: accept its terms on the Hugging Face hub and set
`HF_TOKEN`.

```bash
python -m inference.download_benchmarks
python -m inference.prepare_benchmarks
```

**2. Responses** (inference env). Any set of models can be used. For open-weights models, list
them in a CSV:

```csv
repo_id,variant,vram_gb
some-org/some-model,instruct,16
some-org/another-model,base,5
```

`variant` is `base` (raw prompt) or `instruct` / `reasoning` (chat template, thinking off);
`vram_gb` decides whether a model takes one GPU or all of them.

```bash
python -m inference.download_models --models-csv my_models.csv       # optional
python -m inference.run_local --models-csv my_models.csv --gpus 0,1
```

A single model, or a model that needs tensor parallelism through vLLM:

```bash
python -m inference.core.worker --model some-org/some-model --variant instruct
python -m inference.core.worker --model some-org/large-model --variant instruct --backend vllm --tp 8
```

Hosted models that return log-probs:

```bash
export OPENROUTER_API_KEY=...
python -m inference.run_openrouter --model vendor/model --budget 5
export DEEPSEEK_API_KEY=...
python -m inference.run_deepseek --model model-id --prices 0.003 0.14 0.28 --budget 2
```

For every item the prompt ends with `The answer is (` and the next-token distribution is read
there (chat APIs are instead asked to output the letter only). Each run writes
`runs/<benchmark>/responses/<model>.json` with the log-probability of every option, and
`runs/<benchmark>/meta/<model>.json` with accuracy and the probability mass that fell on the
option letters.

**3. Response bank** (fitting env). Pools all responses into one `[LLM, item, option]` array.

```bash
python -m llmnrm.data --runs runs --out results/bank
```

**4. Fit** (fitting env). Writes the estimated parameters ($\theta$, $s$, $\delta$, $\rho$, $w_0$,
$\kappa$, $a$, $c$, $\tilde b$) and prints the LLMs ranked by ability.

```bash
python -m llmnrm.fit --bank results/bank --out results/llmnrm.npz
```

All parameters are estimated jointly by MAP with Adam (2,500 steps, learning rate 0.05). The loss
is the cross-entropy between the observed and predicted option distributions, plus a binary
cross-entropy on the keyed option (`--bce-weight`, default 2), with a standard normal prior on
ability.

**5. Held-out evaluation** (fitting env). Recomputes the LLM-NRM rows of Table 1 on your bank.

```bash
python -m llmnrm.metrics --bank results/bank --out results/heldout.json
```

For each of 5 seeds, the observed (LLM, item) cells are split 80/20 at random; LLM-NRM, the three
single-component ablations and the soft-channel NRM (all three removed) are fit on the training
cells and scored on the held-out cells. Two channels are scored. *Binary correctness*: the
predicted probability of the keyed option against whether the LLM's top choice is the key
(accuracy, log-loss, Brier score). *Answer option*: the predicted distribution against the LLM's
top choice (accuracy, log-loss). The table reports the mean and standard deviation over seeds.

## License

MIT, see `LICENSE`.

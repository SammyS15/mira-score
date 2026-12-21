# Mira: A Score for Conditional Distribution Accuracy and Model Comparison

[![PyPI](https://img.shields.io/pypi/v/mira-score.svg?style=flat-square)](https://pypi.org/project/mira-score/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg?style=flat-square)](https://pypi.org/project/mira-score/)
[![arXiv](https://img.shields.io/badge/arXiv-2605.02014-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/2605.02014)
[![OpenReview](https://img.shields.io/badge/OpenReview-ra2t1V4nml-8c1b13.svg?style=flat-square)](https://openreview.net/forum?id=ra2t1V4nml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

Mira tells you how well calibrated a candidate conditional distribution is, using
only paired samples from the data-generating process.
## Install

```bash
pip install mira-score
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv add mira-score
```

The plotting helper needs matplotlib, which is an optional extra:

```bash
pip install "mira-score[plot]"
```

## Usage

```python
from mira_score import mira

score, std = mira(truth, conditional, num_runs=100, norm=True)
```

| Argument | Default | Description |
|---|---|---|
| `truth` | required | Tensor `(L, q)`: `L` ground truths in `q` dimensions |
| `conditional` | required | Tensor `(M, L, S, q)`: `S` samples from the conditional distribution of each of the same `L` truths, from `M` candidate models |
| `num_runs` | `100` | Number of random regions per truth; more runs reduce Monte Carlo noise |
| `norm` | `False` | Rescale each dimension to mean 0, std 1 (using truth and conditional samples pooled) so regions land on the data; recommended unless your parameters are already in `[0, 1]` |

`mira` returns `(score, std)`, each of shape `(M,)`. `std` is the spread of a
single-region score, **not** the error bar on `score`: use `mira_bootstrap` for
that (see below). Other options (`center_choice`, `reference_choice`,
`device`, ...) are documented in `help(mira)`.

The truth at index `l` must stay paired with the conditional samples at index `l`.
In other words, `conditional[:, l]` must have been generated for the observation
whose ground truth is `truth[l]`; Mira relies on this correspondence and does
not receive the observations themselves.

Mira runs on CPU, CUDA, or Apple Silicon (MPS), picked automatically by
`get_device()`.

## Example

### A calibrated candidate 
Each truth $θ_i$ is drawn from $\mathcal{N}(c_i, 0.1^2)$, and the candidate's samples for that truth come from the same distribution, so the truth is just one more draw from the
candidate.

```python
import numpy as np
import torch

from mira_score import mira

rng = np.random.default_rng(42)
torch.manual_seed(42)

L, S, q = 1000, 500, 2 # ground truths, samples per truth, dimensions

centre = rng.uniform(-5, 5, size=(L, q))
truth = rng.normal(centre, 0.1) # (L, q)
conditional = rng.normal(
  centre[:, None, :], 
  0.1, 
  size=(L, S, q)
) # (L, S, q)

truth_t = torch.tensor(truth, dtype=torch.float32) # (L, q)
conditional_t = torch.tensor(
  conditional, 
  dtype=torch.float32
)[None] # (M, L, S, q) with M = 1

score, std = mira(truth_t, conditional_t, num_runs=100, norm=True)
print(f"score:  {float(score[0]):.4f} +/- {float(std[0]):.4f}")
```

```
score:  0.6665 +/- 0.0072
```

### A non calibrated candidate 

Now we break the correspondence between the truths and candidate samples. The samples
are exactly the same, but each set is now paired with the wrong ground truth, so the truth $\theta_i$ is no longer a draw from the conditional distribution it is scored against.

```python
shuffled = torch.tensor(
  conditional[rng.permutation(L)], 
  dtype=torch.float32
)[None]

score, std = mira(truth_t, shuffled, num_runs=100, norm=True)
print(f"score: {float(score[0]):.4f} +/- {float(std[0]):.4f}")
```

```
score: 0.5089 +/- 0.0091
```

For a runnable walkthrough, see the [Getting Started notebook](notebook/Getting%20Started.ipynb).

## How to interpret the result

| Score | Reading |
|---|---|
| **2/3** | The conditional distribution is calibrated |
| **< 2/3** | Overconfident |
| **> 2/3** | Underconfident |

Because we have an analytical formula for the `mira` score we can also derive its standard derviation (std):

$$\sqrt{\frac{1}{18L}}.$$

This is the exact std when we use a single region
(`num_runs=1`). When the score averages over several regions per truth, as
`mira` does by default, the std is smaller and $\sqrt{1/(18L)}$ is only an
upper bound. For the actual error bar on the score, use `mira_bootstrap`, which
resamples whole truths together with all of their regions:

```python
from mira_score import mira_bootstrap

boot_mean, boot_std = mira_bootstrap(
  truth, 
  conditional, 
  num_bootstrap=1000,
  num_runs=100, 
  norm=True
)
```

Do not divide the `std` returned by `mira` by $\sqrt{\text{num\_runs}}$: the
regions of one truth share that truth and its conditional samples, so they are
correlated.

## Developing

```bash
git clone https://github.com/SammyS15/mira-score.git
cd mira-score
uv sync --extra notebooks
```

or with pip:

```bash
pip install -e ".[notebooks]"
```

## Citation

```bibtex
@article{sharief2026mira,
  title   = {Mira: A Score for Conditional Distribution Accuracy and Model Comparison},
  author  = {Sharief, Sammy and Zeghal, Justine and Barco, Gabriel Missael and
             Lemos, Pablo and Hezaveh, Yashar and Perreault-Levasseur, Laurence},
  journal = {arXiv preprint arXiv:2605.02014},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.02014}
}
```

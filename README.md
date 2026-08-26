# Mira: A Score for Conditional Distribution Accuracy and Model Comparison

[![PyPI](https://img.shields.io/pypi/v/mira-score.svg?style=flat-square)](https://pypi.org/project/mira-score/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg?style=flat-square)](https://pypi.org/project/mira-score/)
[![arXiv](https://img.shields.io/badge/arXiv-2605.02014-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/2605.02014)
[![OpenReview](https://img.shields.io/badge/OpenReview-ra2t1V4nml-8c1b13.svg?style=flat-square)](https://openreview.net/forum?id=ra2t1V4nml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

Mira tells you how well calibrated a candidate conditional distribution is, using
only paired samples from the data-generating process. No density evaluations,
no evidence integral, no reference posterior.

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

score, std = mira(truth, posterior, num_runs=100, norm=True)
```

| Argument | Shape | |
|---|---|---|
| `truth` | `(T, q)` | `T` ground-truth parameter vectors in `q` dimensions |
| `posterior` | `(M, T, S, q)` | `S` posterior samples for each of the same `T` truths, from `M` candidate models |

The truth at index `t` must stay paired with the posterior samples at index `t`.
In other words, `posterior[:, t]` must have been generated for the observation
whose ground truth is `truth[t]`; Mira relies on this correspondence and does
not receive the observations themselves.

Mira runs on CPU, CUDA, or Apple Silicon (MPS), picked automatically by
`get_device()`.

## Example

A well-calibrated posterior. Each ground truth is drawn from the same Gaussian
its posterior samples came from, so the truth is simply another draw from that
posterior — which is what being calibrated means.

```python
import numpy as np
import torch

from mira_score import mira

rng = np.random.default_rng(42)
torch.manual_seed(42)

L, N, dim = 1000, 500, 2      # ground truths, posterior samples each, dimensions

centre = rng.uniform(-5, 5, size=(L, dim))
truth = rng.normal(centre, 0.1)                                   # (L, dim)
posterior = rng.normal(centre[:, None, :], 0.1, size=(L, N, dim))  # (L, N, dim)

truth_t = torch.tensor(truth, dtype=torch.float32)                 # (T, q)
posterior_t = torch.tensor(posterior, dtype=torch.float32)[None]   # (M, T, S, q)

score, std = mira(truth_t, posterior_t, num_runs=100, norm=True)
print(f"calibrated:  {float(score[0]):.4f} +/- {float(std[0]):.4f}")
```

```
calibrated:  0.6665 +/- 0.0072
```

Now break the correspondence between the truths and the posteriors. The samples
are exactly the same — they are just paired with the wrong ground truths, so each
posterior no longer says anything about its truth:

```python
shuffled = torch.tensor(posterior[rng.permutation(L)], dtype=torch.float32)[None]

score, std = mira(truth_t, shuffled, num_runs=100, norm=True)
print(f"independent: {float(score[0]):.4f} +/- {float(std[0]):.4f}")
```

```
independent: 0.5089 +/- 0.0091
```

The score drops from 2/3 to 1/2 — the two reference values. Here, 1/2 means
the candidate provides no conditional information about the truth because the
truth–posterior pairing has been made uninformative.

## How to interpret the result

A calibrated posterior scores **2/3**, and this reference value does not depend
on the number of parameters. How close to 2/3 counts as close is set by the
number of ground truths `L`, through

$$\sqrt{\frac{1}{18L}}$$

— ±0.0075 at `L = 1000`, ±0.0024 at `L = 10000`.

The direction of the deviation is informative in these calibration examples:

| Score | Reading |
|---|---|
| **≈ 2/3** | Consistent with a calibrated posterior |
| **< 2/3** | Posterior too narrow, or off-centre |
| **> 2/3** | Often suggests a posterior that is too wide |
| **≈ 1/2** | Truth–posterior pairing provides little or no conditional information |

For a runnable walkthrough, see the [Getting Started notebook](notebook/Getting%20Started.ipynb).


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

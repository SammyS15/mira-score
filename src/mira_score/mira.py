from typing import Tuple

import torch
from tqdm import tqdm

def get_device():
    """
    Choose the most capable computation device available: CUDA, MPS (Mac GPU), or CPU.
    """
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def mira(truth: torch.Tensor,
          posterior: torch.Tensor,
          num_runs: int = 100,
          norm: bool = False,
          center_choice: torch.Tensor = None,
          reference_choice: torch.Tensor = None,
          disable_tqdm: bool = False,
          device: torch.device = None,
          num_bootstrap: int = 1000
          ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute the Mira score, and its error bar, for one or more candidate
    conditional distributions.

    For each Monte Carlo run a random region is drawn per ground truth, and the
    number of samples falling inside it is compared with whether the truth
    itself falls inside. Each truth's statistic is averaged over its
    ``num_runs`` regions, and the score is the mean over the L truths.

    The error bar comes from bootstrapping the truths: whole truths, each with
    all of its regions, are resampled with replacement and the score is
    recomputed. The regions of one truth share that truth and its samples, so
    they are correlated and must be resampled together.

    Parameters
    ----------
    truth : Tensor of shape (L, q)
        Ground-truth parameter vectors (L truths in q dims).
    posterior : Tensor of shape (M, L, S, q)
        Samples from M candidate models, L truths, S samples each in q dims.
        Every model must be evaluated on the same L truths, in the same order.
    num_runs : int
        Number of region draws per truth. Higher values reduce the Monte Carlo
        noise on the score but do not change what it converges to.
    norm : bool
        If True, z-score truth and posterior with the per-dimension mean and
        standard deviation of the two pooled together, putting every dimension
        on a common scale. The same affine map is applied to both, so relative
        positions are preserved and nothing is compressed into a fixed range.
    center_choice : Tensor of shape (L, q), optional
        Fixed region centres to use instead of fresh U[0,1]^q draws each run.
    reference_choice : Tensor of shape (L, q), optional
        Reference points defining the region radii instead of a held-out
        sample. Supply points on the scale of the samples; radii are taken as
        the centre-to-reference distances, so references far outside the
        samples produce regions that contain every sample.
    disable_tqdm : bool
        Suppress the progress bar.
    device : torch.device, optional
        Computation device; auto-detected via ``get_device()`` if None.
    num_bootstrap : int
        Number of bootstrap resamples of the L truths used for the error bar.

    Returns
    -------
    mira_score : Tensor of shape (M,)
        Mira score per model. For a calibrated candidate this converges to 2/3,
        independently of q.
    mira_err : Tensor of shape (M,)
        Bootstrap standard deviation of the score: its error bar from the
        finite number of truths. With ``num_runs=1`` it matches
        sqrt(1 / (18 * L)) for a calibrated candidate; more regions per truth
        make it smaller.
    """
    device = device or get_device()
    per_truth = _mira_scores(truth, posterior, num_runs, norm, center_choice,
                             reference_choice, disable_tqdm, device)  # (M, L)

    mira_score = per_truth.mean(dim=1)                                # (M,)
    _, mira_err = _bootstrap(per_truth, num_bootstrap)
    return mira_score, mira_err


def _bootstrap(per_truth, num_bootstrap, chunk=100):
    """
    Resample truths with replacement. ``per_truth`` has shape (M, L); returns
    the mean and standard deviation of the resampled scores, each of shape (M,).
    The same resamples are used for every model, so models stay paired.
    Resamples are drawn in chunks to bound memory for large L.
    """
    M, L = per_truth.shape
    boot = []
    for start in range(0, num_bootstrap, chunk):
        n = min(chunk, num_bootstrap - start)
        idx = torch.randint(0, L, (n, L), device=per_truth.device)
        boot.append(per_truth[:, idx].mean(dim=2))                    # (M, n)
    boot = torch.cat(boot, dim=1)                                     # (M, B)
    return boot.mean(dim=1), boot.std(dim=1, unbiased=True)


def _mira_scores(truth, posterior, num_runs, norm, center_choice,
                 reference_choice, disable_tqdm, device):
    """
    Shared Mira computation. Returns each truth's score averaged over the
    num_runs regions, shape (M, L).
    """
    # Device setup
    device = device or get_device()
    truth = truth.to(device)
    posterior = posterior.to(device)

    # Shapes
    M, L, S, q = posterior.shape
    if truth.shape != (L, q):
        raise ValueError(f"Expected truth shape {(L, q)}, got {tuple(truth.shape)}")

    if center_choice is not None:
        center_choice = center_choice.to(device)
    if reference_choice is not None:
        reference_choice = reference_choice.to(device)

    if norm:
        flat = posterior.reshape(-1, q)
        n = truth.shape[0] + flat.shape[0]

        s1 = truth.sum(dim=0) + flat.sum(dim=0)
        s2 = truth.pow(2).sum(dim=0) + flat.pow(2).sum(dim=0)

        mean = s1 / n
        std = (s2 / n - mean.pow(2)).clamp_min(0).sqrt() + 1e-8

        truth = (truth - mean) / std
        posterior = (posterior - mean) / std

        if center_choice is not None:
            center_choice = (center_choice - mean) / std
        if reference_choice is not None:
            reference_choice = (reference_choice - mean) / std

    N = S if reference_choice is not None else S - 1
    max_val = (N + 1) / (N + 2)

    per_truth = torch.zeros((M, L), device=device)
    if disable_tqdm:
        tqdm_iter = range(num_runs)
    else:
        tqdm_iter = tqdm(range(num_runs), desc="Mira MC runs")
    for run in tqdm_iter:
        # 1. Random centers ~ U[0,1]^q
        if center_choice is not None:
            centers = center_choice # Samples from the prior to define the centers
        else:
            centers = torch.rand((L, q), device=device) # Default way

        # 2. Distances (M, L, S)
        dists = torch.norm(centers[None, :, None, :] - posterior, dim=3)

        # 3. Random radius per (M, L)
        if reference_choice is not None:
            ref_dists = torch.norm(centers - reference_choice, dim=1)  # (L,)
            radii = ref_dists.unsqueeze(0).expand(M, -1) + 1e-12       # (M, L)
            masked_dists = dists
        else:
            rand_idx = torch.randint(0, S, (M, L), device=device)
            m_idx = torch.arange(M, device=device)[:, None]
            t_idx = torch.arange(L, device=device)[None, :]
            radii = dists[m_idx, t_idx, rand_idx] # + 1e-12
            mask = torch.ones((M, L, S), dtype=torch.bool, device=device)
            mask[m_idx, t_idx, rand_idx] = False
            masked_dists = dists.masked_fill(~mask, float('inf'))


        # 4. Truth distances
        true_dists = torch.norm(centers - truth, dim=1)       # (L,)
        k = (true_dists[None, :] <= radii).float()            # (M, L)

        # 5. Counts per radius
        counts = (masked_dists < radii.unsqueeze(2)).sum(dim=2)

        # 6. Predictive probability
        prob_in = (counts + 1) / (N + 2)
        prob_out = (N - counts + 1) / (N + 2)
        prob = prob_in * k + prob_out * (1 - k)

        # 7. Calibration
        calib = prob / max_val

        # 8. Aggregate
        per_truth += calib

    return per_truth / num_runs

def mira_bootstrap(truth: torch.Tensor,
                    posterior: torch.Tensor,
                    num_bootstrap: int = 1000,
                    num_runs: int = 100,
                    norm: bool = False,
                    disable_tqdm: bool = False,
                    device: torch.device = None
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Kept for backward compatibility: ``mira`` now returns the bootstrap error
    bar itself.

    Returns the mean and standard deviation of the Mira score over
    ``num_bootstrap`` resamples of the L truths, each of shape (M,). The
    standard deviation is the same quantity as the error bar ``mira`` returns.
    Arguments are as in ``mira``.
    """
    device = device or get_device()
    per_truth = _mira_scores(truth, posterior, num_runs, norm, None, None,
                             disable_tqdm, device)                     # (M, L)
    return _bootstrap(per_truth, num_bootstrap)

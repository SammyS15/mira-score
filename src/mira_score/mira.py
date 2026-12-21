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
          device: torch.device = None
          ) -> (torch.Tensor, torch.Tensor):
    """
    Compute the Mira score for one or more candidate posteriors.

    For each Monte Carlo run a random region is drawn per ground truth, and the
    number of posterior samples falling inside it is compared with whether the
    truth itself falls inside. Averaging the resulting statistic over the T
    ground truths gives one score per run; the returned score is the mean over
    runs.

    Parameters
    ----------
    truth : Tensor of shape (T, q)
        Ground-truth parameter vectors (T truths in q dims).
    posterior : Tensor of shape (M, T, S, q)
        Posterior draws from M candidate models, T truths, S samples each in q dims.
        Every model must be evaluated on the same T truths, in the same order.
    num_runs : int
        Number of region draws. Higher values reduce the Monte Carlo noise on the 
        estimated mean but do not change what it converges to.
    norm : bool
        If True, z-score truth and posterior with the per-dimension mean and
        standard deviation of the two pooled together, putting every dimension
        on a common scale. The same affine map is applied to both, so relative
        positions are preserved and nothing is compressed into a fixed range.
    center_choice : Tensor of shape (T, q), optional
        Fixed region centres to use instead of fresh U[0,1]^q draws each run.
    reference_choice : Tensor of shape (T, q), optional
        Reference points defining the region radii instead of a held-out
        posterior sample. Supply points on the scale of the posterior; radii are
        taken as the centre-to-reference distances, so references far outside the
        posterior produce regions that contain every sample.
    disable_tqdm : bool
        Suppress the progress bar.
    device : torch.device, optional
        Computation device; auto-detected via ``get_device()`` if None.

    Returns
    -------
    mira_score : Tensor of shape (M,)
        Mira score per model, averaged over the ``num_runs`` region draws. For a 
        perfectly calibrated posterior this converges to 2/3, independently of q.
    std_score : Tensor of shape (M,)
        Standard deviation of the Mira score when using only one region. For the 
        perfectly calibrated posterior this converges to sqrt(1 / (18 * T)), where 
        T is the number of truths. When using ``num_runs`` > 1, use ``mira_bootstrap`` 
        for an error bar on the Mira score ``mean_score``. 
    """
    total_score, _ = _mira_scores(truth, posterior, num_runs, norm,
                                  center_choice, reference_choice,
                                  disable_tqdm, device)

    # Aggregate across runs
    mira_score = total_score.mean(dim=0)           # (M,)
    std_score = total_score.std(dim=0, unbiased=True)  # (M,)

    return mira_score, std_score

def _mira_scores(truth, posterior, num_runs, norm, center_choice,
                 reference_choice, disable_tqdm, device):
    """
    Shared Mira computation. Returns the per-run score, shape (num_runs, M),
    and each truth's score averaged over the num_runs regions, shape (M, T).
    """
    # Device setup
    device = device or get_device()
    truth = truth.to(device)
    posterior = posterior.to(device)

    # Shapes
    M, T, S, q = posterior.shape
    if truth.shape != (T, q):
        raise ValueError(f"Expected truth shape {(T, q)}, got {tuple(truth.shape)}")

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

    total_score = torch.zeros((num_runs, M), device=device)
    per_truth = torch.zeros((M, T), device=device)
    if disable_tqdm:
        tqdm_iter = range(num_runs)
    else:
        tqdm_iter = tqdm(range(num_runs), desc="Mira MC runs")
    for run in tqdm_iter:
        # 1. Random centers ~ U[0,1]^q
        if center_choice is not None:
            centers = center_choice # Samples from the prior to define the centers
        else:
            centers = torch.rand((T, q), device=device) # Default way

        # 2. Distances (M, T, S)
        dists = torch.norm(centers[None, :, None, :] - posterior, dim=3)

        # 3. Random radius per (M, T)
        if reference_choice is not None:
            ref_dists = torch.norm(centers - reference_choice, dim=1)  # (T,)
            radii = ref_dists.unsqueeze(0).expand(M, -1) + 1e-12       # (M, T)
            masked_dists = dists
        else:
            rand_idx = torch.randint(0, S, (M, T), device=device)
            m_idx = torch.arange(M, device=device)[:, None]
            t_idx = torch.arange(T, device=device)[None, :]
            radii = dists[m_idx, t_idx, rand_idx] # + 1e-12
            mask = torch.ones((M, T, S), dtype=torch.bool, device=device)
            mask[m_idx, t_idx, rand_idx] = False
            masked_dists = dists.masked_fill(~mask, float('inf'))


        # 4. Truth distances
        true_dists = torch.norm(centers - truth, dim=1)       # (T,)
        k = (true_dists[None, :] <= radii).float()            # (M, T)

        # 5. Counts per radius
        counts = (masked_dists < radii.unsqueeze(2)).sum(dim=2)

        # 6. Predictive probability
        prob_in = (counts + 1) / (N + 2)
        prob_out = (N - counts + 1) / (N + 2)
        prob = prob_in * k + prob_out * (1 - k)

        # 7. Calibration
        calib = prob / max_val

        # 8. Aggregate
        total_score[run] = calib.mean(dim=1)
        per_truth += calib

    return total_score, per_truth / num_runs

def mira_bootstrap(truth: torch.Tensor,
                    posterior: torch.Tensor,
                    num_bootstrap: int = 100,
                    num_runs: int = 100,
                    norm: bool = False,
                    disable_tqdm: bool = False,
                    device: torch.device = None
                    ) -> (torch.Tensor, torch.Tensor):
    """
    Resample the T ground truths with replacement to get an error bar on the
    ``mira`` score that reflects the finite size of the evaluation set.

    Each truth's score is first averaged over ``num_runs`` region draws, in a
    single Mira pass. The bootstrap then resamples whole truths, each keeping
    all of its regions, and averages their scores. The regions of one truth
    share that truth and its posterior samples, so they are correlated and must
    be resampled together.

    Parameters
    ----------
    truth : Tensor of shape (T, q)
    posterior : Tensor of shape (M, T, S, q)
    num_bootstrap : int
        Number of bootstrap resamples of the T truths.
    num_runs : int
        Number of Monte Carlo region draws averaged into each truth's score,
        as in ``mira``. With ``num_runs=1`` the bootstrap spread matches the
        single-region scale sqrt(1 / (18 * T)); larger values give the
        (smaller) spread of the multi-region score ``mira`` returns.
    norm, disable_tqdm, device
        As in ``mira``. With ``norm=True`` the z-scoring uses the full pooled
        data, exactly as in a plain ``mira`` call.

    Returns
    -------
    boot_mean : Tensor of shape (M,)
        Mean score across bootstrap resamples.
    boot_std : Tensor of shape (M,)
        Standard deviation across bootstrap resamples.
    """
    device = device or get_device()

    _, per_truth = _mira_scores(truth, posterior, num_runs, norm, None, None,
                                disable_tqdm, device)          # (M, T)
    T = per_truth.shape[1]

    # Same resampled truths for every model, so models stay paired.
    idx = torch.randint(0, T, (num_bootstrap, T), device=device)
    boot_score = per_truth[:, idx].mean(dim=2)                # (M, num_bootstrap)

    # Mean and std across bootstraps
    boot_mean = boot_score.mean(dim=1)              # (M,)
    boot_std = boot_score.std(dim=1, unbiased=True) # (M,)

    return boot_mean, boot_std

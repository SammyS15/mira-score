"""Standard figure for Mira scores.

Matplotlib is imported lazily, so it is only required if you actually plot.
"""

import numpy as np

# Colours follow the order of the four standard cases:
# Correct, Overconfident, Underconfident, Biased.
DEFAULT_COLORS = (
    "tab:blue",
    "tab:orange",
    "tab:green",
    "tab:red",
    "tab:purple",
    "tab:brown",
    "tab:pink",
    "tab:gray",
)


def plot_mira_scores(scores,
                     stds,
                     labels,
                     L=None,
                     colors=None,
                     title="Mira Score by Posterior Type",
                     ylabel="Mira Score",
                     ax=None):
    """Plot Mira scores against the 2/3 and 1/2 reference lines.

    Parameters
    ----------
    scores : sequence of float
        One Mira score per case.
    stds : sequence of float
        Matching standard deviations, drawn as error bars.
    labels : sequence of str
        Case names, used as the x tick labels.
    L : int, optional
        Number of ground truths. If given, a shaded band of width
        sqrt((1/18) / L) is drawn around 2/3.
    colors : sequence of str, optional
        One colour per case. Defaults to the standard case colours.
    title, ylabel : str
        Figure text.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on. A new figure is created if omitted.

    Returns
    -------
    ax : matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt

    scores = np.asarray(scores, dtype=float).ravel()
    stds = np.asarray(stds, dtype=float).ravel()
    labels = list(labels)

    if not (len(scores) == len(stds) == len(labels)):
        raise ValueError(
            f"scores, stds and labels must match in length; got "
            f"{len(scores)}, {len(stds)}, {len(labels)}"
        )

    if colors is None:
        colors = [DEFAULT_COLORS[i % len(DEFAULT_COLORS)] for i in range(len(labels))]

    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(7, 5))

    x_vals = np.arange(len(labels))

    for x, label, score, std, color in zip(x_vals, labels, scores, stds, colors):
        ax.errorbar(x, score, yerr=std, fmt="o", capsize=5,
                    color=color, ecolor=color)

    # Reference lines: 2/3 for a calibrated posterior, 1/2 below it.
    ax.axhline(y=1 / 2, color="gray", linestyle="--")
    ax.axhline(y=2 / 3, color="black", linestyle="--")

    if L is not None:
        std_ref = np.sqrt((1 / 18) / L)
        support = np.linspace(x_vals[0] - 0.5, x_vals[-1] + 0.5, 100)
        ax.fill_between(support, 2 / 3 - std_ref, 2 / 3 + std_ref,
                        color="gray", alpha=0.2)

    ax.set_xticks(x_vals)
    ax.set_xticklabels(labels)
    ax.set_xlim(x_vals[0] - 0.5, x_vals[-1] + 0.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    return ax

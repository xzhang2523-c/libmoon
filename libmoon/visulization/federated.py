"""Client-level radar charts for a set of federated models."""

import numpy as np

from libmoon.metrics.radar import _radar_geometry


COLORS = ("#2361C8", "#CD482B", "#087862", "#9D42AB", "#B47B00")


def client_radar(accuracy, labels, *, title="Federated learning", subtitle="",
                 order="id", colors=COLORS, radius_limit=1.):
    """Plot [model, client] accuracies. A smaller radius_limit magnifies the
    drawing only. The coverage denominator always uses unit radii.

    Return a Matplotlib figure. Client IDs start at one and remain attached
    to their observations when reordered. A tie is counted for every winner.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    scores = np.asarray(accuracy, dtype=float)
    if (scores.ndim != 2 or scores.shape[1] < 3 or not 1 <= len(scores) <= len(colors)
            or len(scores) != len(labels) or not np.isfinite(scores).all()
            or (scores < 0).any() or (scores > 1).any()):
        raise ValueError("Expected finite [model, client] accuracies in [0, 1], at least "
                         "three clients and a label and color per model")
    if not 0 < radius_limit <= 1 or scores.max() > radius_limit:
        raise ValueError("The radius limit must include all observations and be in (0, 1]")
    if order not in ("winner", "id"):
        raise ValueError("Use winner or id order")
    ink, muted = "#122d47", "#426078"
    count = scores.shape[1]
    ids = np.arange(count)
    best = np.isclose(scores, scores.max(0), atol=1e-12, rtol=0)
    winner = best.argmax(0)
    ids = np.argsort(winner, kind="stable") if order == "winner" else ids
    angles = np.arange(count) * (2 * np.pi / count)
    theta = np.r_[angles, 2 * np.pi]
    fig = plt.figure(figsize=(12.5, 7.3), facecolor="white")
    ax = fig.add_axes([.02, .03, .535, .91], projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.145)
    ax.set_axis_off()
    fig.text(.035, .95, title, fontsize=20, weight="bold", color=ink, va="center")
    fig.text(.035, .901, subtitle, fontsize=11.3, color=muted, va="center")
    ax.set_position([.024, .012, .501, .86])
    coverage, boundary = _radar_geometry(scores[:, ids])
    grid = np.linspace(0, 2 * np.pi, 601)
    for r in np.arange(.2, 1.01, .2):
        ax.plot(grid, np.full_like(grid, r), lw=.95, color="#b8c8d7", zorder=1)
    for angle in angles:
        ax.plot([angle, angle], [0, 1], color="#d6dfe7", lw=.55, zorder=0)
    for i, row in enumerate(scores):
        values = np.r_[row[ids], row[ids[0]]] / radius_limit
        ax.fill(theta, values, color=colors[i], alpha=.09, zorder=2)
        ax.plot(theta, values, color=colors[i], lw=1.32, alpha=.93, zorder=3)
    bx, by = boundary.T
    ax.plot(np.arctan2(by, bx), np.hypot(bx, by) / radius_limit, color="#101c29", lw=3.2, zorder=2.8)
    ax.bar(angles, .022, width=2*np.pi/count, bottom=1.015, linewidth=0,
           color=[colors[i] for i in winner[ids]], zorder=4)
    stride = max(1, int(np.ceil(count / 100)))
    for pos in range(0, count, stride):
        ax.text(angles[pos], 1.092, str(ids[pos]+1), ha="center", va="center",
                fontsize=7.6 if count > 60 else 9.7, color=ink)
    for r in (.2, .4, .6, .8, 1.):
        ax.text(.0, r, f"{100*r*radius_limit:.3g}%", ha="center", va="center", fontsize=7.5,
                color=ink, bbox=dict(facecolor="white", alpha=.86, edgecolor="none", pad=.8),
                zorder=5)

    def note(x, y, text, size=11, bold=False, right=False, color=ink):
        fig.text(x, y, text, size=size, color=color, va="center",
                 weight="bold" if bold else "normal", ha="right" if right else "left")

    def rule(y):
        fig.add_artist(Line2D([.556, .965], [y, y], transform=fig.transFigure,
                              color="#d5dfe7", lw=.95))

    note(.556, .838, "Radar coverage" if order == "id" else "Reordered coverage", 16, True)
    note(.965, .838, f"{coverage:.2%}", 21, True, True)
    caption = ("The black outline counts overlapping areas once." if radius_limit == 1 else
               f"Zoomed to {radius_limit:.1%}. Coverage uses the full 100% scale.")
    note(.556, .781, caption, 10.6, color=muted)
    note(.556, .729, "Model and preference", 10.5, True, color=muted)
    note(.862, .729, "Mean", 10.5, True, True, muted)
    note(.965, .729, "Best or tied", 10.5, True, True, muted)
    rule(.703)
    step = .34 / max(5, len(scores))
    for i, row in enumerate(scores):
        y = .703 - step * (i + .5)
        fig.add_artist(Line2D([.558, .584], [y, y], transform=fig.transFigure,
                              lw=3.5, color=colors[i], solid_capstyle="round"))
        note(.596, y, labels[i], 10.7)
        note(.862, y, f"{row.mean():.2%}", 11.5, True, True)
        note(.965, y, f"{best[i].sum()} / {count}", 11, right=True)
        rule(y - step * .5)
    note(.556, .292, "Each spoke is one client.", 11.5, True)
    order_label = ("Grouped by winner. Area depends on this order." if order == "winner"
                   else "Client IDs increase clockwise from the top.")
    note(.556, .243, order_label, 10.4, color=muted)
    note(.556, .195, "Farther out means higher held-out accuracy.", 10.4, color=muted)
    note(.556, .147, "The rim shows the first model with the top score.", 10.4, color=muted)
    note(.556, .099, "The mean weights each client equally.", 10.4, color=muted)
    return fig

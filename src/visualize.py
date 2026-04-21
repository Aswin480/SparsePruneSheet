"""
visualize.py
─────────────────────────────────────────────────────────────────────────────
DynamicSparseNet: Visualization Suite

Plots produced
──────────────
  1. training_curves     – loss + accuracy over epochs
  2. gate_distribution   – histogram of gate values (final)
  3. layer_sparsity      – per-layer sparsity bar chart
  4. pareto_frontier     – accuracy vs. sparsity scatter + Pareto curve
  5. gate_evolution_gif  – animated gate distribution across epochs
  6. resurrection_plot   – gates that recovered from near-zero

All functions save to `output_dir` and return the figure path.
─────────────────────────────────────────────────────────────────────────────
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec  import GridSpec
from pathlib import Path
import torch
from typing import Optional


# ── Color palette (consistent across all plots) ───────────────────────────────
PALETTE = {
    "primary":   "#6C63FF",
    "secondary": "#FF6584",
    "accent":    "#43E97B",
    "warm":      "#F093FB",
    "neutral":   "#A8DADC",
    "dark":      "#1A1A2E",
    "grid":      "#2D2D4E",
    "text":      "#E0E0E0",
}

RUN_COLORS = [
    "#6C63FF", "#FF6584", "#43E97B", "#F093FB",
    "#F5A623", "#00C9FF", "#FC5C7D",
]

plt.rcParams.update({
    "figure.facecolor":  PALETTE["dark"],
    "axes.facecolor":    PALETTE["dark"],
    "axes.edgecolor":    PALETTE["grid"],
    "axes.labelcolor":   PALETTE["text"],
    "text.color":        PALETTE["text"],
    "xtick.color":       PALETTE["text"],
    "ytick.color":       PALETTE["text"],
    "grid.color":        PALETTE["grid"],
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "legend.facecolor":  "#16213E",
    "legend.edgecolor":  PALETTE["grid"],
    "font.family":       "DejaVu Sans",
    "font.size":         11,
})


def _savefig(fig, path: Path, dpi: int = 150) -> Path:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=PALETTE["dark"])
    plt.close(fig)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# 1. Training curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(
    history: dict,
    run_name: str,
    output_dir: Path,
) -> Path:
    """
    4-panel plot:
      [0] Total loss (train)        [1] CE vs Sparsity loss
      [2] Train vs Val accuracy     [3] Lambda + Temperature schedule
    """
    fig = plt.figure(figsize=(16, 10))
    gs  = GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    epochs = range(1, len(history["train_loss"]) + 1)

    # Panel 0 — Total loss
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(epochs, history["total_loss"], color=PALETTE["primary"], lw=2, label="Total Loss")
    ax0.set_title("Total Training Loss", fontsize=13, fontweight="bold")
    ax0.set_xlabel("Epoch"); ax0.set_ylabel("Loss")
    ax0.legend(); ax0.grid(True)

    # Panel 1 — CE vs Sparsity
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(epochs, history["ce_loss"],       color=PALETTE["accent"],    lw=2, label="CE Loss")
    ax1.plot(epochs, history["sparsity_loss"], color=PALETTE["secondary"], lw=2, label="Sparsity Loss (scaled)")
    ax1.set_title("CE vs Sparsity Loss", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.legend(); ax1.grid(True)

    # Panel 2 — Accuracy
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], color=PALETTE["primary"],  lw=2, label="Train Acc")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]],   color=PALETTE["accent"],   lw=2, label="Val Acc")
    ax2.set_title("Train vs Validation Accuracy", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy (%)")
    ax2.legend(); ax2.grid(True)

    # Panel 3 — Schedules
    ax3 = fig.add_subplot(gs[1, 1])
    color_lam  = PALETTE["warm"]
    color_tau  = PALETTE["neutral"]
    ax3b = ax3.twinx()
    ax3.plot(epochs,  history["lambda"],      color=color_lam, lw=2, label="λ (sparsity)")
    ax3b.plot(epochs, history["temperature"], color=color_tau, lw=2, ls="--", label="τ (temp)")
    ax3.set_title("λ & Temperature Schedules", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("λ", color=color_lam)
    ax3b.set_ylabel("Temperature τ", color=color_tau)
    ax3.grid(True)
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.suptitle(f"Training Dashboard — {run_name}", fontsize=15, fontweight="bold", y=1.02)

    out = output_dir / f"{run_name}_training_curves.png"
    return _savefig(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Gate distribution histogram
# ─────────────────────────────────────────────────────────────────────────────

def plot_gate_distribution(
    model: torch.nn.Module,
    run_name: str,
    output_dir: Path,
) -> Path:
    """
    2-panel: conv gate distribution | linear gate distribution.
    Vertical lines at threshold (1e-2) and 0.5.
    """
    from .layers import PrunableConv2d, PrunableLinear

    with torch.no_grad():
        conv_gates = torch.cat([
            m.gates().flatten().cpu()
            for m in model.modules() if isinstance(m, PrunableConv2d)
        ]).numpy()
        linear_gates = torch.cat([
            m.gates().flatten().cpu()
            for m in model.modules() if isinstance(m, PrunableLinear)
        ]).numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    def _hist(ax, data, title, color):
        ax.hist(data, bins=60, color=color, alpha=0.8, edgecolor="none", density=True)
        ax.axvline(0.01, color=PALETTE["secondary"], lw=1.5, ls="--", label="Threshold (0.01)")
        ax.axvline(0.5,  color=PALETTE["neutral"],   lw=1.5, ls=":",  label="Gate = 0.5")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Gate Value (sigmoid output)")
        ax.set_ylabel("Density")
        sparsity = (data < 0.01).mean() * 100
        ax.text(0.98, 0.95, f"Sparsity: {sparsity:.1f}%",
                transform=ax.transAxes, ha="right", va="top",
                color=PALETTE["secondary"], fontsize=12, fontweight="bold")
        ax.legend(fontsize=9); ax.grid(True)

    _hist(ax1, conv_gates,   f"Conv Filter Gates ({run_name})",   PALETTE["primary"])
    _hist(ax2, linear_gates, f"Linear Weight Gates ({run_name})", PALETTE["accent"])

    fig.suptitle(f"Gate Value Distribution — {run_name}", fontsize=14, fontweight="bold")
    out = output_dir / f"{run_name}_gate_distribution.png"
    return _savefig(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Layer-wise sparsity heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_layer_sparsity(
    sparsity_data: dict,
    run_name: str,
    output_dir: Path,
) -> Path:
    """Horizontal bar chart of per-layer sparsity."""
    layers = {
        k: v for k, v in sparsity_data.items()
        if not k.startswith("_") and isinstance(v, dict)
    }
    names     = list(layers.keys())
    sparsities= [layers[n]["sparsity_pct"] for n in names]
    types     = [layers[n]["type"] for n in names]
    colors    = [PALETTE["primary"] if t == "conv" else PALETTE["accent"] for t in types]

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.7)))
    bars = ax.barh(names, sparsities, color=colors, edgecolor="none", height=0.6)

    for bar, sp in zip(bars, sparsities):
        ax.text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{sp:.1f}%", va="center", ha="left",
            color=PALETTE["text"], fontsize=10,
        )

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=PALETTE["primary"], label="Structured (Conv)"),
        Patch(facecolor=PALETTE["accent"],  label="Unstructured (Linear)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")
    ax.set_xlim(0, 105)
    ax.set_xlabel("Sparsity (% gates < 0.01)")
    ax.set_title(f"Per-Layer Sparsity — {run_name}", fontsize=13, fontweight="bold")
    ax.grid(True, axis="x")

    out = output_dir / f"{run_name}_layer_sparsity.png"
    return _savefig(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Pareto frontier (multi-run)
# ─────────────────────────────────────────────────────────────────────────────

def plot_pareto_frontier(
    run_results: list[dict],
    output_dir: Path,
) -> Path:
    """
    Accuracy vs. Sparsity scatter plot with Pareto frontier highlighted.
    Each point is labeled with run name.
    """
    fig, ax = plt.subplots(figsize=(11, 7))

    accs      = [r["val_acc"] * 100 for r in run_results]
    sparsities= [r["sparsity"] * 100 for r in run_results]
    names     = [r.get("name") or r.get("run_name", "unknown") for r in run_results]
    annealed  = [r.get("tau_annealing", False) for r in run_results]

    # Scatter
    for i, (acc, sp, name, ann) in enumerate(zip(accs, sparsities, names, annealed)):
        marker = "★" if ann else "●"
        color  = RUN_COLORS[i % len(RUN_COLORS)]
        ax.scatter(sp, acc, s=180, color=color, zorder=5, marker="*" if ann else "o",
                   edgecolors="white", linewidths=0.8, label=name)
        ax.annotate(
            name, (sp, acc),
            textcoords="offset points", xytext=(8, 4),
            color=color, fontsize=9, fontweight="bold",
        )

    # ── Compute Pareto frontier (maximize acc, maximize sparsity) ─────────
    points = sorted(zip(sparsities, accs), key=lambda p: p[0])
    pareto_x, pareto_y = [], []
    best_acc = -1
    for sp, acc in points:
        if acc >= best_acc:
            pareto_x.append(sp)
            pareto_y.append(acc)
            best_acc = acc

    if pareto_x:
        ax.plot(pareto_x, pareto_y, color=PALETTE["secondary"],
                lw=2, ls="--", alpha=0.8, label="Pareto Frontier", zorder=3)
        ax.fill_between(pareto_x, pareto_y, alpha=0.05, color=PALETTE["secondary"])

    ax.set_xlabel("Sparsity (% gates < 0.01)", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Accuracy vs. Sparsity Pareto Frontier", fontsize=14, fontweight="bold")
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True)

    # Annotations
    ax.text(
        0.98, 0.05,
        "★ = Temperature Annealed\n● = Fixed Temperature",
        transform=ax.transAxes, ha="right", va="bottom",
        color=PALETTE["neutral"], fontsize=9,
    )

    out = output_dir / "pareto_frontier.png"
    return _savefig(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
# 4b. Accuracy vs. Efficiency (FLOPs)
# ─────────────────────────────────────────────────────────────────────────────

def plot_accuracy_vs_flops(
    run_results: list[dict],
    output_dir: Path,
) -> Path:
    """
    Accuracy vs. GFLOPs scatter plot.
    Shows how much computation is actually saved relative to accuracy.
    """
    fig, ax = plt.subplots(figsize=(11, 7))

    accs      = [r["val_acc"] * 100 for r in run_results]
    gflops    = [r.get("gflops", 0) for r in run_results]
    names     = [r.get("name") or r.get("run_name", "unknown") for r in run_results]
    annealed  = [r.get("tau_annealing", False) for r in run_results]

    # Scatter
    for i, (acc, gf, name, ann) in enumerate(zip(accs, gflops, names, annealed)):
        color  = RUN_COLORS[i % len(RUN_COLORS)]
        ax.scatter(gf, acc, s=180, color=color, zorder=5, marker="*" if ann else "o",
                   edgecolors="white", linewidths=0.8, label=name)
        ax.annotate(
            name, (gf, acc),
            textcoords="offset points", xytext=(8, 4),
            color=color, fontsize=9, fontweight="bold",
        )

    ax.set_xlabel("Computation (Theoretical GFLOPs)", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Accuracy vs. Computational Efficiency (FLOPs)", fontsize=14, fontweight="bold")
    ax.invert_xaxis()  # Lower GFLOPs (Right to Left) is better efficiency
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True)

    ax.text(
        0.02, 0.05,
        "← More Efficient (Lower GFLOPs)",
        transform=ax.transAxes, ha="left", va="bottom",
        color=PALETTE["secondary"], fontsize=10, fontweight="bold"
    )

    out = output_dir / "accuracy_vs_flops.png"
    return _savefig(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Gate evolution GIF
# ─────────────────────────────────────────────────────────────────────────────

def plot_gate_evolution_gif(
    gate_snapshots: list,
    run_name: str,
    output_dir: Path,
    fps: int = 3,
) -> Optional[Path]:
    """
    Animated GIF showing gate distribution evolving across training epochs.
    Each frame is a histogram of all gate values at that snapshot epoch.
    """
    if not gate_snapshots:
        return None

    fig, ax = plt.subplots(figsize=(9, 5))

    all_gates_np = [g[1].numpy() for g in gate_snapshots]
    vmax = max(np.percentile(g, 99) for g in all_gates_np)
    max_density = 0

    # Pre-compute max density for fixed y-axis
    for g in all_gates_np:
        counts, _ = np.histogram(g, bins=60, range=(0, 1), density=True)
        max_density = max(max_density, counts.max())

    def animate(i):
        ax.cla()
        epoch, gates = gate_snapshots[i]
        g_np = gates.numpy()
        sparsity = (g_np < 0.01).mean() * 100

        ax.hist(g_np, bins=60, range=(0, 1), color=PALETTE["primary"],
                alpha=0.85, edgecolor="none", density=True)
        ax.axvline(0.01, color=PALETTE["secondary"], lw=2, ls="--",
                   label="Prune threshold")

        ax.set_ylim(0, max_density * 1.15)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Gate Value (sigmoid output)", fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.set_title(
            f"Gate Distribution — {run_name}  |  Epoch {epoch}  |  Sparsity {sparsity:.1f}%",
            fontsize=12, fontweight="bold",
        )
        ax.legend(fontsize=9)
        ax.grid(True)

        # Progress bar
        progress = (i + 1) / len(gate_snapshots)
        ax.text(
            0.98, 0.95, f"Frame {i+1}/{len(gate_snapshots)}",
            transform=ax.transAxes, ha="right", va="top",
            color=PALETTE["neutral"], fontsize=9,
        )

    ani = animation.FuncAnimation(
        fig, animate, frames=len(gate_snapshots), interval=1000 // fps, repeat=True
    )

    out = output_dir / f"{run_name}_gate_evolution.gif"
    ani.save(str(out), writer="pillow", fps=fps, dpi=100)
    plt.close(fig)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 6. Resurrection plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_resurrection(
    gate_snapshots: list,
    resurrection_data: dict,
    run_name: str,
    output_dir: Path,
) -> Path:
    """
    Shows gate trajectories for resurrected gates across epochs.
    Each line is a single gate's history — going near 0 then recovering.
    """
    events = resurrection_data.get("resurrection_events", [])
    if not events or not gate_snapshots:
        # Create a placeholder
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.text(0.5, 0.5, "No resurrection events detected in this run.",
                ha="center", va="center", fontsize=13, color=PALETTE["neutral"],
                transform=ax.transAxes)
        ax.set_title(f"Gate Resurrection Analysis — {run_name}", fontsize=13, fontweight="bold")
        out = output_dir / f"{run_name}_resurrection.png"
        return _savefig(fig, out)

    epochs = [s[0] for s in gate_snapshots]
    gates_matrix = torch.stack([s[1] for s in gate_snapshots]).numpy()   # (T, N)

    fig, ax = plt.subplots(figsize=(12, 6))

    n_show = min(len(events), 12)
    colors = plt.cm.plasma(np.linspace(0.2, 0.9, n_show))

    for i, event in enumerate(events[:n_show]):
        idx   = event["gate_idx"]
        traj  = gates_matrix[:, idx]
        ax.plot(epochs, traj, color=colors[i], lw=1.8, alpha=0.85,
                label=f"Gate {idx}")
        # Mark death and revival
        death_e  = event["death_epoch"]
        revival_e = event["revival_epoch"]
        if death_e   in epochs: ax.scatter([death_e],   [gates_matrix[epochs.index(death_e),   idx]], marker="v", color=PALETTE["secondary"], s=80, zorder=5)
        if revival_e in epochs: ax.scatter([revival_e], [gates_matrix[epochs.index(revival_e), idx]], marker="^", color=PALETTE["accent"],    s=80, zorder=5)

    ax.axhline(0.01, color=PALETTE["secondary"], lw=1.5, ls="--", alpha=0.7, label="Prune threshold")
    ax.axhline(0.30, color=PALETTE["accent"],    lw=1.5, ls=":",  alpha=0.7, label="Recovery threshold")

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="v", color="w", markerfacecolor=PALETTE["secondary"], markersize=9, label="Death event"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=PALETTE["accent"],    markersize=9, label="Revival event"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + legend_elements, labels + ["Death event", "Revival event"],
              fontsize=8, ncol=3, loc="upper right")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Gate Value", fontsize=12)
    ax.set_title(
        f"Gate Resurrection Analysis — {run_name}\n"
        f"({resurrection_data['resurrected']} resurrected out of {resurrection_data['ever_dead']} ever-dead gates)",
        fontsize=13, fontweight="bold",
    )
    ax.grid(True)

    out = output_dir / f"{run_name}_resurrection.png"
    return _savefig(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Pruning Sensitivity Heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_sensitivity_heatmap(
    history: dict,
    run_name: str,
    output_dir: Path,
) -> Optional[Path]:
    """
    Plots a heatmap showing gate sensitivity (gradient magnitude) per layer
    across training epochs.
    """
    sensitivity_data = history.get("sensitivity", {})
    if not sensitivity_data:
        return None

    layers = list(sensitivity_data.keys())
    # Sort layers by order in network (approximate by name if needed, but dict order is usually fine)
    data = np.array([sensitivity_data[l] for l in layers]) # (Layers, Epochs)
    epochs = np.arange(1, data.shape[1] + 1)

    fig, ax = plt.subplots(figsize=(12, max(6, len(layers) * 0.5)))
    
    # Use a log scale for sensitivity as gradients can vary by orders of magnitude
    im = ax.imshow(data, aspect="auto", cmap="magma", interpolation="nearest")
    
    # Colorbar
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Mean Absolute Gradient (Gate Scores)", fontsize=10)
    
    # Labels
    ax.set_yticks(np.arange(len(layers)))
    ax.set_yticklabels(layers, fontsize=9)
    ax.set_xticks(np.arange(0, len(epochs), max(1, len(epochs) // 10)))
    ax.set_xticklabels(epochs[::max(1, len(epochs) // 10)])
    
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Layer", fontsize=11)
    ax.set_title(f"Dynamic Pruning Sensitivity Heatmap — {run_name}", fontsize=13, fontweight="bold")
    
    # Annotate where lambda warmup or annealing might be happening
    # (Optional: could add vertical lines if we pass in config)
    
    out = output_dir / f"{run_name}_sensitivity_heatmap.png"
    return _savefig(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Neuron Rehabilitation Stats
# ─────────────────────────────────────────────────────────────────────────────

def plot_rehabilitation_stats(
    history: dict,
    run_name: str,
    output_dir: Path,
) -> Optional[Path]:
    """
    Plots a bar chart of neuron rehabilitation events over training epochs.
    """
    rehab_stats = history.get("rehab_stats", {})
    events = rehab_stats.get("events", [])
    if not events:
        return None

    epochs, counts = zip(*events)

    fig, ax = plt.subplots(figsize=(10, 5))
    
    bars = ax.bar(epochs, counts, color="#00d2ff", alpha=0.8, label="Neurons Rehabilitated")
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title(f"Neuron Rehabilitation Events — {run_name}", fontsize=13, fontweight="bold")
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    ax.legend()
    
    # Ensure x-axis shows only integer epochs
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    out = output_dir / f"{run_name}_rehabilitation.png"
    return _savefig(fig, out)


# ─────────────────────────────────────────────────────────────────────────────
# 9. Robustness Analysis
# ─────────────────────────────────────────────────────────────────────────────

def plot_robustness_curve(
    robustness_dict: dict,
    run_name: str,
    output_dir: Path,
) -> Optional[Path]:
    """
    Plots a line chart showing accuracy across noise levels.
    """
    if not robustness_dict:
        return None

    # Parse levels and accuracies
    levels = []
    accuracies = []
    for k, v in robustness_dict.items():
        if k.startswith("noise_"):
            levels.append(float(k.split("_")[1]))
            accuracies.append(v)

    # Sort by noise level
    idx = np.argsort(levels)
    levels = np.array(levels)[idx]
    accuracies = np.array(accuracies)[idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(levels, accuracies, "o-", color="#ff7f0e", linewidth=2.5, markersize=8, label="Model Accuracy")
    ax.fill_between(levels, 0, accuracies, color="#ff7f0e", alpha=0.1)
    
    # Visual cues
    ax.set_ylim(0, 105)
    ax.set_xlabel("Noise Intensity (σ)", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title(f"Robustness to Inference Noise — {run_name}", fontsize=13, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.legend()
    
    # Annotate critical points
    for l, a in zip(levels, accuracies):
        ax.annotate(f"{a:.1f}%", (l, a), textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)

    out = output_dir / f"{run_name}_robustness.png"
    return _savefig(fig, out)

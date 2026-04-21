"""
train.py
─────────────────────────────────────────────────────────────────────────────
DynamicSparseNet: Training Engine

Features
────────
  • AdamW optimizer with weight-decay (applied ONLY to weights, NOT gates/biases)
  • OneCycleLR learning rate schedule
  • Lambda warmup scheduler (sparsity penalty)
  • Temperature annealing (gate hardening)
  • Per-epoch metrics logging with tqdm progress bars
  • Checkpoint saving (best model by val accuracy)
  • Early stopping with patience
  • Gate snapshot history (for animation)
─────────────────────────────────────────────────────────────────────────────
"""

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
from typing import Optional

from .loss import SparsityLoss, LambdaScheduler, TemperatureScheduler
from .layers import PrunableLinear, PrunableConv2d


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_optimizer(model: nn.Module, lr: float, weight_decay: float):
    """
    Separate parameter groups:
      - weights  → AdamW with weight_decay
      - gates    → AdamW with no weight_decay  (L1 in loss handles regularization)
      - biases   → AdamW with no weight_decay
      - BN/LN    → AdamW with no weight_decay
    """
    weight_params, gate_params, other_params = [], [], []

    for name, param in model.named_parameters():
        if "gate_scores" in name:
            gate_params.append(param)
        elif "weight" in name and param.dim() >= 2:
            weight_params.append(param)
        else:
            other_params.append(param)

    param_groups = [
        {"params": weight_params, "weight_decay": weight_decay, "lr": lr},
        {"params": gate_params,   "weight_decay": 0.0,          "lr": lr * 2.0},
        {"params": other_params,  "weight_decay": 0.0,          "lr": lr},
    ]
    return torch.optim.AdamW(param_groups)


@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        correct += (logits.argmax(1) == labels).sum().item()
        total   += labels.size(0)
    model.train()
    return correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Main Trainer
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Full training engine for DynamicSparseNet.

    Parameters
    ----------
    model          : nn.Module
    train_loader   : DataLoader
    val_loader     : DataLoader
    cfg            : dict  – training config (see config.yaml)
    device         : torch.device
    run_name       : str   – used for checkpoint naming
    checkpoint_dir : Path
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        device: torch.device,
        run_name: str = "default",
        checkpoint_dir: Path = Path("checkpoints"),
    ) -> None:
        self.model         = model.to(device)
        self.train_loader  = train_loader
        self.val_loader    = val_loader
        self.cfg           = cfg
        self.device        = device
        self.run_name      = run_name
        self.checkpoint_dir= checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # ── Optimizer ──────────────────────────────────────────────────────
        self.optimizer = _build_optimizer(
            model,
            lr=cfg["lr"],
            weight_decay=cfg.get("weight_decay", 1e-4),
        )

        # ── LR Scheduler ───────────────────────────────────────────────────
        self.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=[
                cfg["lr"],
                cfg["lr"] * 2.0,   # gates learn faster
                cfg["lr"],
            ],
            epochs=cfg["epochs"],
            steps_per_epoch=len(train_loader),
            pct_start=0.3,
            anneal_strategy="cos",
        )

        # ── Loss functions ──────────────────────────────────────────────────
        self.ce_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.sp_criterion = SparsityLoss(
            lambda_conv=cfg["lambda_sparsity"],
            sep_lambdas=False,
        )

        # ── Lambda warmup ──────────────────────────────────────────────────
        self.lambda_scheduler = LambdaScheduler(
            sparsity_criterion=self.sp_criterion,
            lambda_target=cfg["lambda_sparsity"],
            warmup_epochs=cfg.get("warmup_epochs", 10),
            total_epochs=cfg["epochs"],
        )

        # ── Temperature annealing ──────────────────────────────────────────
        self.temp_scheduler = TemperatureScheduler(
            model=model,
            tau_start=cfg.get("tau_start", 2.0),
            tau_end=cfg.get("tau_end", 0.1),
            total_epochs=cfg["epochs"],
        )

        # ── History tracking ───────────────────────────────────────────────
        self.history = {
            "train_loss": [], "train_acc": [], "val_acc": [],
            "sparsity_loss": [], "ce_loss": [], "total_loss": [],
            "lambda": [], "temperature": [], "sparsity": [],
            "gate_snapshots": [],  # (epoch, flat_gates_tensor) for animation
            "sensitivity": {},     # {layer_name: [sensitivity_per_epoch]}
            "rehab_stats": {
                "total_rehabbed": 0,
                "events": [],      # list of (epoch, count)
            }
        }
        self.dead_counters = {}    # {layer_name: tensor}
        self.rehab_patience = cfg.get("rehab_patience", 5)
        self.best_val_acc = 0.0
        self.best_epoch   = 0

    # ─────────────────────────────────────────────────────────────────────
    # Training loop
    # ─────────────────────────────────────────────────────────────────────

    def train(self) -> dict:
        """Run full training. Returns history dict."""
        epochs          = self.cfg["epochs"]
        patience        = self.cfg.get("patience", 15)
        snapshot_epochs = set(range(0, epochs, max(1, epochs // 10)))  # 10 snapshots
        no_improve      = 0

        print(f"\n{'─'*60}")
        print(f"  Run: {self.run_name}  │  λ={self.cfg['lambda_sparsity']:.1e}  │  Epochs={epochs}")
        print(f"{'─'*60}\n")

        for epoch in range(epochs):
            epoch_start = time.time()

            # ── Schedule updates ──────────────────────────────────────────
            current_lambda = self.lambda_scheduler.step(epoch)
            current_tau    = self.temp_scheduler.step(epoch)

            # ── One epoch of training ─────────────────────────────────────
            train_results = self._train_one_epoch()
            train_loss = train_results["loss"]
            train_acc  = train_results["acc"]
            ce_loss_avg = train_results["ce_loss"]
            sp_loss_avg = train_results["sp_loss"]
            
            # Store sensitivity
            for name, val in train_results["sensitivity"].items():
                if name not in self.history["sensitivity"]:
                    self.history["sensitivity"][name] = []
                self.history["sensitivity"][name].append(val)

            # ── Validation ────────────────────────────────────────────────
            val_acc = _evaluate(self.model, self.val_loader, self.device)

            # ── Sparsity report ───────────────────────────────────────────
            sp_report = self.model.sparsity_report()
            sparsity  = sp_report["overall"]

            # ── Best checkpoint ───────────────────────────────────────────
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch   = epoch
                self._save_checkpoint("best")
                no_improve = 0
            else:
                no_improve += 1

            # ── Gate snapshot (for animation) ─────────────────────────────
            if epoch in snapshot_epochs:
                with torch.no_grad():
                    gates = torch.cat(
                        [g.flatten().cpu() for g in self.model.all_gates()]
                    )
                self.history["gate_snapshots"].append((epoch, gates))
            
            # ── Dynamic Rehabilitation ──────────────────────────────────────
            n_rehabbed = self._rehabilitate_dead_neurons()
            if n_rehabbed > 0:
                self.history["rehab_stats"]["total_rehabbed"] += n_rehabbed
                self.history["rehab_stats"]["events"].append((epoch, n_rehabbed))
                print(f"  ✨ Rehabilitated {n_rehabbed} dead neurons (giving them a second chance)")

            # ── Log ───────────────────────────────────────────────────────
            elapsed = time.time() - epoch_start
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_acc"].append(val_acc)
            self.history["ce_loss"].append(ce_loss_avg)
            self.history["sparsity_loss"].append(sp_loss_avg)
            self.history["total_loss"].append(train_loss)
            self.history["lambda"].append(current_lambda)
            self.history["temperature"].append(current_tau)
            self.history["sparsity"].append(sparsity)

            print(
                f"  Epoch {epoch+1:>3}/{epochs} │ "
                f"Loss {train_loss:.4f} (CE {ce_loss_avg:.4f} + SP {sp_loss_avg:.4f}) │ "
                f"TrainAcc {train_acc*100:.2f}% │ ValAcc {val_acc*100:.2f}% │ "
                f"Sparse {sparsity*100:.1f}% │ τ={current_tau:.3f} │ {elapsed:.1f}s"
            )

            # ── Early stopping ────────────────────────────────────────────
            if no_improve >= patience:
                print(f"\n  ⚠ Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break

        self._save_checkpoint("final")
        print(f"\n  ✓ Best val acc: {self.best_val_acc*100:.2f}% at epoch {self.best_epoch+1}")
        return self.history

    # ─────────────────────────────────────────────────────────────────────
    # Single epoch
    # ─────────────────────────────────────────────────────────────────────

    def _train_one_epoch(self):
        self.model.train()
        # Sensitivity accumulation
        epoch_sensitivity = {}
        total_loss = ce_total = sp_total = correct = n_samples = 0
        n_batches = 0

        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()

            logits      = self.model(images)
            ce_loss     = self.ce_criterion(logits, labels)
            sp_loss     = self.sp_criterion(self.model)
            loss        = ce_loss + sp_loss

            loss.backward()

            # ── Capture Sensitivity (Gradients) ───────────────────────────
            for name, m in self.model.named_modules():
                if isinstance(m, (PrunableConv2d, PrunableLinear)):
                    if m.gate_scores.grad is not None:
                        grad_norm = m.gate_scores.grad.abs().mean().item()
                        epoch_sensitivity[name] = epoch_sensitivity.get(name, 0) + grad_norm

            # Gradient clipping — prevents gate explosion
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()
            self.lr_scheduler.step()

            batch_size  = labels.size(0)
            total_loss += loss.item()  * batch_size
            ce_total   += ce_loss.item() * batch_size
            sp_total   += sp_loss.item() * batch_size
            correct    += (logits.argmax(1) == labels).sum().item()
            n_samples  += batch_size
            n_batches  += 1

        # Average sensitivity over batches
        for name in epoch_sensitivity:
            epoch_sensitivity[name] /= n_batches

        return {
            "loss":      total_loss / n_samples,
            "acc":       correct    / n_samples,
            "ce_loss":   ce_total   / n_samples,
            "sp_loss":   sp_total   / n_samples,
            "sensitivity": epoch_sensitivity
        }

    # ─────────────────────────────────────────────────────────────────────
    # Rehabilitation logic
    # ─────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _rehabilitate_dead_neurons(self) -> int:
        """
        Scans all prunable layers, updates dead-age counters, and triggers
        rehabilitation for neurons dead longer than rehab_patience.
        """
        total_rehabbed = 0
        threshold = 1e-2

        for name, m in self.model.named_modules():
            if not isinstance(m, (PrunableConv2d, PrunableLinear)):
                continue

            gates = m.gates()
            if name not in self.dead_counters:
                self.dead_counters[name] = torch.zeros_like(gates, dtype=torch.long)

            # Update counters
            is_dead = gates < threshold
            self.dead_counters[name][is_dead] += 1
            self.dead_counters[name][~is_dead] = 0

            # Trigger rehab
            rehab_mask = self.dead_counters[name] >= self.rehab_patience
            if rehab_mask.any():
                n = m.rehabilitate(rehab_mask)
                total_rehabbed += n
                self.dead_counters[name][rehab_mask] = 0
                
        return total_rehabbed

    # ─────────────────────────────────────────────────────────────────────
    # Checkpoint
    # ─────────────────────────────────────────────────────────────────────

    def _save_checkpoint(self, tag: str) -> None:
        path = self.checkpoint_dir / f"{self.run_name}_{tag}.pt"
        torch.save({
            "model_state":  self.model.state_dict(),
            "optim_state":  self.optimizer.state_dict(),
            "history":      self.history,
            "cfg":          self.cfg,
            "best_val_acc": self.best_val_acc,
            "best_epoch":   self.best_epoch,
        }, path)

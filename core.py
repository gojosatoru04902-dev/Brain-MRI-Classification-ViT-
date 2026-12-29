"""
core.py - shared backend for the Brain MRI Vision Transformer classifier.

Used by the Colab notebook, the CLI scripts (train.py / predict.py)
and the web front end (app.py), so every part of the project behaves the same.

Label convention: 0 = healthy, 1 = not healthy (the "positive" class).
"""
import html
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from sklearn.metrics import (precision_recall_curve, roc_auc_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm.auto import tqdm

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
MODEL_NAME = "vit_base_patch16_224"
IMG_SIZE = 224
CLASS_NAMES = ["healthy", "not healthy"]
HEALTHY_FOLDERS = {"healthy", "normal", "notumor", "no_tumor", "no"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DISCLAIMER = "Learning project only. Not a medical diagnosis."


# --------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def collect_samples(folder):
    """Return a list of (image_path, label). Folder name decides the label."""
    samples = []
    for class_dir in sorted(Path(folder).iterdir()):
        if not class_dir.is_dir():
            continue
        label = 0 if class_dir.name.lower() in HEALTHY_FOLDERS else 1
        for f in sorted(class_dir.rglob("*")):
            if f.suffix.lower() in IMAGE_EXTS:
                samples.append((str(f), label))
    if not samples:
        raise RuntimeError(f"No images found in {folder}")
    return samples


class ScanDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")  # grayscale -> 3 channels
        return self.transform(img), label


def get_norm_stats(model_name=MODEL_NAME):
    """Mean/std the pretrained model expects (read from timm's config)."""
    m = timm.create_model(model_name, pretrained=False, num_classes=2)
    cfg = timm.data.resolve_data_config({}, model=m)
    return list(cfg["mean"]), list(cfg["std"])


def build_transforms(mean, std, img_size=IMG_SIZE):
    """Return (train_transform, eval_transform)."""
    train_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomRotation(10),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    eval_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_tf, eval_tf


def make_loader(samples, transform, batch_size=32, shuffle=False, workers=2):
    return DataLoader(ScanDataset(samples, transform), batch_size=batch_size,
                      shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available())


def class_weights(samples, device):
    """Inverse-frequency weights so the smaller class is not ignored."""
    counts = np.bincount([label for _, label in samples], minlength=2)
    w = counts.sum() / (2.0 * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32, device=device)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def build_model(model_name=MODEL_NAME, pretrained=True, num_classes=2):
    return timm.create_model(model_name, pretrained=pretrained,
                             num_classes=num_classes)


def set_trainable(model, head_only):
    """Freeze everything except the classifier head, or unfreeze all."""
    for name, p in model.named_parameters():
        p.requires_grad = (not head_only) or name.startswith("head")
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def _make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _train_one_epoch(model, loader, optimizer, loss_fn, device, scaler, amp):
    model.train()
    total, n = 0.0, 0
    for x, y in tqdm(loader, leave=False, desc="train"):
        x, y = x.to(device, non_blocking=True), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(y)
        n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def get_probs(model, loader, device):
    """Return (P(not healthy), true labels) as numpy arrays."""
    model.eval()
    amp = device.type == "cuda"
    probs, labels = [], []
    for x, y in tqdm(loader, leave=False, desc="eval"):
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp):
            logits = model(x.to(device, non_blocking=True))
        probs.append(logits.float().softmax(1)[:, 1].cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def new_tracker():
    """Keeps the best weights (by validation AUC) across training phases."""
    return {"auc": -1.0, "state": None, "phase": None, "epoch": None}


def fit_phase(model, train_dl, val_dl, loss_fn, device, *, lr, epochs,
              head_only, phase, tracker, history):
    """Train one phase (head-only or full fine-tuning); log into `history`."""
    n_trainable = set_trainable(model, head_only)
    print(f"{phase}: training {n_trainable:,} parameters, "
          f"lr={lr}, epochs={epochs}")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    amp = device.type == "cuda"
    scaler = _make_scaler(amp)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = _train_one_epoch(model, train_dl, optimizer, loss_fn,
                                      device, scaler, amp)
        probs, labels = get_probs(model, val_dl, device)
        val_auc = roc_auc_score(labels, probs)
        val_acc = float(((probs >= 0.5).astype(int) == labels).mean())
        history.append({"phase": phase, "epoch": len(history) + 1,
                        "train_loss": train_loss, "val_auc": val_auc,
                        "val_acc": val_acc})
        improved = val_auc > tracker["auc"]
        if improved:
            tracker.update(auc=val_auc, state=_snapshot(model),
                           phase=phase, epoch=epoch)
        print(f"  epoch {epoch:02d}/{epochs}  loss {train_loss:.4f}  "
              f"val_auc {val_auc:.4f}  val_acc {val_acc:.4f}  "
              f"({time.time() - t0:.0f}s){'  <- best' if improved else ''}")
    return history


# --------------------------------------------------------------------------
# Threshold and metrics
# --------------------------------------------------------------------------
def pick_threshold(probs, labels, target_recall=0.95):
    """Highest threshold that still reaches `target_recall` on 'not healthy'."""
    _, recall, thresholds = precision_recall_curve(labels, probs)
    ok = np.where(recall[:-1] >= target_recall)[0]
    return float(thresholds[ok].max()) if len(ok) else 0.5


def compute_metrics(probs, labels, threshold):
    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {
        "threshold": float(threshold),
        "accuracy": (tp + tn) / max(len(labels), 1),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "auc": (float(roc_auc_score(labels, probs))
                if len(set(labels.tolist())) > 1 else float("nan")),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


# --------------------------------------------------------------------------
# Checkpoint
# --------------------------------------------------------------------------
def save_checkpoint(path, state, threshold, mean, std,
                    model_name=MODEL_NAME, metrics=None):
    torch.save({"state": state, "threshold": float(threshold),
                "model_name": model_name, "mean": list(mean),
                "std": list(std), "metrics": metrics or {}}, path)


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
def certainty_level(p_abnormal, threshold):
    margin = abs(p_abnormal - threshold)
    if margin < 0.15:
        return "Low"
    if margin < 0.35:
        return "Medium"
    return "High"


class Predictor:
    """Loads a saved checkpoint and classifies single scans."""

    def __init__(self, ckpt_path, device=None):
        self.device = device or get_device()
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.threshold = float(ckpt["threshold"])
        self.model = build_model(ckpt["model_name"], pretrained=False)
        self.model.load_state_dict(ckpt["state"])
        self.model.to(self.device).eval()
        _, self.transform = build_transforms(ckpt["mean"], ckpt["std"])
        self.metrics = ckpt.get("metrics", {})

    @torch.no_grad()
    def predict(self, image):
        """`image` is a file path or a PIL image. Returns a result dict."""
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        p = self.model(x).float().softmax(1)[0, 1].item()
        abnormal = p >= self.threshold
        return {
            "p_abnormal": p,
            "threshold": self.threshold,
            "label": CLASS_NAMES[1] if abnormal else CLASS_NAMES[0],
            "is_abnormal": bool(abnormal),
            "certainty": certainty_level(p, self.threshold),
        }


# --------------------------------------------------------------------------
# Presentation (text for the terminal, HTML card for notebook and web app)
# --------------------------------------------------------------------------
def format_report(name, res, width=46):
    verdict = ("NOT HEALTHY - possible abnormality detected"
               if res["is_abnormal"] else "HEALTHY - no abnormality detected")
    filled = round(res["p_abnormal"] * 30)
    bar = "[" + "#" * filled + "-" * (30 - filled) + \
          f"] {res['p_abnormal'] * 100:.0f}%"
    note = " (borderline, treat with caution)" if res["certainty"] == "Low" else ""
    lines = ["=" * width,
             f" Scan      : {Path(name).name}",
             f" Result    : {verdict}",
             f" Abnormal  : {bar}",
             f" Certainty : {res['certainty']}{note}",
             "-" * width,
             f" {DISCLAIMER}",
             "=" * width]
    return "\n".join(lines)


def result_html(res, title=None):
    """A self-contained HTML result card (works in light and dark mode)."""
    low = res["certainty"] == "Low"
    if low:
        color, tag = "#d97706", "Borderline"
    elif res["is_abnormal"]:
        color, tag = "#dc2626", "Attention"
    else:
        color, tag = "#16a34a", "Clear"
    headline = ("Possible abnormality detected" if res["is_abnormal"]
                else "No abnormality detected")
    pct = res["p_abnormal"] * 100
    thr = res["threshold"] * 100
    name = (f"<div style='font-size:12px;opacity:.7;margin-bottom:2px'>"
            f"{html.escape(str(title))}</div>") if title else ""
    return f"""
<div style="border-left:8px solid {color};background:{color}1f;
            padding:18px 20px;border-radius:12px;font-family:sans-serif">
  {name}
  <div style="font-size:12px;letter-spacing:.1em;opacity:.7">
    RESULT &middot; {tag.upper()}</div>
  <div style="font-size:26px;font-weight:700;color:{color};margin:4px 0 14px">
    {headline}</div>
  <div style="font-size:14px;margin-bottom:6px">
    Abnormality score: <b>{pct:.0f}%</b></div>
  <div style="position:relative;height:14px;border-radius:8px;overflow:hidden;
              background:rgba(128,128,128,.28)">
    <div style="width:{pct:.1f}%;height:100%;background:{color}"></div>
    <div style="position:absolute;left:{thr:.1f}%;top:0;bottom:0;width:2px;
                background:#111"></div>
  </div>
  <div style="font-size:12px;opacity:.7;margin-top:4px">
    Black marker = decision threshold ({thr:.0f}%)</div>
  <div style="margin-top:12px;font-size:14px">
    Certainty: <b>{res['certainty']}</b></div>
  <div style="margin-top:12px;font-size:12px;opacity:.7">{DISCLAIMER}</div>
</div>"""

"""
Command-line training (the notebook does the same thing step by step).

Expected folders:
    data/train/<class>/*.jpg     data/test/<class>/*.jpg
Folder names healthy / normal / notumor = healthy, anything else = not healthy.

    python train.py --data data --head-epochs 3 --ft-epochs 12
"""
import argparse
from pathlib import Path

import torch.nn as nn
from sklearn.model_selection import train_test_split

import core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default=core.MODEL_NAME)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--ft-epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--target-recall", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="brain_vit.pt")
    args = ap.parse_args()

    core.seed_everything()
    device = core.get_device()
    print("device:", device)

    mean, std = core.get_norm_stats(args.model)
    train_tf, eval_tf = core.build_transforms(mean, std)

    all_train = core.collect_samples(Path(args.data) / "train")
    test_samples = core.collect_samples(Path(args.data) / "test")
    train_samples, val_samples = train_test_split(
        all_train, test_size=args.val_frac, random_state=42,
        stratify=[label for _, label in all_train])
    print(f"train={len(train_samples)} val={len(val_samples)} "
          f"test={len(test_samples)}")

    train_dl = core.make_loader(train_samples, train_tf, args.batch_size,
                                shuffle=True, workers=args.workers)
    val_dl = core.make_loader(val_samples, eval_tf, args.batch_size,
                              workers=args.workers)
    test_dl = core.make_loader(test_samples, eval_tf, args.batch_size,
                               workers=args.workers)

    model = core.build_model(args.model, pretrained=not args.no_pretrained)
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(
        weight=core.class_weights(train_samples, device))

    tracker, history = core.new_tracker(), []
    common = dict(train_dl=train_dl, val_dl=val_dl, loss_fn=loss_fn,
                  device=device, tracker=tracker, history=history)
    core.fit_phase(model, lr=1e-3, epochs=args.head_epochs, head_only=True,
                   phase="head-training", **common)
    core.fit_phase(model, lr=2e-5, epochs=args.ft_epochs, head_only=False,
                   phase="fine-tuning", **common)

    model.load_state_dict(tracker["state"])
    val_probs, val_labels = core.get_probs(model, val_dl, device)
    thr = core.pick_threshold(val_probs, val_labels, args.target_recall)
    test_probs, test_labels = core.get_probs(model, test_dl, device)
    m = core.compute_metrics(test_probs, test_labels, thr)

    print(f"\nthreshold={thr:.3f}")
    for k in ("accuracy", "precision", "recall", "specificity", "f1", "auc"):
        print(f"  test {k:<11}: {m[k]:.3f}")
    print(f"  confusion: TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}")

    core.save_checkpoint(args.out, tracker["state"], thr, mean, std,
                         args.model, metrics=m)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()

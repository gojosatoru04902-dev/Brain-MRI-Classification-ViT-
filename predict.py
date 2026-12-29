"""
    python predict.py scan.png
    python predict.py scan1.png scan2.jpg --ckpt brain_vit.pt
"""
import argparse

import core

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--ckpt", default="brain_vit.pt")
    args = ap.parse_args()

    predictor = core.Predictor(args.ckpt)
    flagged = checked = 0
    for path in args.images:
        try:
            res = predictor.predict(path)
        except Exception as e:
            print(f"Could not read {path}: {e}")
            continue
        print(core.format_report(path, res))
        checked += 1
        flagged += res["is_abnormal"]

    if checked > 1:
        print(f"\nSummary: {checked} scans checked, {flagged} flagged "
              f"not healthy, {checked - flagged} healthy.")

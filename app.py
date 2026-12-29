"""
Web front end (Gradio).

    python app.py --ckpt brain_vit.pt                 # local
    python app.py --ckpt brain_vit.pt --share         # public link (Colab)
    python app.py --ckpt brain_vit.pt --examples data/test/glioma
"""
import argparse
from pathlib import Path

import gradio as gr

import core

INTRO = """# 🧠 Brain MRI Screening
Upload a brain **MRI slice** and a Vision Transformer will classify it as
**healthy** or **not healthy**.

*Learning project only. It is not a medical device and must not be used to
make health decisions.*"""

EMPTY_CARD = ("<div style='padding:18px;opacity:.6;font-family:sans-serif'>"
              "Upload a scan and press <b>Analyze scan</b>.</div>")


def build_demo(predictor, example_paths=None):
    def analyze(image):
        if image is None:
            return EMPTY_CARD, None
        res = predictor.predict(image)
        p = res["p_abnormal"]
        return (core.result_html(res),
                {core.CLASS_NAMES[0]: 1 - p, core.CLASS_NAMES[1]: p})

    with gr.Blocks(title="Brain MRI Screening (ViT)") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="MRI slice", height=380)
                button = gr.Button("Analyze scan", variant="primary")
                if example_paths:
                    gr.Examples(examples=[[p] for p in example_paths],
                                inputs=image, label="Example scans")
            with gr.Column():
                card = gr.HTML(value=EMPTY_CARD)
                probs = gr.Label(label="Class probabilities", num_top_classes=2)
        button.click(analyze, inputs=image, outputs=[card, probs])
        image.clear(lambda: (EMPTY_CARD, None), outputs=[card, probs])
        gr.Markdown(
            f"Model: `{core.MODEL_NAME}` · decision threshold "
            f"{predictor.threshold:.2f} · input resized to "
            f"{core.IMG_SIZE}×{core.IMG_SIZE}")
    return demo


def find_examples(folder, n=6):
    if not folder:
        return None
    files = sorted(p for p in Path(folder).rglob("*")
                   if p.suffix.lower() in core.IMAGE_EXTS)
    return [str(p) for p in files[:n]] or None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="brain_vit.pt")
    ap.add_argument("--examples", default=None,
                    help="folder with a few scans to show as examples")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()

    demo = build_demo(core.Predictor(args.ckpt), find_examples(args.examples))
    demo.launch(share=args.share)

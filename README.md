# Brain MRI Classification with a Vision Transformer

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USER/REPO/blob/main/notebooks/brain_vit_colab.ipynb)

A binary classifier that looks at a brain MRI slice and predicts **healthy** or **not healthy**. It fine-tunes a pretrained Vision Transformer in PyTorch and comes with a small web app.

> **Disclaimer:** This is a learning project. It is not a medical device and must not be used for diagnosis or any health decision.

<!-- After you add screenshots to the assets/ folder, remove the comment markers around the lines below.
![Web app](assets/app_screenshot.png)
-->

## Why a Vision Transformer?

CNNs have long been the default for medical imaging. A Vision Transformer takes a different approach: it cuts the image into small patches and uses self-attention to relate every patch to every other patch. I built this project to learn how that works in practice.

## How it works

1. **Input:** a brain MRI slice (any square size, e.g. 1080x1080).
2. **Resize** to 224x224 and convert to 3 channels. Pretrained ViTs expect this size, and feeding 1080x1080 directly would mean thousands of tokens per image.
3. **Patch embedding:** the image becomes a 14x14 grid of 16x16-pixel patches (196 patches), each projected to a 768-dimensional vector.
4. **Transformer encoder:** position embeddings and a `[CLS]` token are added, then the sequence passes through 12 encoder blocks.
5. **Classification head:** the `[CLS]` output goes to a 2-class layer (healthy / not healthy).

Model: `vit_base_patch16_224` from [timm](https://github.com/huggingface/pytorch-image-models), pretrained on ImageNet.

## Training approach

- **Transfer learning in two phases:** first only the new classifier head is trained (lr 1e-3), then the whole network is unfrozen and fine-tuned at a low learning rate (2e-5).
- **Class weights** to handle imbalance between healthy and abnormal scans.
- **Augmentation** (training only): small rotations, horizontal flips, brightness and contrast jitter.
- **Mixed precision** on GPU for speed.
- **Recall-focused threshold:** missing an abnormal scan is worse than a false alarm, so the decision threshold is tuned on the validation set to reach about 95% recall on "not healthy".

## Dataset

[Brain Tumor MRI Dataset (Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset): MRI slices in four folders (glioma, meningioma, pituitary, no tumor). The three tumor folders are merged into one "not healthy" class. The data is not included in this repository; the notebook downloads it for you.

## Results

| Metric (test set) | Value |
|---|---|
| Recall (not healthy) | [X] |
| Precision | [X] |
| Specificity | [X] |
| F1 | [X] |
| ROC-AUC | [X] |

<!-- Add your plots to assets/ and remove the comment markers:
![Confusion matrix](assets/confusion_matrix.png)
![ROC curve](assets/roc_curve.png)
![Training curves](assets/training_curves.png)
-->

## Repository layout

```
.
├── core.py                      # back end: data, model, training, metrics, predictor
├── app.py                       # front end: Gradio web app
├── train.py                     # command-line training
├── predict.py                   # command-line prediction
├── requirements.txt
└── notebooks/
    └── brain_vit_colab.ipynb    # 16-section walkthrough (runs on Colab)
```

## Quick start

**Easiest:** click the "Open In Colab" badge, choose a T4 GPU runtime and run the cells top to bottom. You will need a free Kaggle API token (`kaggle.json`).

**On your own machine** (a GPU is strongly recommended):

```bash
pip install -r requirements.txt

# data/train/<class>/*.jpg and data/test/<class>/*.jpg
# folders named healthy / normal / notumor count as healthy, any other name as not healthy
python train.py --data data

python predict.py scan.png
python app.py --ckpt brain_vit.pt          # web app (add --share for a public link)
```

Example output of `predict.py`:

```
==============================================
 Scan      : scan.png
 Result    : NOT HEALTHY - possible abnormality detected
 Abnormal  : [#############################-] 97%
 Certainty : High
----------------------------------------------
 Learning project only. Not a medical diagnosis.
==============================================
```

The trained weights (`brain_vit.pt`) are not stored in the repository because of their size. [Download link: add your Release or Hugging Face URL here]

## Limitations

- The train/validation split is by image, not by patient, so scores can be inflated.
- The public dataset merges several sources and contains near-duplicate images, so test scores may not carry over to new data.
- The model may learn scanner style or image borders instead of anatomy. No explainability has been added yet.
- It has not been validated on data from other scanners or hospitals.
- It classifies a single 2D slice and outputs only healthy / not healthy. It does not name the tumor type or its location.
- MRI only. CT scans and X-rays are out of scope.

## Next steps

- Patient-level split and external validation
- Grad-CAM / attention maps
- ResNet baseline for comparison
- 384x384 input for small abnormalities
- Multi-class (tumor type) and 3D volumes

## Tech stack

Python, PyTorch, timm, scikit-learn, Gradio, Google Colab

## License

MIT, see [LICENSE](LICENSE).

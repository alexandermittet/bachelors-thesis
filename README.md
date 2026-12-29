# Foundational Model for Endoscopy

**What I learned pre-training a Vision Transformer on 370,000 unlabelled endoscopy frames, and where it still falls short.**

Bachelor's thesis, Machine Learning & Data Science, University of Copenhagen (DIKU), submitted 10 June 2024. Advisor: Bulat Ibragimov. Co-advisor: Bjørn Leth Møller.

[Thesis PDF](<AM_Foundational Model for Encoscopy_Bachelors Thesis.pdf>) | [Slides](<AM_Foundational Model for Encoscopy_Bachelors Thesis.pptx>)

## The result first

Ulcerative colitis severity is graded from endoscopy images with the Mayo Endoscopic Subscore (MES). A supervised ViT baseline reached an F1 of 54 (+/- 3.6). With Masked Autoencoder (MAE) pre-training it reached 61 to 71.

- Best run: +16 +/- 0.35 F1 points over baseline.
- Average over runs, excluding one Adam run that fell below baseline: 66 +/- 2.9, a gain of +12 +/- 3.2 points.
- Pre-training reduced confusion between the middle MES classes.

> **Caveat:** these numbers were measured with a split that leaked patients between train and test. See [Data leakage: found and fixed](#data-leakage-found-and-fixed). F1 is class-weighted; +/- values are standard deviations over three fine-tuning runs.

![Results overview](https://github.com/user-attachments/assets/6d66dc3c-440d-4006-9d7a-a023befe1f76)

Baseline vs. MAE pre-training vs. fine-tuned `timm`:

![Result tables](https://github.com/user-attachments/assets/3925a43a-09ee-4a8a-9cb0-ab899cafb0f1)

## What did not work

- The MAE still lags behind fine-tuning large ImageNet-pretrained `timm` models.
- t-SNE of the embeddings showed no clean clusters by MES score (class 4 = bad or unusable images).

![t-SNE](https://github.com/user-attachments/assets/c65264f5-7414-4341-91a4-7ca6c36abb43)

## Data leakage: found and fixed

Found after submission, while re-reading the code.

- **Bug:** the labelled data was split per image (`train_test_split`, stratified by class). The data has about 4 images per patient (609 patients), so images of the same patient landed in both train and test.
- **Size:** on the full label file, with the original split 292 of 348 test images (84%) and 79% of validation images had their patient in the training set. The model could partly recognise patients instead of grading inflammation, so the thesis F1 scores are optimistic, the baseline and the MAE runs alike.
- **Fix:** the fine-tuning notebooks (`w_notebook7`, `w_notebook8_SSIM`, `w_notebook9 timm tiny`) now split by patient. Test uses the patient-level `train_test` flag already in `img_labels_ALL.csv`; validation is 20% of the training patients (`StratifiedGroupKFold`, stratified by class). An assert stops the run if a patient appears on two sides.
- **Check:** `python utils/check_patient_split.py` runs on the label file alone and prints the leakage for the old and the new split (new: 0%).
- **Not done:** the experiments have not been re-run with the new split, because the images are not in this repo. The numbers above are the original, leaky ones.

The pre-training data was not affected: it was split by video, see below.

## What I learned

- **Doctors disagree, so labels are noisy.** Inter-observer Cohen's kappa for MES is only 0.6 to 0.7, and labelling costs doctor time. That is the reason to use unlabelled data at all.
- **Reconstruction loss is a quality signal.** It flags low-quality frames, for example "no signal" frames from the hospital camera, which the model reconstructs.

![No signal frames](https://github.com/user-attachments/assets/ab9cfed7-67a1-4965-916b-650713fa9064)

- **Reconstructions are real, not blur.** SSIM shows they are better than an average blur (best and worst 5 images, input masked at left, reconstruction in the middle, original at right).

![SSIM and examples](https://github.com/user-attachments/assets/e3c302ef-908b-4180-8441-71f2b1bb69a6)

- **The model may be oversized.** PCA of the embeddings suggests it could be made smaller.
- **Leakage hides in video.** Consecutive frames are near-identical, so the pre-training experiments split train and validation by video.

## The build log

Solo project. Mine: extracting every 5th frame from about 20 GB of video, scoring sharpness with a Laplacian filter and bucketing frames to balance the data (`notebooks/week4-*`, `utils/laplacian_filter.py`); PyTorch Lightning pipelines for the baseline, MAE pre-training and fine-tuning, with a masking-aware MSE loss; experiments on masking ratio (50% vs 75%), Prodigy vs Adam, model size and batch size; SSIM, loss-based quality analysis, t-SNE and PCA.

Used, not built: the MAE method (He et al., 2021), with part of the implementation adapted from IcarusWizard's open-source code; `timm` ViTs and weights; PyTorch, Lightning, `prodigyopt`, scikit-learn. The labelled MES data (Lo et al., 2022; 2,561 images) was created at Hvidovre Hospital and supplied by the supervisor. The unlabelled videos come from a source cited in the thesis (Zhao Wang et al., 2024).

## Run it

The patient images and videos are not in this repo, so the notebooks cannot be re-run end to end without the datasets. Included: `img_labels_ALL.csv` (labels, patient id, train/test flag), the notebooks, plots and the thesis. No pinned environment file exists. `utils/check_patient_split.py` needs only pandas and scikit-learn.

```bash
pip install torch torchvision timm lightning torchmetrics prodigyopt torchsampler einops scikit-learn pandas matplotlib seaborn opencv-python tqdm wandb
```

Notebook order: `week1`, `week2-lightning` (baseline); `week4-extract-frames`; `week5-mae`, `week6-pre-cluster`; `w_notebook7`, `w_notebook8_SSIM`, `w_notebook9 timm tiny`. `cluster scripts/` holds the SLURM and ERDA scripts. Paths in the notebooks point to a local machine.

```
notebooks/   utils/   plots/   cluster scripts/   papers/   img_labels_ALL.csv
```

## Next steps

Compare with Masked Siamese Networks (and Prior Matching for Siamese Networks for class imbalance), filter bad images by reconstruction loss and re-run, tailor the masking strategy, run a proper hyperparameter sweep with more compute.

Stack: Python, PyTorch, PyTorch Lightning, timm, scikit-learn, OpenCV, Weights & Biases, SLURM GPU cluster.

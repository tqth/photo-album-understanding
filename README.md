# Photo Album Understanding

PyTorch code for *An Intelligent Multi-task Framework Integrating Vision-Language Models and
Semantic Objects for Photo Album Understanding*. It covers event recognition, album segmentation
and image importance prediction on ML-CUFED and PEC.

```
images ─┬─ CLIP ViT-B/32 ─────────────────────┐
        └─ RAM tags ── CLIP text or SBERT ────┴─ concat ─ attention pooling ─ event
CLIP features ─ SVR (+ event information) ─ importance score per image
```

## Run on Kaggle

1. Create a notebook and import [`notebooks/kaggle_run.ipynb`](notebooks/kaggle_run.ipynb).
2. Turn on a GPU and Internet, then add these inputs:

   | Input | Kaggle page |
   |---|---|
   | ML-CUFED | [nguyenbon/ml-cufed](https://www.kaggle.com/datasets/nguyenbon/ml-cufed) |
   | PEC | [tqthinh2611/pec-dataset](https://www.kaggle.com/datasets/tqthinh2611/pec-dataset) |
   | RAM weights | [tqthinh2611/recognize-anything-model](https://www.kaggle.com/models/tqthinh2611/recognize-anything-model) |
3. Choose **Save & Run All**. Input folders are found automatically.

Feature extraction is saved in parts. If the session runs out of time, attach the output of that
version as an input and run again; it continues from the last finished part.

## Commands

```bash
pip install -r requirements.txt && pip install --no-deps -e .

python -m photo_album check      --config configs/cufed_multi.yaml
python -m photo_album extract    --config configs/cufed_multi.yaml --encoders clip ram_tags
python -m photo_album train      --config configs/cufed_multi.yaml --suite main text size
python -m photo_album train      --config configs/pec.yaml --features clip+ram_join_c_10 --fold set_0
python -m photo_album importance --config configs/cufed_multi.yaml
python -m photo_album benchmark  --config configs/cufed_multi.yaml
python -m photo_album report     --config configs/cufed_multi.yaml
python -m photo_album plots      --config configs/cufed_multi.yaml --only 1 7
```

Settings are in [`configs/base.yaml`](configs/base.yaml). Override one with
`--set train.epochs=20`. Outside Kaggle, set `data.root` (the folder that contains `images/`),
`paths.ram_weights`, `paths.features` and `paths.outputs`.

Feature names: `clip`, a CNN name, or `ram_<join|avg|max>_<c|s>_<number of tags>` where `c` is the
CLIP text encoder and `s` is SBERT. Join sources with `+`.

## Output

```
outputs/
├── RESULTS.md        all tables, mean ± std over folds
├── tables/*.csv      the same tables, one file each
├── figures/          ten figure types, PNG (300 dpi) and PDF
├── benchmark.json    time, FLOPs and parameters per block and pipeline
├── runs/             per fold: scores (.json), predictions (.npz), weights (.pt)
├── splits/           the folds that were used
├── features/         cached features, reused by later runs
└── log.txt
```

## Protocol

- **Folds.** Five disjoint folds, stratified by the first label and fixed by a seed. The CUFED folds
  are in [`splits/`](splits). A split file given through `splits.file` is refused if a test album is
  also in its training set, unless `splits.allow_leakage=true`.
- **Training.** Adam, learning rate 0.001, batch size 32, 15 epochs. The last epoch is reported.
- **Accuracy on multi-label data** counts an album as correct when at least one predicted label is
  right. `exact_match` is reported next to it.
- **Albums** are represented by 20 images drawn once per album. Smaller sizes are prefixes of the
  same draw, and short albums are resampled.
- **Importance** is scored in two ways: `standard` uses ground-truth albums and fits the scaler on
  training images; `notebook` uses predicted albums and refits the scaler on test images.
- **SVR** uses cuML when it is installed. Otherwise scikit-learn runs on 15,000 training images;
  the result files record which one was used.
- **FLOPs** count one multiply-add as 2 FLOPs. Times exclude image loading.

## Layout

```
configs/            one YAML per task, all based on base.yaml
src/photo_album/    data, splits, encoders, features, models, train, importance, benchmark, report, plots
notebooks/          the Kaggle notebook
splits/             CUFED folds
tests/              run on a CPU with fake data: pip install pytest && pytest
```

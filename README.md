# colonyscope

Bacterial colony **counting** and **species classification** on Petri dish photos, trained on the
AGAR dataset, with a deployment path PyTorch -> ONNX -> TensorRT.

The main result is not the in-domain score. A model that counts with a mean error of about half a colony on its own
imaging setup **fails completely on a different camera and lighting setup** (count MAE 0.6 -> 20-47).
Retraining on all imaging setups fixes this: count MAE **1.01** and classifier accuracy **98.5 %** over all four setups
(see [section 7](#7-fix-training-on-mixed-imaging-conditions)). The work here is about measuring that honestly and finding
where the real difficulties are (see [Core problems](#core-problems)).

---

## 1. Pipeline

```
photo --> YOLO11n detector --> boxes with conf >= 0.3 --> count
                                     |
                                     `-> square crop per colony (128 px, 30 % margin)
                                             --> ResNet18 classifier --> species per colony
                                                                   `-> majority vote --> species per plate
```

| Model | Task | Input | Output |
|---|---|---|---|
| **Counter**: YOLO11n (Ultralytics), single class `colony` | Find every colony; count = number of boxes above the confidence threshold | Whole plate image, letterboxed to 1280 x 1280 | Boxes and confidences, total count |
| **Classifier**: ResNet18 (ImageNet-pretrained, fine-tuned) | Identify the species of one colony | One colony crop, 128 x 128 | One of 5 species: *B. subtilis, C. albicans, E. coli, P. aeruginosa, S. aureus* |

The two models are trained independently, on the same image-level split, and are chained at inference time
(`src/abeye/infer/pipeline.py`). Why detect-then-count instead of regressing a number: every count can be drawn on the image
and checked, AGAR provides a box for every colony, and the boxes feed the classifier.

## 2. Data

**AGAR** (NeuroSYS, 18,000 photos, 5 species, CC BY-NC 2.0; not included in this repository). Each image `N.jpg` has
`N.json` with the background type, species and one box per colony (`x, y` = top-left corner, in pixels).
The images come from four imaging setups:

| Subset | Look | Used here for |
|---|---|---|
| `lower-resolution` | dark grey background, crisp white colonies | **training, validation, in-domain test** |
| `higher-resolution` (bright + dark) | backlit, beige / yellow medium, soft brown colonies | cross-condition test |
| `vague` | blurred | cross-condition test |

**Split.** We use AGAR's official `training_lists` (countable plates only), split by whole image so that colonies of
one plate never appear in two sets. The official list only has train / val, so the official val list is split
50 / 50 into **val** and **test**, stratified by main species. Both models share this split.

The models reported below were trained on a **reduced ("quick") training set** to fit a 2-hour budget on a
6 GB laptop GPU. Train and val are capped per species. The test set is kept **complete**, so its scores are directly
comparable with a full-size training run.

| lower-resolution | Plates | Colonies (boxes) | Notes |
|---|---:|---:|---|
| train | 1,068 | 22,022 | at most 250 plates per species; *B. subtilis* only has 68 (all kept) |
| val | 253 | 5,355 | at most 60 per species; used for early stopping and threshold selection |
| test | 553 | 10,638 | complete half of official val, never used for any decision |

| Cross-condition test sets | Plates | Colonies |
|---|---:|---:|
| higher-resolution test (128 bright + 746 dark) | 874 | 29,843 |
| vague test (only *E. coli*, *P. aeruginosa*, *S. aureus*) | 107 | 2,578 |

Classifier crops: one per annotated colony, max 40 per plate (so very crowded plates do not dominate).
Lower-resolution test: 9,401 crops. Higher-resolution test: 16,683 crops. Vague test: 2,171 crops.

## 3. Training setup

| | Counter (YOLO11n) | Classifier (ResNet18) |
|---|---|---|
| Init | COCO-pretrained `yolo11n.pt` | ImageNet-pretrained, last layer replaced (5 classes) |
| Input | 1280 px (images pre-resized to 1536 long side) | 128 x 128 crop |
| Epochs | 60 (best at epoch 58), patience 15 | 12 |
| Batch | 2 (AutoBatch on 6 GB), gradient accumulation to nominal 64 | 128 |
| Optimizer | AdamW (Ultralytics `auto`, lr 0.002) | AdamW lr 1e-3, wd 1e-4, cosine schedule |
| Loss extras | default YOLO losses | class-weighted cross-entropy (imbalance) |
| Augmentation | flips (up/down, left/right), mosaic (off for the last 10 epochs) | flips, rotation, slight colour jitter |
| Training time | 1.05 h on an RTX 3060 Laptop (6 GB) | about 38 s / epoch |

## 4. Evaluation parameters

| Parameter | Value | Meaning and how it was chosen |
|---|---|---|
| **Confidence threshold** | **0.30** | A box counts as a colony if `conf >= 0.30`. Chosen on **val** by sweeping 0.05 to 0.95 (step 0.05) and taking the value with the lowest count MAE (val MAE 0.40). Never tuned on test. For cross-condition tests the same 0.30 is reused, because a deployed system cannot re-tune for every new camera. |
| **NMS IoU** | **0.70** | Ultralytics default. Two predicted boxes overlapping more than this are merged into one. Higher values keep touching colonies apart but allow more duplicates. |
| **Matching IoU** | **0.50** | A prediction and an annotation are the same colony if their IoU is at least 0.50 (used for box-level TP / FP / FN). Also reported: "localization pairs", where an unmatched prediction and an unmatched annotation overlap with 0.1 <= IoU < 0.5. That is one colony with a loose box, counted as 1 FN + 1 FP although the count is right. |
| max detections | 1000 per image | default 300 would truncate crowded plates |
| Input shape | square 1280 (`rect=False`) | the same as the ONNX / TensorRT engines, so the threshold transfers to deployment |

**Metrics.**
- Counting: **MAE** (mean absolute count error per plate), **RMSE**, **Bias** (mean signed error; negative = undercount),
  relative error `|err| / true`, **Exact %** (plates counted exactly right).
- Detection: precision `TP/(TP+FP)`, recall `TP/(TP+FN)`, mAP50, mAP50-95.
- Classification (one-vs-rest per class): precision, recall, **specificity** `TN/(TN+FP)`, F1.
- **Specificity for the counter**: a detector has no countable true negatives (every background pixel would be one), so
  specificity is not defined per box. The meaningful equivalent is **false positives on empty plates**: plates with zero
  colonies, none of them seen in training.

## 5. Results: lower resolution (in-domain test)

### Counter

Detection on **val** (Ultralytics validation, IoU 0.50, best epoch):

| Precision | Recall | mAP50 | mAP50-95 |
|---:|---:|---:|---:|
| 0.981 | 0.966 | 0.984 | 0.673 |

The gap between mAP50 (0.98) and mAP50-95 (0.67) mostly comes from the loose annotation boxes (problem 2 below),
not from wrong counts.

Detection on **test** at the deployed operating point (conf 0.30, NMS IoU 0.70, matching IoU 0.50, 553 plates, 10,637 annotated colonies):

| TP | FP | FN | Box precision | Box recall |
|---:|---:|---:|---:|---:|
| 10,253 | 263 | 384 | **0.975** | **0.964** |

134 of these FP / FN are localization pairs (one colony, box too tight or too loose relative to the annotation; the count is right).
Excluding them leaves **250 real misses** and **129 real false detections**. 63.5 % of the test plates have no box error at all.
The hardest 10 % of plates account for 63.8 % of the total count error.

**Empty plates** (specificity equivalent): 131 empty lower-resolution plates never used in training.
**Mean 0.02 false colonies per plate; 98.5 % of plates have zero false positives**; worst plate: 1.

Counting on **test** (553 plates, threshold 0.30):

| | n | MAE | RMSE | Bias | Rel. err. | Exact |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 553 | **0.53** | 1.64 | -0.22 | 3.2 % | **70.9 %** |
| 1-10 colonies | 258 | 0.12 | 0.39 | +0.02 | 3.5 % | 89.5 % |
| 11-50 colonies | 252 | 0.77 | 1.96 | -0.39 | 3.1 % | 57.5 % |
| 51-150 colonies | 43 | 1.56 | 3.34 | -0.63 | 2.2 % | 37.2 % |
| *B. subtilis* | 14 | 2.07 | 3.31 | -0.79 | 4.1 % | 21.4 % |
| *C. albicans* | 96 | 0.80 | 2.15 | -0.47 | 3.4 % | 63.5 % |
| *E. coli* | 219 | 0.56 | 1.89 | -0.28 | 4.1 % | 69.9 % |
| *P. aeruginosa* | 155 | 0.25 | 0.63 | +0.01 | 2.1 % | 80.0 % |
| *S. aureus* | 69 | 0.36 | 0.79 | -0.07 | 2.6 % | 73.9 % |

Total over the test set: 10,516 predicted vs 10,637 true colonies. Inference is about 10 ms per image (PyTorch, RTX 3060 Laptop).

### Classifier

Test: 9,401 colonies. **Colony accuracy 98.67 %**, **plate-vote accuracy 99.7 %** (364 single-species plates).

| Species | Precision | Recall | Specificity | F1 | Support |
|---|---:|---:|---:|---:|---:|
| *B. subtilis* | 0.971 | 0.989 | 0.998 | 0.980 | 471 |
| *C. albicans* | 0.987 | 0.996 | 0.997 | 0.991 | 1,866 |
| *E. coli* | 0.994 | 0.980 | 0.997 | 0.987 | 2,917 |
| *P. aeruginosa* | 0.967 | 0.985 | 0.992 | 0.976 | 1,861 |
| *S. aureus* | 0.997 | 0.988 | 0.999 | 0.993 | 2,286 |

Most frequent confusions: *E. coli* -> *P. aeruginosa* (57), *S. aureus* -> *C. albicans* (25),
*P. aeruginosa* -> *E. coli* (17). These are the species pairs that also look alike to the eye.

## 6. Results: cross-condition tests (no retraining, threshold 0.30)

| Test set | Counter MAE | Bias | Exact | Classifier colony acc. | Plate vote |
|---|---:|---:|---:|---:|---:|
| lower-resolution (in-domain) | 0.53 | -0.22 | 70.9 % | 98.7 % | 99.7 % |
| **higher-resolution** | **33.61** | **-33.57** | 0.8 % | **24.8 %** | 23.7 % |
| higher-resolution, inference at 1536 px | 33.58 | -33.55 | 0.8 % | - | - |
| **vague** | **23.46** | **-23.46** | 0.0 % | **72.3 %** | 75.0 % (20 plates) |

Higher-resolution, by background: bright (128 plates) MAE 46.6, dark (746) MAE 31.4.
By density: 1-10 colonies MAE 3.9, 11-50 MAE 27.1, 51-150 MAE 86.1, >150 MAE 227.0. The bias is almost equal to minus
the true count: **the detector finds almost nothing** (median prediction 0 colonies per plate).

Higher-resolution classifier (16,683 colonies):

| Species | Precision | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|
| *B. subtilis* | 0.108 | 0.185 | 0.786 | 0.136 |
| *C. albicans* | 0.165 | 0.478 | 0.370 | 0.246 |
| *E. coli* | 1.000 | 0.000 | 1.000 | 0.001 |
| *P. aeruginosa* | 0.201 | 0.072 | 0.926 | 0.106 |
| *S. aureus* | 0.953 | 0.501 | 0.993 | 0.657 |

The classifier collapses towards *C. albicans* (E. coli -> C. albicans 3,100, P. aeruginosa -> C. albicans 2,509).
*E. coli*'s "precision 1.000" comes from only 2 correct predictions out of 4,043. It is a symptom of the collapse, not a good result.

**Vague** (107 plates, 2,578 colonies): the counter finds 68 colonies in total (median 0 per plate, max 8). By density:
1-10 MAE 4.0, 11-50 MAE 35.6, 51-150 MAE 59.0. The vague test set only contains three species, and only 10 *S. aureus* plates,
so its per-class numbers are less reliable.

Vague classifier (2,171 colonies):

| Species | Precision | Recall | Specificity | F1 | Support |
|---|---:|---:|---:|---:|---:|
| *E. coli* | 0.831 | 0.087 | 0.994 | 0.157 | 566 |
| *P. aeruginosa* | 0.389 | 0.984 | 0.682 | 0.558 | 371 |
| *S. aureus* | 0.996 | 0.937 | 0.995 | 0.965 | 1,234 |

The main failure is *E. coli* -> *P. aeruginosa* (512 of 566 *E. coli* colonies), the same pair that is the top confusion
in-domain: blur removes the fine texture that separates these two species. *S. aureus* survives blur well.

## 7. Fix: training on mixed imaging conditions

Both models were retrained from their pretrained weights on a mix of all four imaging setups
(`configs/data_mixed.yaml`, `scripts/overnight_mixed.ps1`, one unattended overnight run):

| Mixed training set | Train plates | Val plates |
|---|---:|---:|
| lower-resolution (same plates as the quick run) | 1,068 | 253 |
| higher-resolution bright / dark (max 300 per species) | 227 / 1,274 | 29 / 171 |
| vague (all) | 643 | 107 |
| **total** | **3,212** | **560** |

Each subset is split on its own with the same seed, so the **test sets are exactly the ones used above** (1,534 plates,
verified plate by plate). Counter: YOLO11n from COCO weights, 80 epochs (321 min, batch 1), stronger brightness augmentation
(`hsv_v 0.5`); val mAP50 0.964, mAP50-95 0.652. Classifier: ResNet18 from ImageNet weights, 15 epochs (13 min).
The count threshold was re-picked on the **mixed val** set and came out at 0.30 again.

Before / after on the same test set (old = quick lower-resolution models, threshold 0.30):

| Test set | Plates | Count MAE old -> new | Exact count old -> new | Bias new | Classifier acc. old -> new |
|---|---:|---:|---:|---:|---:|
| lower-resolution | 553 | 0.62 -> 0.66 | 67.1 % -> 68.7 % | -0.20 | 98.7 % -> 98.6 % |
| bright | 128 | 46.54 -> **1.77** | 3.1 % -> 52.3 % | +0.32 | 24.4 % -> **97.5 %** |
| dark | 746 | 31.26 -> **1.20** | 0.4 % -> 60.3 % | +0.32 | 25.1 % -> **98.6 %** |
| vague | 107 | 23.45 -> **0.57** | 0.0 % -> 66.4 % | +0.07 | 72.7 % -> **98.6 %** |
| **all** | **1,534** | **20.94 -> 1.01** | 24.6 % -> 63.1 % | +0.12 | **53.2 % -> 98.5 %** |

Plate-vote accuracy (1,161 single-species plates): 48.7 % -> **99.1 %**. New counter by density: 1-10 colonies MAE 0.17,
11-50 MAE 1.05, 51-150 MAE 2.53, >150 MAE 9.22 (old: 227).

The lower-resolution baseline here (0.62) is re-measured under exactly the same conditions as the new model. It differs from
section 5 (0.53) because the conversion now drops boxes whose label is not one of the five species (this removed 1-7
"colonies" from 22 test plates).

New classifier on the mixed test set (28,255 colonies):

| Species | Precision | Recall | Specificity | F1 | Support |
|---|---:|---:|---:|---:|---:|
| *B. subtilis* | 0.979 | 0.994 | 0.998 | 0.987 | 2,524 |
| *C. albicans* | 0.989 | 0.998 | 0.997 | 0.993 | 5,322 |
| *E. coli* | 0.985 | 0.981 | 0.995 | 0.983 | 7,519 |
| *P. aeruginosa* | 0.969 | 0.971 | 0.992 | 0.970 | 5,662 |
| *S. aureus* | 0.997 | 0.988 | 0.999 | 0.992 | 7,228 |

Remaining main confusions: *E. coli* <-> *P. aeruginosa* (136 + 113) and *S. aureus* -> *C. albicans* (59).

**What this shows.** The architecture was never the problem; the training data was. One model covering all four setups
costs almost nothing on the original setup (MAE 0.62 -> 0.66). **What it does not show:** every test setup was also seen in
training. How the model handles a setup it has *never* seen (a new camera in the lab) is still open; the next experiment is
leave-one-setup-out (e.g. train without vague, test on vague).

## Core problems

1. **Domain shift is the dominant risk.** In-domain MAE 0.53 becomes MAE 33.6 on the higher-resolution setup and 23.5 on
   the vague setup (the detector misses more than 96 % of the colonies in both). Classifier accuracy drops from 98.7 % to 24.8 % and
   72.3 %. The classifier degrades more gracefully than the detector, because it is given correctly placed crops; in the real
   pipeline it would receive almost no crops at all. Checked that this is not a pipeline bug: the annotations are drawn correctly on the
   resized images, and zooming the input 2-3x still gives a max confidence below 0.4. The look of the plates is simply
   different (dark grey background with white colonies vs. backlit beige medium with soft brown colonies, some only 4-15 px).
   Larger inference size does not help (1536 px: same numbers). **A good in-domain score says nothing about a new camera,
   lighting or medium.** Training data must cover the production imaging setup, and every new setup needs a held-out test.
   Retraining on all four setups brought the overall count MAE from 20.9 to 1.01 (section 7).
2. **Loose, square annotation boxes.** 89 % of AGAR boxes are square, and often one fixed size per plate (plate 13018:
   40 of 44 boxes are exactly 29 x 29 px). The detector predicts tighter boxes (median width ratio pred / GT 0.83). For
   small colonies the IoU falls below 0.5 (about 0.42), so one correctly found colony becomes an FN + FP pair. Box-level
   metrics at IoU 0.5, and mAP50-95, therefore understate how well colonies are counted. Count metrics are the primary target.
3. **Density.** Error grows with colony count (Exact 89.5 % at 1-10 colonies vs. 37.2 % at 51-150) with a consistent
   undercount: touching and merged colonies become one box. NMS IoU and input resolution are the levers being tested.
4. **Rare class.** *B. subtilis* has only 68 training plates and the worst counting error (MAE 2.07). The test only has 14
   plates, so this number is itself uncertain.
5. **Label noise.** Some boxes lie partly or completely outside the image (clipped or dropped during conversion), and some
   plates' `colonies_number` does not match their number of boxes. Some boxes carry a label that is not a species
   (e.g. `Defect`): with single-class conversion they were silently counted as colonies (1-7 per plate on 22 lower-resolution
   test plates) until the conversion filtered them. About 4,500 plates are "uncountable" and excluded.
6. **No empty plates in training.** The official lists contain only countable plates with colonies, so the model never
   learned "nothing here". In practice this did **not** cause false alarms in-domain: 0.02 false colonies per held-out
   empty plate. The errors are dominated by misses (250 real misses vs. 129 real false detections on test).
7. **Possible shortcuts in the classifier.** Crops include 30 % background margin, and most plates hold a single species, so
   the classifier can partly learn the plate or medium instead of the colony. The higher-resolution collapse is consistent
   with that.
8. **Deployment details that silently change results.**
   - Ultralytics `.pt` inference uses a rectangular letterbox by default, while ONNX / TensorRT use a fixed square. This
     changed counts by up to 80 on a weak model. Fixed with `rect=False` everywhere.
   - Passing a list of paths to `predict` loads all images as one batch (out of memory on 6 GB).
   - TensorRT engines are tied to the GPU and the TensorRT version, and FP16 shifts confidences near the threshold.
     `tests/compare_backends.py` checks count and class agreement between backends.

## Reproduce

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[train]"            # + ".[deploy]" for ONNX, ".[serve]" for the HTTP service

# data (AGAR expected in data/AGAR/{dataset,training_lists})
python scripts/prepare_data.py --config configs/data_quick.yaml split
python scripts/prepare_data.py --config configs/data_quick.yaml yolo
python scripts/prepare_data.py --config configs/data_quick.yaml crops

# train
python scripts/train.py counter    --config configs/counter_quick.yaml
python scripts/train.py classifier --config configs/classifier_quick.yaml

# evaluate (picks the threshold on val, reports on test)
python scripts/evaluate.py counter    --weights runs/counter/yolo11n_quick/weights/best.pt --data-config configs/data_quick.yaml
python scripts/evaluate.py classifier --weights runs/classifier/resnet18_quick/best.pt     --data-config configs/data_quick.yaml

# cross-condition test (prepare configs/data_test_higher_resolution.yaml the same way first)
python scripts/evaluate.py counter --weights runs/counter/yolo11n_quick/weights/best.pt \
       --data-config configs/data_test_higher_resolution.yaml --conf 0.3 --tag highres

# overnight: mixed-condition data, both models, before/after evaluation (Windows PowerShell)
powershell -ExecutionPolicy Bypass -File scripts/overnight_mixed.ps1

# export and serve
python scripts/export.py onnx --counter runs/counter/yolo11n_quick/weights/best.pt --classifier runs/classifier/resnet18_quick/best.pt
python scripts/export.py trt
python scripts/serve.py --backend trt
```

## Repository layout

```
configs/      all settings (paths, split, model and training parameters)
src/abeye/
  data/       AGAR reader, statistics, split, YOLO conversion, colony crops, hard-example mining
  train/      YOLO counter and ResNet classifier training
  eval/       counting metrics (by background / density / species), classification metrics
  export/     ONNX export and TensorRT engine build
  infer/      one pipeline for PyTorch / ONNX Runtime / TensorRT, FastAPI service
scripts/      command-line entry points
tests/        backend agreement check (PyTorch vs ONNX vs TensorRT)
```

`data/`, `datasets/`, `runs/` and model weights are not tracked.

## Status

- [x] Data pipeline, split, YOLO and crop conversion
- [x] Counter and classifier trained (quick set) and evaluated in-domain
- [x] Cross-condition test on higher-resolution
- [x] Box-level test precision / recall, empty-plate false positives
- [x] Cross-condition test on vague
- [ ] Hard-example fine-tuning (oversampled hard plates + empty-plate negatives) and before / after comparison
- [ ] ONNX / TensorRT backend agreement on the deployment GPU
- [x] Training on mixed imaging setups to address the domain shift (count MAE 20.9 -> 1.01, classifier 53.2 % -> 98.5 %)
- [ ] Leave-one-setup-out test (generalization to an imaging setup never seen in training)

## License

Code: MIT. The AGAR dataset is CC BY-NC 2.0 and is not redistributed here.

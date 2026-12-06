# Figures and Tables

The 16 figures and tables for the final report. The experiment itself is described in [research_info.md](research_info.md).

- All 16 are made automatically from one full run and the training records of the two trained baselines. They are saved to `outputs/<run>/report/`: figures as PNG and PDF, tables as CSV.
- 8 items go in the main text. The other 8 are supplementary.
- The "Report subsection" column says where each item belongs in the report's Experiments and Results section. The results behind each item are in [research_result.md](research_result.md).
- The notebook shows main items by default and supplementary items with `SHOW_DETAILS = True`. T4 is always shown in Section 8.
- If a run cannot support an item, the item is skipped and the reason is given.

## Overview

| ID | Title | Kind | Placement | Report subsection | Question it answers |
|---|---|---|---|---|---|
| **Methods** | | | | | |
| F1 | Augmented support views | Image grid | Supp. | Experimental Setup | What do the augmented images look like? |
| T2 | Models and training | Table | Supp. | Experimental Setup | How big and costly is each model, and did the base-class training work? |
| T4 | Labels used | Table | Supp. | Experimental Setup | How many labels does each role use? |
| **Results: models and baselines** (notebook Section 6) | | | | | |
| T1 | Main results | Table | **Main** | Model Comparison | Which model and baseline is most accurate at each shot? |
| T5 | Many-label check | Table | **Main** | Effect of Pretraining and Fine-Tuning | Is a few-shot gap between baselines lost information, or information that is hard to find? |
| F2 | Few-shot curves | Line chart | **Main** | Model Comparison | Does the model ranking change with more labels? |
| F3 | Paired model differences | Forest plot | **Main** | Model Comparison | Is one model reliably better than another? |
| F4 | Per-class recall | Heatmap | Supp. | Model Comparison | Which classes are hard, and for which model? |
| F5 | Confusion matrices | Matrix grid | Supp. | Model Comparison | Which classes get mixed up? |
| F11 | Baseline effects | Forest plot | **Main** | Effect of Pretraining and Fine-Tuning | What do ImageNet pretraining and satellite training each add? |
| **Results: augmentation** (notebook Section 7) | | | | | |
| F6 | Augmentation gains | Heatmap | **Main** | Effect of Support Augmentation | Which methods help, for which model, baseline and shot? |
| F7 | All-augmentation gain by shot | Line chart | Supp. | Effect of Support Augmentation | Does augmentation matter most with the fewest labels? |
| F8 | Label-gap closure | Dot plot | **Main** | Effect of Support Augmentation | How many real labels is augmentation worth? |
| T3 | Preferred augmentation | Table | **Main** | Effect of Support Augmentation | Which method is best for each model, chosen without test data? |
| F9 | Number of views | Line chart | Supp. | Effect of Support Augmentation | Do more views keep helping? |
| F10 | Class-level augmentation effects | Heatmap | Supp. | Effect of Support Augmentation | Does a method help one class and hurt another? |

## How to read them

- Baselines always appear in the order Sat-trained, Pretrained, Fine-tuned. A figure with baselines has one panel per baseline.
- Each model keeps the same color in every figure.
- Error bars and brackets are 95% confidence intervals (bootstrap over test episodes).
- "pp" means percentage points: 70% → 75% is +5 pp.
- "Paired" means compared on the same episodes. A paired difference whose interval does not cross 0 is reliable.
- Different shot budgets use different episodes, so they are compared by means only.
- Chance accuracy is 25% (4 classes).

---

## Methods

### F1 · Augmented support views
- **Shows:** one development support image per class (rows). Columns: the original, then one view from each of the 8 methods.
- **Purpose:** to show what each method does to a support image: views stay recognizable, and zoom and quarter-turn views have no filled borders. A flip or rotation of a symmetric image can look the same as the original.

### T2 · Models and training
- **Shows:** one row per model. Type, pretraining, parameters and embedding size. Cost: embedding speed (images per second), classifier fitting time and peak GPU memory. For each trained baseline (sat-trained, fine-tuned): chosen learning rate, 6-class val and test accuracy, training time.
- **Purpose:** context for model differences, and a check that both trained baselines learned the six base classes.
- **Read it:** times are wall-clock on one computer (RTX 5060 Ti, 8-core CPU). The cost columns come from the pretrained backbone of each model. Embedding speed and memory depend only on the architecture. The classifier fitting time is for that backbone's 60 result groups.

### T4 · Labels used
- **Shows:** one row per shot budget, plus all shots and the base-class training. Three columns of labeled images: those that train each classifier (the shot budget), those that only choose settings (development), and those that only score (test).
- **Purpose:** the proposal promises to report development labels apart from the shot budget. A 1-shot classifier trains on 4 labels, but its settings are chosen with many more.

## Results: models and baselines

### T1 · Main results
- **Shows:** one row per baseline and model (12 rows). Accuracy at 1, 5 and 10 shots as mean [95% CI], each with Macro-F1. No augmentation.
- **Purpose:** the headline numbers.
- **Read it:** a high mean can hide a weak class (see F4).

### T5 · Many-label check
- **Shows:** the same 12 rows. Next to 10-shot accuracy from T1, three checks on the embeddings, with no augmentation:
  - accuracy when the classifier trains on every development image used in the episodes (2,999 of the 3,000) and is scored on all 7,000 test images. C is chosen by 5-fold cross-validation inside the development images.
  - effective dimensions: how many directions the embeddings really use. It is the participation ratio of the embedding covariance over all 9,999 evaluated images.
  - the share of variance in the top 5 directions. This describes variance concentration; a six-class head does not constrain the embedding rank to five.
- **Purpose:** when one baseline is well below another in T1, T5 shows whether its embeddings lost the class information or only made it hard to find with few labels.
- **Read it:** read the accuracy and the dimensions together.
  - In the full run, fine-tuned embeddings used 4.5–4.7 effective dimensions, against 19.5–35.8 for pretrained. Yet with 2,999 labels, fine-tuned came within 1.1 pp of pretrained. So some class information stayed usable with more labels; this check does not establish why the few-shot accuracy dropped. Sat-trained stayed 8.7–12.6 pp below pretrained even with many labels.
  - A trained backbone loads only if its training record names its model, baseline and start, and its weights match the checksum in that record.

### F2 · Few-shot curves
- **Shows:** accuracy against shots (1, 5, 10), one panel per baseline. One line per model with a 95% CI band, and a chance line.
- **Purpose:** to see whether the model ranking changes with more labels, and whether it differs between baselines.

### F3 · Paired model differences
- **Shows:** one panel per baseline. At each shot: ConvNeXt − ResNet, DINO − ViT-B/16, and Transformers − CNNs, as mean paired differences in pp.
- **Purpose:** the test behind "model A beats model B". These are the proposal's three comparisons.
- **Read it:** one strong model can drive Transformers − CNNs, so read it with the other two rows.

### F4 · Per-class recall
- **Shows:** one panel per baseline. Rows: models. Columns: the four classes at 1, 5 and 10 shots. Cells: mean recall. No augmentation.
- **Purpose:** to find the hard classes, and the models that struggle with them.

### F5 · Confusion matrices
- **Shows:** a 4×4 matrix for each model and baseline (12), at 10 shots. Each row is one true class, split by the label it received (shares).
- **Purpose:** to see which classes get mixed up. In the full run, the most common errors are PermanentCrop and HerbaceousVegetation, and River and Pasture.

### F11 · Baseline effects
- **Shows:** three panels. Rows: model × shot. Mean paired differences in pp.
  - Fine-tuned − Sat-trained: both trained on the six satellite classes; only fine-tuned started from ImageNet. The effect of ImageNet pretraining.
  - Fine-tuned − Pretrained: both start from ImageNet; only fine-tuned trained on satellite images. The effect of satellite training.
  - Pretrained − Sat-trained: ImageNet only against the six satellite classes only.
- **Purpose:** to measure what each kind of training adds. This is the main result of the three-baseline design.
- **Read it:** the panels have different scales. T5 helps explain a large negative difference.

## Results: augmentation

### F6 · Augmentation gains
- **Shows:** one panel per baseline. Rows: all augmentations (track 2), each of the 8 methods (track 3), and the two repeat controls. Columns: model × shot. Cells: paired accuracy gain over no augmentation, in pp. Bold means the interval excludes 0.
- **Purpose:** one view of both augmentation tracks.
- **Read it:** the repeat rows should be near 0. With about 130 cells per panel, a few are bold by chance, so look for consistent patterns.

### F7 · All-augmentation gain by shot
- **Shows:** the track-2 gain over no augmentation against shots, one panel per baseline, one line per model.
- **Purpose:** to see whether augmentation matters most when labels are scarcest.

### F8 · Label-gap closure
- **Shows:** one panel per baseline, one row per model. Four accuracy points: 1-shot, 1-shot with all augmentations, 5-shot and 10-shot. A label gives the share of the 1-shot to 5-shot gap that augmentation closes.
- **Purpose:** to express the value of augmentation in real labels.
- **Read it:** these are means over different episodes, not paired differences.

### T3 · Preferred augmentation
- **Shows:** one row per baseline, model and shot (36 rows). The method chosen on development episodes, its development gain, its test gain as mean [95% CI], and the share of test episodes with no gain.
- **Purpose:** to name the best method for each model without choosing on test data, and to show when augmentation fails.
- **Read it:** the candidates are the 8 single methods and "none".

### F9 · Number of views
- **Shows:** one panel per baseline. The 1-shot gain over no augmentation, averaged over the models, against 1, 2, 4 and 8 views per support image. One line per method, plus a gray repeat line with the same number of rows.
- **Purpose:** to see whether more views keep helping.
- **Read it:** the gap between a method and the repeat line is the value of new pixels. Flip stops at 2 views and rotation at 3.

### F10 · Class-level augmentation effects
- **Shows:** one panel per baseline. Rows: all augmentations and each of the 8 methods. Columns: the four classes. Cells: the 1-shot recall change over no augmentation, in pp, averaged over the models.
- **Purpose:** to show trade-offs that the average hides.
- **Read it:** single cells are noisy. Treat them as hypotheses.

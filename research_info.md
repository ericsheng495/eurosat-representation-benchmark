# Research Info

The research plan for the EuroSAT few-shot benchmark. Where it differs from the [original proposal](docs/project-proposal.pdf), this file is the current version (section 6).

> **Status (2026-12-05):** the full run is done. Its results are in [research_result.md](research_result.md). Next: the write-up (section 5).

## 1. Summary

We test how well four image models classify satellite images when only 1, 5 or 10 labeled images per class are available.

- The models stay frozen. Only a small classifier learns from the labeled images.
- Each model is tested in three states, called **baselines**:
  - **Sat-trained:** random start, trained only on six other EuroSAT classes.
  - **Pretrained:** ImageNet weights, no satellite training.
  - **Fine-tuned:** ImageNet weights, then trained on the same six classes.
- Three studies, called **tracks**, run on every model and baseline: a model comparison, all augmentations together, and each augmentation alone.

Terms used below:

| Term | Meaning |
|---|---|
| Episode | One small 4-way task with its own labeled and unlabeled images |
| Support images | The labeled images in an episode. "k-shot" means k per class |
| Query images | The images the classifier must label: 15 per class |
| Backbone | One model in one baseline. There are 4 × 3 = 12 |
| Embedding | The backbone's output vector for one image |
| Development / test | Two separate image pools. Development chooses settings. Test only scores |

## 2. Design at a glance

| | |
|---|---|
| Models | ResNet-18, ConvNeXt-Tiny, ViT-B/16, DINO ViT-S/16 |
| Baselines | Sat-trained · Pretrained · Fine-tuned |
| Tracks | 1 Model comparison · 2 All augmentations · 3 Each augmentation |
| Shots | 1, 5 or 10 support images per class |
| Episodes | 100 development + 600 test per shot |
| Where it runs | One local computer (RTX 5060 Ti, 16 GB). The notebook also works on Colab |

All 12 backbones use the same episodes, so any two results can be compared episode by episode.

## 3. Research questions

The IDs refer to [figure_n_table_sug.md](figure_n_table_sug.md).

| Topic | Questions | Evidence |
|---|---|---|
| Models (track 1) | Which model is best, and does the ranking change with more shots? Does ConvNeXt beat ResNet? Do Transformers beat CNNs? Does self-supervised DINO beat the supervised ViT? | T1, F2, F3 (class errors: F4, F5) |
| Baselines | What does ImageNet pretraining add (fine-tuned vs sat-trained)? What does satellite training add (fine-tuned vs pretrained)? Which is better alone (pretrained vs sat-trained)? | T1, F11, and T5 for why |
| All augmentations (track 2) | Do augmented support images help, and for which models and baselines? How much of the gap to more real labels do they close? | F6, F7, F8 |
| Each augmentation (track 3) | Which methods help or hurt? Which model–method pairs work best? Do methods trade off between classes? Do more views help? | F6, T3, F10, F9 |

In the report, each topic has a Results subsection:

| Topic | Report subsection |
|---|---|
| Models (track 1) | Model Comparison |
| Baselines | Effect of Pretraining and Fine-Tuning |
| All augmentations and each augmentation (tracks 2 and 3) | Effect of Support Augmentation |

The answers are in [research_result.md](research_result.md).

## 4. Setup

### 4.1 Data

EuroSAT RGB: 27,000 Sentinel-2 tiles, 64×64 px, 10 classes. The split is fixed in [splits_manifest.json](splits_manifest.json).

| Use | Classes | Images |
|---|---|---|
| Few-shot evaluation | HerbaceousVegetation, Pasture, PermanentCrop, River | 3,000 development · 7,000 test |
| Base-class training (sat-trained, fine-tuned) | AnnualCrop, Forest, Highway, Industrial, Residential, SeaLake | 10,200 train · 3,400 val · 3,400 test |

- Each base class is split 60/20/20 (train/val/test). Each evaluated class is split 30/70 (development/test).
- When the data loads, the code checks the archive checksum and removes exact-pixel duplicates (there are none). It also checks that no development image has the same pixels as a test image.
- In an episode, support and query images never overlap.
- Development and test images never mix. One image can appear in many episodes.
- Each shot budget has its own episodes, drawn independently. So the 1-shot supports are not a subset of the 5-shot supports.
- The four evaluated classes never train any backbone.
- Every model gets RGB input resized to 224×224 (bilinear) with ImageNet normalization.

### 4.2 Models

| Model | Type | Pretraining (ImageNet-1K) | Embedding size | Parameters |
|---|---|---|---:|---:|
| ResNet-18 | Standard CNN | Supervised | 512 | 11.2M |
| ConvNeXt-Tiny | Modern CNN | Supervised | 768 | 27.8M |
| ViT-B/16 | Transformer | Supervised | 768 | 85.8M |
| DINO ViT-S/16 | Transformer | Self-supervised (no labels) | 384 | 21.7M |

- The CNN embedding is the pooled feature vector before the final linear layer (for ConvNeXt, after its last LayerNorm). The Transformer embedding is the final normalized class token.
- Embeddings are computed once per image and view, in full precision.
- ImageNet weights: torchvision `IMAGENET1K_V1` for ResNet-18, ConvNeXt-Tiny and ViT-B/16, and the official DINO release for DINO ViT-S/16.
- DINO ViT-S/16 replaces DINOv2, which was pretrained on far more data. Now all four models are pretrained on ImageNet-1K. DINO is pinned to commit 7c446df of its repository.

### 4.3 Baselines

| Baseline | Backbone weights |
|---|---|
| Sat-trained | Random (seed 42), then trained on the six base classes |
| Pretrained | Official ImageNet-1K weights. No satellite training |
| Fine-tuned | ImageNet-1K, then trained on the six base classes |

Each pair of baselines differs in one kind of training (F11):

- Fine-tuned − sat-trained: the effect of ImageNet pretraining. Both had the same satellite training recipe. Each chose its own learning rate on val, so the rates can differ ([research_result.md](research_result.md) section 2.2).
- Fine-tuned − pretrained: the effect of satellite training. Both started from ImageNet.
- Pretrained − sat-trained: ImageNet alone against satellite training alone.

No backbone ever trains on development or test images. The 12 backbones are kept apart: each of the 8 trained backbones has its own training, and it loads only the weights trained for its own model and baseline.

**Training recipe.** The same for every model and for both trained baselines. It uses the stabilizers from the teammates' training code.

- Start from random weights (sat-trained) or ImageNet weights (fine-tuned).
- Train the whole backbone and a new 6-class head on the 10,200 train images, in the same data order for every model.
- The new head starts at zero, so every model starts at the same loss, whatever its embedding size.
- AdamW with weight decay 0.05. No decay on biases, normalization weights, layer scale, position embeddings and class tokens.
- 10 epochs, batch 64. Mixed precision on a GPU, full precision on a CPU.
- No augmentation, dropout or stochastic depth. ConvNeXt's default stochastic depth is turned off to match the other models.
- Learning rate: 0.1× in epoch 1 (warmup), then a cosine decay over epochs 2–10.
- Try 10 learning rates from 1e-6 to 1e-3. Keep the run and epoch with the best val accuracy; a tie keeps the smaller rate and the earlier epoch. Test accuracy is only a check.
- A run that diverges does not stop the training. It is kept, with its losses saved as missing, and its val accuracy is compared like any other run's.
- Then drop the head and freeze the backbone.

Each finished run is saved, so a stopped training resumes. Finished weights are reused on any device; `python -m eurosat train --overwrite` trains them again (see the [README](README.md)).

### 4.4 Few-shot classifier

- Multinomial logistic regression with L2 regularization, on L2-normalized embeddings (scikit-learn, lbfgs solver, up to 5,000 iterations).
- C is chosen on the development episodes: the value with the best mean accuracy, ties to the smaller C. It is chosen separately for each baseline, model, augmentation condition and shot.
- The C candidates are ten values, one per decade from 0.001 to 1,000,000. A pick at either end is flagged. Section 6 says why the range is this wide.
- With C fixed, a new classifier is fitted on each test episode's supports and scored on its queries.
- Test labels never choose anything. The development labels used to choose settings are counted apart from the shot budget (T4).

### 4.5 Tracks

| Track | Training rows per support image | Control ("repeat") |
|---|---|---|
| 1 Model comparison | The original | — |
| 2 All augmentations | The original + one view from each of the 8 methods (9 rows) | The original 9 times |
| 3 Each augmentation | The original + one view from one method (2 rows) | The original twice |

- Track 2 combines exactly the eight track-3 views.
- The repeat control has the same number of rows but no new pixels. It separates the effect of new views from the effect of more rows.
- View sweep, in the same run, at 1 shot only: 1, 2, 4 and 8 views per image for the six methods that can make many different views. Each view count has a repeat control with the same number of rows. Flip stops at 2 views and rotation at 3.
- Each backbone has 60 result groups: 12 conditions (none, all, repeat ×9, the 8 methods, repeat ×2) at 3 shots, plus 24 view-sweep groups at 1 shot. That is 720 groups for the 12 backbones.

### 4.6 Augmentation

- Support images only. Queries are never augmented, and views do not count as shots.
- Every model and baseline gets the same views.
- Zoom and quarter turns leave no filled borders.
- One image's flip or rotation views never repeat an operation. A symmetric image can still look the same after a flip, and blur barely changes a smooth image.

| Method | What it does | Setting (on the 224×224 input) |
|---|---|---|
| flip | Mirror | left-right or top-bottom |
| rotation | Quarter turn | 90°, 180° or 270° |
| scale up | Zoom in on the center | ×1.1–1.3 |
| brightness/contrast | Change both | each ×0.7–0.9 or ×1.1–1.3 |
| noise | Gaussian pixel noise | std 0.05 |
| blur | Gaussian blur | σ 2.5–3.5 px |
| erasing | Gray square | side 20–30% of the image |
| cutout | Black square | side 20–30% of the image |

- Settings were fixed before any run. Blur, noise, erasing and cutout were checked by eye on development support images.
- Translation, zoom-out and tilted rotation were dropped because they create black edges.

### 4.7 Metrics

- Accuracy and Macro-F1 on the test queries, averaged over the 600 test episodes, with 95% bootstrap confidence intervals. The intervals use 2,000 resamples of the episodes (percentile method).
- Per-class recall and confusion matrices.
- Paired differences in percentage points (pp) on the same episodes: model vs model, baseline vs baseline, augmentation vs none. Their intervals resample the per-episode differences. Also the share of episodes with no gain.
- Many-label check (T5): accuracy when the classifier learns from every development image in the episodes (2,999) and is scored on all 7,000 test images. C is chosen by 5-fold cross-validation inside the development images. T5 also gives how many directions the embeddings really use, over all 9,999 images.
- Cost (T2): embedding speed, classifier fitting time and peak GPU memory. Labels used by role (T4).

How to read the results:

- Different shot budgets use different episodes, so they are compared by means only.
- The preferred augmentation (T3) is chosen on development episodes from the 8 single methods and "none". Its gain is then checked on test.

## 5. Progress

| Step | What | Status |
|---|---|---|
| 1 | Agree the plan (this file and the figure plan) | Done. Two items are still open (section 8) |
| 2 | Update the code and the notebook | Done. The sat-trained baseline was added on 2026-12-03 |
| 3 | Install GPU PyTorch locally | Done: conda env `eurosat`, PyTorch 2.15, CUDA 13.2 |
| 4 | Smoke run of every stage | Done on 2026-12-04, before the last code fixes |
| 5 | Train the 8 trained backbones (sat-trained and fine-tuned, 4 models each) | Done on 2026-12-05: 6.6 hours |
| 6 | Full run: tracks 1–3 and the view sweep on all 12 backbones | Done on 2026-12-05: 720 result groups, 16 of 16 report items |
| 7 | Write-up | In progress. Results: [research_result.md](research_result.md) |

Earlier runs, replaced by the full run above. Their files are deleted.

- **First fine-tuning (2026-11):** 2.8 hours. Chosen learning rates: ResNet 2e-5, ConvNeXt 1e-5, ViT and DINO 5e-6.
- **Full run of 2026-11-20:** its first baseline was random, untrained weights, so its numbers do not describe the sat-trained baseline.
- **Run with the old C range:** led to the many-label check (T5) and to the wider C range (section 6).
- **Full run of 2026-12-04:** the same training results as the final run. In 12 of 720 groups, a float rounding error broke a C tie toward the larger C. It also used another random draw of the augmented views. Fixing the tie rule led to the final run.

## 6. Changes from the original proposal

| Topic | Proposal | Now |
|---|---|---|
| Task | 10-way, 60/20/20 image split | 4-way episodes on 4 classes. The other 6 classes train the sat-trained and fine-tuned baselines |
| Baselines | Frozen pretrained models; fine-tuning optional | Sat-trained, pretrained and fine-tuned. Sat-trained replaced random, untrained weights on 2026-12-03, so that each pair of baselines differs in one kind of training |
| Fourth model | DINOv2 ViT-S/14 | DINO ViT-S/16, so all models are ImageNet-1K-pretrained |
| Augmentation | Flip, rotation, translation, scaling, brightness/contrast, noise, blur, erasing, cutout | The same without translation; rotation in 90° steps; zoom-in only |
| Views | Original + 4 views | One view per method, plus a view sweep |
| Augmentation strength | Tuned on development data | Fixed before any run, after a visual check |
| Support nesting | 1-shot inside 5-shot inside 10-shot | Not nested; shot budgets are compared by means |
| Classifier C | Not specified | 0.001–1,000,000, chosen on development episodes. The first run used 0.01–1000 and picked 1000 in about half the groups. On development episodes, accuracy peaks near 1000 and falls well before the new ends |

## 7. Limitations

**Models and baselines**

- The models differ in size, from 11M to 86M parameters. ViT-B/16 trained on ImageNet-1K alone is a weak ViT.
- Every random choice uses one seed (42): the random start of each sat-trained model, one training run per learning rate, and one view per image and method. Confidence intervals cover the spread over episodes only, so small gaps within the sat-trained or fine-tuned baseline may not hold for another seed. Pretrained results depend only on the views. Another draw of the views changed the preferred method (T3) in 11 of 36 rows ([research_result.md](research_result.md) section 7).
- Sat-trained models learn from scratch on 10,200 small images for 10 epochs. That is a short schedule for training from scratch, especially for the Transformers. So this baseline is a lower reference, not the best a model can reach without ImageNet.
- Both trained baselines learn other classes than the evaluated ones. They measure learning from satellite images, not knowledge of the test classes.
- The learning rate is chosen by 6-class val accuracy. In the full run, 7–9 of the 10 fine-tuning rates reached 99.2–99.8%, so this choice says little about how well the embeddings transfer.

**Data**

- Images recur across episodes, and the split is by image, not by place. Confidence intervals describe this episode set, not new regions.
- Only four classes are evaluated, and three of them are vegetation.
- The 64 px tiles are upsampled to 224 px.

**Method**

- Blur changes smooth tiles very little. In a check of 40 development supports, 12 blurred views (mostly Pasture) looked almost the same as the original. That check used an earlier draw of the views. A stronger blur would erase class cues such as orchard texture.
- Many conditions are compared. Choices are made on development data, and every condition is reported, including negative results.

## 8. Open items

| # | Item | Why it matters |
|---|---|---|
| 1 | Team agreement to replace DINOv2 with DINO ViT-S/16 | It changes a model named in the proposal |
| 2 | Which figures and tables go in the main text | Page limit. The plan has 8 main items out of 16 |

## 9. Where things live

| What | Where |
|---|---|
| Experiments | [EuroSAT_Representation_Benchmark.ipynb](EuroSAT_Representation_Benchmark.ipynb) |
| Settings and defaults | Notebook Section 1; [src/eurosat/config.py](src/eurosat/config.py) |
| Split | [splits_manifest.json](splits_manifest.json), [SPLITS.md](SPLITS.md) |
| Figure and table plan | [figure_n_table_sug.md](figure_n_table_sug.md) |
| Results summary for the write-up | [research_result.md](research_result.md) |
| Trained weights | `cache/weights/sat_trained/`, `cache/weights/finetuned/` |
| Results, figures and tables | `outputs/<run>/` (`results.json` and `report/`). The full run: `outputs/a508ac11…/` |

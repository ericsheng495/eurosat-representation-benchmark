# Research Results

The results of the full run, summarized for the write-up. The plan and setup are in [research_info.md](research_info.md). The figure and table IDs refer to [figure_n_table_sug.md](figure_n_table_sug.md).

> **Status (2026-12-05):** the full run is done and checked. Every number here comes from that run (section 2), unless a line names an earlier run.

How this file maps to the report:

| Report subsection | Sections here | Figures and tables |
|---|---|---|
| Experimental Setup | 2, with [research_info.md](research_info.md) section 4 | T2, T4, F1 |
| Model Comparison | 3 | T1, F2, F3, F4, F5 |
| Effect of Pretraining and Fine-Tuning | 4 | F11, T5, with T1 |
| Effect of Support Augmentation | 5.1–5.4 | F6, F7, F8, T3, F9, F10 |
| Augmentation–Model Matching | 5.5 | The table in section 5.5, with F6 |
| Discussion | 7 | — |

Sections 1–6 state results only. Sections 3–5 each end with a one-line takeaway. Explanations, open questions and limitations are in section 7, for the Discussion.

## 1. Summary

- **Pretrained is the most accurate baseline** for every model and shot: 57.6–64.6% at 1 shot and 86.6–90.1% at 10 shots. Chance is 25%.
- **Fine-tuned is 11.4–22.2 pp below pretrained.** Sat-trained is another 3.4–17.0 pp lower.
- **With 2,999 labels, the gap to pretrained shrinks:** to at most 1.1 pp for fine-tuned and 8.7–12.6 pp for sat-trained. The trained embeddings use 3.2–5.1 effective dimensions, against 19.5–35.8 for pretrained (T5).
- **The best model depends on the baseline.** Sat-trained: ConvNeXt is best at every shot. Pretrained: DINO is best at 5 and 10 shots. Fine-tuned: the four models are within 6 pp. Within a baseline, the four models are 3.5–12.8 pp apart.
- **All augmentations together help every backbone** (track 2): +0.5 to +2.0 pp for pretrained, +1.5 to +10.7 pp for the trained baselines. The repeat controls stay near 0.
- **The preferred single method depends on the baseline** (T3). It is rotation for pretrained (10 of 12 rows), blur for fine-tuned (6 of 12) and brightness/contrast for sat-trained (7 of 12). At 1 shot, noise lowers pretrained accuracy for every model, and blur for three of the four.
- **At 1 shot, all augmentations close 3–8% of the 1-shot to 5-shot gap** for pretrained, and 8–30% for the trained baselines.

## 2. Experimental setup

The design is in [research_info.md](research_info.md) section 4. This section adds what the run produced.

### 2.1 The run

| | |
|---|---|
| Results | `outputs/a508ac1189c11fd5b9ed50232de1b7d7c70b2df84e3fbcba19c7420121e5e0b4/` |
| Code | Commit 73b0bf9 |
| Computer | RTX 5060 Ti (16 GB), PyTorch 2.15 with CUDA 13.2, scikit-learn 1.7.2 |
| Training | 8 trained backbones × 10 learning rates: 6.6 hours of training runs |
| Few-shot run | 12 backbones × 60 result groups = 720 groups, 600 test episodes each: about 1.5 hours. The 60 groups are 12 conditions at 3 shots plus 24 view-sweep groups at 1 shot |
| Labels used (T4) | Each classifier trains on 4, 20 or 40 support images (1, 5 or 10 shots). The settings are chosen with 2,610–2,902 development images per shot budget, 2,999 in all |
| Report | 16 of 16 figures and tables made |

### 2.2 Base-class training (T2)

| Model | Sat-trained rate | Val / test (%) | Fine-tuned rate | Val / test (%) |
|---|---:|---|---:|---|
| ResNet-18 | 1e-4 | 98.3 / 97.9 | 1e-4 | 99.7 / 99.9 |
| ConvNeXt-Tiny | 5e-4 | 94.0 / 93.9 | 1e-4 | 99.8 / 99.9 |
| ViT-B/16 | 1e-4 | 97.0 / 96.4 | 5e-6 | 99.8 / 100.0 |
| DINO ViT-S/16 | 5e-5 | 96.7 / 96.6 | 5e-6 | 99.8 / 99.9 |

- Both trained baselines learned the six base classes. No run diverged, and no chosen rate is at an end of the grid.
- Every sat-trained model had its best val accuracy in the last epoch.
- For fine-tuned, 7–9 of the 10 rates reached 99.2–99.8% val accuracy. For ViT-B/16, every rate from 1e-6 to 1e-4 is within 0.2 pp.
- Sat-trained DINO had a tie: 5e-5 and 2e-4 both reached 96.74%. The smaller rate was kept.
- Training repeats on this computer. An earlier training run (2026-12-04) gave the same best val accuracy, to four decimals, and the same best epoch in all 80 learning-rate runs.
- Cost (T2, measured on the pretrained backbones): 270 (ViT-B/16) to 1,232 (ResNet-18) images per second for embeddings, and 0.4–0.9 GB of peak GPU memory.

### 2.3 Checks

- Every trained backbone loaded the weights named in its training record. The checksums match.
- The three baselines are what the design says. Each trained backbone, loaded through the experiment's code and given its saved head back, reproduces its recorded 6-class test accuracy exactly. The sat-trained weights are far from the ImageNet weights, and the fine-tuned weights stay close to them.
- No classifier fit hit the iteration limit.
- C was chosen at an end of its range in 15 of 720 groups, all at 1 shot. Development accuracy had leveled off there: the end beat its neighbor by at most 0.8 pp.
- In the many-label check, only sat-trained ConvNeXt chose the largest C. Its accuracy rose by about 0.1 pp per decade at that end.
- The 72 repeat-control cells stay within −0.6 and +0.3 pp of no augmentation.

## 3. Model comparison (track 1)

### 3.1 Main results (T1)

Accuracy (%) without augmentation, mean of 600 test episodes. The 95% intervals are ±0.3 to ±0.9 pp.

| Baseline | Model | 1-shot | 5-shot | 10-shot |
|---|---|---:|---:|---:|
| Sat-trained | ResNet-18 | 32.9 | 45.8 | 53.4 |
| | ConvNeXt-Tiny | 42.5 | 58.7 | 63.6 |
| | ViT-B/16 | 34.4 | 50.1 | 58.7 |
| | DINO ViT-S/16 | 34.2 | 50.2 | 59.4 |
| Pretrained | ResNet-18 | 64.6 | 84.3 | 88.3 |
| | ConvNeXt-Tiny | 60.0 | 83.0 | 88.3 |
| | ViT-B/16 | 57.6 | 80.5 | 86.6 |
| | DINO ViT-S/16 | 64.4 | 86.0 | 90.1 |
| Fine-tuned | ResNet-18 | 44.3 | 62.8 | 70.2 |
| | ConvNeXt-Tiny | 45.9 | 66.7 | 75.5 |
| | ViT-B/16 | 42.2 | 66.3 | 75.2 |
| | DINO ViT-S/16 | 42.2 | 65.6 | 76.2 |

- Macro-F1 is at most 2.9 pp below accuracy.
- Pretrained gains more from 1 to 5 shots (+19.7 to +23.0 pp) than from 5 to 10 shots (+4.0 to +6.1 pp).
- So does every backbone: +12.9 to +24.1 pp from 1 to 5 shots, and +4.0 to +10.6 pp from 5 to 10 shots.

### 3.2 Model differences (F2, F3)

Most accurate model:

| Baseline | 1-shot | 5-shot | 10-shot |
|---|---|---|---|
| Sat-trained | ConvNeXt-Tiny 42.5 | ConvNeXt-Tiny 58.7 | ConvNeXt-Tiny 63.6 |
| Pretrained | ResNet-18 64.6 (DINO 64.4) | DINO ViT-S/16 86.0 | DINO ViT-S/16 90.1 |
| Fine-tuned | ConvNeXt-Tiny 45.9 | ConvNeXt-Tiny 66.7 | DINO ViT-S/16 76.2 |

Paired differences (F3) in pp, at 1 / 5 / 10 shots. Intervals are ±0.3 to ±0.8 pp.

| Comparison | Sat-trained | Pretrained | Fine-tuned |
|---|---|---|---|
| ConvNeXt − ResNet | +9.6 / +12.8 / +10.3 | −4.6 / −1.3 / 0.0† | +1.6 / +3.9 / +5.3 |
| DINO − ViT-B/16 | −0.2† / +0.1† / +0.7 | +6.8 / +5.5 / +3.5 | 0.0† / −0.8 / +1.0 |
| Transformers − CNNs | −3.4 / −2.1 / +0.5 | −1.3 / −0.5 / 0.0† | −2.8 / +1.2 / +2.9 |

† The interval includes 0.

- ConvNeXt beats ResNet after satellite training, but not when pretrained.
- Transformers beat CNNs only at 5–10 shots for fine-tuned and at 10 shots for sat-trained. At 1 shot, CNNs lead in every baseline.
- Self-supervised DINO beats supervised ViT-B/16 by 3.5–6.8 pp when pretrained. After satellite training, the two are within 1 pp (−0.8 to +1.0).
- ViT-B/16 is the weakest pretrained model at every shot. ResNet-18 is the weakest trained model, except fine-tuned at 1 shot.

### 3.3 Classes (F4, F5)

- Pretrained: HerbaceousVegetation is the easiest class (recall 76.6% at 1 shot, 92.4% at 10). River (50.5%) and PermanentCrop (55.6%) are the hardest at 1 shot.
- At 10 shots, the most common pretrained errors are PermanentCrop labeled HerbaceousVegetation (9.3% of PermanentCrop images) and River labeled Pasture (7.6%).
- Sat-trained finds HerbaceousVegetation the hardest (48.0% at 10 shots). It labels 25.9% of these images PermanentCrop.
- Fine-tuned recall is 72.2–78.6% at 10 shots, with PermanentCrop the highest.

**Takeaway:** no model is best in every baseline: ConvNeXt-Tiny leads when sat-trained, and DINO ViT-S/16 leads when pretrained at 5 and 10 shots.

## 4. Effect of pretraining and fine-tuning

### 4.1 Baseline effects (F11)

Mean paired difference over the four models, in pp. All 36 model-and-shot differences have intervals that exclude 0.

| Comparison | What it measures | 1-shot | 5-shot | 10-shot | Range of the 12 cells |
|---|---|---:|---:|---:|---|
| Fine-tuned − sat-trained | ImageNet pretraining | +7.6 | +14.2 | +15.5 | +3.4 to +17.0 |
| Fine-tuned − pretrained | Satellite training | −18.0 | −18.1 | −14.0 | −22.2 to −11.4 |
| Pretrained − sat-trained | ImageNet alone vs satellite training alone | +25.6 | +32.2 | +29.5 | +17.5 to +38.5 |

Both trained baselines use the same recipe, but each model and baseline has its own learning rate (section 2.2).

- ImageNet pretraining adds the most at 5 and 10 shots. It adds the least to ConvNeXt at 1 shot (+3.4 pp).
- Fine-tuned is below pretrained for every model and shot. It is not better than pretrained in 91–100% of the test episodes.
- Pretrained is above sat-trained for every model and shot.

### 4.2 Many-label check (T5)

| Baseline | 10-shot (%) | All 2,999 development labels (%) | Effective dimensions | Variance in top 5 directions (%) |
|---|---|---|---|---|
| Sat-trained | 53.4–63.6 | 84.1–88.3 | 3.2–5.1 | 91–97 |
| Pretrained | 86.6–90.1 | 95.4–97.0 | 19.5–35.8 | 30–39 |
| Fine-tuned | 70.2–76.2 | 94.4–96.5 | 4.5–4.7 | 85–93 |

- Fine-tuned is 11.4–22.2 pp below pretrained with 1–10 labels, and at most 1.1 pp below with 2,999 labels.
- Sat-trained is 8.7–12.6 pp below pretrained with 2,999 labels.
- Both trained baselines put 85–97% of the variance in the top five directions. Pretrained puts 30–39% there.

**Takeaway:** ImageNet pretraining raises few-shot accuracy, and training on the six base classes lowers it, for every model and shot.

## 5. Effect of support augmentation (tracks 2 and 3)

F1 shows one view from each method on development support images.

### 5.1 All augmentations (track 2; F6, F7, F8)

Mean paired gain over no augmentation, over the four models, in pp:

| Baseline | 1-shot | 5-shot | 10-shot | Range of the 12 cells | Repeat ×9 control |
|---|---:|---:|---:|---|---|
| Sat-trained | +3.1 | +7.3 | +7.0 | +1.7 to +10.7 | −0.1 to +0.1 |
| Pretrained | +1.1 | +1.4 | +0.9 | +0.5 to +2.0 | −0.1 to +0.1 |
| Fine-tuned | +4.4 | +7.3 | +6.8 | +1.5 to +8.9 | −0.1 to +0.3 |

- All 36 cells gain, with intervals that exclude 0. The repeat control stays near 0.
- All augmentations together have a larger mean gain than the best single method in 34 of 36 cells. This holds even when that method is picked on test. The exceptions are pretrained ViT-B/16 at 1 shot and pretrained ResNet-18 at 10 shots.
- On average over the models, the gain is not largest at 1 shot (F7). For the trained baselines it grows from 1 to 5 shots, then stays. For pretrained it stays near 1 pp.
- For pretrained, 38–55% of the test episodes show no gain.
- Label-gap closure (F8), at 1 shot: 3–8% of the 1-shot to 5-shot gap for pretrained, 11–29% for sat-trained and 8–30% for fine-tuned. The largest are fine-tuned ViT-B/16 (30%) and sat-trained ResNet-18 (29%). These compare means over different episodes.

### 5.2 Each augmentation (track 3; F6, T3)

Mean gain over the four models and three shots, in pp. In brackets: how many of the 12 cells have an interval above 0 / below 0.

| Method | Sat-trained | Pretrained | Fine-tuned |
|---|---|---|---|
| flip | +1.2 (11 / 0) | +0.4 (11 / 0) | +1.3 (11 / 0) |
| rotation | +1.3 (11 / 0) | +0.9 (12 / 0) | +1.5 (11 / 0) |
| scale up | +1.7 (12 / 0) | +0.2 (6 / 0) | +2.3 (12 / 0) |
| brightness/contrast | +1.8 (9 / 0) | 0.0 (0 / 0) | +1.4 (10 / 0) |
| noise | +0.9 (7 / 1) | −0.2 (1 / 4) | −0.1 (7 / 4) |
| blur | +1.7 (10 / 0) | −0.2 (1 / 5) | +3.2 (11 / 0) |
| erasing | +0.9 (8 / 2) | −0.1 (0 / 2) | +0.7 (8 / 0) |
| cutout | +0.8 (8 / 1) | 0.0 (2 / 2) | +0.9 (9 / 0) |
| repeat ×2 (control) | 0.0 (2 / 3) | 0.0 (0 / 2) | 0.0 (4 / 1) |

- Over all 288 method cells, 188 gain and 21 lose with intervals that exclude 0.
- Pretrained: mainly the geometric methods help. Rotation gains in all 12 cells, flip in 11 and scale up in 6. Every other method gains in at most 2. Noise and blur lose up to 1.2 pp at 1 shot.
- Fine-tuned: blur helps most, mainly the Transformers (+3.1 to +5.8 pp for ViT-B/16 and DINO). Scale up gains in all 12 cells. Noise costs ResNet-18 3.9 pp at 1 shot.
- Sat-trained: almost every method helps a little. Brightness/contrast has the largest mean gain (+1.8 pp, up to +5.5 pp), then blur and scale up (+1.7 pp). Scale up gains in all 12 cells. ConvNeXt gains at most 0.9 pp from any method.

Preferred method (T3), chosen on development episodes:

| Baseline | Methods chosen (of 12 rows) |
|---|---|
| Sat-trained | brightness/contrast 7, noise 2, rotation 2, blur 1 |
| Pretrained | rotation 10, flip 2 |
| Fine-tuned | blur 6, flip 2, scale up 2, rotation 1, brightness/contrast 1 |

- "None" was never chosen. The test gain excludes 0 in 35 of 36 rows. The exception is sat-trained ConvNeXt at 1 shot (noise, +0.4 pp, interval −0.02 to +0.74).
- The test gain is 0.1 pp lower than the development gain on average (SD 0.7 pp).
- The preferred method gives no gain in 26–67% of test episodes. For pretrained, it is 45–67%.

### 5.3 Number of views (F9)

At 1 shot, mean over the four models:

- Brightness/contrast keeps gaining with more views on the trained baselines. It rises from +0.4 pp with 1 view to +3.3 (sat-trained) and +2.9 (fine-tuned) with 8 views. On pretrained it stays at 0.
- Rotation grows from +1.2 to +1.9 pp on pretrained with 1 to 3 views.
- Noise loses more with more views on pretrained and fine-tuned (−2.3 pp with 8 views). Blur also loses more on pretrained (−0.4 to −1.3 pp), and gains less on fine-tuned (+3.2 to +2.1 pp).
- Scale up, erasing and cutout change by less than 1 pp from 1 to 8 views.
- The repeat controls with 2 to 9 rows stay within −0.12 and +0.05 pp.

### 5.4 Class trade-offs (F10)

At 1 shot, recall change in pp, mean over the four models. Single cells are noisy.

- Noise lowers HerbaceousVegetation recall (−6.0 pretrained, −5.7 fine-tuned) and raises PermanentCrop recall (+4.4, +4.7).
- Blur on fine-tuned raises HerbaceousVegetation and PermanentCrop (+7.9 each) but lowers Pasture (−2.0).
- Erasing on sat-trained lowers River (−5.7) and raises Pasture (+3.3).
- All augmentations on sat-trained lower River (−3.0), while the other classes gain 3.8–7.2 pp.

### 5.5 Augmentation–model matching

Mean gain over 1, 5 and 10 shots, in pp, for each backbone and method. Bold marks the largest gain in each row. Per-shot values and intervals are in F6. This table is made from results.json by a script; it is not one of the 16 report items.

| Baseline | Model | flip | rotation | scale up | b/c | noise | blur | erasing | cutout |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sat-trained | ResNet-18 | +1.4 | +1.7 | +2.4 | +2.9 | −0.1 | **+3.7** | +1.2 | +0.9 |
| Sat-trained | ConvNeXt-T | +0.7 | **+0.8** | +0.6 | +0.4 | +0.4 | +0.2 | −0.6 | −0.1 |
| Sat-trained | ViT-B/16 | +1.5 | +1.3 | **+2.0** | +1.7 | +1.3 | +1.4 | +1.4 | +1.3 |
| Sat-trained | DINO ViT-S/16 | +1.3 | +1.3 | +1.8 | **+2.2** | +2.0 | +1.5 | +1.4 | +1.2 |
| Pretrained | ResNet-18 | +0.4 | **+0.9** | +0.1 | 0.0 | −0.4 | −0.4 | −0.2 | −0.3 |
| Pretrained | ConvNeXt-T | +0.5 | **+1.1** | +0.5 | 0.0 | 0.0 | +0.3 | +0.1 | +0.1 |
| Pretrained | ViT-B/16 | +0.4 | **+1.2** | +0.5 | −0.1 | −0.4 | −0.4 | 0.0 | +0.1 |
| Pretrained | DINO ViT-S/16 | +0.2 | **+0.4** | −0.1 | 0.0 | −0.1 | −0.2 | −0.1 | 0.0 |
| Fine-tuned | ResNet-18 | +1.4 | +1.5 | +1.7 | +1.1 | −2.4 | **+2.2** | +1.1 | +0.8 |
| Fine-tuned | ConvNeXt-T | +1.5 | **+1.8** | +1.7 | +1.6 | +0.6 | +1.5 | +0.3 | +0.3 |
| Fine-tuned | ViT-B/16 | +1.0 | +1.4 | +2.8 | +1.9 | +1.0 | **+4.4** | +0.5 | +0.5 |
| Fine-tuned | DINO ViT-S/16 | +1.4 | +1.4 | +3.1 | +1.1 | +0.5 | **+4.7** | +1.0 | +2.1 |

- The largest pairs are fine-tuned ViT-B/16 and DINO with blur (+4.4 and +4.7 pp). The interval is above 0 at all three shots.
- ConvNeXt-Tiny gains most from rotation in all three baselines. Sat-trained ConvNeXt gains at most +0.8 pp from any method.
- ResNet-18 gains most from blur when sat-trained (+3.7 pp) and fine-tuned (+2.2 pp). Noise costs fine-tuned ResNet-18 2.4 pp, with the interval below 0 at all three shots.
- The same method can act in opposite directions: noise gives sat-trained DINO +2.0 pp and fine-tuned ResNet-18 −2.4 pp.
- With pretrained weights, rotation is the best method for all four models (+0.4 to +1.2 pp).

**Takeaway:** support augmentation helps every backbone, the trained baselines most on average. The preferred single method depends on the baseline.

## 6. Answers to the research questions

The questions are in [research_info.md](research_info.md) section 3. The answers state results only.

| Topic | Question | Answer | Evidence |
|---|---|---|---|
| Models | Which model is best? Does the ranking change with shots? | It depends on the baseline: ConvNeXt when sat-trained, DINO when pretrained (ResNet-18 at 1 shot), ConvNeXt then DINO when fine-tuned. Within a baseline, the best model changes at most once with shots | T1, F2 |
| | ConvNeXt vs ResNet | ConvNeXt is better after satellite training (+1.6 to +12.8 pp), not when pretrained (−4.6 to 0.0) | F3 |
| | Transformers vs CNNs | Transformers are better only at 5–10 shots for fine-tuned (+1.2, +2.9) and at 10 shots for sat-trained (+0.5). CNNs lead at 1 shot | F3 |
| | DINO vs ViT-B/16 | DINO is better when pretrained (+3.5 to +6.8 pp). Within 1 pp after satellite training | F3 |
| | Class errors | PermanentCrop vs HerbaceousVegetation and River vs Pasture | F4, F5 |
| Baselines | What does ImageNet pretraining add? | +3.4 to +17.0 pp (fine-tuned − sat-trained) | F11 |
| | What does satellite training add? | It costs 11.4–22.2 pp (fine-tuned − pretrained) | F11 |
| | Which is better alone? | ImageNet, by 17.5–38.5 pp | F11 |
| | What does T5 show? | With 2,999 labels, fine-tuned is within 1.1 pp of pretrained, and sat-trained 8.7–12.6 pp below. Trained embeddings use 3.2–5.1 effective dimensions | T5 |
| All augmentations | Do they help, and for which backbones? | Yes, for all 12. On average most for the trained baselines, least for pretrained | F6, F7 |
| | How much of the label gap do they close? | 3–8% of the 1-shot to 5-shot gap for pretrained, 8–30% for the trained baselines | F8 |
| Each augmentation | Which methods help or hurt? | Flip and rotation gain in 11–12 of 12 cells in every baseline. Blur and scale up help fine-tuned most. Noise and blur lower pretrained accuracy, mainly at 1 shot | F6, T3 |
| | Best model–method pairs | Fine-tuned ViT-B/16 or DINO with blur (+5.8, +5.4 pp at 1 shot). Sat-trained ResNet-18 with brightness/contrast (+5.5 pp at 10 shots) | F6, T3 |
| | Trade-offs between classes? | Yes, for noise, blur and erasing. Single cells are noisy | F10 |
| | Do more views help? | Clearly only brightness/contrast on the trained baselines (+2.5 to +2.8 pp from 1 to 8 views) and rotation on pretrained. Noise and blur lose more | F9 |

## 7. Notes for the Discussion

Not for the Results section. These are readings of the results, open questions and limitations, each with its evidence.

**Readings the results support**

- Fine-tuned embeddings keep most of the class information, but it is hard to use with few labels. The gap to pretrained falls from 11.4–22.2 pp (1–10 labels) to at most 1.1 pp (2,999 labels) (T5).
- Sat-trained embeddings hold less class information than pretrained ones. They stay 8.7–12.6 pp below with 2,999 labels (T5).
- Training on six classes concentrates the embedding variance in a few directions (T5). The few directions go with low few-shot accuracy, but T5 does not show that they cause it.

**Open questions**

- The trained baselines gain more from augmentation than pretrained (section 5.1). Whether augmentation works against the concentrated embeddings was not tested.
- Pretrained gains mainly from geometric methods, and loses from noise and blur at 1 shot (section 5.2). The run does not show why.

**Limitations seen in the results** (these add to [research_info.md](research_info.md) section 7)

- **The draw of views matters for single methods.** An earlier full run (2026-12-04) gave the same training results and the same T1 and T5 numbers. Its main difference was another random draw of the augmented views. Its T3 chose a different method in 11 of 36 rows. The main T3 patterns held in both runs: rotation for pretrained, blur for fine-tuned ViT-B/16 and DINO at 1 and 5 shots, and brightness/contrast most often for sat-trained. So report the patterns across models and shots; single winners can change.
- **Sat-trained is undertrained.** All four models were still improving in the last epoch (section 2.2).
- **The fine-tuned learning rate says little.** Most rates reach the same 6-class val accuracy (section 2.2).
- **Many cells are compared.** Small gains (below 0.5 pp) and single class cells can be chance, even with intervals that exclude 0.

## 8. Where things live

| What | Where |
|---|---|
| Results | `outputs/a508ac11…/results.json` |
| Figures and tables | `outputs/a508ac11…/report/` |
| Run log | `outputs/a508ac11…/EuroSAT_Representation_Benchmark_executed.ipynb`. Its training cell shows only the last training session |
| Training records (every learning rate and epoch) | `cache/weights/sat_trained/`, `cache/weights/finetuned/` (`*.json`) |

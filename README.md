# EuroSAT Classification: MLP Head vs KAN Head

This repository compares two classifier heads for EuroSAT remote-sensing image classification:

- **MLP head**
- **KAN head**

Both models were trained on the same EuroSAT split and evaluated under the same organized 20-epoch setup. The comparison focuses on training behavior, final test performance, inference efficiency, and qualitative example cases where one model succeeds while the other fails.

---

## Dataset

The dataset is **not included in this repository** because it is large (~3.4 GB after extraction).

This project uses the **EuroSAT** dataset, which contains **27,000 labeled Sentinel-2 image patches** across **10 land-use / land-cover classes**.

Download the dataset archive from:

`https://madm.dfki.de/files/sentinel/EuroSAT.zip`

After downloading, extract it so that the folder structure becomes:

```text
data/
└── EuroSAT/
    └── 2750/
        ├── AnnualCrop/
        ├── Forest/
        ├── HerbaceousVegetation/
        ├── Highway/
        ├── Industrial/
        ├── Pasture/
        ├── PermanentCrop/
        ├── Residential/
        ├── River/
        └── SeaLake/
```

The training and evaluation scripts expect the dataset root at:

`data/EuroSAT/`

So the repository contains:

- source code
- trained model outputs
- evaluation results
- comparison plots
- qualitative example cases

but not the raw dataset itself.

---

## Setup and environments

Two separate Python environments were used in this project:

- `.venv` for the baseline MLP workflow, installed from `requirements.txt`
- `.venv_kan` for the KAN workflow, installed from `requirements-kan.txt`

This separation was kept because the KAN workflow and supporting scripts were maintained independently from the baseline workflow during experimentation.

Typical setup was:

MLP environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
```

KAN environment

```powershell
python -m venv .venv_kan
.\.venv_kan\Scripts\Activate.ps1
pip install -r requirements-kan.txt
python train_kan.py
```

If you prefer, both workflows can later be merged into a single environment, but for this project they were intentionally kept separate for convenience and reproducibility.

---

## Final evaluation summary

| Metric | MLP | KAN |
|---|---:|---:|
| Accuracy | 0.798889 | **0.807593** |
| Balanced Accuracy | 0.788700 | **0.800683** |
| F1 Macro | 0.791419 | **0.799147** |
| F1 Weighted | 0.797416 | **0.805627** |
| Precision Macro | 0.804450 | **0.808069** |
| Recall Macro | 0.788700 | **0.800683** |
| MCC | 0.777364 | **0.786898** |
| ROC AUC OvR Macro | 0.979461 | **0.979620** |
| Cross-Entropy Loss | 0.566836 | **0.561930** |
| Top-3 Accuracy | **0.968704** | 0.965370 |
| Total Parameters | **3692906** | 3713672 |
| Trainable Parameters | **3692906** | 3709536 |
| Checkpoint Size (MB) | **14.091720** | 14.174288 |
| Mean Batch Latency (ms) | 122.456500 | **97.568900** |
| Mean Image Latency (ms) | 0.505282 | **0.402590** |
| Throughput (img/s) | 1979.094137 | **2483.915891** |

Across the final evaluation metrics, the KAN head comes out ahead overall. It achieves better top-1 accuracy, balanced accuracy, macro F1, MCC, and slightly lower cross-entropy loss, while also being noticeably faster during CPU inference. The MLP head still remains competitive: it has slightly better top-3 accuracy, slightly fewer parameters, and a slightly smaller checkpoint. Taken together, the results suggest that under this 20-epoch setup, KAN is the stronger overall model, while MLP remains a compact and credible baseline.

---

## MLP training curves

<p>
  <img src="mlp_model/training_artifacts/training_curves/accuracy_curve.png" width="32%"/>
  <img src="mlp_model/training_artifacts/training_curves/loss_curve.png" width="32%"/>
  <img src="mlp_model/training_artifacts/training_curves/lr_curve.png" width="32%"/>
</p>

The MLP model improves steadily throughout training. Its curves show smooth optimization, a consistent drop in loss, and a stable rise in accuracy without obvious instability. It catches up particularly well in the middle of training, which is one reason it stays competitive despite finishing slightly behind KAN on the final 20-epoch evaluation.

---

## KAN training curves

<p>
  <img src="kan_model/training_artifacts/training_curves/accuracy_curve.png" width="32%"/>
  <img src="kan_model/training_artifacts/training_curves/loss_curve.png" width="32%"/>
  <img src="kan_model/training_artifacts/training_curves/lr_curve.png" width="32%"/>
</p>

The KAN model also converges stably, but its trajectory differs from the MLP baseline. It gains ground more quickly in the earlier part of training and finishes the 20-epoch run with the stronger overall endpoint. This is important because it suggests that KAN is not only competitive in the final metrics, but also effective under a limited training budget.

---

## Training comparison plots

<p>
  <img src="comparison/training_comparison/learning_rate_comparison.png" width="32%"/>
  <img src="comparison/training_comparison/test_accuracy_comparison.png" width="32%"/>
  <img src="comparison/training_comparison/test_loss_comparison.png" width="32%"/>
  <img src="comparison/training_comparison/train_accuracy_comparison.png" width="32%"/>
  <img src="comparison/training_comparison/train_loss_comparison.png" width="32%"/>
</p>

The comparison plots make the difference in training behavior clearer. KAN is ahead in the earlier portion of training, MLP closes the gap well in the middle, and KAN regains a slight lead by epoch 20. So the difference between the two heads is not just a final-number effect; they also use the available epoch budget differently. In other words, this is a difference in convergence behavior as well as in endpoint performance.

---

## Evaluation comparison plots

<p>
  <img src="comparison/evaluation_comparison/evaluation_metric_comparison.png" width="32%"/>
</p>

The metric comparison plot summarizes the tradeoff clearly. KAN leads on most of the main classification metrics and also on inference speed, while MLP holds a small advantage in top-3 accuracy and compactness. This makes the comparison more balanced than a simple win/loss statement: KAN is better overall here, but MLP still preserves some useful strengths.

---

## Example cases: KAN correct, MLP wrong

These are samples where the **KAN model predicted correctly** and the **MLP model predicted incorrectly**.

<p>
  <img src="comparison/example_cases/kan_correct_mlp_wrong/sample_00098.png" width="32%"/>
  <img src="comparison/example_cases/kan_correct_mlp_wrong/sample_00243.png" width="32%"/>
  <img src="comparison/example_cases/kan_correct_mlp_wrong/sample_00311.png" width="32%"/>
  <img src="comparison/example_cases/kan_correct_mlp_wrong/sample_00333.png" width="32%"/>
  <img src="comparison/example_cases/kan_correct_mlp_wrong/sample_00385.png" width="32%"/>
</p>

These examples show some of the situations where KAN seems to have a real qualitative advantage. In `sample_00098.png`, the scene is dominated by a broad, curving water structure, and KAN correctly recognizes it as **River**, while MLP confuses it with **AnnualCrop**. In `sample_00333.png`, the image is visually dominated by a uniform water region, and KAN correctly predicts **SeaLake**, again avoiding a land-cover confusion that affects the MLP model. The cases `sample_00243.png` and `sample_00311.png` are especially interesting because both belong to **PermanentCrop**, where the repeated row-like agricultural pattern appears to be captured better by KAN than by MLP, which instead leans toward **HerbaceousVegetation**. In `sample_00385.png`, MLP mistakes a structured crop scene for **Highway**, while KAN preserves the correct **PermanentCrop** label. Taken together, these examples suggest that KAN is especially useful when the decision depends on large-scale scene organization, smooth water-body structure, or repeated agricultural geometry.

---

## Example cases: MLP correct, KAN wrong

These are samples where the **MLP model predicted correctly** and the **KAN model predicted incorrectly**.

<p>
  <img src="comparison/example_cases/mlp_correct_kan_wrong/sample_00145.png" width="32%"/>
  <img src="comparison/example_cases/mlp_correct_kan_wrong/sample_00214.png" width="32%"/>
  <img src="comparison/example_cases/mlp_correct_kan_wrong/sample_00312.png" width="32%"/>
  <img src="comparison/example_cases/mlp_correct_kan_wrong/sample_00972.png" width="32%"/>
  <img src="comparison/example_cases/mlp_correct_kan_wrong/sample_01661.png" width="32%"/>
</p>

The MLP-better examples show the complementary side of the comparison. In `sample_00145.png`, the true class is **River**, but KAN predicts **Highway**, suggesting that a thin elongated boundary may have pulled it toward a road-like interpretation, while MLP stays correct. In `sample_00312.png`, MLP correctly identifies **Highway**, whereas KAN predicts **Pasture**, indicating that the baseline can sometimes isolate man-made linear transport features more reliably when they are embedded in surrounding vegetation. In `sample_00972.png`, the true class is **Industrial**, and MLP again gets it right while KAN predicts **Highway**, suggesting that KAN may sometimes over-focus on elongated bright structures instead of the broader built-up layout. In `sample_01661.png`, MLP correctly predicts **Forest**, while KAN drifts toward **Pasture**, showing that dense vegetation texture remains an area where the baseline is still strong. These examples suggest that MLP retains an advantage in some scenes involving thin linear man-made structure, industrial layout, or dense forest texture.

---

## Overall interpretation

The comparison is more interesting than a simple statement that one head is always better than the other. KAN is better overall at the final 20-epoch endpoint and appears especially strong on scenes dominated by broad shape, water-body geometry, or repeated agricultural structure. MLP, on the other hand, remains highly competitive and still handles certain road-like, industrial, and dense-texture vegetation scenes more reliably.

This makes the conclusion more informative:

> **KAN is the stronger overall choice under the final organized 20-epoch setup, while MLP remains a meaningful and competitive baseline with distinct strengths of its own.**

---

## Reproducing the experiments

Train MLP

```bash
python train.py
```

Train KAN

```bash
python train_kan.py
```

Evaluate MLP

```bash
python evaluate_saved_model.py --model_path ".\mlp_model\best_model\model_best.pth" --data_dir data/EuroSAT/ --device cpu --split test --seed 42 --batch_size 256 --save_dir .\mlp_model\evaluation
```

Evaluate KAN

```bash
python evaluate_saved_model.py --model_path ".\kan_model\best_model\model_best.pth" --data_dir data/EuroSAT/ --device cpu --split test --seed 42 --batch_size 256 --save_dir .\kan_model\evaluation
```

Generate comparison plots and example cases

```bash
python compare_mlp_kan.py
```

---

## Origin of the codebase

This project is based on the public repository:

`canturan10/image.classification.on.EuroSAT`

The original repository provided the baseline EuroSAT PyTorch implementation. This project builds on that codebase and extends it by:

- reorganizing experiment outputs,
- adding structured training/evaluation folders,
- introducing a KAN head alongside the original MLP head,
- adding fair model-vs-model comparison code,
- generating comparison plots and qualitative example cases.

So the MLP pipeline originates from the original implementation, while the KAN pipeline and comparison workflow were added as part of this modified project.

---

## License and attribution

The original repository is licensed under the MIT License, and the original LICENSE file is preserved in this repository.

If you use or further modify this repository, please keep the original attribution and license notice.

---

## Folder layout

```text
mlp_model/
kan_model/
comparison/
```
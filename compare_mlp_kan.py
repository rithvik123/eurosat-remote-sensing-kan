import os
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataset import EurosatDataset


# =============================================================================
# FAST-EDIT SECTION
# =============================================================================
MLP_ROOT = Path("./mlp_model")
KAN_ROOT = Path("./kan_model")
COMPARISON_ROOT = Path("./comparison")

SEED = 42
DATA_DIR = "data/EuroSAT/"
SPLIT = "test"

TOP_EXAMPLES_PER_GROUP = 30
COPY_IMAGES = True
# =============================================================================


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def find_first_file(root: Path, filename: str) -> Path:
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not find '{filename}' under {root}")
    return matches[0]


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_training_history(model_root: Path) -> pd.DataFrame:
    history_path = model_root / "training_artifacts" / "epoch_history.csv"
    if not history_path.exists():
        raise FileNotFoundError(f"Missing training history: {history_path}")
    return pd.read_csv(history_path)


def load_training_summary(model_root: Path) -> dict:
    summary_path = model_root / "training_artifacts" / "training_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing training summary: {summary_path}")
    return load_json(summary_path)


def load_eval_artifacts(model_root: Path):
    eval_root = model_root / "evaluation"
    metrics_path = find_first_file(eval_root, "metrics.json")
    report_path = find_first_file(eval_root, "classification_report.json")
    preds_path = find_first_file(eval_root, "predictions.csv")
    cm_path = find_first_file(eval_root, "confusion_matrix.csv")

    metrics = load_json(metrics_path)
    report = load_json(report_path)
    preds = pd.read_csv(preds_path)
    cm = pd.read_csv(cm_path)

    return {
        "metrics": metrics,
        "report": report,
        "predictions": preds,
        "confusion_matrix": cm,
        "metrics_path": metrics_path,
        "predictions_path": preds_path,
    }


def compare_training_histories(
    mlp_hist: pd.DataFrame,
    kan_hist: pd.DataFrame,
    output_dir: Path,
):
    ensure_dir(output_dir)

    merged = pd.merge(
        mlp_hist,
        kan_hist,
        on="epoch",
        suffixes=("_mlp", "_kan"),
        how="outer",
    ).sort_values("epoch")
    merged.to_csv(output_dir / "epoch_history_comparison.csv", index=False)

    # Train loss
    plt.figure(figsize=(9, 5))
    plt.plot(merged["epoch"], merged["train_loss_mlp"], label="MLP Train Loss")
    plt.plot(merged["epoch"], merged["train_loss_kan"], label="KAN Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train Loss Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "train_loss_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Test loss
    plt.figure(figsize=(9, 5))
    plt.plot(merged["epoch"], merged["test_loss_mlp"], label="MLP Test Loss")
    plt.plot(merged["epoch"], merged["test_loss_kan"], label="KAN Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Test Loss Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "test_loss_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Train acc
    plt.figure(figsize=(9, 5))
    plt.plot(merged["epoch"], merged["train_acc_mlp"], label="MLP Train Accuracy")
    plt.plot(merged["epoch"], merged["train_acc_kan"], label="KAN Train Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Train Accuracy Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "train_accuracy_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Test acc
    plt.figure(figsize=(9, 5))
    plt.plot(merged["epoch"], merged["test_acc_mlp"], label="MLP Test Accuracy")
    plt.plot(merged["epoch"], merged["test_acc_kan"], label="KAN Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Test Accuracy Comparison")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "test_accuracy_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # LR
    if "lr_mlp" in merged.columns and "lr_kan" in merged.columns:
        plt.figure(figsize=(9, 5))
        plt.plot(merged["epoch"], merged["lr_mlp"], label="MLP LR")
        plt.plot(merged["epoch"], merged["lr_kan"], label="KAN LR")
        plt.xlabel("Epoch")
        plt.ylabel("Learning Rate")
        plt.title("Learning Rate Comparison")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "learning_rate_comparison.png", dpi=300, bbox_inches="tight")
        plt.close()

    # Key-epoch summary
    key_epochs = [5, 10, 15, 20]
    rows = []
    for ep in key_epochs:
        row = merged[merged["epoch"] == ep]
        if len(row) == 0:
            continue
        row = row.iloc[0]
        rows.append({
            "epoch": int(ep),
            "mlp_test_acc": float(row["test_acc_mlp"]),
            "kan_test_acc": float(row["test_acc_kan"]),
            "kan_minus_mlp": float(row["test_acc_kan"] - row["test_acc_mlp"]),
        })
    pd.DataFrame(rows).to_csv(output_dir / "key_epoch_accuracy_comparison.csv", index=False)


def compare_evaluation_metrics(
    mlp_metrics: dict,
    kan_metrics: dict,
    output_dir: Path,
):
    ensure_dir(output_dir)

    selected_metrics = [
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
        "f1_weighted",
        "precision_macro",
        "recall_macro",
        "mcc",
        "roc_auc_ovr_macro",
        "cross_entropy_loss",
        "top_3_accuracy",
        "total_parameters",
        "trainable_parameters",
        "checkpoint_size_mb",
        "mean_batch_latency_ms",
        "mean_image_latency_ms",
        "throughput_images_per_sec",
    ]

    rows = []
    for metric in selected_metrics:
        mlp_val = mlp_metrics.get(metric)
        kan_val = kan_metrics.get(metric)

        if metric in ["cross_entropy_loss", "mean_batch_latency_ms", "mean_image_latency_ms", "checkpoint_size_mb"]:
            better = "MLP" if mlp_val < kan_val else "KAN" if kan_val < mlp_val else "Tie"
            delta = (kan_val - mlp_val) if (mlp_val is not None and kan_val is not None) else None
        else:
            better = "MLP" if mlp_val > kan_val else "KAN" if kan_val > mlp_val else "Tie"
            delta = (kan_val - mlp_val) if (mlp_val is not None and kan_val is not None) else None

        rows.append({
            "metric": metric,
            "mlp": mlp_val,
            "kan": kan_val,
            "kan_minus_mlp": delta,
            "better": better,
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "evaluation_metric_comparison.csv", index=False)
    save_json(output_dir / "evaluation_metric_comparison.json", rows)

    # bar chart for core metrics
    plot_metrics = [
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
        "mcc",
        "roc_auc_ovr_macro",
        "top_3_accuracy",
    ]
    plot_df = df[df["metric"].isin(plot_metrics)].copy()

    x = np.arange(len(plot_df))
    width = 0.35

    plt.figure(figsize=(11, 5))
    plt.bar(x - width / 2, plot_df["mlp"], width, label="MLP")
    plt.bar(x + width / 2, plot_df["kan"], width, label="KAN")
    plt.xticks(x, plot_df["metric"], rotation=20, ha="right")
    plt.ylabel("Value")
    plt.title("Evaluation Metric Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "evaluation_metric_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()


def get_confidence_for_true_label(pred_df: pd.DataFrame, class_names, row_idx: int) -> float:
    y_true = int(pred_df.iloc[row_idx]["y_true"])
    col = f"prob_{class_names[y_true]}"
    return float(pred_df.iloc[row_idx][col])


def get_predicted_confidence(pred_df: pd.DataFrame, class_names, row_idx: int) -> float:
    y_pred = int(pred_df.iloc[row_idx]["y_pred"])
    col = f"prob_{class_names[y_pred]}"
    return float(pred_df.iloc[row_idx][col])


def save_example_image(img_chw: np.ndarray, out_path: Path, title: str):
    img = np.transpose(img_chw, (1, 2, 0))
    img = np.clip(img, 0.0, 1.0)

    plt.figure(figsize=(4, 4))
    plt.imshow(img)
    plt.title(title, fontsize=9)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def create_example_cases(
    mlp_preds: pd.DataFrame,
    kan_preds: pd.DataFrame,
    dataset: EurosatDataset,
    output_dir: Path,
    top_n: int = 30,
    copy_images: bool = True,
):
    ensure_dir(output_dir)

    kan_better_dir = output_dir / "kan_correct_mlp_wrong"
    mlp_better_dir = output_dir / "mlp_correct_kan_wrong"
    ensure_dir(kan_better_dir)
    ensure_dir(mlp_better_dir)

    class_names = dataset.label_encoding

    if len(mlp_preds) != len(dataset) or len(kan_preds) != len(dataset):
        raise ValueError("Prediction file length does not match dataset length.")

    records_kan_better = []
    records_mlp_better = []

    for i in range(len(dataset)):
        y_true_m = int(mlp_preds.iloc[i]["y_true"])
        y_pred_m = int(mlp_preds.iloc[i]["y_pred"])

        y_true_k = int(kan_preds.iloc[i]["y_true"])
        y_pred_k = int(kan_preds.iloc[i]["y_pred"])

        if y_true_m != y_true_k:
            raise ValueError(f"Mismatch in y_true at index {i}")

        y_true = y_true_m

        mlp_correct = (y_pred_m == y_true)
        kan_correct = (y_pred_k == y_true)

        mlp_true_conf = get_confidence_for_true_label(mlp_preds, class_names, i)
        kan_true_conf = get_confidence_for_true_label(kan_preds, class_names, i)

        record = {
            "index": i,
            "true_label_idx": y_true,
            "true_label_name": class_names[y_true],
            "mlp_pred_idx": y_pred_m,
            "mlp_pred_name": class_names[y_pred_m],
            "kan_pred_idx": y_pred_k,
            "kan_pred_name": class_names[y_pred_k],
            "mlp_true_conf": mlp_true_conf,
            "kan_true_conf": kan_true_conf,
            "true_conf_gap_kan_minus_mlp": kan_true_conf - mlp_true_conf,
        }

        if kan_correct and not mlp_correct:
            records_kan_better.append(record)
        elif mlp_correct and not kan_correct:
            records_mlp_better.append(record)

    # sort by confidence gap
    records_kan_better = sorted(
        records_kan_better,
        key=lambda x: x["true_conf_gap_kan_minus_mlp"],
        reverse=True,
    )[:top_n]

    records_mlp_better = sorted(
        records_mlp_better,
        key=lambda x: x["true_conf_gap_kan_minus_mlp"],
        reverse=False,
    )[:top_n]

    pd.DataFrame(records_kan_better).to_csv(kan_better_dir / "metadata.csv", index=False)
    pd.DataFrame(records_mlp_better).to_csv(mlp_better_dir / "metadata.csv", index=False)

    if copy_images:
        for rec in records_kan_better:
            idx = rec["index"]
            img, _ = dataset[idx]
            title = (
                f"TRUE: {rec['true_label_name']}\n"
                f"KAN: {rec['kan_pred_name']} | MLP: {rec['mlp_pred_name']}"
            )
            save_example_image(
                img,
                kan_better_dir / f"sample_{idx:05d}.png",
                title,
            )

        for rec in records_mlp_better:
            idx = rec["index"]
            img, _ = dataset[idx]
            title = (
                f"TRUE: {rec['true_label_name']}\n"
                f"MLP: {rec['mlp_pred_name']} | KAN: {rec['kan_pred_name']}"
            )
            save_example_image(
                img,
                mlp_better_dir / f"sample_{idx:05d}.png",
                title,
            )

    summary = {
        "num_kan_correct_mlp_wrong_total": len([
            1 for i in range(len(dataset))
            if int(kan_preds.iloc[i]["y_pred"]) == int(kan_preds.iloc[i]["y_true"])
            and int(mlp_preds.iloc[i]["y_pred"]) != int(mlp_preds.iloc[i]["y_true"])
        ]),
        "num_mlp_correct_kan_wrong_total": len([
            1 for i in range(len(dataset))
            if int(mlp_preds.iloc[i]["y_pred"]) == int(mlp_preds.iloc[i]["y_true"])
            and int(kan_preds.iloc[i]["y_pred"]) != int(kan_preds.iloc[i]["y_true"])
        ]),
        "saved_top_examples_per_group": top_n,
    }
    save_json(output_dir / "example_case_summary.json", summary)


def main():
    ensure_dir(COMPARISON_ROOT)

    training_comp_dir = COMPARISON_ROOT / "training_comparison"
    eval_comp_dir = COMPARISON_ROOT / "evaluation_comparison"
    example_comp_dir = COMPARISON_ROOT / "example_cases"

    ensure_dir(training_comp_dir)
    ensure_dir(eval_comp_dir)
    ensure_dir(example_comp_dir)

    # Load training artifacts
    mlp_hist = load_training_history(MLP_ROOT)
    kan_hist = load_training_history(KAN_ROOT)

    mlp_summary = load_training_summary(MLP_ROOT)
    kan_summary = load_training_summary(KAN_ROOT)

    save_json(
        COMPARISON_ROOT / "comparison_overview.json",
        {
            "mlp_root": str(MLP_ROOT.resolve()),
            "kan_root": str(KAN_ROOT.resolve()),
            "mlp_training_summary": mlp_summary,
            "kan_training_summary": kan_summary,
        },
    )

    compare_training_histories(mlp_hist, kan_hist, training_comp_dir)

    # Load evaluation artifacts
    mlp_eval = load_eval_artifacts(MLP_ROOT)
    kan_eval = load_eval_artifacts(KAN_ROOT)

    compare_evaluation_metrics(
        mlp_eval["metrics"],
        kan_eval["metrics"],
        eval_comp_dir,
    )

    # Example cases from test split
    dataset = EurosatDataset(
        is_train=(SPLIT == "train"),
        seed=SEED,
        root_dir=DATA_DIR,
    )

    create_example_cases(
        mlp_preds=mlp_eval["predictions"],
        kan_preds=kan_eval["predictions"],
        dataset=dataset,
        output_dir=example_comp_dir,
        top_n=TOP_EXAMPLES_PER_GROUP,
        copy_images=COPY_IMAGES,
    )

    print("=" * 80)
    print("Comparison complete")
    print("=" * 80)
    print(f"Saved comparison folder: {COMPARISON_ROOT}")
    print(f"Training comparison:     {training_comp_dir}")
    print(f"Evaluation comparison:   {eval_comp_dir}")
    print(f"Example cases:           {example_comp_dir}")


if __name__ == "__main__":
    main()
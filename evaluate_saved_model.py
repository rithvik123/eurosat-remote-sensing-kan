import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from torch.utils.data import DataLoader

from dataset import EurosatDataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a saved EuroSAT classifier and export comparison metrics."
    )
    parser.add_argument("--model_path", type=str, required=True, help="Path to saved .pth checkpoint")
    parser.add_argument("--data_dir", type=str, default="data/EuroSAT/", help="EuroSAT root directory")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
    )
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42, help="Must match the split seed used during training")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--save_dir", type=str, default="evaluation_results")
    parser.add_argument("--warmup_batches", type=int, default=5, help="Warmup batches before timing")
    parser.add_argument("--benchmark_batches", type=int, default=20, help="Max batches to use for timing throughput/latency")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def detect_model_type(checkpoint: dict) -> str:
    config = checkpoint.get("config", {})
    state_dict = checkpoint.get("state_dict", {})
    keys = list(state_dict.keys())

    if config.get("use_kan_head", False):
        return "kan"

    if any("classifier.kan" in k for k in keys):
        return "kan"

    if any(k.startswith("feature_extractor.") or k.startswith("pre_head.") for k in keys):
        return "kan"

    if any(k.startswith("backbone.") for k in keys):
        return "mlp"

    # Safe default for older baseline checkpoints
    return "mlp"


def build_model_from_checkpoint(checkpoint: dict, device: str):
    model_type = detect_model_type(checkpoint)
    config = checkpoint["config"]

    if model_type == "kan":
        from model_kan import Classifier
    else:
        from model import Classifier

    model = Classifier(config=config)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    model.eval()
    return model, model_type


def load_model(model_path: str, device: str):
    checkpoint = torch.load(model_path, map_location=device)
    if not isinstance(checkpoint, dict) or "config" not in checkpoint or "state_dict" not in checkpoint:
        raise ValueError(
            "Checkpoint format not supported. Expected a dict with 'config' and 'state_dict'."
        )

    model, model_type = build_model_from_checkpoint(checkpoint, device)
    return model, checkpoint, model_type


def build_loader(args):
    is_train = args.split == "train"
    dataset = EurosatDataset(is_train=is_train, seed=args.seed, root_dir=args.data_dir)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )
    return dataset, loader


def benchmark_inference(model, loader, device, warmup_batches=5, benchmark_batches=20):
    batch_times = []
    image_count = 0

    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(loader):
            images = images.to(device)

            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(images)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            if batch_idx >= warmup_batches:
                batch_times.append(elapsed)
                image_count += images.size(0)

            if batch_idx >= warmup_batches + benchmark_batches - 1:
                break

    if not batch_times:
        return {
            "mean_batch_latency_ms": None,
            "mean_image_latency_ms": None,
            "throughput_images_per_sec": None,
            "timed_batches": 0,
            "timed_images": 0,
        }

    total_time = float(np.sum(batch_times))
    mean_batch_latency_ms = 1000.0 * float(np.mean(batch_times))
    mean_image_latency_ms = 1000.0 * total_time / max(image_count, 1)
    throughput = image_count / total_time if total_time > 0 else None

    return {
        "mean_batch_latency_ms": mean_batch_latency_ms,
        "mean_image_latency_ms": mean_image_latency_ms,
        "throughput_images_per_sec": throughput,
        "timed_batches": len(batch_times),
        "timed_images": image_count,
    }


def evaluate(model, loader, dataset, device):
    all_targets = []
    all_preds = []
    all_probs = []
    loss_sum = 0.0
    n_samples = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            logits = model(images)
            loss = model.loss(logits, targets)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            batch_size = targets.size(0)
            loss_sum += loss.item() * batch_size
            n_samples += batch_size

            all_targets.append(targets.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    avg_loss = loss_sum / max(n_samples, 1)
    labels = list(range(len(dataset.label_encoding)))
    class_names = dataset.label_encoding

    metrics = {
        "num_samples": int(n_samples),
        "cross_entropy_loss": float(avg_loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "top_3_accuracy": float(top_k_accuracy_score(y_true, y_prob, k=min(3, y_prob.shape[1]), labels=labels)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "log_loss": float(log_loss(y_true, y_prob, labels=labels)),
    }

    try:
        metrics["roc_auc_ovr_macro"] = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        )
        metrics["roc_auc_ovr_weighted"] = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")
        )
    except ValueError:
        metrics["roc_auc_ovr_macro"] = None
        metrics["roc_auc_ovr_weighted"] = None

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=6,
        output_dict=True,
        zero_division=0,
    )
    conf_mat = confusion_matrix(y_true, y_pred, labels=labels)

    return metrics, report, conf_mat, y_true, y_pred, y_prob


def save_outputs(save_dir, metrics, report, conf_mat, class_names, y_true, y_pred, y_prob):
    os.makedirs(save_dir, exist_ok=True)

    with open(os.path.join(save_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(save_dir, "classification_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(os.path.join(save_dir, "confusion_matrix.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true/pred"] + class_names)
        for class_name, row in zip(class_names, conf_mat.tolist()):
            writer.writerow([class_name] + row)

    prob_headers = [f"prob_{name}" for name in class_names]
    with open(os.path.join(save_dir, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["y_true", "y_pred"] + prob_headers)
        for yt, yp, probs in zip(y_true.tolist(), y_pred.tolist(), y_prob.tolist()):
            writer.writerow([yt, yp] + probs)


def main():
    args = parse_args()
    set_seed(args.seed)

    save_dir = os.path.join(args.save_dir, f"{Path(args.model_path).stem}_{args.split}_seed{args.seed}")

    dataset, loader = build_loader(args)
    model, checkpoint, model_type = load_model(args.model_path, args.device)

    total_params, trainable_params = count_parameters(model)
    checkpoint_size_mb = os.path.getsize(args.model_path) / (1024 ** 2)

    metrics, report, conf_mat, y_true, y_pred, y_prob = evaluate(model, loader, dataset, args.device)
    timing = benchmark_inference(
        model,
        loader,
        args.device,
        warmup_batches=args.warmup_batches,
        benchmark_batches=args.benchmark_batches,
    )

    metrics.update(
        {
            "split": args.split,
            "seed": args.seed,
            "model_path": os.path.abspath(args.model_path),
            "data_dir": os.path.abspath(args.data_dir),
            "num_classes": len(dataset.label_encoding),
            "class_names": dataset.label_encoding,
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "checkpoint_size_mb": float(checkpoint_size_mb),
            "detected_model_type": model_type,
            "checkpoint_epoch": checkpoint.get("epoch"),
            "checkpoint_test_acc": checkpoint.get("test_acc"),
            "checkpoint_train_acc": checkpoint.get("train_acc"),
        }
    )
    metrics.update(timing)

    save_outputs(save_dir, metrics, report, conf_mat, dataset.label_encoding, y_true, y_pred, y_prob)

    print("=" * 80)
    print("Evaluation summary")
    print("=" * 80)
    print(f"Model:                 {args.model_path}")
    print(f"Detected model type:   {model_type}")
    print(f"Split:                 {args.split}")
    print(f"Seed:                  {args.seed}")
    print(f"Samples:               {metrics['num_samples']}")
    print(f"Cross-entropy loss:    {metrics['cross_entropy_loss']:.6f}")
    print(f"Accuracy:              {metrics['accuracy']:.6f}")
    print(f"Top-3 Accuracy:        {metrics['top_3_accuracy']:.6f}")
    print(f"Balanced Accuracy:     {metrics['balanced_accuracy']:.6f}")
    print(f"F1 Macro:              {metrics['f1_macro']:.6f}")
    print(f"F1 Weighted:           {metrics['f1_weighted']:.6f}")
    print(f"Precision Macro:       {metrics['precision_macro']:.6f}")
    print(f"Recall Macro:          {metrics['recall_macro']:.6f}")
    print(f"MCC:                   {metrics['mcc']:.6f}")
    print(f"ROC AUC OVR Macro:     {metrics['roc_auc_ovr_macro']}")
    print(f"Total params:          {metrics['total_parameters']}")
    print(f"Trainable params:      {metrics['trainable_parameters']}")
    print(f"Checkpoint size (MB):  {metrics['checkpoint_size_mb']:.4f}")
    print(f"Mean batch latency ms: {metrics['mean_batch_latency_ms']}")
    print(f"Mean image latency ms: {metrics['mean_image_latency_ms']}")
    print(f"Throughput img/s:      {metrics['throughput_images_per_sec']}")
    print(f"Saved to:              {save_dir}")


if __name__ == "__main__":
    main()
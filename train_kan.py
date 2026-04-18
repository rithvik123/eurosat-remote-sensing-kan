import os
import json
import copy
import random
import warnings
import argparse
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from colorama import Fore
from sklearn.metrics import accuracy_score
from torch.autograd import Variable
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import EurosatDataset
from model_kan import Classifier

warnings.filterwarnings("ignore")

# =============================================================================
# FAST-EDIT SECTION
# =============================================================================
EPOCHS = 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SAVE_ROOT = "./kan_model"
DATA_DIR = "data/EuroSAT/"

BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
NUM_WORKERS = 3
SEED = 42

CRITERION = "crossentropy"
OPTIMIZER = "adam"
LEARNING_RATE = 0.001
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
LABEL_SMOOTHING = 0.0

# KAN head: 128 -> 10
KAN_GRID = 5
KAN_K = 3
KAN_HIDDEN_DIMS: List[int] = []

# store internal KAN checkpoints inside training_artifacts
KAN_CKPT_SUBDIR = "kan_head_ckpts"

# EMA
USE_EMA = True
EMA_DECAY = 0.999

# Scheduler
USE_SCHEDULER = True
SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.5

SAVE_TRAINING_CURVES = True
# =============================================================================


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        model_sd = model.state_dict()
        ema_sd = self.ema.state_dict()

        for k, v in ema_sd.items():
            if v.dtype.is_floating_point:
                v.copy_(v * self.decay + model_sd[k].detach() * (1.0 - self.decay))
            else:
                v.copy_(model_sd[k])


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument("--epoch", type=int, default=EPOCHS)
    parser.add_argument("--device", type=str, default=DEVICE, choices=["cuda", "cpu"])

    parser.add_argument("--save_root", type=str, default=SAVE_ROOT)
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)

    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--eval_batch_size", type=int, default=EVAL_BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=SEED)

    parser.add_argument("--criterion", type=str, default=CRITERION, choices=["crossentropy"])
    parser.add_argument("--optimizer", type=str, default=OPTIMIZER, choices=["sgd", "adam"])
    parser.add_argument("--learning_rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--momentum", type=float, default=MOMENTUM)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--label_smoothing", type=float, default=LABEL_SMOOTHING)

    parser.add_argument("--kan_grid", type=int, default=KAN_GRID)
    parser.add_argument("--kan_k", type=int, default=KAN_K)
    parser.add_argument("--kan_ckpt_subdir", type=str, default=KAN_CKPT_SUBDIR)

    parser.add_argument("--use_ema", action="store_true", default=USE_EMA)
    parser.add_argument("--ema_decay", type=float, default=EMA_DECAY)

    parser.add_argument("--use_scheduler", action="store_true", default=USE_SCHEDULER)
    parser.add_argument("--scheduler_patience", type=int, default=SCHEDULER_PATIENCE)
    parser.add_argument("--scheduler_factor", type=float, default=SCHEDULER_FACTOR)

    return parser.parse_args()


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def accuracy(gt_s: np.ndarray, pred_s: np.ndarray) -> float:
    _, alp = torch.max(torch.from_numpy(pred_s), 1)
    return accuracy_score(gt_s, np.asarray(alp))


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: torch.nn.Module, args) -> optim.Optimizer:
    if args.optimizer == "adam":
        return optim.Adam(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
    if args.optimizer == "sgd":
        return optim.SGD(
            model.parameters(),
            lr=args.learning_rate,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    raise ValueError("Unknown optimizer")


def get_config(train_dataset, args, kan_ckpt_path: str) -> Dict[str, Any]:
    return {
        "input_size": train_dataset.size[0],
        "labels": train_dataset.label_encoding,
        "loss_function": args.criterion,
        "dropout": args.dropout,
        "device": args.device,
        "use_kan_head": True,
        "kan_grid": args.kan_grid,
        "kan_k": args.kan_k,
        "kan_seed": args.seed,
        "kan_hidden_dims": KAN_HIDDEN_DIMS,   # [] => 128 -> 10
        "kan_ckpt_path": kan_ckpt_path,
    }


def save_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_history_files(history_rows: List[Dict[str, Any]], training_dir: str) -> None:
    if not history_rows:
        return

    df = pd.DataFrame(history_rows)
    df.to_csv(os.path.join(training_dir, "epoch_history.csv"), index=False)

    with open(os.path.join(training_dir, "epoch_history.json"), "w", encoding="utf-8") as f:
        json.dump(history_rows, f, indent=2)


def plot_and_save_curves(history_rows: List[Dict[str, Any]], output_dir: str) -> None:
    if not history_rows:
        return

    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(history_rows)

    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_loss"], label="Train Loss")
    plt.plot(df["epoch"], df["test_loss"], label="Test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Test Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_acc"], label="Train Accuracy")
    plt.plot(df["epoch"], df["test_acc"], label="Test Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Test Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "accuracy_curve.png"), dpi=300, bbox_inches="tight")
    plt.close()

    if "lr" in df.columns:
        plt.figure(figsize=(8, 5))
        plt.plot(df["epoch"], df["lr"], label="Learning Rate")
        plt.xlabel("Epoch")
        plt.ylabel("LR")
        plt.title("Learning Rate Schedule")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "lr_curve.png"), dpi=300, bbox_inches="tight")
        plt.close()


@torch.no_grad()
def evaluate_model(model, loader, device, label_encoding):
    model.eval()

    test_losses = []
    test_acc = []

    correct_pred = {classname: 0 for classname in label_encoding}
    total_pred = {classname: 0 for classname in label_encoding}

    with tqdm(
        loader,
        unit="batch",
        bar_format="{l_bar}%s{bar}%s{r_bar}" % (Fore.RED, Fore.RESET),
    ) as test_epoch:
        for data, target in test_epoch:
            data, target = (
                Variable(data.to(device)),
                Variable(target.long().to(device)),
            )

            output = model(data)
            loss = model.loss(output, target)
            test_losses.append(loss.item())

            _, pred_labels = torch.max(output, 1)

            for label, prediction in zip(target, pred_labels):
                label_idx = int(label.item())
                pred_idx = int(prediction.item())
                class_name = label_encoding[label_idx]
                if label_idx == pred_idx:
                    correct_pred[class_name] += 1
                total_pred[class_name] += 1

            pred = output.detach().cpu().numpy()
            pred = softmax(pred)
            gt = target.detach().cpu().numpy()
            test_acc.append(accuracy(gt, pred))

            test_epoch.set_description("Test")
            test_epoch.set_postfix(
                loss=loss.item(),
                acc=test_acc[-1],
                mean_loss=np.mean(test_losses),
                mean_acc=np.mean(test_acc),
            )

    return (
        float(np.mean(test_losses)),
        float(np.mean(test_acc)),
        correct_pred,
        total_pred,
    )


def main(args):
    set_seed(args.seed)

    training_dir = os.path.join(args.save_root, "training_artifacts")
    best_model_dir = os.path.join(args.save_root, "best_model")
    evaluation_dir = os.path.join(args.save_root, "evaluation")
    curves_dir = os.path.join(training_dir, "training_curves")
    tensorboard_dir = os.path.join(training_dir, "tensorboard")
    kan_ckpt_dir = os.path.join(training_dir, args.kan_ckpt_subdir)

    os.makedirs(training_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(evaluation_dir, exist_ok=True)
    os.makedirs(curves_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)
    os.makedirs(kan_ckpt_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=tensorboard_dir)

    train_dataset = EurosatDataset(
        is_train=True,
        seed=args.seed,
        root_dir=args.data_dir
    )
    print(f"Number of data on Train Dataset is {len(train_dataset)}")

    test_dataset = EurosatDataset(
        is_train=False,
        seed=args.seed,
        root_dir=args.data_dir
    )
    print(f"Number of data on Test Dataset is {len(test_dataset)}")

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    print(f"The images split in train and test is based on the seed {args.seed}")

    config = get_config(train_dataset, args, kan_ckpt_dir)
    save_json(os.path.join(training_dir, "run_config.json"), config)

    model = Classifier(config=config).to(args.device)
    model.loss_fcn = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    optimizer = build_optimizer(model, args)
    ema_model = ModelEMA(model, decay=args.ema_decay) if args.use_ema else None

    scheduler = None
    if args.use_scheduler:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=args.scheduler_factor,
            patience=args.scheduler_patience,
            verbose=True,
        )

    best_acc = -1.0
    best_epoch = -1
    history_rows: List[Dict[str, Any]] = []

    print("=" * 80)
    print("Start KAN-head training")
    print(f"Epochs              : {args.epoch}")
    print(f"Device              : {args.device}")
    print(f"Optimizer           : {args.optimizer}")
    print(f"Learning rate       : {args.learning_rate}")
    print(f"Weight decay        : {args.weight_decay}")
    print(f"Dropout             : {args.dropout}")
    print(f"Label smoothing     : {args.label_smoothing}")
    print(f"EMA enabled         : {args.use_ema}")
    print(f"EMA decay           : {args.ema_decay}")
    print("KAN head shape      : 128 -> 10")
    print(f"KAN grid            : {args.kan_grid}")
    print(f"KAN spline order k  : {args.kan_k}")
    print(f"Scheduler enabled   : {args.use_scheduler}")
    print("=" * 80)

    for e in range(1, args.epoch + 1):
        train_losses = []
        train_acc = []

        model.train()
        with tqdm(
            train_loader,
            unit="batch",
            bar_format="{l_bar}%s{bar}%s{r_bar}" % (Fore.BLUE, Fore.RESET),
        ) as train_epoch:
            for data, target in train_epoch:
                data, target = (
                    Variable(data.to(args.device)),
                    Variable(target.long().to(args.device)),
                )

                optimizer.zero_grad()
                output = model(data)
                loss = model.loss(output, target)
                loss.backward()
                optimizer.step()

                if ema_model is not None:
                    ema_model.update(model)

                train_losses.append(loss.item())
                pred = output.detach().cpu().numpy()
                pred = softmax(pred)
                gt = target.detach().cpu().numpy()
                train_acc.append(accuracy(gt, pred))

                train_epoch.set_description(f"Epoch {e}")
                train_epoch.set_postfix(
                    loss=loss.item(),
                    acc=train_acc[-1],
                    mean_loss=np.mean(train_losses),
                    mean_acc=np.mean(train_acc),
                    lr=optimizer.param_groups[0]["lr"],
                )

        writer.add_scalar("Loss/train", np.mean(train_losses), e)
        writer.add_scalar("Accuracy/train", np.mean(train_acc), e)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], e)

        eval_model = ema_model.ema if ema_model is not None else model
        eval_model.loss_fcn = model.loss_fcn

        epoch_test_loss, epoch_test_acc, correct_pred, total_pred = evaluate_model(
            eval_model, test_loader, args.device, train_dataset.label_encoding
        )

        epoch_train_loss = float(np.mean(train_losses))
        epoch_train_acc = float(np.mean(train_acc))
        current_lr = float(optimizer.param_groups[0]["lr"])

        writer.add_scalar("Loss/test", epoch_test_loss, e)
        writer.add_scalar("Accuracy/test", epoch_test_acc, e)

        history_rows.append({
            "epoch": e,
            "train_loss": epoch_train_loss,
            "train_acc": epoch_train_acc,
            "test_loss": epoch_test_loss,
            "test_acc": epoch_test_acc,
            "lr": current_lr,
        })

        save_model = ema_model.ema if ema_model is not None else model

        state = {
            "config": config,
            "state_dict": save_model.state_dict(),
            "epoch": e,
            "train_loss": epoch_train_loss,
            "train_acc": epoch_train_acc,
            "test_loss": epoch_test_loss,
            "test_acc": epoch_test_acc,
            "head_type": "KAN",
            "kan_head_shape": [128, len(train_dataset.label_encoding)],
            "label_smoothing": args.label_smoothing,
            "ema_enabled": args.use_ema,
            "ema_decay": args.ema_decay,
        }

        if epoch_test_acc > best_acc:
            best_acc = epoch_test_acc
            best_epoch = e
            torch.save(state, os.path.join(best_model_dir, "model_best.pth"))
            save_json(
                os.path.join(best_model_dir, "best_model_info.json"),
                {
                    "best_epoch": best_epoch,
                    "best_acc": best_acc,
                    "test_loss": epoch_test_loss,
                    "train_loss": epoch_train_loss,
                    "train_acc": epoch_train_acc,
                    "head_type": "KAN",
                },
            )

        for classname, correct_count in correct_pred.items():
            if total_pred[classname] > 0:
                t_accuracy = 100 * float(correct_count) / total_pred[classname]
                writer.add_scalar(f"Accuracy/{classname}", t_accuracy, e)

        if scheduler is not None:
            scheduler.step(epoch_test_acc)

        print(
            f"Epoch {e:02d} | "
            f"train_loss={epoch_train_loss:.4f} train_acc={epoch_train_acc:.4f} | "
            f"test_loss={epoch_test_loss:.4f} test_acc={epoch_test_acc:.4f} | "
            f"best_acc={best_acc:.4f} (epoch {best_epoch})"
        )

    writer.close()

    summary = {
        "best_acc": best_acc,
        "best_epoch": best_epoch,
        "epochs_completed": args.epoch,
        "optimizer": args.optimizer,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "label_smoothing": args.label_smoothing,
        "ema_enabled": args.use_ema,
        "ema_decay": args.ema_decay,
        "kan_grid": args.kan_grid,
        "kan_k": args.kan_k,
        "kan_hidden_dims": KAN_HIDDEN_DIMS,
        "device": args.device,
        "folders": {
            "training_artifacts": training_dir,
            "best_model": best_model_dir,
            "evaluation": evaluation_dir,
        },
    }
    save_json(os.path.join(training_dir, "training_summary.json"), summary)

    save_history_files(history_rows=history_rows, training_dir=training_dir)

    if SAVE_TRAINING_CURVES:
        plot_and_save_curves(history_rows=history_rows, output_dir=curves_dir)

    print(f"Best model accuracy: {best_acc:.4f} at epoch {best_epoch}")
    print("Finished KAN-head Training")
    print(f"Saved root folder: {args.save_root}")


if __name__ == "__main__":
    args = parse_arguments()
    main(args)
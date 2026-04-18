from typing import Dict, List, Optional

import numpy as np
import torch
from torch import nn


class KANWrapper(nn.Module):
    """
    Thin wrapper around pykan so the rest of the training code can
    access the actual KAN object consistently through `.kan`.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Optional[List[int]],
        out_dim: int,
        grid: int,
        k: int,
        seed: int,
        device: str,
        ckpt_path: str = "./kan_head_ckpts",
    ):
        super().__init__()

        from kan import KAN

        hidden_dims = hidden_dims or []
        width = [in_dim] + hidden_dims + [out_dim]

        self.kan = KAN(
            width=width,
            grid=grid,
            k=k,
            seed=seed,
            device=device,
            symbolic_enabled=False,
            auto_save=False,
            ckpt_path=ckpt_path,
        )

        # Important for custom training loops
        if hasattr(self.kan, "speed"):
            self.kan.speed()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kan(x)


class Classifier(nn.Module):
    """
    EuroSAT classifier with real KAN head.

    Backbone:
        Conv(3->16, 3x3) -> ReLU
        Conv(16->32, 3x3) -> ReLU
        MaxPool2d(2)
        Flatten
        Linear(... -> 128) -> ReLU -> Dropout

    Head:
        If use_kan_head = True:
            KAN(128 -> hidden_dims -> num_classes)
        else:
            Linear(128 -> num_classes)
    """

    __default_config__ = {
        "input_size": 64,
        "labels": [
            "AnnualCrop",
            "Forest",
            "HerbaceousVegetation",
            "Highway",
            "Industrial",
            "Pasture",
            "PermanentCrop",
            "Residential",
            "River",
            "SeaLake",
        ],
        "loss_function": "crossentropy",
        "dropout": 0.2,

        # KAN options
        "use_kan_head": False,
        "kan_grid": 5,
        "kan_k": 3,
        "kan_seed": 42,
        "kan_hidden_dims": [32],   # 128 -> 32 -> 10 by default
        "kan_ckpt_path": "./kan_head_ckpts",
        "device": "cpu",
    }

    def __init__(self, config: Dict = None):
        super().__init__()

        self.config = dict(self.__default_config__)
        if config is not None:
            self.config.update(config)

        self.labels = list(self.config["labels"])
        self.num_classes = len(self.labels)
        self.device_name = self.config.get("device", "cpu")
        self.use_kan_head = bool(self.config.get("use_kan_head", False))

        if self.config["loss_function"] == "crossentropy":
            self.loss_fcn = nn.CrossEntropyLoss()
        else:
            raise ValueError("Unknown criterion")

        # -----------------------------
        # Feature extractor
        # -----------------------------
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=16,
                kernel_size=(3, 3),
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=16,
                out_channels=32,
                kernel_size=(3, 3),
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(),
        )

        # Same formula as the original repo
        self.feature_dim = int(((self.config["input_size"] - 5 + 1) // 2)) ** 2 * 32

        # -----------------------------
        # Latent 128-d representation
        # -----------------------------
        self.pre_head = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(self.config["dropout"]),
        )

        # -----------------------------
        # Final head
        # -----------------------------
        if self.use_kan_head:
            self.classifier = KANWrapper(
                in_dim=128,
                hidden_dims=self.config.get("kan_hidden_dims", [32]),
                out_dim=self.num_classes,
                grid=int(self.config.get("kan_grid", 5)),
                k=int(self.config.get("kan_k", 3)),
                seed=int(self.config.get("kan_seed", 42)),
                device=self.device_name,
                ckpt_path=self.config.get("kan_ckpt_path", "./kan_head_ckpts"),
            )
        else:
            self.classifier = nn.Linear(128, self.num_classes)

    def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Returns the 128-dimensional latent representation before the final head.
        """
        x = self.feature_extractor(inputs)
        x = self.pre_head(x)
        return x

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(inputs)
        x = self.classifier(x)
        return x

    def predict(self, inputs: np.ndarray) -> List[Dict[str, float]]:
        data = self.preprocess_input(inputs)
        preds = torch.softmax(self.forward(data), axis=-1)

        outputs = []
        for scores in preds.detach().cpu().numpy().tolist():
            output = {
                label: round(score, 3)
                for score, label in zip(scores, self.labels)
            }
            outputs.append(output)
        return outputs

    @classmethod
    def from_pretrained(cls, model_path: str, map_location=None, *args, **kwargs) -> nn.Module:
        state_dict = torch.load(model_path, map_location=map_location)
        pretrained_model = cls(config=state_dict["config"], *args, **kwargs)
        pretrained_model.load_state_dict(state_dict["state_dict"])
        return pretrained_model

    def to(self, device: str, *args, **kwargs):
        self.device = device
        self.device_name = str(device)
        return super().to(device, *args, **kwargs)

    def preprocess_input(self, input_array: np.ndarray) -> torch.Tensor:
        data = input_array.copy()

        if len(data.shape) == 3:  # h,w,c
            new_inputs = torch.from_numpy(
                np.expand_dims(data, axis=0)
            ).float().permute(0, 3, 1, 2).contiguous()
        elif len(data.shape) == 4:  # bs,h,w,c
            new_inputs = torch.from_numpy(
                data
            ).float().permute(0, 3, 1, 2).contiguous()
        else:
            raise AssertionError(f"input shape not supported: {data.shape}")

        return new_inputs.to(self.device)

    def loss(self, y_pred, y_true):
        return self.loss_fcn(y_pred, y_true)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Baseline-style head test
    baseline_model = Classifier().to(device)
    x = torch.randn(2, 3, 64, 64).to(device)
    y = baseline_model(x)
    print("Baseline output shape:", y.shape)

    # Real KAN-head test
    kan_config = {
        "use_kan_head": True,
        "kan_hidden_dims": [32],   # 128 -> 32 -> 10
        "kan_grid": 5,
        "kan_k": 3,
        "kan_seed": 42,
        "device": str(device),
    }
    kan_model = Classifier(config=kan_config).to(device)
    y2 = kan_model(x)
    print("KAN output shape:", y2.shape)
    print("Classifier type:", type(kan_model.classifier))
    if hasattr(kan_model.classifier, "kan"):
        print("Real KAN found:", type(kan_model.classifier.kan))
import argparse
import json
from pathlib import Path
from typing import Dict, Tuple, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
from tqdm import tqdm

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def build_dataloaders(data_root: str, batch_size: int, num_workers: int) -> Tuple[Dict[str, DataLoader], Dict[str, int], List[str]]:
    data_dir = Path(data_root)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    image_datasets = {
        "train": datasets.ImageFolder(str(train_dir), transform=train_tfms),
        "val": datasets.ImageFolder(str(val_dir), transform=eval_tfms),
        "test": datasets.ImageFolder(str(test_dir), transform=eval_tfms),
    }
    class_names = image_datasets["train"].classes

    dataloaders = {
        split: DataLoader(
            image_datasets[split],
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True
        )
        for split in ["train", "val", "test"]
    }
    sizes = {k: len(v) for k, v in image_datasets.items()}
    return dataloaders, sizes, class_names

def build_model(num_classes: int, feature_extract: bool = True) -> torch.nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if feature_extract:
        for p in model.parameters():
            p.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model

def train_one_epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    running_loss = 0.0
    for inputs, labels in tqdm(loader, desc="Train", leave=False):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
    return running_loss / len(loader.dataset)

def eval_model(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc="Eval", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
    avg_loss = running_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="weighted", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds)
    return avg_loss, acc, prec, rec, f1, cm, np.array(all_labels), np.array(all_preds)

def plot_confusion_matrix(cm, class_names, out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix"
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:d}", ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)

def export_onnx(model, labels, onnx_path: Path, opset: int = 13):
    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 3, 224, 224)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model_cpu, dummy, str(onnx_path),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset
    )
    with open(onnx_path.parent / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)
    print(f"[ONNX] Exported to {onnx_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="data/processed")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--models_dir", type=str, default="models")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    loaders, sizes, class_names = build_dataloaders(args.data_dir, args.batch_size, args.num_workers)
    model = build_model(num_classes=len(class_names), feature_extract=True).to(device)

    params_to_update = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(params_to_update, lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, val_acc, val_prec, val_rec, val_f1, val_cm, _, _ = eval_model(model, loaders["val"], criterion, device)

        print(f"[Train] loss={train_loss:.4f}")
        print(f"[Val]   loss={val_loss:.4f} acc={val_acc:.4f} prec={val_prec:.4f} rec={val_rec:.4f} f1={val_f1:.4f}")

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_acc": val_acc, "val_prec": val_prec, "val_rec": val_rec, "val_f1": val_f1})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), models_dir / "resnet18_best.pt")
            print(f"[SAVE] Best model updated (val_acc={best_val_acc:.4f})")

        plot_confusion_matrix(val_cm, class_names, Path("results") / "val_confusion_matrix.png")

    model.load_state_dict(torch.load(models_dir / "resnet18_best.pt", map_location=device))
    test_loss, test_acc, test_prec, test_rec, test_f1, test_cm, _, _ = eval_model(model, loaders["test"], criterion, device)
    print(f"\n[TEST] loss={test_loss:.4f} acc={test_acc:.4f} prec={test_prec:.4f} rec={test_rec:.4f} f1={test_f1:.4f}")
    plot_confusion_matrix(test_cm, class_names, Path("results") / "test_confusion_matrix.png")

    Path("results").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv("results/training_history.csv", index=False)
    pd.DataFrame({"metric": ["accuracy", "precision", "recall", "f1"],
                  "value": [test_acc, test_prec, test_rec, test_f1]}).to_csv("results/test_metrics.csv", index=False)

    export_onnx(model, class_names, Path("models") / "model.onnx")

if __name__ == "__main__":
    main()
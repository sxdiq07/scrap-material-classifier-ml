import json
from pathlib import Path
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

def main():
    models_dir = Path("models")
    weights_path = models_dir / "resnet18_best.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing {weights_path}. Train first.")

    train_dir = Path("data/processed/train")
    class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for p in model.parameters():
        p.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, len(class_names)))
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)
    onnx_path = models_dir / "model.onnx"
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13
    )
    (models_dir / "labels.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    print(f"[ONNX] Exported to {onnx_path}")

if __name__ == "__main__":
    main()
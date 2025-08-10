import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    ex = np.exp(x)
    return ex / ex.sum(axis=-1, keepdims=True)

def infer(image_path: str, onnx_path: str, labels_path: str):
    image = Image.open(image_path).convert("RGB")
    tensor = preprocess(image).unsqueeze(0).numpy()

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    logits = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
    probs = softmax(logits)[0]
    idx = int(probs.argmax())
    conf = float(probs[idx])
    labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    return labels[idx], conf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="models/model.onnx")
    ap.add_argument("--labels", default="models/labels.json")
    args = ap.parse_args()

    label, conf = infer(args.image, args.model, args.labels)
    print(f"pred={label} conf={conf:.4f}")

if __name__ == "__main__":
    main()
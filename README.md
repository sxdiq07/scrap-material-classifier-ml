## End-to-End ML Pipeline for Real-Time Material Classification

Mini pipeline that classifies scrap materials into 5 classes: `plastic`, `paper`, `metal`, `glass`, `clothes`. Includes data prep, transfer-learning with ResNet18, ONNX export, a single-image inference script, and a simulated real-time loop with logging, low-confidence flags, optional manual override, and an active-learning queue.

### Dataset
- Source: Kaggle “Garbage Classification v2”
- link:  https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2
- Why this dataset
  - Common recyclable categories
  - Sufficient diversity for a lightweight demo
  - Public and easy to extend
- Classes used: `plastic`, `paper`, `metal`, `glass`, `clothes`

### Architecture & Training
- Backbone: ResNet18 with ImageNet weights (transfer learning)
- Strategy: Feature extraction (freeze backbone), replace final `fc` with Dropout + Linear
- Augmentations: RandomResizedCrop, HorizontalFlip, Rotation, ColorJitter
- Normalization: ImageNet mean/std
- Training script: `src/training/train_resnet18.py`
- Key outputs:
  - Best weights: `models/resnet18_best.pt`
  - Deployed model: `models/model.onnx`
  - Labels: `models/labels.json`
  - Metrics CSV: `results/test_metrics.csv`
  - Confusion matrices: `results/val_confusion_matrix.png`, `results/test_confusion_matrix.png`
  - Training history: `results/training_history.csv`

### Deployment Decisions
- Export to ONNX for portable CPU inference
- Use `onnxruntime` for fast and lightweight inference
- Deterministic preprocessing (same transforms at train/eval/infer)
- Real-time loop uses folder-as-conveyor, logs to CSV, flags low-confidence frames
- Optional: manual override + retraining queue to simulate active learning

### How to Run (Windows, PowerShell)
- Setup
  ```powershell
  py -3.11 -m venv .venv
  .\.venv\Scripts\Activate.ps1
  pip install "torch==2.8.0+cpu" "torchvision==0.23.0+cpu" --index-url https://download.pytorch.org/whl/cpu
  pip install -r requirements.txt
  ```
- Prepare data (after placing class folders in `data/raw`)
  ```powershell
  python src\data_prep\prepare_dataset.py --raw_dir data\raw --out_dir data\processed
  ```
- Train + export
  ```powershell
  python src\training\train_resnet18.py --data_dir data\processed --epochs 5 --batch_size 32 --lr 1e-3
  python src\deploy\export_onnx.py
  ```
- Single-image inference
  ```powershell
  $img = Get-ChildItem data\processed\test -Recurse -File | Select-Object -First 1
  python src\deploy\infer_onnx.py --image "$($img.FullName)"
  ```
- Real-time simulation (logs to `results/inference_log.csv`)
  ```powershell
  python src\deploy\simulate_conveyor.py --frames_dir data\processed\test --interval_sec 0.8 --threshold 0.6
  ```
- Optional: manual override + active-learning queue
  ```powershell
  python src\deploy\simulate_conveyor.py --frames_dir data\sample_frames --interval_sec 0.1 --threshold 0.6 --enable_override --queue_on_lowconf
  ```

### Performance (insert your numbers)
Open `results/test_metrics.csv` and paste here:
- Accuracy: <paste value>
- Precision (weighted): <paste value>
- Recall (weighted): <paste value>
- F1 (weighted): <paste value>

Or print them in terminal:
```powershell
Import-Csv results\test_metrics.csv
```

### Visuals
- Validation confusion matrix: `results/val_confusion_matrix.png`
- Test confusion matrix: `results/test_confusion_matrix.png`
- Inference log sample: `results/inference_log.csv`

### Notes / Next Steps
- Try MobileNetV3 or fine-tune more layers for higher accuracy
- Quantize ONNX for faster CPU inference
- Extend manual override UI and automate retraining schedule
## Performance 
- Accuracy: 0.8984302862419206
- Precision (weighted): 0.9014211385507452
- Recall (weighted): 0.8984302862419206
- F1 (weighted): 0.898407746491994

See visuals in 
esults/ (confusion matrices) and logs in 
esults/inference_log.csv.

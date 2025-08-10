import argparse
import csv
import json
import shutil
import time
from pathlib import Path
import platform

from infer_onnx import infer

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def copy_to_queue(src_path: Path, queue_dir: Path, bucket: str, label: str):
    dst = queue_dir / bucket / label
    ensure_dir(dst)
    shutil.copy2(src_path, dst / src_path.name)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_dir", type=str, default="data/processed/test")
    ap.add_argument("--interval_sec", type=float, default=0.8)
    ap.add_argument("--model", type=str, default="models/model.onnx")
    ap.add_argument("--labels", type=str, default="models/labels.json")
    ap.add_argument("--out_csv", type=str, default="results/inference_log.csv")
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--enable_override", action="store_true", help="Press 'o' to override")
    ap.add_argument("--override_csv", type=str, default="results/manual_overrides.csv")
    ap.add_argument("--queue_on_lowconf", action="store_true", help="Queue low-confidence frames")
    ap.add_argument("--queue_dir", type=str, default="data/retrain_queue")
    args = ap.parse_args()

    frames_dir = Path(args.frames_dir)
    if not frames_dir.exists():
        raise FileNotFoundError(frames_dir)

    image_paths = sorted([
        p for p in frames_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ])
    if not image_paths:
        raise RuntimeError(f"No images in {frames_dir}")

    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    ensure_dir(Path(args.out_csv).parent)
    ensure_dir(Path(args.override_csv).parent)
    ensure_dir(Path(args.queue_dir))

    # windows non-blocking key read
    is_windows = platform.system().lower().startswith("win")
    msvcrt = None
    if is_windows:
        try:
            import msvcrt  # type: ignore
        except Exception:
            pass

    with open(args.out_csv, "w", newline="", encoding="utf-8") as flog, \
         open(args.override_csv, "w", newline="", encoding="utf-8") as fovr:
        log_writer = csv.writer(flog)
        ovr_writer = csv.writer(fovr)
        log_writer.writerow(["timestamp", "image_path", "pred_label", "confidence", "low_confidence_flag"])
        ovr_writer.writerow(["timestamp", "image_path", "pred_label", "confidence", "correct_label"])

        print(f"[SIM] {len(image_paths)} frames | thr={args.threshold:.2f} | override={'ON' if args.enable_override else 'OFF'}")
        print("      Press 'o' to enter a correct label when prompted.")

        while True:
            for img in image_paths:
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                pred_label, conf = infer(str(img), args.model, args.labels)
                low = conf < args.threshold
                print(f"{ts} | {img.name:35s} | pred={pred_label:8s} | conf={conf:.3f} {'LOW_CONF' if low else ''}")
                log_writer.writerow([ts, str(img), pred_label, f"{conf:.6f}", int(low)])
                flog.flush()

                if low and args.queue_on_lowconf:
                    copy_to_queue(img, Path(args.queue_dir), "lowconf", pred_label)

                if args.enable_override:
                    do_prompt = False
                    if msvcrt and msvcrt.kbhit():
                        ch = msvcrt.getwch().lower()
                        if ch == "o":
                            do_prompt = True
                    if do_prompt:
                        user = input("Override → enter correct label (plastic/paper/metal/glass/clothes), or blank to skip: ").strip().lower()
                        if user in labels:
                            ovr_writer.writerow([ts, str(img), pred_label, f"{conf:.6f}", user])
                            fovr.flush()
                            copy_to_queue(img, Path(args.queue_dir), "manual", user)
                            print(f"[OVERRIDE] {img.name} -> {user}")
                        elif user != "":
                            print("[OVERRIDE] Invalid label, skipped.")

                time.sleep(args.interval_sec)
            if not args.loop:
                break

    print(f"[SIM] Logs at {args.out_csv}, overrides at {args.override_csv}")
    print(f"[SIM] Retrain queue at {args.queue_dir}")

if __name__ == "__main__":
    main()
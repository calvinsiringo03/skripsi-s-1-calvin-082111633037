# -*- coding: utf-8 -*-
"""
Evaluasi Model Klasifikasi Stratified 5-Fold Cross-Validation
Mengevaluasi satu skenario eksperimen (Fold 1-5) pada:
- In-Domain    : CRC-VAL (7.180 citra)
- Cross-Domain : Kather-16 (4.375 citra)

Keluaran:
1. kfold_summary_metrics.csv : Rekap Accuracy & Macro F1 per fold + Mean ± SD (ddof=1) & Min-Max
2. per_class_crc_val.csv     : Evaluasi per kelas rata-rata 5 fold (In-Domain)
3. per_class_kather_16.csv   : Evaluasi per kelas rata-rata 5 fold (Cross-Domain)
4. cm_fold1_*.png            : Heatmap Confusion Matrix Fold 1 (opsional untuk model terbaik)
"""

import gc
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import timm
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm


# =============================================================================
# 1. KONFIGURASI EKSPERIMEN (Sesuaikan untuk Setiap Folder Eksperimen)
# =============================================================================
@dataclass
class EvalConfig:
    experiment_name: str = "lambda_15_best"
    # Pilihan backbone: "convnextv2_tiny", "resnet18", atau "resnet50"
    model_name: str = "convnextv2_tiny"

    # Folder eksperimen yang berisi subfolder fold_1 s.d. fold_5
    checkpoint_dir: str = r"G:\My Drive\SIRL3D_Workspace\checkpoints\phase2_training\lambda15"
    stage_subfolder: str = "stage2_ft"
    folds: tuple = (1, 2, 3, 4, 5)

    # Path dataset uji (sesuaikan jika memakai data hasil stain normalization Macenko/Vahadane)
    crc_val_dir: str = r"C:\Calvin_082111633037\testing\CRC-VAL"
    kather_16_dir: str = r"C:\Calvin_082111633037\testing\KATHER-2016"

    # Folder tujuan penyimpanan laporan CSV dan gambar CM
    output_dir: str = r"G:\My Drive\SIRL3D_Workspace\results\evaluation\04_consistency_loss\lambda_15_best"
    save_fold1_cm: bool = True  # Set True khusus untuk model terbaik (Gambar 4.10 & 4.11)

    class_names: tuple = ("TUM", "STR", "LYM", "DEB", "ADI", "BACK", "NORM")
    input_size: int = 224
    batch_size: int = 64
    num_workers: int = 2
    use_amp: bool = True


# =============================================================================
# 2. DATASET & DATALOADER PENGUJIAN
# =============================================================================
class HistopathologyTestDataset(Dataset):
    VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

    def __init__(self, root_dir: str, class_names: tuple, input_size: int):
        self.root = Path(root_dir).expanduser().resolve()
        self.image_paths, self.labels = [], []

        for class_idx, class_name in enumerate(class_names):
            class_dir = self.root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Folder kelas '{class_name}' tidak ditemukan: {class_dir}")

            files = sorted(
                p for p in class_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in self.VALID_EXTENSIONS
            )
            self.image_paths.extend(str(p) for p in files)
            self.labels.extend([class_idx] * len(files))

        self.transform = transforms.Compose([
            transforms.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        with Image.open(self.image_paths[idx]) as img:
            return self.transform(img.convert("RGB")), self.labels[idx]


def build_test_loader(data_dir: str, cfg: EvalConfig) -> DataLoader:
    dataset = HistopathologyTestDataset(data_dir, cfg.class_names, cfg.input_size)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                      num_workers=cfg.num_workers, pin_memory=True)


# =============================================================================
# 3. PEMUATAN MODEL & INFERENSI
# =============================================================================
def load_fold_model(ckpt_path: Path, cfg: EvalConfig, device: torch.device) -> torch.nn.Module:
    model = timm.create_model(cfg.model_name, pretrained=False,
                              num_classes=len(cfg.class_names), drop_path_rate=0.0)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("model", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def run_inference(model: torch.nn.Module, loader: DataLoader,
                  device: torch.device, use_amp: bool, desc: str) -> tuple:
    all_true, all_pred = [], []
    amp_enabled = use_amp and (device.type == "cuda")

    for images, labels in tqdm(loader, desc=desc, dynamic_ncols=True):
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(images)
        all_pred.append(torch.argmax(logits, dim=1).cpu().numpy())
        all_true.append(labels.numpy())

    return np.concatenate(all_true), np.concatenate(all_pred)


# =============================================================================
# 4. PERHITUNGAN METRIK, AGREGASI 5-FOLD & CONFUSION MATRIX
# =============================================================================
def compute_fold_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                         fold_num: int, class_names: tuple) -> dict:
    labels_idx = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    supports = cm.sum(axis=1)
    per_class_acc = np.divide(np.diag(cm), supports, out=np.zeros(len(class_names)), where=(supports != 0))
    per_class_f1 = f1_score(y_true, y_pred, labels=labels_idx, average=None, zero_division=0)

    return {
        "fold": fold_num,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_acc": per_class_acc,
        "per_class_f1": per_class_f1,
        "supports": supports,
        "cm": cm,
    }


def summarize_kfold(records: list, class_names: tuple) -> dict:
    ddof = 1 if len(records) > 1 else 0

    def agg(vals):
        arr = np.asarray(vals, dtype=float)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=ddof)),
                "min": float(arr.min()), "max": float(arr.max())}

    acc_mat = np.stack([r["per_class_acc"] for r in records], axis=0)
    f1_mat = np.stack([r["per_class_f1"] for r in records], axis=0)
    supports = records[0]["supports"]

    per_class = {
        name: {
            "acc": agg(acc_mat[:, idx]),
            "f1": agg(f1_mat[:, idx]),
            "support": int(supports[idx]),
        }
        for idx, name in enumerate(class_names)
    }

    return {
        "per_fold": [{"fold": r["fold"], "accuracy": r["accuracy"], "macro_f1": r["macro_f1"]} for r in records],
        "overall": {
            "accuracy": agg([r["accuracy"] for r in records]),
            "macro_f1": agg([r["macro_f1"] for r in records]),
        },
        "per_class": per_class,
        "total_support": int(supports.sum()),
    }


def build_summary_df(crc_sum: dict, kather_sum: dict) -> pd.DataFrame:
    rows = []
    for c, k in zip(crc_sum["per_fold"], kather_sum["per_fold"]):
        rows.append({
            "Fold": f"Fold {c['fold']}",
            "CRC_Acc(%)": f"{c['accuracy']*100:.2f}",
            "CRC_Macro_F1(%)": f"{c['macro_f1']*100:.2f}",
            "Kather_Acc(%)": f"{k['accuracy']*100:.2f}",
            "Kather_Macro_F1(%)": f"{k['macro_f1']*100:.2f}",
        })

    c_ov, k_ov = crc_sum["overall"], kather_sum["overall"]
    fmt_ms = lambda d: f"{d['mean']*100:.2f} ± {d['std']*100:.2f}"
    fmt_mm = lambda d: f"{d['min']*100:.2f}-{d['max']*100:.2f}"

    rows.append({
        "Fold": "MEAN ± SD (%)",
        "CRC_Acc(%)": fmt_ms(c_ov["accuracy"]),
        "CRC_Macro_F1(%)": fmt_ms(c_ov["macro_f1"]),
        "Kather_Acc(%)": fmt_ms(k_ov["accuracy"]),
        "Kather_Macro_F1(%)": fmt_ms(k_ov["macro_f1"]),
    })
    rows.append({
        "Fold": "MIN-MAX (%)",
        "CRC_Acc(%)": fmt_mm(c_ov["accuracy"]),
        "CRC_Macro_F1(%)": fmt_mm(c_ov["macro_f1"]),
        "Kather_Acc(%)": fmt_mm(k_ov["accuracy"]),
        "Kather_Macro_F1(%)": fmt_mm(k_ov["macro_f1"]),
    })
    return pd.DataFrame(rows)


def build_per_class_df(summary: dict, class_names: tuple) -> pd.DataFrame:
    rows = []
    for name in class_names:
        item = summary["per_class"][name]
        rows.append({
            "Class": name,
            "Acc_Mean(%)": round(item["acc"]["mean"] * 100, 2),
            "Acc_SD(%)": round(item["acc"]["std"] * 100, 2),
            "F1_Mean(%)": round(item["f1"]["mean"] * 100, 2),
            "F1_SD(%)": round(item["f1"]["std"] * 100, 2),
            "Support": item["support"],
        })

    ov = summary["overall"]
    rows.append({
        "Class": "Overall (Acc / Macro F1)",
        "Acc_Mean(%)": round(ov["accuracy"]["mean"] * 100, 2),
        "Acc_SD(%)": round(ov["accuracy"]["std"] * 100, 2),
        "F1_Mean(%)": round(ov["macro_f1"]["mean"] * 100, 2),
        "F1_SD(%)": round(ov["macro_f1"]["std"] * 100, 2),
        "Support": summary["total_support"],
    })
    return pd.DataFrame(rows)


def plot_confusion_matrix(cm: np.ndarray, class_names: tuple, title: str, save_path: Path) -> None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(title, fontsize=13)
    plt.ylabel("True Label", fontsize=11)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# =============================================================================
# 5. EKSEKUSI UTAMA
# =============================================================================
def main() -> None:
    cfg = EvalConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_root = Path(cfg.checkpoint_dir).expanduser().resolve()
    out_dir = Path(cfg.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    crc_loader = build_test_loader(cfg.crc_val_dir, cfg)
    kather_loader = build_test_loader(cfg.kather_16_dir, cfg)

    crc_records, kather_records = [], []

    for fold_num in cfg.folds:
        ckpt_path = ckpt_root / f"fold_{fold_num}" / cfg.stage_subfolder / "best_model.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt_path}")

        model = load_fold_model(ckpt_path, cfg, device)

        y_true_crc, y_pred_crc = run_inference(model, crc_loader, device, cfg.use_amp, f"F{fold_num} | CRC-VAL")
        crc_rec = compute_fold_metrics(y_true_crc, y_pred_crc, fold_num, cfg.class_names)
        crc_records.append(crc_rec)

        y_true_kat, y_pred_kat = run_inference(model, kather_loader, device, cfg.use_amp, f"F{fold_num} | Kather-16")
        kat_rec = compute_fold_metrics(y_true_kat, y_pred_kat, fold_num, cfg.class_names)
        kather_records.append(kat_rec)

        if cfg.save_fold1_cm and fold_num == 1:
            plot_confusion_matrix(
                crc_rec["cm"], cfg.class_names,
                f"[{cfg.experiment_name}] Confusion Matrix - CRC-VAL (In-Domain) | Fold 1",
                out_dir / "cm_fold1_crc_val.png",
            )
            plot_confusion_matrix(
                kat_rec["cm"], cfg.class_names,
                f"[{cfg.experiment_name}] Confusion Matrix - Kather-16 (Cross-Domain) | Fold 1",
                out_dir / "cm_fold1_kather_16.png",
            )

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    crc_summary = summarize_kfold(crc_records, cfg.class_names)
    kather_summary = summarize_kfold(kather_records, cfg.class_names)

    summary_df = build_summary_df(crc_summary, kather_summary)
    summary_df.to_csv(out_dir / "kfold_summary_metrics.csv", index=False, encoding="utf-8-sig")
    build_per_class_df(crc_summary, cfg.class_names).to_csv(out_dir / "per_class_crc_val.csv", index=False, encoding="utf-8-sig")
    build_per_class_df(kather_summary, cfg.class_names).to_csv(out_dir / "per_class_kather_16.csv", index=False, encoding="utf-8-sig")

    print(f"\n=== HASIL EVALUASI 5-FOLD: {cfg.experiment_name} ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
# Evaluasi Model Klasifikasi Lintas-Domain (Stratified 5-Fold Cross-Validation)

Direktori ini memuat skrip evaluasi dan rekapitulasi hasil pengujian seluruh skenario eksperimen pada dua dataset terpisah:

- **In-Domain:** `CRC-VAL` (7.180 citra, 7 kelas hasil _label mapping_).
- **Lintas-Domain (Zero-Shot):** `Kather-16` (4.375 citra, 625 citra per kelas).

Seluruh metrik **Accuracy (Acc)** dan **Macro F1-Score (F1)** dilaporkan sebagai rata-rata lintas lima _fold_ beserta _sample standard deviation_ ($\pm \text{SD}$, `ddof=1`) serta rentang nilai terendah hingga tertinggi (**Min-Max**).

## Struktur Direktori

- [`evaluate_5fold.py`](./evaluate_5fold.py): Skrip evaluasi seragam untuk satu folder eksperimen 5-Fold CV. Cukup sesuaikan parameter `model_name`, `checkpoint_dir`, serta _path_ dataset uji pada kelas `EvalConfig`.
- [`01_baseline_backbone/`](./01_baseline_backbone/): Pengujian _baseline_ arsitektur CNN (`resnet50`, `resnet18`, `convnextv2_tiny`).
- [`02_ssl_pretraining/`](./02_ssl_pretraining/): Perbandingan inisialisasi bobot ImageNet dan SSL MoCoV2 (`imagenet`, `ssl_mocov2_p10`, `ssl_mocov2_p05`).
- [`03_stain_method/`](./03_stain_method/): Perbandingan _stain normalization_ dan augmentasi warna (`sn_macenko`, `sn_vahadane`, `randstainna`).
- [`04_consistency_loss/`](./04_consistency_loss/): Pengujian variasi bobot $\lambda$ pada _Normalized Feature Consistency Loss_ (`lambda_00_ce` hingga `lambda_20`, termasuk _confusion matrix_ model terbaik pada `lambda_15_best`).

Setiap subfolder eksperimen memuat 3 berkas inti: `kfold_summary_metrics.csv`, `per_class_crc_val.csv`, dan `per_class_kather_16.csv`.

---

## Ringkasan Progres Kerangka Kerja (Macro F1-Score)

Grafik berikut merangkum peningkatan bertahap **Macro F1-Score** dari _baseline_ ConvNeXt V2-Tiny hingga integrasi penuh seluruh komponen strategi _Domain Generalization_:

```mermaid
xychart-beta
    title "Progres Macro F1-Score per Tahap Pengembangan (%)"
    x-axis ["Baseline", "+ SSL (p=0.5)", "+ RandStainNA", "+ Cons (λ=1.5)"]
    y-axis "Macro F1-Score (%)" 82 --> 98
    bar [84.50, 95.24, 95.70, 95.98]
    line [87.58, 88.49, 88.82, 89.01]
```

> _Keterangan grafik: **Batang (Bar)** = In-Domain CRC-VAL | **Garis (Line)** = Lintas-Domain Kather-16._

---

## 1. Evaluasi Baseline Arsitektur Backbone (Subbab 4.6.1)

| Arsitektur Backbone  | In-Domain Acc ± SD (%) | In-Domain F1 ± SD (%) | Lintas-Domain Acc ± SD (%) | Lintas-Domain F1 ± SD (%) |
| :------------------- | :--------------------: | :-------------------: | :------------------------: | :-----------------------: |
| ResNet-50            |      70,58 ± 1,76      |     68,12 ± 2,19      |        67,22 ± 0,75        |       67,24 ± 0,93        |
| ResNet-18            |      76,64 ± 0,68      |     75,67 ± 0,95      |        78,83 ± 0,31        |       78,77 ± 0,31        |
| **ConvNeXt V2-Tiny** |    **84,53 ± 0,98**    |   **84,50 ± 1,43**    |      **87,88 ± 0,19**      |     **87,58 ± 0,22**      |

```mermaid
xychart-beta
    title "Perbandingan Macro F1-Score Baseline Backbone (%)"
    x-axis ["ResNet-50", "ResNet-18", "ConvNeXt V2-Tiny"]
    y-axis "Macro F1-Score (%)" 60 --> 92
    bar [68.12, 75.67, 84.50]
    line [67.24, 78.77, 87.58]
```

> _Keterangan grafik: **Batang (Bar)** = In-Domain CRC-VAL | **Garis (Line)** = Lintas-Domain Kather-16._

## 2. Evaluasi Inisialisasi Self-Supervised Pre-Training (Subbab 4.6.2)

| Bobot Awal               | In-Domain Acc ± SD (%) | In-Domain F1 ± SD (%) | Lintas-Domain Acc ± SD (%) | Lintas-Domain F1 ± SD (%) |
| :----------------------- | :--------------------: | :-------------------: | :------------------------: | :-----------------------: |
| ImageNet                 |      83,61 ± 1,29      |     83,90 ± 1,70      |        87,26 ± 0,23        |       87,04 ± 0,24        |
| SSL MoCoV2 ($p=1,0$)     |      87,81 ± 0,49      |     87,98 ± 0,62      |        87,31 ± 0,12        |       87,13 ± 0,13        |
| **SSL MoCoV2 ($p=0,5$)** |    **95,00 ± 0,12**    |   **95,24 ± 0,12**    |      **88,60 ± 0,17**      |     **88,49 ± 0,17**      |

```mermaid
xychart-beta
    title "Pengaruh Inisialisasi Bobot terhadap Macro F1-Score (%)"
    x-axis ["ImageNet", "SSL (p=1.0)", "SSL (p=0.5)"]
    y-axis "Macro F1-Score (%)" 80 --> 98
    bar [83.90, 87.98, 95.24]
    line [87.04, 87.13, 88.49]
```

> _Keterangan grafik: **Batang (Bar)** = In-Domain CRC-VAL | **Garis (Line)** = Lintas-Domain Kather-16._

## 3. Evaluasi Augmentasi Warna RandStainNA (Subbab 4.6.3)

| Metode Penanganan Warna | In-Domain Acc ± SD (%) | In-Domain F1 ± SD (%) | Lintas-Domain Acc ± SD (%) | Lintas-Domain F1 ± SD (%) |
| :---------------------- | :--------------------: | :-------------------: | :------------------------: | :-----------------------: |
| Macenko                 |      94,26 ± 0,08      |     94,45 ± 0,09      |        84,89 ± 0,20        |       84,69 ± 0,20        |
| Vahadane                |      95,60 ± 0,10      |   **95,78 ± 0,10**    |        87,23 ± 0,09        |       87,18 ± 0,08        |
| **RandStainNA**         |    **95,67 ± 0,07**    |     95,70 ± 0,07      |      **88,91 ± 0,11**      |     **88,82 ± 0,10**      |

```mermaid
xychart-beta
    title "Stain Normalization vs RandStainNA pada Macro F1-Score (%)"
    x-axis ["Macenko", "Vahadane", "RandStainNA"]
    y-axis "Macro F1-Score (%)" 82 --> 98
    bar [94.45, 95.78, 95.70]
    line [84.69, 87.18, 88.82]
```

> _Keterangan grafik: **Batang (Bar)** = In-Domain CRC-VAL | **Garis (Line)** = Lintas-Domain Kather-16._

## 4. Evaluasi Normalized Feature Consistency Loss (Subbab 4.6.4)

| Nilai Bobot ($\lambda$)    | In-Domain Acc ± SD (%) | In-Domain F1 ± SD (%) | Lintas-Domain Acc ± SD (%) | Lintas-Domain F1 ± SD (%) |
| :------------------------- | :--------------------: | :-------------------: | :------------------------: | :-----------------------: |
| 0,0 (_Cross-Entropy only_) |      95,67 ± 0,07      |     95,70 ± 0,07      |        88,91 ± 0,11        |       88,82 ± 0,10        |
| 0,1                        |      95,72 ± 0,09      |     95,76 ± 0,09      |        88,85 ± 0,04        |       88,77 ± 0,03        |
| 0,3                        |      95,80 ± 0,08      |     95,86 ± 0,08      |        88,87 ± 0,11        |       88,81 ± 0,11        |
| 0,5                        |      95,78 ± 0,07      |     95,85 ± 0,04      |        88,92 ± 0,09        |       88,86 ± 0,08        |
| 0,7                        |      95,83 ± 0,07      |     95,89 ± 0,05      |        88,96 ± 0,09        |       88,91 ± 0,08        |
| 1,0                        |      95,86 ± 0,04      |     95,93 ± 0,02      |        88,99 ± 0,12        |       88,95 ± 0,12        |
| **1,5 (Model Terbaik)**    |    **95,91 ± 0,06**    |   **95,98 ± 0,08**    |      **89,05 ± 0,12**      |     **89,01 ± 0,13**      |
| 2,0                        |    **96,02 ± 0,09**    |   **96,08 ± 0,10**    |        89,05 ± 0,13        |       89,02 ± 0,14        |

```mermaid
xychart-beta
    title "Tren Lintas-Domain Kather-16 terhadap Bobot λ (%)"
    x-axis ["0.0", "0.1", "0.3", "0.5", "0.7", "1.0", "1.5", "2.0"]
    y-axis "Skor (%)" 88.6 --> 89.2
    bar [88.91, 88.85, 88.87, 88.92, 88.96, 88.99, 89.05, 89.05]
    line [88.82, 88.77, 88.81, 88.86, 88.91, 88.95, 89.01, 89.02]
```

> _Keterangan grafik: **Batang (Bar)** = Accuracy | **Garis (Line)** = Macro F1-Score. Terlihat peningkatan konsisten dari $\lambda=0,5$ hingga titik optimal $\lambda=1,5$, lalu mulai jenuh pada $\lambda=2,0$._

```mermaid
xychart-beta
    title "Tren In-Domain CRC-VAL terhadap Bobot λ (%)"
    x-axis ["0.0", "0.1", "0.3", "0.5", "0.7", "1.0", "1.5", "2.0"]
    y-axis "Skor (%)" 95.5 --> 96.2
    bar [95.67, 95.72, 95.80, 95.78, 95.83, 95.86, 95.91, 96.02]
    line [95.70, 95.76, 95.86, 95.85, 95.89, 95.93, 95.98, 96.08]
```

> _Keterangan grafik: **Batang (Bar)** = Accuracy | **Garis (Line)** = Macro F1-Score. Performa in-domain terus meningkat hingga $\lambda=2,0$, menandakan kecenderungan spesialisasi terhadap distribusi domain sumber._

---

## 5. Confusion Matrix Model Terbaik ($\lambda = 1,5$, Representasi Fold 1)

### In-Domain (CRC-VAL)

![Confusion Matrix In-Domain](./04_consistency_loss/lambda_15_best/fold_1/cm_crc_val.png)

### Lintas-Domain (Kather-16)

![Confusion Matrix Cross-Domain](./04_consistency_loss/lambda_15_best/fold_1/cm_kather_16.png)

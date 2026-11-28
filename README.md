<div align="center">

# Klasifikasi Jaringan Kanker Kolorektal Lintas-Domain Menggunakan ConvNeXt Berbasis Self-Supervised Learning dan Regularisasi Konsistensi Representasi

[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Backbone](https://img.shields.io/badge/Backbone-ConvNeXt%20V2--Tiny-0A66C2)](https://github.com/huggingface/pytorch-image-models)
[![SSL](https://img.shields.io/badge/Pre--Training-MoCoV2%20(InfoNCE)-6f42c1)](#alur-metodologi)
[![Validation](https://img.shields.io/badge/Validasi-Stratified%205--Fold%20CV-2ea44f)](#sorotan-hasil-utama)
[![Task](https://img.shields.io/badge/Domain%20Generalization-Histopatologi%20H%26E-f59e0b)](#ringkasan-penelitian)

**Repositori Resmi Kode Program, Konfigurasi, dan Keluaran Eksperimen Skripsi**  
Program Studi S-1 Sistem Informasi, Fakultas Sains dan Teknologi, Universitas Airlangga (2026)

[Ringkasan](#-ringkasan-penelitian) •
[Alur Metodologi](#-alur-metodologi) •
[Hasil Utama](#-sorotan-hasil-utama) •
[Struktur Direktori](#-struktur-direktori-repositori) •
[Dataset](#-dataset-dan-lingkungan-komputasi) •
[Identitas](#-identitas-peneliti)

</div>

---

## Ringkasan Penelitian

Klasifikasi citra histopatologi jaringan kanker kolorektal menggunakan *deep learning* rentan mengalami penurunan akurasi akibat ***domain shift*** yang dipicu oleh perbedaan protokol pewarnaan *Hematoxylin and Eosin* (H&E) serta spesifikasi pemindai (*scanner*) antarinstitusi medis.

Penelitian ini mengembangkan strategi ***Domain Generalization*** tanpa normalisasi warna saat pengujian (*test-time stain normalization*) dengan mengintegrasikan tiga komponen utama pada *backbone* **ConvNeXt V2-Tiny**:

1. **Self-Supervised Pre-Training (MoCoV2):** Mempelajari representasi morfologi dasar jaringan dari **402.205 *patch* tanpa label** hasil ekstraksi 50 *Whole Slide Image* (WSI) TCGA menggunakan *contrastive learning* dan *InfoNCE Loss*.
2. **Stain Augmentation (RandStainNA):** Memperkaya variasi pewarnaan data latih secara realistis berdasarkan parameter statistik ruang warna LAB untuk melatih fitur yang invarian terhadap pewarnaan.
3. **Normalized Feature Consistency Loss ($\mathcal{L}_{cons}$):** Mengunci keselarasan arah vektor fitur antara citra asli dan citra teraugmentasi warna pada skema *shared-weights* **Siamese Network** berbasis *L2-normalization* dan *cosine distance* ($\mathcal{L}_{total} = \mathcal{L}_{CE} + \lambda\mathcal{L}_{cons}$, optimal pada $\lambda = 1,5$).

---

## Alur Metodologi

```mermaid
flowchart LR
    A["50 WSI TCGA<br/>(Unlabeled)"] -->|"Grid Patching 20x<br/>& Filtrasi Kualitas"| B["402.205 Patch<br/>(224x224 px)"]
    B -->|"MoCoV2 + InfoNCE<br/>RandStainNA (p=0.5)"| C["Bobot SSL<br/>convnext_v2_tiny_ssl.pth"]
    D["100.000 Patch NCT-CRC<br/>(7 Kelas)"] -->|"Stratified 5-Fold CV<br/>80k Train / 20k Val"| E["Siamese Network<br/>Stage 1: Linear Probing<br/>Stage 2: Full Fine-Tuning"]
    C --> E
    E -->|"Multi-Objective Loss<br/>L_CE + 1.5 L_cons"| F["Model Terbaik<br/>(5 Fold Terlatih)"]
    F -->|"Evaluasi In-Domain"| G["CRC-VAL<br/>(7.180 citra)"]
    F -->|"Evaluasi Zero-Shot<br/>Lintas-Domain"| H["Kather-16<br/>(4.375 citra)"]
```

---

## Sorotan Hasil Utama

Seluruh skenario klasifikasi dievaluasi menggunakan skema **Stratified 5-Fold Cross-Validation** ($K=5$, `random_state = 42`) dan dilaporkan dalam rata-rata $\pm$ standar deviasi (*sample SD*, `ddof = 1`).

| Tahap Pengembangan Model | In-Domain CRC-VAL Acc (%) | In-Domain CRC-VAL F1 (%) | Lintas-Domain Kather-16 Acc (%) | Lintas-Domain Kather-16 F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline ConvNeXt V2-Tiny | 84,53 ± 0,98 | 84,50 ± 1,43 | 87,88 ± 0,19 | 87,58 ± 0,22 |
| + SSL MoCoV2 ($p=0,5$) | 95,00 ± 0,12 | 95,24 ± 0,12 | 88,60 ± 0,17 | 88,49 ± 0,17 |
| + Augmentasi RandStainNA ($\lambda=0,0$) | 95,67 ± 0,07 | 95,70 ± 0,07 | 88,91 ± 0,11 | 88,82 ± 0,10 |
| **+ Consistency Loss ($\lambda=1,5$, Model Terbaik)** | **95,91 ± 0,06** | **95,98 ± 0,08** | **89,05 ± 0,12** | **89,01 ± 0,13** |

```mermaid
xychart-beta
    title "Peningkatan Macro F1-Score per Tahap Pengembangan (%)"
    x-axis ["Baseline", "+ SSL (p=0.5)", "+ RandStainNA", "+ Cons (λ=1.5)"]
    y-axis "Macro F1-Score (%)" 82 --> 98
    bar [84.50, 95.24, 95.70, 95.98]
    line [87.58, 88.49, 88.82, 89.01]
```

> *Keterangan grafik: **Batang (Bar)** = In-Domain CRC-VAL | **Garis (Line)** = Lintas-Domain Kather-16.*

<details>
<summary><b>Perbandingan Kinerja dengan Penelitian Terdahulu (Klik untuk membuka)</b></summary>

<br>

| Skenario Pengujian | Penelitian Ini (%) | Shen et al. (2022) (%) | Raza et al. (2024) (%) | Vuong et al. (2023) (%) |
| :--- | :---: | :---: | :---: | :---: |
| **NCT-CRC ke CRC-VAL** (In-Domain) | **95,91 (95,98)** | 94,66 (92,50) | - | - |
| **NCT-CRC ke Kather-16** (Lintas-Domain) | **89,05 (89,01)** | - | 87,80 (87,70) | 86,80 (86,50) |

*Format nilai: Akurasi (Macro F1-Score).*

</details>

---

## Struktur Direktori Repositori

Setiap direktori disusun berurutan sesuai tahapan eksperimen dan penomoran lampiran penelitian:

| Direktori | Tahapan | Deskripsi Singkat |
| :--- | :--- | :--- |
| [**`Lampiran_1_Ekstraksi_WSI`**](./Lampiran_1_Ekstraksi_WSI) | Prapemrosesan WSI | Sintaks pemotongan 50 WSI TCGA (20x, $224\times224$ px) dengan `tiatoolbox`, filtrasi kualitas jaringan (HSV & Laplacian blur), serta metadata kelolosan 402.205 *patch*. |
| [**`Lampiran_2_RandStainNA`**](./Lampiran_2_RandStainNA) | Statistik Warna LAB | Sintaks ekstraksi parameter distribusi warna LAB dan berkas konfigurasi `.yaml` untuk dataset TCGA dan NCT-CRC (mengecualikan kelas `BACK`). |
| [**`Lampiran_3_PreTraining_MoCoV2`**](./Lampiran_3_PreTraining_MoCoV2) | Self-Supervised Learning | Sintaks *dual-encoder* MoCoV2 pada ConvNeXt V2-Tiny ($K=65.536$, $m=0,999$, $\tau=0,2$), *InfoNCE Loss*, serta log konvergensi 50 *epoch* (`Loss = 6,4855`). |
| [**`Lampiran_4_Pelatihan_Klasifikasi`**](./Lampiran_4_Pelatihan_Klasifikasi) | Pelatihan 5-Fold LP-FT | Sintaks pelatihan *Stratified 5-Fold* dua tahap (*Linear Probing* & *Full Fine-Tuning*), transformasi spasial sinkron, *Normalized Feature Consistency Loss* ($\lambda=1,5$), rekap validasi 5 fold, dan riwayat per *epoch*. |
| [**`Lampiran_5_Evaluasi_Model`**](./Lampiran_5_Evaluasi_Model) | Evaluasi & Ablasi | Skrip evaluasi 5-Fold seragam (`evaluate_5fold.py`), rekap seluruh eksperimen ablasi (Baseline, SSL, Stain Method, variasi $\lambda$), grafik perbandingan, serta *confusion matrix* model terbaik. |

---

## Dataset dan Lingkungan Komputasi

<details>
<summary><b>Ringkasan 4 Dataset yang Digunakan (Klik untuk membuka)</b></summary>

<br>

| Dataset | Format Awal | Jumlah Data | Status Label | Peran | Sumber |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **TCGA-COAD & TCGA-READ** | WSI (`.dcm`) | 50 WSI $\rightarrow$ 402.205 *patch* | *Unlabeled* | *Self-Supervised Pre-Training* | [IDC Portal](https://portal.imaging.datacommons.cancer.gov) |
| **NCT-CRC-HE-100K-NONORM** | Patch ($224\times224$) | 100.000 citra | 9 $\rightarrow$ 7 Kelas | *Training* & *Validation* (5-Fold) | [Zenodo 1214456](https://zenodo.org/records/1214456) |
| **CRC-VAL-HE-7K** | Patch ($224\times224$) | 7.180 citra | 9 $\rightarrow$ 7 Kelas | Pengujian *In-Domain* | [Zenodo 1214456](https://zenodo.org/records/1214456) |
| **Kather-16** | Patch ($150\times150 \rightarrow 224\times224$) | 5.000 $\rightarrow$ 4.375 citra | 8 $\rightarrow$ 7 Kelas | Pengujian Lintas-Domain (*Zero-Shot*) | [Zenodo 53169](https://zenodo.org/records/53169) |

</details>

<details>
<summary><b>Skema Label Mapping Lintas-Domain 7 Kelas (Klik untuk membuka)</b></summary>

<br>

| Indeks | Label Akhir | Kelas NCT-CRC / CRC-VAL | Kelas Kather-16 | Penyesuaian |
| :---: | :---: | :---: | :---: | :--- |
| 0 | **TUM** | `TUM` | `01_TUMOR` | Pemetaan langsung |
| 1 | **STR** | `STR`, `MUS` | `02_STROMA` | Gabung `MUS` ke `STR` |
| 2 | **LYM** | `LYM` | `04_LYMPHO` | Pemetaan langsung |
| 3 | **DEB** | `DEB`, `MUC` | `05_DEBRIS` | Gabung `MUC` ke `DEB` |
| 4 | **ADI** | `ADI` | `07_ADIPOSE` | Pemetaan langsung |
| 5 | **BACK** | `BACK` | `08_EMPTY` | Pemetaan langsung |
| 6 | **NORM** | `NORM` | `06_MUCOSA` | Pemetaan langsung |
| - | *Dihapus* | - | `03_COMPLEX` | Dieliminasi (campuran tumor-stroma) |

</details>

<details>
<summary><b>Spesifikasi Perangkat Keras & Pustaka Utama (Klik untuk membuka)</b></summary>

<br>

- **GPU:** NVIDIA GeForce RTX 3070 (8 GB VRAM)
- **CPU:** Intel Core i7-12700 (12th Gen)
- **RAM:** 32,0 GB DDR5
- **Pustaka Inti:** `PyTorch`, `timm`, `torchvision`, `torchmetrics`, `tiatoolbox`, `scikit-learn`, `OpenCV`, `RandStainNA`, `matplotlib`, `seaborn`

</details>

---

## Identitas Peneliti

| Keterangan | Detail |
| :--- | :--- |
| **Penyusun** | Calvin Immanuel Siringoringo |
| **NIM** | 082111633037 |
| **Program Studi** | S-1 Sistem Informasi, Departemen Matematika, Fakultas Sains dan Teknologi |
| **Institusi** | Universitas Airlangga, Surabaya (2026) |
| **Dosen Pembimbing I** | Drs. Eto Wuryanto, DEA. |
| **Dosen Pembimbing II** | Indah Werdiningsih, S.Si., M.Kom. |

<details>
<summary><b>Sitasi Penelitian / BibTeX (Klik untuk membuka)</b></summary>

```bibtex
@thesis{siringoringo2026colorectal,
  author  = {Siringoringo, Calvin Immanuel},
  title   = {Klasifikasi Jaringan Kanker Kolorektal Lintas-Domain Menggunakan ConvNeXt Berbasis Self-Supervised Learning dan Regularisasi Konsistensi Representasi},
  school  = {Program Studi S-1 Sistem Informasi, Fakultas Sains dan Teknologi, Universitas Airlangga},
  year    = {2026},
  address = {Surabaya, Indonesia}
}
```

</details>

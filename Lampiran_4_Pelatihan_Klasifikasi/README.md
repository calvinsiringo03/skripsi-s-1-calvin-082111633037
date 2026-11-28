# Lampiran 4: Pelatihan Model Klasifikasi (Stratified 5-Fold Cross-Validation)

Direktori ini memuat kode program dan riwayat pelatihan model klasifikasi tujuh kelas jaringan kanker kolorektal menggunakan arsitektur **ConvNeXt V2-Tiny** berinisialisasi bobot **SSL MoCoV2** (`convnext_v2_tiny_ssl.pth`), skema _shared-weights_ **Siamese Network**, augmentasi warna **RandStainNA**, serta regularisasi **Normalized Feature Consistency Loss** ($`\mathcal{L}_{cons}`$) pada bobot optimal $\lambda = 1,5$. Pelatihan dieksekusi melalui tahapan _Linear Probing_ (Stage 1) dan _Full Fine-Tuning_ (Stage 2) pada 100.000 citra **NCT-CRC** menggunakan skema **Stratified 5-Fold Cross-Validation** ($K = 5$, `random_state = 42`).

## Daftar Berkas

1. [`train_classification_siamese.py`](./train_classification_siamese.py): Skrip utama pelatihan dua tahap (_Automated Two-Stage LP-FT_) berbasis Stratified 5-Fold Cross-Validation dengan transformasi spasial sinkron (`torch.cat` dan `torch.split`), _Dual Cross-Entropy Loss_ ($`\mathcal{L}_{CE}`$), dan _Normalized Feature Consistency Loss_ ($`\mathcal{L}_{cons}`$).
2. [`kfold_summary.csv`](./kfold_summary.csv): Rekapitulasi capaian validasi terbaik (Epoch, Akurasi, Macro F1-Score, dan Loss) untuk seluruh lima _fold_ beserta nilai rata-rata dan standar deviasi.
3. [`history/`](./history/): Log riwayat pelatihan dan validasi per _epoch_ pada tahap _Linear Probing_ (`stage1_lp_history.csv`) dan _Full Fine-Tuning_ (`stage2_ft_history.csv`) untuk Fold 1 hingga Fold 5.
4. [`plot_training_curves.py`](./plot_training_curves.py): Skrip visualisasi kurva dinamika fungsi _loss_ ($`\mathcal{L}_{total}, \mathcal{L}_{CE}, \mathcal{L}_{cons}`$) dan progres _Macro F1-Score_ lintas tahap.

## Ringkasan Konfigurasi Pelatihan

| Parameter                             |                Tahap 1: Linear Probing (LP)                 |               Tahap 2: Full Fine-Tuning (FT)                |
| :------------------------------------ | :---------------------------------------------------------: | :---------------------------------------------------------: |
| **Skema Validasi**                    | Stratified 5-Fold CV (80.000 Train / 20.000 Val per _fold_) | Stratified 5-Fold CV (80.000 Train / 20.000 Val per _fold_) |
| **Inisialisasi Bobot**                |                 `convnext_v2_tiny_ssl.pth`                  |           `best_model.pth` (hasil LP tiap _fold_)           |
| **Status Parameter Backbone**         |             _Frozen_ (`requires_grad = False`)              |             _Unfrozen_ (`requires_grad = True`)             |
| **Optimizer & Weight Decay**          |                AdamW (`weight_decay = 0,05`)                |                AdamW (`weight_decay = 0,05`)                |
| **Base Learning Rate**                |                    $5,00 \times 10^{-4}$                    |                    $1,00 \times 10^{-6}$                    |
| **Min Learning Rate**                 |                    $1,00 \times 10^{-5}$                    |                    $1,00 \times 10^{-7}$                    |
| **Layer-wise LR Decay**               |                             1,0                             |                             0,9                             |
| **Koefisien Konsistensi ($\lambda$)** |                             1,5                             |                             1,5                             |
| **Maksimum Epoch & Early Stopping**   |                 10 _epoch_ (`patience = 3`)                 |                 10 _epoch_ (`patience = 3`)                 |

## Rekapitulasi Capaian Validasi 5-Fold ($\lambda = 1,5$)

|        Fold        | LP Best Epoch |  LP Val Acc (%)  |  LP Val F1 (%)   |    LP Val Loss    | FT Best Epoch |  FT Val Acc (%)  |  FT Val F1 (%)   |    FT Val Loss    |
| :----------------: | :-----------: | :--------------: | :--------------: | :---------------: | :-----------: | :--------------: | :--------------: | :---------------: |
|       Fold 1       |      10       |      97,36       |      97,64       |       0,090       |       9       |      98,00       |      98,18       |       0,067       |
|       Fold 2       |       9       |      97,18       |      97,49       |       0,096       |      10       |      97,89       |      98,14       |       0,072       |
|      Fold 3\*      |       3       |      97,24       |      97,50       |       0,101       |      10       |      97,86       |      98,03       |       0,076       |
|       Fold 4       |       9       |      97,08       |      97,36       |       0,098       |      10       |      97,71       |      97,91       |       0,075       |
|       Fold 5       |      10       |      97,43       |      97,72       |       0,091       |      10       |      98,08       |      98,28       |       0,069       |
| **Rata-rata ± SD** |     **-**     | **97,26 ± 0,14** | **97,54 ± 0,14** | **0,095 ± 0,005** |     **-**     | **97,91 ± 0,14** | **98,11 ± 0,14** | **0,072 ± 0,004** |

_\*Pada tahap Linear Probing Fold 3, mekanisme early stopping terpicu pada Epoch 6 karena Validation Macro F1-Score terbaik dari Epoch 3 tidak meningkat selama 3 epoch berturut-turut._

## Visualisasi Kurva Pelatihan Klasifikasi (Representasi Fold 1)

![Gambar_Kurva_Pelatihan_Klasifikasi](./Gambar_Kurva_Pelatihan_Klasifikasi.png)

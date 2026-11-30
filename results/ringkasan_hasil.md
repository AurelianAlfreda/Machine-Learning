# Ringkasan hasil evaluasi

Sumber: output `UAS_ML_Klasifikasi_Emosi_Suara.ipynb`.
Data: RAVDESS Speech, 1.440 klip, 24 aktor, 8 kelas. Fitur: 63 dimensi.
Latih: aktor 1-20 (1.200 klip). Uji: aktor 21-24 (240 klip). Tidak ada aktor yang sama di latih dan uji.

## Cross-validation (GroupKFold 5-fold per aktor, hanya data latih)

| Model | CV accuracy | std | CV F1-macro | std |
|---|---|---|---|---|
| SVM (RBF) | 0,4908 | 0,0542 | 0,4799 | 0,0528 |
| Random Forest | 0,4875 | 0,0482 | 0,4559 | 0,0471 |
| KNN (k=5) | 0,3842 | 0,0433 | 0,3669 | 0,0496 |

Grid search SVM: C = 10, gamma = 0,003 (CV F1-macro 0,4974).

## Evaluasi pada data uji (aktor 21-24)

| Model | CV F1-macro | Test accuracy | Test F1-macro |
|---|---|---|---|
| SVM (RBF, tuned) | 0,4974 | 0,4125 | 0,4176 |
| Random Forest | 0,4559 | 0,5167 | 0,4897 |
| KNN (k=5) | 0,3669 | 0,3833 | 0,3609 |

Model dipilih berdasarkan skor CV (bukan skor uji), sehingga yang terpilih adalah SVM.
Data uji hanya 240 klip dari 4 aktor, jadi angka uji cukup berisik (galat standar sekitar 3 poin persen).
Peluang acak untuk 8 kelas adalah 12,5%.

## Laporan klasifikasi SVM (data uji)

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| jijik | 0,19 | 0,31 | 0,23 | 32 |
| marah | 0,45 | 0,66 | 0,53 | 32 |
| netral | 0,62 | 0,31 | 0,42 | 16 |
| sedih | 0,27 | 0,31 | 0,29 | 32 |
| senang | 0,38 | 0,38 | 0,38 | 32 |
| takut | 0,60 | 0,28 | 0,38 | 32 |
| tenang | 0,91 | 0,31 | 0,47 | 32 |
| terkejut | 0,61 | 0,69 | 0,65 | 32 |
| **accuracy** | | | **0,41** | 240 |
| macro avg | 0,50 | 0,41 | 0,42 | 240 |

Gambar: `confusion_matrix.png` (ternormalisasi per kelas) dan `distribusi_kelas.png`.

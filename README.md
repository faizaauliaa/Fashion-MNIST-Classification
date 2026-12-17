# Fashion-MNIST Classification Project

Proyek ini berisi tahapan eksperimen klasifikasi Fashion-MNIST menggunakan model MLP dan ELM, mulai dari eksplorasi data hingga evaluasi dan pembuatan submission.

## Struktur file

- `01_EDA_Preprocessing.ipynb` — eksplorasi data dan preprocessing.
- `02a_MLP_Original.ipynb` — implementasi awal MLP.
- `02b_MLP_Final.ipynb` — implementasi dan tuning MLP.
- `03a_ELM_Original.ipynb` — implementasi awal ELM.
- `03b_ELM_Final.ipynb` — implementasi dan tuning ELM.
- `04_Evaluation_Submission.ipynb` — evaluasi model dan pembuatan submission.
- `05_Ensemble_TTA.ipynb` — ensemble dan test-time augmentation.
- `utils.py` — fungsi pendukung.
- `submission*.csv` — hasil prediksi.
- `eksperimen_awal/` — notebook eksperimen awal.

## Cara menjalankan

1. Siapkan `train.csv`, `test.csv`, dan `sample_submission.csv` pada folder `data/`.
2. Install dependensi:
   `pip install numpy pandas matplotlib jupyter`
3. Jalankan notebook sesuai urutan kebutuhan. Untuk alur utama, mulai dari notebook EDA dan preprocessing, kemudian MLP/ELM, evaluasi, dan ensemble.

Catatan: beberapa notebook menggunakan file hasil eksperimen yang dihasilkan oleh notebook model sebelumnya. Jalankan tahapan terkait terlebih dahulu sebelum menjalankan evaluasi.

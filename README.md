# Query Bahasa Natural untuk Data Presensi

Proyek UAS Mata Kuliah Natural Language Processing (CDS4121) - **Kelompok D**
- Brian Christian Suroso (232202983)
- Joey Victor Natanael Djaja (232203245)

Sistem ini menerjemahkan pertanyaan presensi berbahasa Indonesia sehari-hari (misalnya *"brp org yg telat di NLP minggu lalu?"* atau *"siapa aja yg bolos kemarin"*) menjadi tiga label terstruktur, lalu merakitnya menjadi query SQL berparameter yang aman (read-only) untuk menjawab pertanyaan dosen atau admin akademik.

Seluruh alur eksperimen, pelatihan, evaluasi, error analysis, hingga demo ada di [notebook/UAS_NLP_final.ipynb](notebook/UAS_NLP_final.ipynb).

---

## Cara Kerja & Skema Label

Daripada memakai satu label gabungan untuk setiap jenis query, arti dari pertanyaan dipecah menjadi tiga dimensi:

| Dimensi | Nilai Label |
|---|---|
| `operasi` | `tampilkan`, `hitung`, `persentase`, `cek`, `lainnya` (di luar domain presensi) |
| `status` | `hadir`, `tidak_hadir`, `terlambat`, `semua` |
| `pengelompokan` | `tidak_ada`, `per_orang`, `per_kelas`, `per_hari` |

Untuk pertanyaan di luar domain (`lainnya`), dimensi `status` dan `pengelompokan` bernilai `na` dan diabaikan saat pelatihan. Teks asli pengguna tidak pernah dimasukkan langsung ke query SQL; sistem hanya memilih potongan SQL yang sudah ditentukan berdasarkan prediksi tiga dimensi tersebut.

Kombinasi `hitung | terlambat | per_hari` sengaja disisihkan dari data latih (*held-out*) untuk menguji apakah model bisa memahami kombinasi perintah yang belum pernah dilihat saat training.

---

## Data

- **Data latih & validasi (766 kalimat bersih):** dibuat secara sintetis (602 kalimat v1 + 164 kalimat tambahan v2 yang menyasar kelemahan dari error analysis v1), lalu dibagi 85/15 secara *stratified* menjadi **651 train** dan **115 val**. Di versi 2, data latih ditambah augmentasi typo dan singkatan (`AUG_N = 3`) menjadi **2.578 kalimat latih**.
- **Data uji (`test_kuesioner`, 99 kalimat):** dikumpulkan lewat Google Form dari 17 responden untuk 7 situasi presensi, dilabeli manual berdasarkan isi kalimatnya. Lima kalimat di antaranya merupakan kombinasi *held-out*.
- **Data uji berisik (`test_berisik`, 99 kalimat):** salinan `test_kuesioner` yang diberi singkatan dan typo otomatis untuk menguji ketahanan model terhadap teks tidak baku.

Kalimat latih yang terlalu mirip dengan data uji sudah disaring terlebih dahulu (ambang kemiripan 0,85 untuk v1 dan 0,75 untuk data tambahan v2).

---

## Model yang Dibandingkan

1. **Model 1 - BiLSTM:** embedding kata 128-d (dilatih dari nol), BiLSTM 1 layer, max-pooling, memprediksi 48 label gabungan (*flat*).
2. **Model 2 - IndoBERT-base:** `indobenchmark/indobert-base-p1` (~124 juta parameter) yang di-fine-tune pada 48 label gabungan (*flat*).
3. **Model 3 (Usulan) - IndoBERT-lite + Char-CNN (Multi-Head):** memakai backbone `indobenchmark/indobert-lite-base-p1` (~11,7 juta parameter) yang digabung dengan Char-CNN di atas karakter mentah, lalu bercabang ke 3 kepala klasifikasi terpisah + *constrained decoding* agar hanya memilih kombinasi label yang valid.

Kami juga menjalankan dua model ablasi untuk Model 3: **tanpa Char-CNN** dan **tanpa augmentasi typo**.

---

## Hasil Evaluasi

Karena distribusi label data uji tidak seimbang, evaluasi utama memakai **macro-F1** per dimensi dan **exact match** (benar hanya jika ketiga dimensi benar). Untuk memastikan selisih antar model tidak kebetulan, seluruh model dilatih ulang dengan **5 seed berbeda**.

| Model | Parameter | Kecepatan CPU | Exact Match (`test_kuesioner`) | Exact Match (`test_berisik`) | Held-out (Run Utama) |
|---|---|---|---|---|---|
| BiLSTM | 0,45 jt | ~8,8 ms/kalimat | 53,3 ± 3,7% | 43,2 ± 1,7% | 0/5 |
| IndoBERT-base | 124,48 jt | ~61,1 ms/kalimat | 75,4 ± 2,2% | 67,7 ± 2,1% | 0/5 |
| **Model 3 (Usulan)** | **11,73 jt** | **~63,9 ms/kalimat** | **76,8 ± 1,2%** | **72,3 ± 2,1%** | **5/5** |
| Model 3 tanpa Char-CNN | 11,69 jt | ~62,6 ms/kalimat | 75,6 ± 2,8% | 69,7 ± 2,1% | 5/5 |
| Model 3 tanpa augmentasi | 11,73 jt | ~63,6 ms/kalimat | 73,5 ± 3,7% | 58,4 ± 3,9% | 4/5 (kuesioner), 1/5 (berisik) |

Pada uji komposisional lanjutan (10 kombinasi label disisihkan bergiliran, total 84 kalimat uji), model multi-head tetap bisa menjawab benar **55% (rata-rata per kombinasi) sampai 64% (berbobot jumlah kalimat)**, sedangkan model label gabungan selalu 0%.

Pada run utama (seed 42), Model 3 mencapai exact match **77,8%** (salah di 22 dari 99 kalimat). Sebagian besar kesalahan berasal dari pengelompokan yang tersirat tanpa kata *"per"* (7 kasus), permintaan persentase yang ditulis sebagai *"rata-rata"* atau *"bandingkan"* (4 kasus), kalimat sangat pendek yang dikira di luar domain (4 kasus), serta permintaan di luar skema seperti menanyakan jam datang atau dua perintah sekaligus (3 kasus).

---

## Log Keputusan

| No | Tahap | Keputusan | Alternatif yang Ditolak | Alasan | Bukti |
|:--:|-------|-----------|------------------------|--------|-------|
| 1 | Data | Test dari kuesioner manusia, train dari data sintetis | Kuesioner sebagai data latih | 99 kalimat terlalu sedikit untuk melatih, tetapi paling jujur untuk menguji bahasa pengguna | Jarak validasi (sekitar 0,97) dan test (sekitar 0,80) menunjukkan gaya manusia memang berbeda |
| 2 | Data | Label test berdasarkan isi kalimat | Kunci situasi kuesioner | Responden sering menulis maksud berbeda dari situasinya | Hanya sekitar 64% jawaban sesuai maksud situasi |
| 3 | Data | Jawaban kosong, salinan soal, dan bukan pertanyaan dibuang | Semua jawaban dipakai | Bukan pertanyaan ke sistem, tidak bisa dilabeli | 7 dari 106 jawaban dibuang, tersisa 99 |
| 4 | Data | Kalimat latih yang mirip test dibuang (v1 0,85, v2 0,75) | Tanpa filter | Mencegah kebocoran; data v2 dirancang dari error test sehingga filternya lebih ketat | 8 kalimat dibuang (`laporan_data.txt`) |
| 5 | Label | Tiga dimensi: operasi, status, pengelompokan | Satu label intent gabungan | 12 label cukup untuk 48 kombinasi; kombinasi baru tetap bisa dirakit | Held-out 5/5 vs 0/5; uji komposisional 55 sampai 64% vs 0% |
| 6 | Label | Label `na` untuk status dan pengelompokan kalimat `lainnya`, diabaikan di loss dan metrik | Label “lainnya” di tiap dimensi | Kalimat di luar domain tidak punya status atau pengelompokan | 48 kalimat `lainnya` di train |
| 7 | Label | Aturan kombinasi: cek hanya tanpa pengelompokan, persentase tidak dengan semua | Semua 64 kombinasi dianggap sah | Kombinasi itu tidak bermakna (persentase dari semua catatan selalu 100%) | 48 kombinasi valid + `lainnya` = 49 |
| 8 | Label | Satu kombinasi (hitung + terlambat + per_hari) disisihkan dari train | Semua kombinasi masuk train | Menguji generalisasi ke kombinasi yang belum pernah dilihat | 5 kalimat test berisi kombinasi ini |
| 9 | Preprocessing | Tanpa hapus stopword dan tanpa kamus normalisasi singkatan | Hapus stopword, kamus singkatan | Kata pendek (“berapa”, “siapa”, “per”) menentukan label; kamus tidak pernah lengkap | Model 2 dan 3 sama baiknya pada kalimat rapi dan tidak rapi |
| 10 | Preprocessing | `max_len` 64 token | 128 | Kalimat terpanjang 28 kata; 64 cukup dan lebih cepat | Statistik panjang kalimat (EDA) |
| 11 | Split | Train/val 85/15 stratified per kombinasi, seed 42 | Split acak | Setiap kombinasi terwakili di validasi | 651 train, 115 val |
| 12 | Model | BiLSTM dua arah + max-pooling sebagai Model 1 | LSTM satu arah, state terakhir | Konteks dua arah; kata kunci bisa di posisi mana pun | Baseline 48,5% exact match, OOV 15,9% |
| 13 | Model | IndoBERT-base, fine-tuning penuh, label gabungan sebagai Model 2 | Encoder dibekukan; langsung multi-head | Pretraining dan subword mengatasi OOV; label gabungan agar adil dengan Model 1 | 75,8% exact match, held-out 0/5 |
| 14 | Model | Model 3: IndoBERT-lite + Char-CNN + tiga kepala | IndoBERT-base multi-head | Modul harus kecil untuk Tugas Akhir; Char-CNN untuk typo; tiga kepala untuk kombinasi baru | 11,7 juta parameter, setara IndoBERT-base (76,8 ± 1,2 vs 75,4 ± 2,2) |
| 15 | Model | Decoding terbatas ke 49 kombinasi valid | Argmax tiap kepala | Keluaran harus selalu valid untuk query builder | Akurasi sama (terbatas vs bebas hampir identik); dipertahankan untuk menjamin validitas |
| 16 | Training | Learning rate berbeda: 2e-3, 3e-5, 5e-5 | Satu learning rate untuk semua | BiLSTM dari nol butuh langkah besar; IndoBERT butuh langkah kecil agar pretraining tidak rusak | Log training: loss ketiga model turun dan val macro-F1 naik sampai early stopping |
| 17 | Training | Early stopping pada macro-F1 validasi | Jumlah epoch tetap | Mencegah overfitting; test tidak dipakai untuk memilih model | Model 3 berhenti di epoch 8, ablasi di epoch 10 |
| 18 | Evaluasi | Exact match + macro-F1 per dimensi | Accuracy saja | Data test tidak seimbang; SQL hanya benar kalau ketiga dimensi benar | `tidak_ada` sekitar 65% test |
| 19 | Evaluasi | Test berisik sebagai test kedua | Hanya test kuesioner | Mengukur ketahanan typo secara terpisah | Perbedaan model lebih jelas di test berisik |
| 20 | v2 | Data tambahan 170 kalimat per pola kesalahan v1 | Menambah data acak | Menyasar kelemahan nyata: kalimat pendek, pengelompokan tersirat, “absen”, typo kata kunci | +7 poin exact match (ablasi tanpa augmentasi) |
| 21 | v2 | Satu label data latih diperbaiki (“kenapa kelas saya sepi”) | Dibiarkan | Bertentangan dengan aturan label test (keluhan kelas sepi = tampilkan tidak_hadir) | `catatan_perbaikan_data.md` |
| 22 | v2 | Label test tidak diubah | Merapikan label test | Mengubah kunci setelah melihat kesalahan model membuat evaluasi tidak jujur | v1 dan v2 dinilai dengan kunci yang sama |
| 23 | v2 | Augmentasi typo 3 salinan per kalimat, hanya train, seed berbeda dari test berisik | Tanpa augmentasi; augmentasi yang sama dengan test berisik | Char-CNN saja tidak cukup di v1; seed berbeda agar tidak meniru test | +13,9 poin di test berisik, 5 dari 5 seed |
| 24 | Analisis | Ablasi tanpa Char-CNN dan tanpa augmentasi | Tanpa ablasi | Memisahkan kontribusi tiap komponen | Augmentasi terbukti, Char-CNN cenderung membantu |
| 25 | Analisis | Multi-seed (5 seed) | Satu run | Selisih antar model hanya 1 sampai 2 kalimat | Model 3 vs IndoBERT-base setara di kalimat rapi, lebih tahan typo |
| 26 | Analisis | Uji komposisional: 10 kombinasi disisihkan bergiliran | Hanya 1 kombinasi held-out | 5 kalimat terlalu sedikit untuk klaim generalisasi | 84 kalimat manusia; kemampuan dari desain multi-head, bukan ukuran encoder |
| 27 | Sistem | Slot (nama, kelas, waktu) dengan aturan | Model NER | Nama dan kelas dari daftar tetap, tanggal harus dihitung dari kalender | Semua contoh slot di demo terbaca benar; NER dicatat sebagai pengembangan |
| 28 | Sistem | SQL dirakit dari potongan tetap, nilai lewat parameter, database read-only | LLM menulis SQL langsung | Teks pengguna tidak pernah masuk ke SQL; tidak bisa mengubah data | Percobaan menyisipkan SQL lewat teks tidak berpengaruh |
| 29 | Sistem | Hak akses per dosen | Semua pengguna melihat semua kelas | Dosen hanya berhak atas kelasnya sendiri | Pertanyaan tentang kelas lain ditolak |
| 30 | Aplikasi | Tanya balik saat keyakinan di bawah 60% | Selalu menjalankan tebakan teratas | Sisa kesalahan kebanyakan kalimat ambigu; lebih baik bertanya daripada salah | 3 interpretasi teratas ditawarkan |
| 31 | Aplikasi | Data presensi bayangan (fiktif) | Data presensi asli | Tidak ada isu privasi saat diuji orang lain | 20 mahasiswa, 6 kelas, 3 dosen fiktif |
| 32 | Aplikasi | Log penilaian Benar/Salah | Tanpa log | Menjadi calon test set baru dari pengguna yang belum pernah dilihat model | `app/test_log.csv` |

---

## Kesimpulan

- **Transformer pretrained jauh lebih baik dari BiLSTM dari nol** (75,4% vs 53,3% exact match). BiLSTM terhambat oleh 15,9% kata uji yang tidak ada di kosakata latihnya (OOV).
- **Model 3 menyamai IndoBERT-base dengan ukuran 10x lebih kecil, tapi tidak lebih cepat.** Parameter turun dari ~124 juta ke ~11,7 juta (checkpoint 47 MB vs 498 MB), akurasinya sedikit lebih tinggi dan lebih stabil (76,8 ± 1,2%), serta lebih tahan typo (+4,6 poin di `test_berisik`). Namun waktu inferensi CPU tetap setara karena arsitektur ALBERT memakai bobot yang sama berulang di 12 layer.
- **Desain multi-head dan augmentasi adalah penyumbang utama.** Multi-head membuat model bisa menebak kombinasi perintah baru (5/5 held-out dan 55–64% pada uji komposisional), sementara augmentasi typo menaikkan skor `test_berisik` sebesar 13,9 poin (menang di 5/5 seed). Kontribusi Char-CNN sendiri kecil (+1,2 sampai +2,6 poin) dan masih berada dalam variasi antar seed.
- **Keterbatasan dan batasan pemakaian:** jumlah data uji masih kecil (99 kalimat), data tambahan v2 dibuat setelah melihat error analysis dari test set yang sama, dan pelabelan dilakukan tim sendiri tanpa ukur *inter-annotator agreement*. Karena sekitar 1 dari 4 pertanyaan masih berpotensi salah, sistem ini **belum layak dipakai otomatis untuk keputusan yang berdampak ke mahasiswa** (seperti sanksi) tanpa dicek manusia. Di aplikasi uji, sistem menampilkan interpretasi, asumsi waktu, dan SQL-nya, serta bertanya balik saat keyakinan di bawah 60%.

Pengembangan berikutnya yang paling relevan adalah mengumpulkan test set baru dari log aplikasi, menambah ekstraksi entitas (nama, kelas, waktu) serta dukungan pertanyaan ganda/jam datang, dan membandingkannya dengan pendekatan LLM *text-to-SQL*.

---

## Struktur Folder

```
.
├── requirements.txt        # Daftar library Python
├── app/
│   ├── app.py              # Aplikasi demo Gradio
│   ├── core.py             # Query builder & eksekusi SQL read-only
│   ├── mock_data.py        # Generator database presensi fiktif (SQLite)
│   └── char_vocab.json     # Vocab karakter untuk Char-CNN
├── data/
│   ├── raw/                # Respon kuesioner, label manual, dan data latih AI
│   └── processed/          # Hasil split train/val/test dan laporan_data.txt
└── notebook/
    ├── UAS_NLP_final.ipynb # Notebook utama (data, training, evaluasi, error analysis, demo)
    ├── UAS_NLP.ipynb       # Notebook versi awal
    └── UAS_NLP_v2.ipynb    # Notebook versi 2
```
---

## Link Repository GitHub
https://github.com/bcsuroso/NLP_Smart_Attendance/tree/main

---

## Cara Menjalankan

1. **Install dependency:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Menjalankan notebook:**  
   Buka [notebook/UAS_NLP_final.ipynb](notebook/UAS_NLP_final.ipynb) dan jalankan sel dari atas ke bawah. Jika `LATIH_ULANG = False` dan checkpoint sudah ada di folder `checkpoints/`, model langsung dimuat tanpa training ulang.
3. **Menjalankan aplikasi demo (Gradio):**
   ```bash
   python app/app.py
   ```
   Aplikasi memakai database bayangan (`mock_data.py`) dengan hak akses per dosen, menampilkan interpretasi + SQL, dan menyediakan tombol penilaian Benar/Salah.

---

## Pembagian Kerja

| Anggota | Kontribusi | Porsi |
|---|---|---|
| Brian Christian Suroso | Desain topik dan skema label, kuesioner dan pelabelan test set, data latih v1 dan v2, Model 3 dan ablasi, eksperimen lanjutan, query builder dan aplikasi, narasi | 50% |
| Joey Victor Natanael Djaja | Model 1 dan Model 2, evaluasi dan perbandingan, error analysis, README dan repository | 50% |
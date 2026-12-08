# Report Brief UAS KPT

## 1. Identitas & Judul Proyek
- **Judul:** Implementasi Pengindeksan Embedding Dokumen SOP Pabrik Minuman Terdistribusi dengan Multiprocessing untuk Mempercepat Pembaruan Basis Pengetahuan Sistem RAG
- **Studi Kasus:** Pembaruan basis pengetahuan dokumen SOP pabrik minuman (36 dokumen sintetis, total 288–324 chunk) pada sistem RAG yang lambat jika diindeks ulang secara sekuensial setiap ada revisi dokumen.
- **Lingkungan Pengujian:** 1 mesin lokal (CPU 8 core fisik / 16 thread logis), model embedding `intfloat/multilingual-e5-small` (CPU), database vektor Qdrant (mode lokal terpisah untuk Primer & Replika).

## 2. Peta Fungsi File Program (Untuk Bab Implementasi Kode)
- `core.py`: Modul inti bersama untuk membaca header SOP, memecah dokumen per bagian (`chunk_sop`), membuat ID deterministik (`uuid5`), menghitung sidik jari isi chunk (`SHA-256` untuk deteksi revisi inkremental), dan menjalankan model embedding.
- `sequential.py` & `multiproc.py`: Implementasi pemrosesan sekuensial (1 proses) dan paralel lokal (`multiprocessing.Pool` dengan `imap_unordered` dan `torch.set_num_threads(1)` per worker agar tidak terjadi perebutan thread).
- `protocol.py`: Protokol komunikasi jaringan TCP kustom menggunakan header panjang pesan biner (`struct`), metadata JSON, dan pengiriman matriks vektor sebagai byte `float32`.
- `master.py`: Node koordinator (port `5555`) yang memegang antrean tugas dinamis (*pull-based*), memfilter chunk yang tidak berubah lewat hash SHA-256, mengalihkan ulang tugas jika ada worker yang putus, dan mengirim hasil ke Primer serta Replika.
- `worker.py`: Node *warm worker* yang memuat model embedding sekali di awal, lalu terus menarik tugas dari Master lewat soket TCP.
- `replica.py` & `store.py`: Node penyimpanan replika terpisah (port `5556`) yang menerima salinan vektor secara sinkron dari Master dan melayani query pencarian saat Primer mati.
- `bench.py`, `launcher.py`, `analyze.py`, `analyze_v4.py`: Skrip otomasi benchmark, injeksi kegagalan (*failure injection*), dan pembuatan grafik.

## 3. Ringkasan Data Hasil Eksperimen (Untuk Bab Hasil & Analisis)
Seluruh angka lengkap tersedia di folder `results/`:

### A. Benchmark Paralelisme Lokal (`results/v2_seq.csv` & `results/v2_mp.csv`, 288 chunk)
- **Sequential (1 thread):** Compute `65,90 ± 0,22 s` (`4,37 chunk/s`) — baseline murni 1 core.
- **Sequential (8 thread default PyTorch):** Compute `16,77 ± 0,08 s` (`17,18 chunk/s`, speedup `3,93×` vs 1 thread) — baseline kuat.
- **Multiprocessing W=1:** Compute `65,46 ± 0,17 s` (overhead komunikasi antarproses nyaris nol).
- **Multiprocessing W=2:** Compute `36,92 ± 1,66 s` (speedup `1,78×`, efisiensi `89%`).
- **Multiprocessing W=4:** Compute `22,11 ± 0,47 s` (speedup `2,98×`, efisiensi `74,5%`).
- **Multiprocessing W=8:** Compute `13,10 ± 0,18 s` (`21,99 chunk/s`, speedup `5,03×` vs 1 thread dan `1,28×` vs 8 thread, efisiensi `63%`).
- **Multiprocessing W=16 (Hyperthreading):** Compute `9,91 ± 0,09 s` (`29,08 chunk/s`, speedup `6,65×` vs 1 thread), tetapi waktu startup melonjak menjadi `64,61 ± 4,42 s` akibat perebutan CPU/memori saat 16 proses memuat model bersamaan.

### B. Benchmark Arsitektur Terdistribusi & Pembaruan Inkremental (`results/v4_dist.csv`, W=8, 324 chunk)
- **Eliminasi Cold Start:** Mempertahankan worker dalam kondisi siaga (*warm pool*) memangkas waktu total pembaruan penuh (`k=36`) sebesar **56,3%** (dari `40,98 s` pada `cold_pool_rep` menjadi `17,91 s` pada `warm_pool_rep`), karena menghilangkan waktu pemuatan model `~22,8 s`.
- **Titik Silang (*Crossover*) Revisi Incremental (`k = 1, 2, 4, 8, 16, 36` dokumen):**
  - Revisi kecil (`k=1` dan `k=2`): Single Warm Process (`1,26 s` dan `2,37 s`) lebih cepat daripada pool worker (`3,39 s` dan `3,90 s`) karena sebagian besar worker menganggur sementara ada overhead soket `~2 s`.
  - Titik silang terjadi di **`k = 4` dokumen** (`4,41 s` tunggal vs `4,18 s` pool tanpa replika / `4,49 s` pool dengan replika).
  - Revisi sedang–besar (`k \ge 8`): Pool worker unggul konsisten hingga **speedup 1,33×** tanpa replika (`16,65 s` vs `22,08 s`) dan **1,23×** dengan replika (`17,91 s` vs `22,08 s`) pada `k=36`.
- **Efektivitas Hash Diff:** Revisi 1 dokumen (`k=1`) hanya memakan `3,39 s` dibanding `17,91 s` re-index penuh (**hemat 81,1%** waktu).
- **Biaya Replikasi Sinkron:** Penulisan ke Node Replika hanya menambah **2,0%–6,7%** (`0,067 s` hingga `1,200 s`) dari total waktu pembaruan.
- **Konsistensi Data:** Seluruh 96 run menghasilkan `state_hash` SHA-256 yang 100% identik antar mode.

### C. Uji Ketahanan / Failure Injection (`fault_test.png`)
1. **Worker Mati di Tengah Tugas:** Saat `worker-0` dimatikan paksa pada detik ke-2,5 dari 4 worker aktif, Master mendeteksi putusnya soket TCP dan otomatis mengembalikan 1 tugas menggantung ke antrean (`tugas diulang=1`). Sisa 3 worker menyelesaikan 324 chunk dalam `32,19 s` (penalti `+6,07 s` vs run normal `26,11 s`) dengan hash indeks Primer dan Replika tetap identik (`98cc9fba5321cf01`).
2. **Failover Baca ke Replika:** Saat Node Primer dimatikan, query pencarian vektor top-3 langsung dialihkan ke Node Replika (`324 titik`) dan mengembalikan hasil dokumen serta skor kosinus yang identik (`0.8904`, `0.8889`, `0.8861`).

## 4. Batasan Sistem
- Semua node (Master, 8 Worker, dan Replika) dijalankan pada satu laptop yang sama, sehingga node berbagi sumber daya CPU/RAM fisik dan latensi jaringan antar-komputer nyata tidak terwakili.
- Korpus 36 dokumen SOP merupakan data sintetis yang dibuat untuk meniru struktur dan panjang dokumen industri manufaktur sebagai beban uji.
- Master masih bersifat *single point of failure* (jika Master mati, antrean di memori hilang), dan pengalihan read (*failover*) ke replika saat ini dipicu dari sisi klien.
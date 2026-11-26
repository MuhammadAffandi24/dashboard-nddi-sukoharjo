# Dashboard Peta NDDI Sawah Sukoharjo

Dashboard interaktif (Streamlit) untuk hasil notebook Kaggle
[notebook-eda-dan-modeling-geospasial-2](https://www.kaggle.com/code/irpanadi/notebook-eda-dan-modeling-geospasial-2):
NDDI observasi Sentinel-2 dibandingkan dengan prediksi 16 model pada musim uji **MT3 2026**, lengkap dengan
simulasi dari file model PKL, pengaruh fitur, dan bobot spasial KNN vs Queen.

## Slicer

| Slicer | Pilihan |
|---|---|
| Fase tanam | Awal tanam (T0 s.d. T0 + 30 hari) · Menjelang panen (puncak EVI s.d. + 30 hari) |
| Skenario fitur | A tanpa hujan · B dengan hujan CHIRPS |
| Model | Random Forest · XGBoost · XGBoost Optuna · LightGBM · LightGBM Optuna · SLX · SLX Queen · SLM · SLM Queen · SAR · SAR Queen · GWR · GWR Queen · MGWR · MGWR Queen · Baseline |
| Kecamatan | 12 kecamatan, bisa pilih lebih dari satu (kosong = semua) |

Animasi observasi mengikuti fase tanam dan kecamatan. Model serta skenario hanya memengaruhi
perbandingan musim uji, KPI, grafik perbandingan, dan tabel.

## Isi dashboard

- **Animasi NDDI observasi**: 21 musim dari MT1 2019/20 sampai MT3 2026, berurutan mengikuti kolom `urut`.
  Klik **Putar**, **Jeda**, **Awal**, atau pilih musim pada penggeser (kecepatan tetap lambat, ±2,2 detik per musim).
  Tampilan awal menggunakan median per kecamatan, dengan pilihan titik sampel dan layer kanal/sungai.
  Rentang warna memakai minimum–maksimum seluruh musim dan kecamatan pada fase terpilih sehingga
  warna dapat dibandingkan sepanjang animasi. Rentang ini terpisah dari peta perbandingan musim uji.
  Warna median kecamatan bertransisi bertahap dengan easing antar musim, diselingi jeda singkat
  pada nilai observasi asli. Frame perantara diberi label interpolasi visual dan tooltip menampilkan
  median kedua musim asal/tujuan. Penggeser selalu memilih observasi asli; nilai yang hilang tidak
  diinterpolasi.
  Jumlah titik valid ditampilkan untuk setiap musim; area tanpa observasi tetap abu-abu.
  Koordinat titik diambil dari panel historis bila tersedia, atau dicocokkan lewat `pid` dan `kecamatan`
  pada data prediksi. Observasi tanpa koordinat tidak dipetakan sebagai titik dan jumlahnya dijelaskan
  di dashboard; seluruh observasi tetap dihitung dalam median kecamatan. Jumlah sampel dapat berubah
  antar musim, sehingga animasi bukan perbandingan himpunan titik yang selalu sama.
- **KPI**: jumlah titik uji, median NDDI observasi & prediksi, R², RMSE, dan Bias. Nilainya dihitung ulang untuk titik
  yang tersaring. Bila semua kecamatan dipilih, angkanya sama dengan `metrik.csv` di notebook.
- **Peta berdampingan**: observasi (kiri) vs prediksi atau galat (kanan). Tampilan per titik sampel atau median per
  kecamatan, plus layer kanal & sungai (OSM). Skala warna tetap per fase (netral = median observasi), jadi kedua peta
  bisa dibandingkan langsung. Tombol kamera di pojok peta menyimpan PNG untuk laporan.
- **Grafik**: perbandingan R²
  semua model, dan tren NDDI per musim 2019–2026.
- **Simulasi model PKL**: pilih satu titik uji, ubah nilai fitur (ketinggian, HAND, jarak kanal/sungai, kemiringan,
  riwayat NDDI, NDDI awal tanam, hujan), lalu lihat prediksi file PKL berubah. Dengan nilai asli, prediksinya sama
  persis dengan hasil notebook. SLX memakai lag fitur tetangga yang tetap, SLM/SAR menghitung lewat (I − ρW)⁻¹,
  GWR/MGWR memakai koefisien lokal titik itu.
- **Pengaruh fitur**: % pengaruh tiap fitur untuk model terpilih. Untuk model linear/lokal, warna menunjukkan arah
  (cokelat = mendorong lebih kering, hijau-biru = lebih basah).
- **Kurva respons**: prediksi titik terpilih saat satu fitur digeser dari persentil 2 sampai 98, fitur lain tetap.
- **Bobot spasial KNN vs Queen**: heatmap antarkecamatan (penerima × sumber) untuk bobot W, SLX, SLM, SAR, GWR,
  dan MGWR, berdampingan antara KNN-8/Gaussian dan Queen.
- **Koefisien lokal GWR/MGWR**: peta koefisien tiap titik uji dan median per kecamatan, plus bandwidth.
- **Tabel & unduhan**: ringkasan per kecamatan dan metrik semua model, bisa diunduh sebagai CSV.

## Menjalankan

```bash
cd dashboard_nddi
pip install -r requirements.txt
streamlit run app.py
```

Jalankan dari dalam folder `dashboard_nddi` supaya pengaturan di `.streamlit/config.toml` terbaca.

## Memperbarui data

Unduh `model_2020.zip` dan `eda_2020.zip` dari tab *Output* notebook, lalu jalankan:

```bash
python siapkan_data_pkl.py --model model_2020.zip --eda eda_2020.zip
```

Skrip ini (cukup pandas & numpy) menulis ulang `prediksi_titik.csv`, `tren_musim.csv`, `metrik_model.csv`,
`meta.json`, data bagian tambahan, dan menyalin 64 file PKL ke `data/model_pkl/`. `kecamatan.geojson` dan
`perairan.geojson` tidak diubah. Dashboard otomatis memakai data baru tanpa perlu di-restart.

> `siapkan_data.py` yang lama masih mengambil output notebook sebelumnya (6 model). Kalau dijalankan, data
> 16 model akan tertimpa. Pakai `siapkan_data_pkl.py` untuk versi ini.

Cara lama, untuk notebook sebelumnya (setelah di-*Save Version* dengan hasil baru):

```bash
python siapkan_data.py
```

Skrip ini mengunduh output notebook (`prediksi_titik_*.csv`, `metrik.csv`, `panel_hst_*.csv`) serta batas kecamatan,
kanal, dan sungai dari dataset Kaggle (keduanya publik), lalu menyimpannya ke `data/`. Skrip butuh `geopandas`.
Dashboard otomatis memakai data baru tanpa perlu di-restart.
Koordinat `lon` dan `lat` pada panel historis, jika tersedia, ikut disimpan ke `tren_musim.csv`
untuk melengkapi cakupan animasi titik.

Kalau tidak bisa mengakses Kaggle API, unduh manual output notebook (tab *Output*) dan `kecamatan.geojson`,
`osm_canal.geojson`, `osm_river.geojson` dari dataset ke satu folder, lalu jalankan:

```bash
python siapkan_data.py --lokal FOLDER_UNDUHAN
```

## Struktur

```
dashboard_nddi/
├── app.py                 dashboard Streamlit
├── animasi_nddi.py        animasi observasi lintas musim
├── pkl_nddi.py            muat PKL, prediksi ulang & simulasi, grafik bagian tambahan
├── siapkan_data_pkl.py    model_2020.zip + eda_2020.zip -> data/ (versi 16 model)
├── siapkan_data.py        unduh & rapikan output notebook lama -> data/
├── requirements.txt
├── .streamlit/config.toml tema terang, toolbar ringkas
└── data/
    ├── prediksi_titik.csv   1 baris = titik x fase x skenario x model (format panjang)
    ├── tren_musim.csv       NDDI_bersih per titik per musim 2019–2026
    ├── metrik_model.csv     metrik dari notebook (R², RMSE, Bias)
    ├── kecamatan.geojson    batas 12 kecamatan + titik label
    ├── perairan.geojson     kanal & sungai OSM (disederhanakan 25 m)
    ├── meta.json            sumber & waktu pembaruan
    ├── fitur_titik_uji.csv  nilai fitur mentah titik uji (untuk simulasi)
    ├── importance.csv       pengaruh fitur 15 model (Baseline tidak punya fitur)
    ├── bobot_spasial.csv    matriks antarkecamatan KNN/Gaussian vs Queen
    ├── koefisien_lokal.csv  koefisien lokal GWR/MGWR per titik uji
    ├── bandwidth_lokal.csv  bandwidth GWR/MGWR
    └── model_pkl/           64 file PKL (16 model × 2 fase × 2 skenario), ±170 MB
```

`prediksi_titik.csv` juga bisa langsung dipakai di Power BI atau Looker Studio. Kolom `fase`, `skenario`, `model`, dan
`kecamatan` sudah siap dijadikan slicer.

## Deploy (opsional)

Push folder ini ke repositori GitHub, buka [share.streamlit.io](https://share.streamlit.io), pilih **New app**, lalu
arahkan ke `app.py`. Hasilnya berupa link publik yang bisa dibagikan.

File PKL terbesar sekitar 20 MB (Random Forest), masih di bawah batas 100 MB per file GitHub. Versi
xgboost dan lightgbm di `requirements.txt` dikunci sama dengan Kaggle. scikit-learn boleh 1.6.1 sampai 1.x
(1.7.2 dan 1.9.1 sudah diuji memberi prediksi identik); Python 3.14 butuh scikit-learn >= 1.7.2.

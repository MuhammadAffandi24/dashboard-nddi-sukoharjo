# Dashboard Peta NDDI Sawah Sukoharjo

Dashboard interaktif (Streamlit) untuk hasil notebook Kaggle
[notebook-eda-dan-model-nddi-sawah-sukoharjo-2026](https://www.kaggle.com/code/irpanadi/notebook-eda-dan-model-nddi-sawah-sukoharjo-2026):
NDDI observasi Sentinel-2 dibandingkan dengan prediksi model pada musim uji **MT3 2026**.

## Slicer

| Slicer | Pilihan |
|---|---|
| Fase tanam | Awal tanam (T0 s.d. T0 + 30 hari) · Menjelang panen (puncak EVI s.d. + 30 hari) |
| Skenario fitur | A tanpa hujan · B dengan hujan CHIRPS |
| Model | Random Forest · XGBoost · LightGBM · SLX · SLM · Baseline |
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
- **Tabel & unduhan**: ringkasan per kecamatan dan metrik semua model, bisa diunduh sebagai CSV.

## Menjalankan

```bash
cd dashboard_nddi
pip install -r requirements.txt
streamlit run app.py
```

Jalankan dari dalam folder `dashboard_nddi` supaya pengaturan di `.streamlit/config.toml` terbaca.

## Memperbarui data

Setelah notebook di Kaggle di-*Save Version* dengan hasil baru:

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
├── siapkan_data.py        unduh & rapikan output notebook -> data/
├── requirements.txt
├── .streamlit/config.toml tema terang, toolbar ringkas
└── data/
    ├── prediksi_titik.csv   1 baris = titik x fase x skenario x model (format panjang)
    ├── tren_musim.csv       NDDI_bersih per titik per musim 2019–2026
    ├── metrik_model.csv     metrik dari notebook (R², RMSE, Bias)
    ├── kecamatan.geojson    batas 12 kecamatan + titik label
    ├── perairan.geojson     kanal & sungai OSM (disederhanakan 25 m)
    └── meta.json            sumber & waktu pembaruan
```

`prediksi_titik.csv` juga bisa langsung dipakai di Power BI atau Looker Studio. Kolom `fase`, `skenario`, `model`, dan
`kecamatan` sudah siap dijadikan slicer.

## Deploy (opsional)

Push folder ini ke repositori GitHub, buka [share.streamlit.io](https://share.streamlit.io), pilih **New app**, lalu
arahkan ke `app.py`. Hasilnya berupa link publik yang bisa dibagikan.

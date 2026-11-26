# =====================================================================================
# SIAPKAN DATA DASHBOARD DARI OUTPUT NOTEBOOK "notebook-eda-dan-modeling-geospasial-2"
# Input : model_2020.zip & eda_2020.zip (unduhan dari tab Output Kaggle), atau foldernya
# Output: data/ (16 model, feature importance, bobot spasial, koefisien lokal, file PKL)
# Jalankan: python siapkan_data_pkl.py --model model_2020.zip --eda eda_2020.zip
# kecamatan.geojson & perairan.geojson yang sudah ada di data/ tidak diubah.
# =====================================================================================
from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / 'data'
LABEL = {'tanam': 'Awal tanam', 'panen': 'Menjelang panen'}
SKENARIO = {'A': 'A tanpa hujan', 'B': 'B dengan hujan'}
MODEL = ['Random Forest', 'XGBoost', 'XGBoost Optuna', 'LightGBM', 'LightGBM Optuna',
         'SLX', 'SLX Queen', 'SLM', 'SLM Queen', 'SAR', 'SAR Queen',
         'GWR', 'GWR Queen', 'MGWR', 'MGWR Queen', 'Baseline']
NAMA_FILE = {m.lower().replace(' ', '_'): m for m in MODEL}
MUSIM_UJI = 'MT3_2026'
URL_NOTEBOOK = 'https://www.kaggle.com/code/irpanadi/notebook-eda-dan-modeling-geospasial-2'
URL_DATASET = 'https://www.kaggle.com/datasets/irpanadi/dataset-gee-sukoharjo-2020-2026'
# kolom mentah titik uji untuk simulasi (satuan asli, sebelum log & imputasi)
KOL_MENTAH = ['elevation_m', 'hand_m', 'dist_canal_m', 'dist_river_m', 'slope_deg', 'mt',
              'hujan_30h_sebelum_mm', 'hujan_jendela_mm']


def buka(sumber: Path, tmp: Path) -> Path:
    """Zip -> diekstrak ke folder sementara; folder dipakai langsung."""
    if sumber.is_dir():
        return sumber
    tujuan = tmp / sumber.stem
    with zipfile.ZipFile(sumber) as z:
        z.extractall(tujuan)
    return tujuan


def cari_folder(akar: Path, penanda: str) -> Path:
    hasil = sorted(akar.rglob(penanda))
    if not hasil:
        raise FileNotFoundError(f'{penanda} tidak ditemukan di {akar}')
    return hasil[0].parent


def urut_musim(m):                       # MT1_2019_20 -> (2020, 0) | MT2_2020 -> (2020, 1)
    mt, tahun = int(m[2]), int(m[4:8])
    return (tahun + 1, 0) if mt == 1 else (tahun, mt - 1)


def label_musim(m):                      # sama dengan label_musim() di app.py
    return f'MT1 {m[6:8]}/{m[9:11]}' if m[2] == '1' else f'{m[:3]} {m[4:8]}'


def prediksi_titik(tambahan: Path) -> pd.DataFrame:
    bagian = []
    for f, fase in LABEL.items():
        for s, skenario in SKENARIO.items():
            p = pd.read_csv(tambahan / f'prediksi_titik_{f}_{s}.csv')
            kurang = [m for m in MODEL if m not in p]
            if kurang:
                raise ValueError(f'Kolom model hilang di prediksi_titik_{f}_{s}.csv: {kurang}')
            panjang = p.melt(id_vars=['pid', 'kecamatan', 'lon', 'lat', 'obs'], value_vars=MODEL,
                             var_name='model', value_name='nddi_prediksi')
            panjang.insert(0, 'skenario', skenario)
            panjang.insert(0, 'fase', fase)
            bagian.append(panjang)
    d = pd.concat(bagian, ignore_index=True).rename(columns={'obs': 'nddi_observasi'})
    d['galat'] = d['nddi_prediksi'] - d['nddi_observasi']
    d['model'] = pd.Categorical(d['model'], MODEL, ordered=True)
    d = d.sort_values(['fase', 'skenario', 'model', 'kecamatan', 'pid'], kind='stable')
    kol = ['fase', 'skenario', 'model', 'pid', 'kecamatan', 'lon', 'lat',
           'nddi_observasi', 'nddi_prediksi', 'galat']
    return d[kol].round({'nddi_observasi': 6, 'nddi_prediksi': 6, 'galat': 6})


def panel(eda: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for f in LABEL:
        p = pd.read_csv(eda / f'panel_hst_{f}.csv')
        out[f] = p[p['NDDI_bersih'].notna()].copy()
    return out


def tren_musim(pn: dict[str, pd.DataFrame]) -> pd.DataFrame:
    semua = sorted({m for p in pn.values() for m in p['musim'].unique()}, key=urut_musim)
    urut = {m: i for i, m in enumerate(semua)}
    bagian = []
    for f, p in pn.items():
        t = pd.DataFrame({'fase': LABEL[f], 'urut': p['musim'].map(urut), 'musim': p['musim'],
                          'musim_label': p['musim'].map(label_musim), 'pid': p['pid'],
                          'kecamatan': p['kecamatan'], 'nddi': p['NDDI_bersih'].round(5),
                          'lon': p['lon'], 'lat': p['lat']})
        bagian.append(t.sort_values(['urut', 'pid']))
    return pd.concat(bagian, ignore_index=True)


def fitur_titik_uji(pn: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Nilai fitur mentah titik uji MT3 2026, dihitung dengan aturan siapkan_X() di notebook (M1)."""
    bagian = []
    for f, p in pn.items():
        latih = p['musim'] != MUSIM_UJI
        # riwayat_nddi titik uji = rata-rata NDDI_bersih titik yang sama di semua musim latih
        riwayat = p[latih].groupby('pid')['NDDI_bersih'].mean()
        u = p[~latih].sort_values('pid')
        t = u[['pid', 'kecamatan', *KOL_MENTAH]].copy()
        t.insert(0, 'fase', LABEL[f])
        t['riwayat_nddi'] = u['pid'].map(riwayat).values
        t['nddi_tanam'] = u['nddi_tanam'].values if 'nddi_tanam' in u else np.nan
        t['nddi_observasi'] = u['NDDI_bersih'].values
        bagian.append(t)
    return pd.concat(bagian, ignore_index=True)


def metrik_model(tambahan: Path) -> pd.DataFrame:
    m = pd.read_csv(tambahan / 'perbandingan_model.csv').rename(columns={
        'R² titik': 'r2_titik', 'RMSE titik': 'rmse_titik', 'Bias titik': 'bias_titik',
        'R² kecamatan': 'r2_kecamatan', 'RMSE kecamatan': 'rmse_kecamatan'})
    m['model'] = pd.Categorical(m['model'], MODEL, ordered=True)
    return m.sort_values(['fase', 'skenario', 'model']).reset_index(drop=True)


def importance(tambahan: Path) -> pd.DataFrame:
    bagian = []
    for f in sorted((tambahan / 'feature_importance').glob('importance_*.csv')):
        nama = NAMA_FILE[f.stem.removeprefix('importance_')]
        t = pd.read_csv(f)
        t.insert(0, 'model', nama)
        bagian.append(t)
    d = pd.concat(bagian, ignore_index=True)
    if 'arah' not in d:
        d['arah'] = np.nan
    return d[['model', 'fase', 'skenario', 'fitur', 'skor', 'persen_dalam_model', 'arah', 'metode']]


# jenis matriks antarkecamatan: (pola nama file, keluarga, tampilan, satuan, bertanda)
MATRIKS = [
    (r'bobot_(tanam|panen)_(knn|queen)', 'Bobot W', 'Proporsi bobot W', 'Proporsi W', False),
    (r'pengaruh_slx_(tanam|panen)_([AB])_(knn|queen)', 'SLX', 'Ketinggian +1 SD di sumber',
     'Δ NDDI per +1 SD fitur', True),
    (r'rho_w_slm_(tanam|panen)_([AB])_(knn|queen)', 'SLM', 'Satu langkah ρW', 'Koefisien ρW', True),
    (r'rambatan_slm_(tanam|panen)_([AB])_(knn|queen)', 'SLM', 'Rambatan total',
     'Δ NDDI per +1 komponen sistematis sumber', True),
    (r'rho_w_sar_ml_(tanam|panen)_([AB])_(knn|queen)', 'SAR', 'Satu langkah ρW', 'Koefisien ρW', True),
    (r'rambatan_sar_ml_(tanam|panen)_([AB])_(knn|queen)', 'SAR', 'Rambatan total',
     'Δ NDDI per +1 komponen sistematis sumber', True),
    (r'bobot_gwr_(tanam|panen)_([AB])_(gaussian|queen)', 'GWR', 'Bobot kernel', 'Proporsi kernel', False),
    (r'pengaruh_gwr_(tanam|panen)_([AB])_(gaussian|queen)', 'GWR', 'Sensitivitas kalibrasi',
     'Δ NDDI per +1 respons historis sumber', True),
    (r'bobot_mgwr_(tanam|panen)_([AB])_(gaussian|queen)', 'MGWR', 'Bobot kernel (intersep)',
     'Proporsi kernel', False),
    (r'pengaruh_mgwr_(tanam|panen)_([AB])_(gaussian|queen)', 'MGWR', 'Sensitivitas kalibrasi',
     'Δ NDDI per +1 respons historis sumber', True),
]


def bobot_spasial(tambahan: Path) -> pd.DataFrame:
    bagian = []
    for f in sorted(tambahan.glob('*.csv')):
        for pola, keluarga, tampilan, satuan, bertanda in MATRIKS:
            cocok = re.fullmatch(pola, f.stem)
            if not cocok:
                continue
            g = cocok.groups()
            fase, skenario, metode = g[0], (SKENARIO[g[1]] if len(g) == 3 else 'semua'), g[-1]
            t = pd.read_csv(f, index_col=0)
            t.index.name, t.columns.name = 'penerima', 'sumber'
            t = t.stack().rename('nilai').reset_index()
            t.insert(0, 'metode', {'knn': 'KNN-8', 'queen': 'Queen', 'gaussian': 'Gaussian'}[metode])
            t.insert(0, 'skenario', skenario)
            t.insert(0, 'fase', LABEL[fase])
            t.insert(0, 'tampilan', tampilan)
            t.insert(0, 'keluarga', keluarga)
            t['satuan'], t['bertanda'] = satuan, bertanda
            bagian.append(t)
            break
    return pd.concat(bagian, ignore_index=True)


def koefisien_lokal(tambahan: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    koef, bw = [], []
    for nama in ['gwr', 'gwr_queen', 'mgwr', 'mgwr_queen']:
        for f, fase in LABEL.items():
            for s, skenario in SKENARIO.items():
                k = pd.read_csv(tambahan / f'koefisien_lokal_{nama}_{f}_{s}.csv')
                k.insert(0, 'skenario', skenario)
                k.insert(0, 'fase', fase)
                k.insert(0, 'model', NAMA_FILE[nama])
                koef.append(k)
                b = pd.read_csv(tambahan / f'bandwidth_{nama}_{f}_{s}.csv')[['koefisien', 'bandwidth_m']]
                b.insert(0, 'skenario', skenario)
                b.insert(0, 'fase', fase)
                b.insert(0, 'model', NAMA_FILE[nama])
                bw.append(b)
    return pd.concat(koef, ignore_index=True), pd.concat(bw, ignore_index=True)


def salin_pkl(tambahan: Path) -> int:
    asal = tambahan / 'model_pkl'
    tujuan = DATA / 'model_pkl'
    tujuan.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(asal.glob('*.pkl')):
        shutil.copy2(f, tujuan / f.name)
        n += 1
    # salinan JSON untuk model XGBoost: dipakai bila xgboost (sebagian Windows) gagal membuka booster di pickle
    try:
        import pickle
        import warnings
        warnings.filterwarnings('ignore')
        for f in sorted(tujuan.glob('xgboost*.pkl')):
            with open(f, 'rb') as b:
                pickle.load(b)['estimator'].get_booster().save_model(str(f.with_suffix('.json')))
    except Exception as e:
        print(f'Lewati salinan JSON XGBoost ({type(e).__name__}: {e})')
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True, type=Path, help='model_2020.zip atau foldernya')
    ap.add_argument('--eda', required=True, type=Path, help='eda_2020.zip atau foldernya')
    ap.add_argument('--notebook-url', default=URL_NOTEBOOK)
    a = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tambahan = cari_folder(buka(a.model, tmp), 'perbandingan_model.csv')
        eda = cari_folder(buka(a.eda, tmp), 'panel_hst_tanam.csv')

        pred = prediksi_titik(tambahan)
        pn = panel(eda)
        tulis = {
            'prediksi_titik.csv': pred,
            'tren_musim.csv': tren_musim(pn),
            'metrik_model.csv': metrik_model(tambahan),
            'fitur_titik_uji.csv': fitur_titik_uji(pn),
            'importance.csv': importance(tambahan),
            'bobot_spasial.csv': bobot_spasial(tambahan),
        }
        tulis['koefisien_lokal.csv'], tulis['bandwidth_lokal.csv'] = koefisien_lokal(tambahan)
        for nama, df in tulis.items():
            df.to_csv(DATA / nama, index=False)
            print(f'{nama:22s} {len(df):>7,} baris')
        n_pkl = salin_pkl(tambahan)
        print(f'model_pkl/             {n_pkl:>7,} file')

    uji = (pred[(pred['model'] == MODEL[0]) & (pred['skenario'] == SKENARIO['A'])]
           .groupby('fase', observed=True)['pid'].size())
    meta = {'notebook': a.notebook_url, 'dataset': URL_DATASET,
            'versi_output_notebook': 'unduhan manual (model_2020.zip)',
            'sumber': 'Output notebook notebook-eda-dan-modeling-geospasial-2',
            'musim_uji': MUSIM_UJI,
            'diperbarui': datetime.now(timezone(timedelta(hours=7))).strftime('%Y-%m-%dT%H:%M+07:00'),
            'titik_uji': {k: int(v) for k, v in uji.items()},
            'model': MODEL, 'jumlah_pkl': n_pkl}
    (DATA / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
    print('meta.json ditulis. Folder data siap dipakai dashboard.')


if __name__ == '__main__':
    main()

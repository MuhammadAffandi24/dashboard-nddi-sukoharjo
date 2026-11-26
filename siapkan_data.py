# =====================================================================================
# SIAPKAN DATA DASHBOARD NDDI SAWAH SUKOHARJO
# Sumber : output notebook Kaggle 'notebook-eda-dan-model-nddi-sawah-sukoharjo-2026'
#          (model_2020/prediksi_titik_*.csv, model_2020/metrik.csv, eda_2020/panel_hst_*.csv)
#          + dataset 'dataset-gee-sukoharjo-2020-2026' (batas kecamatan, kanal, sungai)
# Hasil  : folder data/ -> dibaca app.py (Streamlit)
# Pakai  : python siapkan_data.py               unduh langsung dari Kaggle (notebook & dataset publik)
#          python siapkan_data.py --lokal DIR   pakai file yang sudah diunduh manual (dicari rekursif di DIR)
# Jalankan ulang setiap kali notebook di Kaggle di-"Save Version" dengan hasil model baru.
# =====================================================================================
import argparse
import json
import re
import sys
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

KERNEL = 'irpanadi/notebook-eda-dan-model-nddi-sawah-sukoharjo-2026'
DATASET = 'irpanadi/dataset-gee-sukoharjo-2020-2026'
API = 'https://www.kaggle.com/api/v1'
HEADER = {'User-Agent': 'dashboard-nddi-sukoharjo/1.0', 'Accept': '*/*'}   # tanpa Accept, Kaggle membalas 404
MUSIM_UJI = 'MT3_2026'                                                     # = UJI di notebook (M1)
CRS_UTM = 'EPSG:32749'
OUT = Path(__file__).resolve().parent / 'data'

FASE = {'tanam': 'Awal tanam', 'panen': 'Menjelang panen'}                 # = LABEL di notebook
SKENARIO = {'A': 'A tanpa hujan', 'B': 'B dengan hujan'}                   # = SKENARIO di notebook
MODEL = ['Random Forest', 'XGBoost', 'LightGBM', 'SLX', 'SLM', 'Baseline']
BULAN_MT = {'1': 11, '2': 3, '3': 7}                                       # untuk mengurutkan musim secara waktu

FILE_NOTEBOOK = ['metrik.csv', 'panel_hst_tanam.csv', 'panel_hst_panen.csv'] + [
    f'prediksi_titik_{f}_{s}.csv' for f in FASE for s in SKENARIO]
FILE_DATASET = ['kecamatan.geojson', 'osm_canal.geojson', 'osm_river.geojson']
WAJIB = FILE_NOTEBOOK + ['kecamatan.geojson']                              # kanal & sungai opsional


# ---------- ambil file ----------
def minta(url, params=None):
    if params:
        url += '?' + urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADER), timeout=180) as r:
        return r.read()


def unduh_dari_kaggle(tujuan):
    berkas, info = {}, {}
    # 1) output notebook (versi terakhir yang di-commit)
    pemilik, slug = KERNEL.split('/')
    token = None
    while True:
        q = {'userName': pemilik, 'kernelSlug': slug, **({'pageToken': token} if token else {})}
        res = json.loads(minta(f'{API}/kernels/output', q))
        for f in res.get('files', []):
            nama = f['fileName'].split('/')[-1]
            if nama in FILE_NOTEBOOK and nama not in berkas:
                berkas[nama] = tujuan / nama
                berkas[nama].write_bytes(minta(f['url']))
                versi = re.search(r'/kf/(\d+)/', f['url'])
                if versi:
                    info['versi_output_notebook'] = versi.group(1)
                print(f'  notebook : {f["fileName"]}')
        token = res.get('nextPageToken')
        if not token:
            break
    # 2) dataset: cari path file (nama folder dataset bisa berubah), lalu unduh per file
    pemilik, slug = DATASET.split('/')
    daftar, token = [], None
    while True:
        q = {'pageSize': 200, **({'pageToken': token} if token else {})}
        res = json.loads(minta(f'{API}/datasets/list/{pemilik}/{slug}', q))
        daftar += [f['name'] for f in res.get('datasetFiles', [])]
        token = res.get('nextPageTokenNullable') or res.get('nextPageToken')
        if not token:
            break
    for nama in FILE_DATASET:
        cocok = sorted(p for p in daftar if p.split('/')[-1] == nama)
        if cocok:
            berkas[nama] = tujuan / nama
            berkas[nama].write_bytes(minta(f'{API}/datasets/download/{pemilik}/{slug}/'
                                           + urllib.parse.quote(cocok[0], safe='')))
            print(f'  dataset  : {cocok[0]}')
    return berkas, info


def cari_lokal(akar):
    berkas = {}
    for nama in FILE_NOTEBOOK + FILE_DATASET:
        f = sorted(akar.rglob(nama))
        if f:
            berkas[nama] = f[0]
            print(f'  lokal    : {f[0]}')
    return berkas


# ---------- olah ----------
def urut_musim(m):                       # 'MT1_2019_20' -> 1 Nov 2019 (sama dengan URUT_MUSIM di notebook)
    return pd.Timestamp(int(m[4:8]), BULAN_MT[m[2]], 1)


def label_musim(m):                      # 'MT1_2019_20' -> 'MT1 19/20' | 'MT2_2020' -> 'MT2 2020'
    return f'MT1 {m[6:8]}/{m[9:11]}' if m[2] == '1' else f'{m[:3]} {m[4:8]}'


def buat_prediksi(berkas):
    # format panjang (1 baris = 1 titik x 1 model) -> mudah dipakai slicer di Streamlit / Power BI / Looker
    potong = []
    for f, fase in FASE.items():
        for s, skenario in SKENARIO.items():
            P = pd.read_csv(berkas[f'prediksi_titik_{f}_{s}.csv'])
            kurang = set(MODEL + ['pid', 'kecamatan', 'lon', 'lat', 'obs']) - set(P.columns)
            if kurang:
                sys.exit(f'Kolom {sorted(kurang)} tidak ada di prediksi_titik_{f}_{s}.csv')
            d = P.melt(id_vars=['pid', 'kecamatan', 'lon', 'lat', 'obs'], value_vars=MODEL,
                       var_name='model', value_name='nddi_prediksi')
            d.insert(0, 'fase', fase)
            d.insert(1, 'skenario', skenario)
            potong.append(d)
    d = pd.concat(potong, ignore_index=True).rename(columns={'obs': 'nddi_observasi'})
    d['galat'] = d['nddi_prediksi'] - d['nddi_observasi']
    d[['lon', 'lat']] = d[['lon', 'lat']].round(6)
    # 7 desimal: metrik yang dihitung ulang di dashboard tetap sama dengan metrik.csv notebook
    d[['nddi_observasi', 'nddi_prediksi', 'galat']] = d[['nddi_observasi', 'nddi_prediksi', 'galat']].round(7)
    return d[['fase', 'skenario', 'model', 'pid', 'kecamatan', 'lon', 'lat',
              'nddi_observasi', 'nddi_prediksi', 'galat']]


def buat_tren(berkas):
    # Pertahankan koordinat panel bila tersedia, termasuk titik di luar himpunan musim uji.
    potong = []
    for f, fase in FASE.items():
        p = pd.read_csv(berkas[f'panel_hst_{f}.csv'],
                        usecols=lambda c: c in ['pid', 'musim', 'kecamatan', 'NDDI_bersih', 'lon', 'lat'])
        potong.append(p[p['NDDI_bersih'].notna()].assign(fase=fase))
    t = pd.concat(potong, ignore_index=True).rename(columns={'NDDI_bersih': 'nddi'})
    urutan = sorted(t['musim'].unique(), key=urut_musim)
    t['urut'] = t['musim'].map({m: i for i, m in enumerate(urutan)})
    t['musim_label'] = t['musim'].map(label_musim)
    t['nddi'] = t['nddi'].round(5)
    kolom = ['fase', 'urut', 'musim', 'musim_label', 'pid', 'kecamatan', 'nddi']
    kolom += [c for c in ['lon', 'lat'] if c in t]
    return t[kolom].sort_values(['fase', 'urut', 'pid'])


def buat_metrik(berkas):
    m = pd.read_csv(berkas['metrik.csv'])
    return m.rename(columns={'R² titik': 'r2_titik', 'RMSE titik': 'rmse_titik', 'Bias titik': 'bias_titik',
                             'R² kecamatan': 'r2_kecamatan', 'RMSE kecamatan': 'rmse_kecamatan'})


def ke_geojson(gdf, desimal=5):
    # GeoJSON ringkas: koordinat dibulatkan 5 desimal (~1 m)
    fc = json.loads(gdf.to_json(drop_id=True))

    def bulat(c):
        return [bulat(x) for x in c] if isinstance(c, list) else round(c, desimal)

    for ft in fc['features']:
        ft['geometry']['coordinates'] = bulat(ft['geometry']['coordinates'])
    return fc


def buat_kecamatan(berkas):
    g = gpd.read_file(berkas['kecamatan.geojson']).to_crs(4326)
    lab = g.to_crs(CRS_UTM).representative_point().to_crs(4326)          # titik label selalu di dalam poligon
    g['label_lon'], g['label_lat'] = lab.x.round(5), lab.y.round(5)
    kolom = [c for c in ['kec_id', 'kecamatan', 'luas_km2', 'label_lon', 'label_lat'] if c in g]
    return g[kolom + ['geometry']].sort_values('kecamatan').reset_index(drop=True)


def buat_perairan(berkas, kec):
    # kanal + sungai utama (tanpa 'stream'), dipotong ke batas kabupaten, disederhanakan 25 m
    batas = kec.to_crs(CRS_UTM).union_all().buffer(300)
    bagian = []
    for nama, jenis, tipe in [('osm_canal.geojson', 'Kanal irigasi', 'canal'), ('osm_river.geojson', 'Sungai', 'river')]:
        if nama not in berkas:
            continue
        g = gpd.read_file(berkas[nama]).to_crs(CRS_UTM)
        if 'waterway' in g:
            g = g[g['waterway'] == tipe]
        g = g.clip(batas)
        g = g[g.geom_type.isin(['LineString', 'MultiLineString'])].copy()
        g['geometry'] = g.simplify(25)
        g = g[~g.is_empty].explode(index_parts=False)
        g['jenis'] = jenis
        g['nama'] = g['name'].fillna('').str.strip() if 'name' in g else ''
        bagian.append(g[['jenis', 'nama', 'geometry']])
    if not bagian:
        return None
    return gpd.GeoDataFrame(pd.concat(bagian, ignore_index=True), crs=CRS_UTM).to_crs(4326)


def cek_konsisten(pred, tren):
    # observasi di file prediksi harus sama dengan NDDI_bersih musim uji di panel
    for fase in FASE.values():
        a = pred[(pred.fase == fase) & (pred.skenario == SKENARIO['A']) & (pred.model == MODEL[0])]
        b = tren[(tren.fase == fase) & (tren.musim == MUSIM_UJI)]
        m = a.merge(b, on='pid', how='outer', indicator=True)
        selisih = (m['nddi_observasi'] - m['nddi']).abs().max()
        ok = (m['_merge'] == 'both').all() and selisih < 1e-4
        print(f'  cek {fase:15s}: {len(a)} titik uji | cocok dengan panel {MUSIM_UJI}: {"ya" if ok else "TIDAK"}')


def proses(berkas, info):
    kurang = [f for f in WAJIB if f not in berkas]
    if kurang:
        sys.exit(f'File wajib tidak ditemukan: {kurang}')
    OUT.mkdir(exist_ok=True)

    pred = buat_prediksi(berkas)
    tren = buat_tren(berkas)
    cek_konsisten(pred, tren)
    pred.to_csv(OUT / 'prediksi_titik.csv', index=False)
    tren.to_csv(OUT / 'tren_musim.csv', index=False)
    buat_metrik(berkas).to_csv(OUT / 'metrik_model.csv', index=False)

    kec = buat_kecamatan(berkas)
    tulis = lambda nama, fc: (OUT / nama).write_text(json.dumps(fc, ensure_ascii=False, separators=(',', ':')),
                                                     encoding='utf-8')
    tulis('kecamatan.geojson', ke_geojson(kec))
    air = buat_perairan(berkas, kec)
    if air is not None:
        tulis('perairan.geojson', ke_geojson(air))

    meta = {
        'notebook': f'https://www.kaggle.com/code/{KERNEL}',
        'dataset': f'https://www.kaggle.com/datasets/{DATASET}',
        'versi_output_notebook': info.get('versi_output_notebook'),
        'sumber': info.get('sumber', 'Kaggle API (publik)'),
        'musim_uji': MUSIM_UJI,
        'diperbarui': datetime.now().astimezone().isoformat(timespec='minutes'),
        'titik_uji': {f: int(pred[(pred.fase == f) & (pred.skenario == SKENARIO['A'])
                                  & (pred.model == MODEL[0])].shape[0]) for f in FASE.values()},
    }
    tulis('meta.json', meta)

    print(f'\nTersimpan di {OUT}:')
    for p in sorted(OUT.iterdir()):
        print(f'  {p.name:22s} {p.stat().st_size / 1024:8.0f} KB')


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser(description='Siapkan data dashboard NDDI dari output notebook Kaggle.')
    ap.add_argument('--lokal', type=Path, help='folder berisi file hasil unduhan manual (dicari rekursif)')
    a = ap.parse_args()
    if a.lokal:
        print(f'Mencari file di {a.lokal} ...')
        proses(cari_lokal(a.lokal), {'sumber': f'folder lokal {a.lokal}'})
    else:
        print('Mengunduh dari Kaggle ...')
        with tempfile.TemporaryDirectory() as tmp:
            berkas, info = unduh_dari_kaggle(Path(tmp))
            proses(berkas, info)


if __name__ == '__main__':
    main()

# =====================================================================================
# DASHBOARD PETA NDDI SAWAH SUKOHARJO - MUSIM UJI MT3 2026
# Slicer  : fase tanam, skenario fitur, model, kecamatan -> semua peta, KPI & grafik ikut slicer
# Data    : folder data/ (dibuat siapkan_data_pkl.py dari model_2020.zip & eda_2020.zip notebook Kaggle)
# Jalankan: streamlit run app.py
# =====================================================================================
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from animasi_nddi import fig_animasi, lokasi_observasi, skala_observasi
from pkl_nddi import (MENTAH, ModelPKL, fig_heatmap, fig_importance, fig_peta_koefisien, fig_respons, ke_fitur,
                      muat_pkl, nama_fitur, nama_pkl, separuh_skala)

st.set_page_config(page_title='Peta NDDI Sawah Sukoharjo', page_icon='🌾', layout='wide',
                   initial_sidebar_state='collapsed')

DATA = Path(__file__).resolve().parent / 'data'
FASE = ['Awal tanam', 'Menjelang panen']
SKENARIO = ['A tanpa hujan', 'B dengan hujan']
MODEL = ['Random Forest', 'XGBoost', 'XGBoost Optuna', 'LightGBM', 'LightGBM Optuna', 'SLX', 'SLX Queen',
         'SLM', 'SLM Queen', 'SAR', 'SAR Queen', 'GWR', 'GWR Queen', 'MGWR', 'MGWR Queen', 'Baseline']
MODE_PETA = ['Titik sampel', 'Median per kecamatan']
AKURASI = ['Per kecamatan', 'Per titik']          # ukuran akurasi untuk KPI & grafik perbandingan model
PETA_KANAN = ['Prediksi', 'Galat']
TINGGI_PETA = 540
DURASI_ANIMASI = 2200                  # ms per musim (lambat)
CFG_PETA = {'scrollZoom': True, 'displaylogo': False, 'modeBarButtonsToRemove': ['select2d', 'lasso2d'],
            'toImageButtonOptions': {'format': 'png', 'scale': 2, 'filename': 'peta_nddi_sukoharjo'}}
CFG_GRAFIK = {'displaylogo': False,
              'modeBarButtonsToRemove': ['select2d', 'lasso2d', 'autoScale2d', 'zoomIn2d', 'zoomOut2d']}

# Warna data grafik: terbaca di tema terang maupun gelap (sumbu, grid & teks grafik mengikuti tema Streamlit)
AKSEN = '#2a78d6'                      # prediksi / model terpilih
NETRAL = '#898781'                     # observasi & pembanding
PITA = 'rgba(137,135,129,0.18)'        # pita kuartil
# Peta selalu memakai peta dasar terang. NDDI: cokelat = kering, hijau-biru = basah (BrBG, seperti notebook).
# Galat: merah = prediksi lebih kering dari observasi, biru = lebih basah, abu-abu = tepat.
PETA = dict(
    gaya='carto-positron', font='"Source Sans", "Source Sans Pro", "Segoe UI", system-ui, sans-serif',
    ink='#0b0b0b', ink2='#52514e', axis='#c3c2b7', surface='#fcfcfb', kartu='rgba(252,252,251,0.9)',
    garis_kec='#52514e', cincin='rgba(11,11,11,0.32)', redup_kec='rgba(137,135,129,0.30)',
    air={'Kanal irigasi': '#1baf7a', 'Sungai': '#2a78d6'},
    nddi=[[0, '#01665e'], [0.125, '#35978f'], [0.25, '#80cdc1'], [0.375, '#c7eae5'], [0.5, '#f0efec'],
          [0.625, '#f6e8c3'], [0.75, '#dfc27d'], [0.875, '#bf812d'], [1, '#8c510a']],
    galat=[[0, '#2a78d6'], [0.5, '#f0efec'], [1, '#e34948']])


# ---------------------------------------------------------------- data
def versi_data():
    # waktu ubah file di data/ -> cache otomatis diperbarui setelah siapkan_data_pkl.py dijalankan ulang
    return tuple(sorted((f.name, f.stat().st_mtime_ns) for f in DATA.glob('*') if f.is_file()))


@st.cache_data(show_spinner='Memuat data ...')
def muat_data(versi):
    wajib = ['prediksi_titik.csv', 'tren_musim.csv', 'metrik_model.csv', 'kecamatan.geojson']
    kurang = [f for f in wajib if not (DATA / f).exists()]
    if kurang:
        return None, kurang

    def baca_json(nama):
        f = DATA / nama
        return json.loads(f.read_text(encoding='utf-8')) if f.exists() else None

    air = baca_json('perairan.geojson')
    return dict(pred=pd.read_csv(DATA / 'prediksi_titik.csv'), tren=pd.read_csv(DATA / 'tren_musim.csv'),
                metrik=pd.read_csv(DATA / 'metrik_model.csv'), kec=baca_json('kecamatan.geojson'),
                air=ke_garis(air) if air else None, meta=baca_json('meta.json') or {}), []


@st.cache_data(show_spinner='Memuat data model PKL ...')
def muat_tambahan(versi):
    # data bagian tambahan (dibuat siapkan_data_pkl.py); None bila belum ada -> bagian tambahan disembunyikan
    nama = ['fitur_titik_uji.csv', 'importance.csv', 'bobot_spasial.csv', 'koefisien_lokal.csv',
            'bandwidth_lokal.csv']
    if not all((DATA / f).exists() for f in nama):
        return None
    return {f.removesuffix('.csv'): pd.read_csv(DATA / f) for f in nama}


@st.cache_resource(show_spinner='Memuat file PKL ...', max_entries=12)
def model_pkl(model, fase, skenario, _mentah, versi):
    # satu file PKL = satu model × fase × skenario; versi = waktu ubah file -> cache diperbarui otomatis
    return ModelPKL(muat_pkl(DATA / 'model_pkl' / nama_pkl(model, fase, skenario)), _mentah)


def ke_garis(fc):
    # GeoJSON garis -> {jenis: (lon, lat)} dengan None sebagai pemisah antarruas (1 trace per jenis)
    out = {}
    for ft in fc['features']:
        lon, lat = out.setdefault(ft['properties']['jenis'], ([], []))
        g = ft['geometry']
        for ruas in ([g['coordinates']] if g['type'] == 'LineString' else g['coordinates']):
            lon.extend([p[0] for p in ruas] + [None])
            lat.extend([p[1] for p in ruas] + [None])
    return out


@st.cache_data
def hitung_skala(pred):
    # Rentang warna TETAP per fase: tidak berubah saat model, skenario, atau kecamatan diganti,
    # sehingga warna di peta observasi & prediksi bisa dibandingkan langsung.
    out = {}
    for fase, d in pred.groupby('fase'):
        obs = d.drop_duplicates('pid')['nddi_observasi']
        tengah = float(obs.median())
        p2, p98 = np.nanpercentile(np.r_[obs.values, d['nddi_prediksi'].values], [2, 98])
        lebar = max(tengah - p2, p98 - tengah)
        k_obs = d.drop_duplicates('pid').groupby('kecamatan')['nddi_observasi'].median()
        k_pred = d.groupby(['skenario', 'model', 'kecamatan'])['nddi_prediksi'].median()
        t_kec = float(k_obs.median())
        l_kec = max(t_kec - min(k_obs.min(), k_pred.min()), max(k_obs.max(), k_pred.max()) - t_kec)
        k_galat = k_pred.values - k_obs.reindex(k_pred.index.get_level_values('kecamatan')).values
        out[fase] = dict(titik=(tengah - lebar, tengah + lebar), tengah=tengah,
                         kec=(t_kec - l_kec, t_kec + l_kec), tengah_kec=t_kec,
                         galat_titik=float(np.nanpercentile(d['galat'].abs(), 98)),
                         galat_kec=float(np.nanmax(np.abs(k_galat))))
    return out


def metrik(obs, pred):
    # sama dengan fungsi metrik() di notebook (M4)
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    ok = np.isfinite(obs) & np.isfinite(pred)
    obs, pred = obs[ok], pred[ok]
    if len(obs) < 2:
        return np.nan, np.nan, np.nan
    e = pred - obs
    sst = ((obs - obs.mean()) ** 2).sum()
    return (1 - (e ** 2).sum() / sst if sst > 0 else np.nan), float(np.sqrt((e ** 2).mean())), float(e.mean())


def ringkas_kecamatan(d):
    k = (d.groupby('kecamatan')
         .agg(titik=('pid', 'size'), obs=('nddi_observasi', 'median'), pred=('nddi_prediksi', 'median'))
         .reset_index())
    k['galat'] = k['pred'] - k['obs']
    k['rmse'] = k['kecamatan'].map(d.groupby('kecamatan')['galat'].apply(lambda e: float(np.sqrt((e ** 2).mean()))))
    return k


def tabel_model(d_fs):
    baris = []
    for m in MODEL:
        dm = d_fs[d_fs['model'] == m]
        r2, rmse, bias = metrik(dm['nddi_observasi'], dm['nddi_prediksi'])
        k = dm.groupby('kecamatan')[['nddi_observasi', 'nddi_prediksi']].median()
        r2k, rmsek, biask = metrik(k['nddi_observasi'], k['nddi_prediksi']) if len(k) >= 3 else (np.nan,) * 3
        baris.append({'Model': m, 'R² titik': r2, 'RMSE titik': rmse, 'Bias titik': bias,
                      'R² kecamatan': r2k, 'RMSE kecamatan': rmsek, 'Bias kecamatan': biask})
    return pd.DataFrame(baris)


def label_musim(m):                     # 'MT3_2026' -> 'MT3 2026' | 'MT1_2019_20' -> 'MT1 19/20'
    return f'MT1 {m[6:8]}/{m[9:11]}' if m[2] == '1' else f'{m[:3]} {m[4:8]}'


def angka(v, tanda=False):
    if v is None or not np.isfinite(v):
        return '–'
    return f'{v:+.3f}' if tanda else f'{v:.3f}'


# ---------------------------------------------------------------- peta
def batas_kecamatan(geo, nama):
    xs, ys = [], []

    def kumpul(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0])
            ys.append(c[1])
        else:
            for x in c:
                kumpul(x)

    for ft in geo['features']:
        if ft['properties']['kecamatan'] in nama:
            kumpul(ft['geometry']['coordinates'])
    return min(xs), min(ys), max(xs), max(ys)


def pusat_zoom(b, lebar_px=640, tinggi_px=TINGGI_PETA, ruang=1.12):
    # zoom web-mercator (ubin 512 px) agar seluruh kecamatan terpilih masuk ke bingkai peta
    lon0, lat0, lon1, lat1 = b
    merc = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    z_lon = math.log2(lebar_px * 360 / (512 * max(lon1 - lon0, 1e-4) * ruang))
    z_lat = math.log2(tinggi_px * 2 * math.pi / (512 * max(merc(lat1) - merc(lat0), 1e-6) * ruang))
    return dict(lon=(lon0 + lon1) / 2, lat=(lat0 + lat1) / 2), min(z_lon, z_lat, 14)


def warna_di(skala, t):
    # warna (r, g, b) pada posisi t (0-1) di skala warna -> untuk memilih teks label hitam/putih
    t = min(max(t, 0.0), 1.0)
    rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    for (t0, c0), (t1, c1) in zip(skala, skala[1:]):
        if t <= t1:
            f = 0 if t1 == t0 else (t - t0) / (t1 - t0)
            a, b = rgb(c0), rgb(c1)
            return tuple(a[i] + (b[i] - a[i]) * f for i in range(3))
    return rgb(skala[-1][1])


def luminans(rgb):
    lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(c / 255) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def fig_peta(d, nilai, mode, kec_aktif, data, sk, uirev, tampil_air):
    galat = nilai == 'galat'
    cs = PETA['galat'] if galat else PETA['nddi']
    kolom = {'observasi': 'nddi_observasi', 'prediksi': 'nddi_prediksi', 'galat': 'galat'}[nilai]
    per_titik = mode == MODE_PETA[0]
    if per_titik:
        lo, hi = (-sk['galat_titik'], sk['galat_titik']) if galat else sk['titik']
    else:
        lo, hi = (-sk['galat_kec'], sk['galat_kec']) if galat else sk['kec']
    cb = dict(orientation='h', x=0.015, xanchor='left', y=0.015, yanchor='bottom', len=0.5, thickness=9,
              bgcolor=PETA['kartu'], outlinewidth=0, xpad=12, ypad=8, tickformat='.2f', nticks=5,
              tickfont=dict(size=11, color=PETA['ink2']),
              title=dict(side='top', font=dict(size=12, color=PETA['ink2']),
                         text='Galat NDDI · merah = prediksi lebih kering' if galat
                         else 'NDDI · cokelat = lebih kering'))
    geo = data['kec']
    semua = [ft['properties']['kecamatan'] for ft in geo['features']]
    luar = [k for k in semua if k not in kec_aktif]
    fig = go.Figure()

    # 1) kecamatan di luar slicer: abu-abu redup
    if luar:
        fig.add_trace(go.Choroplethmap(
            geojson=geo, featureidkey='properties.kecamatan', locations=luar, z=[0] * len(luar), showscale=False,
            colorscale=[[0, PETA['redup_kec']], [1, PETA['redup_kec']]],
            marker=dict(line=dict(width=0.6, color=PETA['axis'])), hoverinfo='skip'))

    # 2) kecamatan terpilih: choropleth median (mode kecamatan) atau garis batas saja (mode titik)
    sk_kec = ringkas_kecamatan(d)
    sk_kec['nilai'] = sk_kec[{'observasi': 'obs', 'prediksi': 'pred', 'galat': 'galat'}[nilai]]
    if per_titik:
        fig.add_trace(go.Choroplethmap(
            geojson=geo, featureidkey='properties.kecamatan', locations=kec_aktif, z=[0] * len(kec_aktif),
            colorscale=[[0, 'rgba(0,0,0,0)'], [1, 'rgba(0,0,0,0)']], showscale=False,
            marker=dict(line=dict(width=1.2, color=PETA['garis_kec'])), hoverinfo='skip'))
    else:
        fig.add_trace(go.Choroplethmap(
            geojson=geo, featureidkey='properties.kecamatan', locations=sk_kec['kecamatan'], z=sk_kec['nilai'],
            colorscale=cs, zmin=lo, zmax=hi, colorbar=cb,
            marker=dict(opacity=0.92, line=dict(width=1.2, color=PETA['garis_kec'])),
            customdata=sk_kec[['titik', 'obs', 'pred', 'galat']].values,
            hovertemplate='<b>%{location}</b> · %{customdata[0]} titik<br>Median observasi: %{customdata[1]:.3f}'
                          '<br>Median prediksi: %{customdata[2]:.3f}<br>Selisih: %{customdata[3]:+.3f}<extra></extra>'))

    # 3) kanal & sungai (opsional)
    if tampil_air and data['air']:
        for jenis, (lon, lat) in data['air'].items():
            fig.add_trace(go.Scattermap(lon=lon, lat=lat, mode='lines', name=jenis, hoverinfo='skip',
                                        line=dict(width=1.3, color=PETA['air'].get(jenis, AKSEN))))

    # 4) titik sampel: cincin gelap di bawah agar titik bernilai netral tetap terlihat di peta dasar terang
    if per_titik:
        fig.add_trace(go.Scattermap(lon=d['lon'], lat=d['lat'], mode='markers', hoverinfo='skip', showlegend=False,
                                    marker=dict(size=9, color=PETA['cincin'])))
        fig.add_trace(go.Scattermap(
            lon=d['lon'], lat=d['lat'], mode='markers', showlegend=False,
            marker=dict(size=6.5, color=d[kolom], colorscale=cs, cmin=lo, cmax=hi, colorbar=cb),
            customdata=d[['kecamatan', 'pid', 'nddi_observasi', 'nddi_prediksi', 'galat']].values,
            hovertemplate='<b>%{customdata[0]}</b> · titik %{customdata[1]}<br>NDDI observasi: %{customdata[2]:.3f}'
                          '<br>NDDI prediksi: %{customdata[3]:.3f}<br>Galat: %{customdata[4]:+.3f}<extra></extra>'))

    # 5) label kecamatan di lapisan paling atas (below=''), teks putih/hitam mengikuti warna isi.
    #    Baris baru di label peta harus '<br>' (plotly membuang '\n').
    lab = pd.DataFrame([ft['properties'] for ft in geo['features']])
    lab = lab[lab['kecamatan'].isin(kec_aktif)]
    if per_titik:
        lab = lab.assign(teks=lab['kecamatan'], putih=False)
    else:
        lab = lab.merge(sk_kec[['kecamatan', 'nilai']], on='kecamatan')
        lab['teks'] = [f'{k}<br>{v:+.3f}' if galat else f'{k}<br>{v:.3f}' for k, v in zip(lab['kecamatan'], lab['nilai'])]
        lab['putih'] = [luminans(warna_di(cs, (v - lo) / (hi - lo))) < 0.18 for v in lab['nilai']]
    for putih, g in lab.groupby('putih'):
        fig.add_trace(go.Scattermap(lon=g['label_lon'], lat=g['label_lat'], mode='text', text=g['teks'], below='',
                                    hoverinfo='skip', showlegend=False,
                                    textfont=dict(size=12, color='#ffffff' if putih else PETA['ink'],
                                                  family='Open Sans Bold')))

    pusat, zoom = pusat_zoom(batas_kecamatan(geo, kec_aktif))
    fig.update_layout(
        map=dict(style=PETA['gaya'], center=pusat, zoom=zoom), height=TINGGI_PETA, uirevision=uirev,
        margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family=PETA['font'], color=PETA['ink2']),
        hoverlabel=dict(bgcolor=PETA['surface'], bordercolor=PETA['axis'],
                        font=dict(family=PETA['font'], size=12, color=PETA['ink'])),
        showlegend=bool(tampil_air and data['air']),
        legend=dict(x=0.985, xanchor='right', y=0.985, yanchor='top', bgcolor=PETA['kartu'],
                    font=dict(size=12, color=PETA['ink2'])))
    return fig


# ---------------------------------------------------------------- grafik (warna sumbu & teks dari tema Streamlit)
def gaya(fig, tinggi, legenda=True):
    fig.update_layout(height=tinggi, showlegend=legenda, margin=dict(l=8, r=24, t=34 if legenda else 10, b=8),
                      legend=dict(orientation='h', x=0, xanchor='left', y=1.0, yanchor='bottom',
                                  traceorder='normal', title_text=''))
    fig.update_xaxes(zeroline=False, automargin=True)
    fig.update_yaxes(zeroline=False, automargin=True)
    return fig


def fig_model(tab, model, tingkat='titik'):
    # tingkat = 'titik' atau 'kecamatan' -> kolom R², RMSE, dan Bias yang dipakai
    r2c, rmsec, biasc = f'R² {tingkat}', f'RMSE {tingkat}', f'Bias {tingkat}'
    s = tab.sort_values(r2c, na_position='first')             # terbaik di atas
    v = s[r2c].fillna(0)
    lo, hi = min(0.0, v.min()), max(0.0, v.max())
    ruang = (hi - lo) * 0.16 or 0.1                           # ruang untuk label angka di ujung batang
    pilih = (s['Model'] == model).values
    fig = go.Figure(go.Bar(
        x=s[r2c], y=s['Model'], orientation='h', width=0.55, cliponaxis=False,
        marker=dict(color=np.where(pilih, AKSEN, NETRAL), opacity=np.where(pilih, 1.0, 0.45), cornerradius=4),
        text=[angka(x) for x in s[r2c]], textposition='outside',
        customdata=s[[rmsec, biasc]].values,
        hovertemplate=f'<b>%{{y}}</b><br>R² {tingkat}: %{{x:.3f}}<br>RMSE: %{{customdata[0]:.3f}}<br>'
                      'Bias: %{customdata[1]:+.3f}<extra></extra>'))
    gaya(fig, max(290, 26 * len(s) + 70), legenda=False)            # 16 model -> grafik ikut lebih tinggi
    fig.update_xaxes(title_text=f'R² per {tingkat} (lebih tinggi = lebih baik)', showgrid=True,
                     range=[lo - (ruang if lo < 0 else 0), hi + ruang], zeroline=True, zerolinewidth=1)
    fig.update_yaxes(showgrid=False)
    return fig


def fig_tren(t, pred_med, label_uji, model):
    g = (t.groupby(['urut', 'musim_label'])['nddi']
         .agg(med='median', q1=lambda s: s.quantile(0.25), q3=lambda s: s.quantile(0.75), n='size')
         .reset_index().sort_values('urut'))
    x = g['musim_label'].tolist()
    fig = go.Figure()
    # pita kuartil digambar dulu (di bawah garis); urutan legenda diatur legendrank
    fig.add_trace(go.Scatter(x=x, y=g['q3'], mode='lines', line=dict(width=0), hoverinfo='skip', showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=g['q1'], mode='lines', line=dict(width=0), fill='tonexty', fillcolor=PITA,
                             name='50% titik tengah', hoverinfo='skip', legendrank=2))
    fig.add_trace(go.Scatter(
        x=x, y=g['med'], mode='lines+markers', name='Observasi (median)', customdata=g[['n', 'q1', 'q3']].values,
        line=dict(color=NETRAL, width=2), marker=dict(size=7, color=NETRAL), legendrank=1,
        hovertemplate='Observasi %{y:.3f} · kuartil %{customdata[1]:.3f}–%{customdata[2]:.3f} · '
                      '%{customdata[0]} titik<extra></extra>'))
    if label_uji in x and np.isfinite(pred_med):
        i = x.index(label_uji)
        fig.add_vrect(x0=i - 0.5, x1=i + 0.5, fillcolor=NETRAL, opacity=0.15, line_width=0, layer='below',
                      annotation_text='musim uji', annotation_position='top left',
                      annotation_font=dict(size=11, color=NETRAL))
        fig.add_trace(go.Scatter(
            x=[label_uji], y=[pred_med], mode='markers', name=f'Prediksi {model}', legendrank=3,
            marker=dict(symbol='diamond', size=13, color=AKSEN),
            hovertemplate=f'Prediksi {model} %{{y:.3f}}<extra></extra>'))
    gaya(fig, 330)
    fig.update_layout(hovermode='x unified')
    fig.update_xaxes(type='category', tickangle=-45, showgrid=False)
    fig.update_yaxes(title_text='NDDI (tinggi = lebih kering)', showgrid=True)
    return fig


# ---------------------------------------------------------------- slicer
def slicer(label, opsi, key, **kw):
    """Slicer pilih-satu (segmented control) yang tidak bisa dikosongkan, seperti slicer Power BI."""
    cadangan = f'_{key}_terakhir'
    if key not in st.session_state:
        st.session_state[key] = opsi[0]

    def jaga():
        if st.session_state[key] is None:                      # klik ulang tombol aktif -> kembalikan
            st.session_state[key] = st.session_state.get(cadangan, opsi[0])
        st.session_state[cadangan] = st.session_state[key]

    st.segmented_control(label, opsi, key=key, on_change=jaga, **kw)
    return st.session_state[key] or opsi[0]


# ================================================================ HALAMAN
data, kurang = muat_data(versi_data())
if data is None:
    st.error(f'File data belum ada di folder data/: {", ".join(kurang)}.\n\n'
             'Jalankan dulu `python siapkan_data_pkl.py --model model_2020.zip --eda eda_2020.zip` '
             'untuk menyiapkan data dari output notebook Kaggle.')
    st.stop()

pred, tren, meta = data['pred'], data['tren'], data['meta']
skala = hitung_skala(pred)
musim_uji = meta.get('musim_uji', 'MT3_2026')
label_uji = label_musim(musim_uji)
semua_kec = sorted(pred['kecamatan'].unique())

st.markdown('<style>[data-testid="stMainBlockContainer"]{padding-top:2.2rem;padding-bottom:2rem}</style>',
            unsafe_allow_html=True)
st.title('Peta NDDI Sawah Kabupaten Sukoharjo')

# ---- slicer (satu panel di atas; semua visual di bawahnya ikut tersaring)
with st.container(border=True):
    c1, c2, c3 = st.columns([1.15, 1.35, 2.6], gap='medium')
    with c1:
        fase = slicer('Fase tanam', FASE, 'fase',
                      help='Awal tanam: median citra dari tanggal tanam (T0) s.d. T0 + 30 hari.  \n'
                           'Menjelang panen: dari puncak EVI s.d. puncak + 30 hari.')
    with c2:
        skenario = slicer('Skenario fitur', SKENARIO, 'skenario', format_func=lambda s: s.replace(' ', ' · ', 1),
                          help='A: tanpa fitur hujan.  \nB: + curah hujan CHIRPS 30 hari sebelum & selama jendela.')
    with c3:
        akurasi = slicer('Ukuran akurasi', AKURASI, 'akurasi',
                         help='Per kecamatan: median observasi vs median prediksi tiap kecamatan (seperti notebook).  \n'
                              'Per titik: setiap titik sawah dibandingkan langsung, lebih ketat dan lebih berisik.')
    # 16 model -> slicer Model di baris sendiri, lebar penuh
    model = slicer('Model', MODEL, 'model',
                   help='Optuna = XGBoost/LightGBM dengan parameter hasil tuning (50 trial).  \n'
                        'SLX, SLM, SAR = regresi spasial dengan bobot KNN-8; versi Queen memakai '
                        'ketetanggaan antarkecamatan.  \nGWR & MGWR = regresi terboboti geografis '
                        '(kernel Gaussian; Queen = hanya kecamatan sendiri & tetangga).  \n'
                        'Baseline = rata-rata NDDI data latih (acuan).')
    kec_pilih = st.pills('Kecamatan · kosongkan untuk semua', semua_kec, selection_mode='multi', key='kecamatan',
                         help='Klik satu atau beberapa kecamatan. Tanpa pilihan = semua 12 kecamatan.')

kec_aktif = list(kec_pilih) or semua_kec
d_fs = pred[(pred['fase'] == fase) & (pred['skenario'] == skenario) & pred['kecamatan'].isin(kec_aktif)]
d = d_fs[d_fs['model'] == model]
per_kec = akurasi == AKURASI[0]
if per_kec:                                                   # median per kecamatan (sama dengan notebook, M4)
    kk = d.groupby('kecamatan')[['nddi_observasi', 'nddi_prediksi']].median()
    r2, rmse, bias = metrik(kk['nddi_observasi'], kk['nddi_prediksi']) if len(kk) >= 3 else (np.nan,) * 3
else:
    r2, rmse, bias = metrik(d['nddi_observasi'], d['nddi_prediksi'])
med_obs, med_pred = d['nddi_observasi'].median(), d['nddi_prediksi'].median()
sk = skala[fase]

# ---- KPI
k = st.columns(6)
if per_kec:
    k[0].metric('Kecamatan', f'{d["kecamatan"].nunique()}', border=True,
                help=f'{len(d)} titik sawah dengan NDDI valid di musim uji {label_uji}, diringkas menjadi '
                     'median per kecamatan.')
else:
    k[0].metric('Titik uji', f'{len(d)}', border=True,
                help=f'Titik sawah dengan NDDI valid di musim uji {label_uji} ({len(kec_aktif)} kecamatan).')
k[1].metric('Median NDDI observasi', angka(med_obs), border=True)
k[2].metric('Median NDDI prediksi', angka(med_pred), border=True,
            help=f'Selisih terhadap median observasi: {med_pred - med_obs:+.3f}.')
tingkat = 'kecamatan' if per_kec else 'titik'
k[3].metric(f'R² per {tingkat}', angka(r2), border=True,
            help=('1 − SSE/SST antara median observasi dan median prediksi tiap kecamatan (rumus notebook, M4). '
                  'Butuh minimal 3 kecamatan.' if per_kec else
                  '1 − SSE/SST pada titik terpilih (rumus sama dengan notebook, M4).'))
k[4].metric(f'RMSE per {tingkat}', angka(rmse), border=True)
k[5].metric('Bias', angka(bias, tanda=True), border=True,
            help=('Rata-rata (median prediksi − median observasi) antarkecamatan. ' if per_kec else
                  'Rata-rata (prediksi − observasi). ') + 'Positif = model menduga lebih kering.')

# ---- animasi observasi lintas musim
st.markdown('### NDDI observasi · perubahan antar musim')
a1, a2 = st.columns([3, 1], vertical_alignment='bottom')
with a1:
    mode_animasi = st.segmented_control('Tampilan animasi', MODE_PETA,
                                        default=MODE_PETA[1], key='mode_animasi') or MODE_PETA[1]
with a2:
    air_animasi = st.toggle('Kanal & sungai', key='air_animasi', disabled=data['air'] is None)

t_fase = lokasi_observasi(tren[tren['fase'] == fase], pred)
musim_animasi = (tren[['urut', 'musim', 'musim_label']].drop_duplicates()
                 .sort_values('urut'))
per_titik = mode_animasi == MODE_PETA[0]
pusat_animasi, zoom_animasi = pusat_zoom(batas_kecamatan(data['kec'], kec_aktif), lebar_px=1000)
st.plotly_chart(fig_animasi(
    t_fase, musim_animasi, data['kec'], data['air'] if air_animasi else None, kec_aktif,
    per_titik, skala_observasi(t_fase, per_titik), PETA, pusat_animasi, zoom_animasi,
    durasi=DURASI_ANIMASI),
    key=f'animasi_obs_{fase}_{mode_animasi}_{air_animasi}_{"|".join(sorted(kec_aktif))}',
    config=CFG_PETA, theme=None)
st.caption(f'Putar / Jeda / Awal, atau pilih musim pada penggeser. Animasi mengikuti fase {fase.lower()} dan kecamatan '
           '(model & skenario tidak berpengaruh). Skala warna tetap untuk semua musim; abu-abu = tidak ada observasi.')
if per_titik:
    t_pilih = t_fase[t_fase['kecamatan'].isin(kec_aktif)]
    hilang = (~np.isfinite(t_pilih[['lon', 'lat']]).all(axis=1)).sum()
    if hilang:
        st.info(f'{hilang:,} observasi titik-musim belum memiliki koordinat dan tidak ditampilkan sebagai titik. '
                'Pilih Median per kecamatan untuk menyertakan seluruh observasi valid.')

# ---- perbandingan peta pada musim uji
st.markdown(f'### Perbandingan musim uji · {label_uji}')
b1, b2, b3 = st.columns([1.3, 1.9, 2.8], vertical_alignment='bottom')
if st.session_state.get('_akurasi_peta') != akurasi:          # ukuran akurasi berganti -> peta ikut menyesuaikan
    st.session_state['mode_peta'] = MODE_PETA[1] if per_kec else MODE_PETA[0]
    st.session_state['_akurasi_peta'] = akurasi
with b1:
    mode = slicer('Tampilan peta', MODE_PETA, 'mode_peta')
with b2:
    kanan = slicer('Peta kanan', PETA_KANAN, 'peta_kanan',
                   format_func=lambda s: 'Error (prediksi − observasi)' if s == 'Galat' else s)
with b3:
    tampil_air = st.toggle('Kanal & sungai', key='air', disabled=data['air'] is None)

uirev = '|'.join(sorted(kec_aktif))                           # zoom direset hanya saat pilihan kecamatan berubah
p1, p2 = st.columns(2, gap='medium')
with p1:
    st.markdown(f'**NDDI observasi** · Sentinel-2, {label_uji}')
    st.plotly_chart(fig_peta(d, 'observasi', mode, kec_aktif, data, sk, uirev, tampil_air),
                    key='peta_obs', config=CFG_PETA, theme=None)
with p2:
    if kanan == 'Prediksi':
        st.markdown(f'**NDDI prediksi** · {model}, skenario {skenario[0]}')
    else:
        st.markdown(f'**Galat prediksi** · {model}, skenario {skenario[0]} (merah = terlalu kering, biru = terlalu basah)')
    st.plotly_chart(fig_peta(d, 'prediksi' if kanan == 'Prediksi' else 'galat', mode, kec_aktif, data, sk,
                             uirev, tampil_air),
                    key='peta_kanan_fig', config=CFG_PETA, theme=None)
tengah = sk['tengah'] if mode == MODE_PETA[0] else sk['tengah_kec']
st.caption(f'Kedua peta memakai skala warna yang sama dan tetap untuk fase {fase.lower()} di semua model, skenario, '
           f'dan kecamatan; warna netral = median observasi ({tengah:.3f}). Gulir untuk zoom, klik ganda untuk kembali.')

# ---- grafik
k_kec = ringkas_kecamatan(d)
tab = tabel_model(d_fs)
g3, g4 = st.columns(2, gap='medium')
with g3:
    st.markdown(f'**Perbandingan model** · {fase.lower()}, skenario {skenario[0]}, {len(kec_aktif)} kecamatan')
    st.plotly_chart(fig_model(tab, model, tingkat), key='g_model', config=CFG_GRAFIK)
    mb = data['metrik']
    mb = mb[(mb['fase'] == fase) & (mb['model'] != 'Baseline')].sort_values(f'rmse_{tingkat}')
    if len(mb):
        st.caption(f'Model terbaik di notebook untuk fase ini (RMSE {tingkat} terendah, semua kecamatan): '
                   f'**{mb.iloc[0]["model"]}**, skenario {mb.iloc[0]["skenario"]}.')
with g4:
    st.markdown(f'**Tren NDDI per musim 2019–2026** · {fase.lower()}, {len(kec_aktif)} kecamatan')
    t = tren[(tren['fase'] == fase) & tren['kecamatan'].isin(kec_aktif)]
    st.plotly_chart(fig_tren(t, med_pred, label_uji, model), key='g_tren', config=CFG_GRAFIK)

# ================================================================ TAMBAHAN: MODEL PKL & BOBOT SPASIAL
# Semua bagian di bawah ini baru; ikut slicer fase, skenario, model, dan kecamatan di atas.
CATATAN_SIMULASI = {
    'konstan': 'Baseline selalu memprediksi rata-rata NDDI data latih, jadi tidak berubah walau fitur diubah.',
    'pohon': 'Prediksi langsung dari estimator di file PKL.',
    'slx': 'SLX: rata-rata fitur tetangga (W·X) tetap; hanya fitur titik ini yang diubah.',
    'lag': 'SLM/SAR: perubahan dihitung lewat (I − ρW)⁻¹, termasuk umpan balik dari tetangga ke titik ini.',
    'lokal': 'GWR/MGWR: memakai koefisien lokal milik titik ini.',
}
BOBOT_OPSI = {'Bobot W': ['Proporsi bobot W'], 'SLX': ['Ketinggian +1 SD di sumber'],
              'SLM': ['Satu langkah ρW', 'Rambatan total'], 'SAR': ['Satu langkah ρW', 'Rambatan total'],
              'GWR': ['Bobot kernel', 'Sensitivitas kalibrasi'],
              'MGWR': ['Bobot kernel (intersep)', 'Sensitivitas kalibrasi']}
PENJELASAN_BOBOT = {
    'Proporsi bobot W': 'Rata-rata bobot W yang diterima titik uji di kecamatan penerima dari titik di kecamatan '
                        'sumber; tiap baris berjumlah 1. KNN-8 = 8 titik terdekat (kebanyakan kecamatan sendiri). '
                        'Queen = semua titik di kecamatan yang bersinggungan (tanpa kecamatan sendiri).',
    'Ketinggian +1 SD di sumber': 'Perubahan NDDI penerima bila ketinggian di kecamatan sumber naik 1 SD. '
                                  'Diagonal = efek langsung (β); luar diagonal = efek lewat fitur tetangga (β_W · W).',
    'Satu langkah ρW': 'ρ × W: seberapa kuat NDDI kecamatan sumber langsung ikut menaikkan NDDI penerima '
                       'dalam satu langkah lag spasial.',
    'Rambatan total': 'Elemen (I − ρW)⁻¹: total rambatan termasuk umpan balik berantai antar tetangga. '
                      'Diagonal > 1 = efek yang kembali ke kecamatan sendiri.',
    'Bobot kernel': 'Proporsi bobot kernel Gaussian dari titik latih di kecamatan sumber saat koefisien lokal '
                    'penerima dikalibrasi. Queen membatasi ke kecamatan sendiri dan tetangganya.',
    'Bobot kernel (intersep)': 'Seperti GWR, memakai bandwidth intersep MGWR. Queen membatasi ke kecamatan sendiri '
                               'dan tetangganya.',
    'Sensitivitas kalibrasi': 'Perubahan prediksi NDDI penerima bila respons historis (NDDI latih) di kecamatan '
                              'sumber naik 1 unit, dengan bandwidth tetap.',
}
MODEL_LOKAL = ['GWR', 'GWR Queen', 'MGWR', 'MGWR Queen']


def pilihan_aman(key, opsi, bawaan):
    # nilai widget lama yang tidak ada di opsi baru (mis. setelah slicer berubah) -> kembali ke bawaan
    if st.session_state.get(key) not in opsi:
        st.session_state[key] = bawaan if bawaan in opsi else opsi[0]


tb = muat_tambahan(versi_data())
if tb is None:
    st.info('Bagian model PKL belum tersedia. Jalankan `python siapkan_data_pkl.py --model model_2020.zip '
            '--eda eda_2020.zip` untuk menyiapkan datanya.')
else:
    # ---- simulasi prediksi dari file PKL
    st.markdown(f'### Simulasi model PKL · {model}')
    f_pkl = DATA / 'model_pkl' / nama_pkl(model, fase, skenario)
    if d.empty or not f_pkl.exists():
        st.info(f'File {f_pkl.name} belum ada di data/model_pkl atau tidak ada titik uji pada pilihan ini.')
    else:
        mentah_fase = tb['fitur_titik_uji'][tb['fitur_titik_uji']['fase'] == fase].reset_index(drop=True)
        try:
            mp = model_pkl(model, fase, skenario, mentah_fase, f_pkl.stat().st_mtime_ns)
        except Exception as e:                                    # satu PKL gagal -> bagian lain tetap jalan
            mp = None
            st.warning(f'File {f_pkl.name} gagal dibuka ({type(e).__name__}: {e}). Simulasi untuk model ini '
                       'dilewati; bagian lain dashboard tetap bisa dipakai.')
    if not d.empty and f_pkl.exists() and mp is not None:
        titik = d.sort_values(['kecamatan', 'pid'])
        label_titik = dict(zip(titik['pid'], titik['kecamatan'] + ' · titik ' + titik['pid'].astype(str)))
        key_pid = f'sim_pid_{fase}'
        pilihan_aman(key_pid, titik['pid'].tolist(), titik['pid'].iloc[0])
        s1, s2 = st.columns([2, 4], vertical_alignment='bottom')
        with s1:
            pid = st.selectbox('Titik uji', titik['pid'].tolist(), format_func=label_titik.get, key=key_pid,
                               help='Titik sawah di musim uji yang ikut slicer kecamatan.')
        i = mp.indeks(pid)
        baris = mp.mentah.iloc[[i]].reset_index(drop=True)
        edit = [m for m in MENTAH if m['fitur'] in mp.info['fitur_input']]
        kunci = {m['kol']: f'sim_{fase}_{pid}_{m["kol"]}' for m in edit}

        def nilai_asli(m):
            v = baris[m['kol']].iloc[0]
            if pd.notna(v):
                return float(v), False
            f = float(mp.X[m['fitur']].iloc[i])                  # kosong -> median data latih (seperti notebook)
            return (float(np.expm1(f)) if m['log'] else f), True

        def kembalikan():
            for k in kunci.values():
                st.session_state.pop(k, None)

        with s2:
            st.button('Kembalikan nilai asli', icon=':material/restart_alt:', on_click=kembalikan)
        with st.container(border=True):
            kol = st.columns(5)
            for j, m in enumerate(edit):
                if j and j % 5 == 0:
                    kol = st.columns(5)
                asli, isi_median = nilai_asli(m)
                if kunci[m['kol']] not in st.session_state:
                    st.session_state[kunci[m['kol']]] = asli
                fmt = {0.01: '%.3f', 0.1: '%.2f'}.get(m['step'], '%.1f')
                with kol[j % 5]:
                    st.number_input(f"{m['label']} ({m['satuan']})", key=kunci[m['kol']], step=m['step'], format=fmt,
                                    min_value=0.0 if m['log'] or m['satuan'] == 'mm' else None,
                                    help=(m.get('bantuan', '') + f'  \nNilai asli: {asli:,.3f} {m["satuan"]}.'
                                          + ('  \nKosong di data, diisi median data latih.' if isi_median else '')))
        baru = baris.copy()
        for m in edit:
            baru[m['kol']] = st.session_state[kunci[m['kol']]]
        p_sim = float(mp.prediksi_titik(i, ke_fitur(baru, mp.info))[0])
        p_asli, obs = float(mp.asli[i]), float(baris['nddi_observasi'].iloc[0])
        diubah = [m['label'] for m in edit if not np.isclose(st.session_state[kunci[m['kol']]], nilai_asli(m)[0])]

        k = st.columns(4)
        k[0].metric('NDDI observasi', angka(obs), border=True, help=f'Sentinel-2, musim uji {label_uji}.')
        k[1].metric('Prediksi asli (PKL)', angka(p_asli), border=True,
                    help='Prediksi file PKL dengan nilai fitur asli; sama dengan peta, KPI, dan tabel.')
        k[2].metric('Prediksi simulasi', angka(p_sim), border=True, delta_color='off',
                    delta=f'{p_sim - p_asli:+.3f} dari prediksi asli' if diubah else None)
        k[3].metric('Simulasi − observasi', angka(p_sim - obs, tanda=True), border=True,
                    help='Positif = model menduga lebih kering dari observasi.')
        st.caption(('Fitur diubah: ' + ', '.join(diubah) + '. ' if diubah else
                    'Ubah nilai fitur di atas untuk melihat prediksi berubah. ')
                   + CATATAN_SIMULASI[mp.jenis] + ' Musim tanam (MT3) tetap.')

        g5, g6 = st.columns(2, gap='medium')
        with g5:
            st.markdown(f'**Pengaruh fitur** · {model}, {fase.lower()}, skenario {skenario[0]}')
            imp = tb['importance']
            imp = imp[(imp['model'] == model) & (imp['fase'] == fase) & (imp['skenario'] == skenario)]
            if imp.empty:
                st.info('Baseline tidak memakai fitur, jadi tidak punya nilai pengaruh fitur.')
            else:
                fi = fig_importance(imp, AKSEN)
                st.plotly_chart(gaya(fi, fi.layout.height, legenda=bool(fi.layout.showlegend)), key='g_importance',
                                config=CFG_GRAFIK)
                st.caption(f'Metode: {imp["metode"].iloc[0]}. Dihitung untuk seluruh model, '
                           'tidak ikut slicer kecamatan.')
        with g6:
            st.markdown(f'**Kurva respons** · {label_titik[pid]}, fitur lain tetap')
            label_edit = {m['label']: m for m in edit}
            urut_imp = [nama_fitur(f) for f in imp.sort_values('skor', ascending=False)['fitur']] if len(imp) else []
            bawaan = next((x for x in urut_imp if x in label_edit), next(iter(label_edit)))
            pilihan_aman('sim_kurva', list(label_edit), bawaan)
            m = label_edit[st.selectbox('Fitur yang digeser', list(label_edit), key='sim_kurva')]
            sebaran = mp.mentah[m['kol']].astype(float).dropna()
            x_now, x_ori = float(baru[m['kol']].iloc[0]), nilai_asli(m)[0]
            grid = (np.nanquantile(sebaran, np.linspace(0.02, 0.98, 41)) if len(sebaran) > 1
                    else np.linspace(x_ori * 0.5, x_ori * 1.5 + 0.1, 41))
            grid = np.unique(np.r_[grid, x_now, x_ori])
            variasi = pd.concat([baru] * len(grid), ignore_index=True)
            variasi[m['kol']] = grid
            y_grid = mp.prediksi_titik(i, ke_fitur(variasi, mp.info))
            st.plotly_chart(gaya(fig_respons(grid, y_grid, x_now, p_sim, x_ori, obs, m['label'], m['satuan'],
                                             AKSEN, NETRAL), 330),
                            key='g_respons', config=CFG_GRAFIK)
            st.caption('Rentang sumbu = persentil 2–98 nilai fitur ini di semua titik uji fase ini.')

    # ---- bobot spasial antarkecamatan: KNN vs Queen
    st.markdown('### Bobot spasial · KNN vs Queen')
    keluarga_model = next((k for k in BOBOT_OPSI if model.startswith(k)), 'Bobot W')
    if 'bobot_kel' not in st.session_state:
        st.session_state['bobot_kel'] = keluarga_model
    w1, w2, w3 = st.columns([3.2, 2.6, 1.6], vertical_alignment='bottom')
    with w1:
        kel = slicer('Model spasial', list(BOBOT_OPSI), 'bobot_kel',
                     help='Bobot W dipakai SLX, SLM, dan SAR. GWR & MGWR memakai kernel Gaussian.')
    with w2:
        tamp = slicer('Tampilan', BOBOT_OPSI[kel], f'bobot_tamp_{kel}')
    with w3:
        tanpa_diag = st.toggle('Skala tanpa diagonal', key='bobot_diag',
                               help='Skala warna dari nilai luar diagonal, agar pengaruh antarkecamatan '
                                    'lebih terlihat. Angka di sel tetap nilai asli.')
    bs = tb['bobot_spasial']
    q = bs[(bs['keluarga'] == kel) & (bs['tampilan'] == tamp) & (bs['fase'] == fase)
           & bs['skenario'].isin([skenario, 'semua'])]
    if q.empty:
        st.info('Matriks ini tidak tersedia untuk pilihan sekarang.')
    else:
        bertanda, satuan = bool(q['bertanda'].iloc[0]), q['satuan'].iloc[0]
        nilai_skala = q.loc[q['penerima'] != q['sumber'], 'nilai'] if tanpa_diag else q['nilai']
        batas = float(nilai_skala.abs().max()) or 1e-6
        h1, h2 = st.columns(2, gap='medium')
        for kolom, metode in zip((h1, h2), sorted(q['metode'].unique(), key=lambda x: x == 'Queen')):
            mat = (q[q['metode'] == metode].pivot(index='penerima', columns='sumber', values='nilai')
                   .reindex(index=[x for x in semua_kec if x in kec_aktif], columns=semua_kec))
            with kolom:
                st.markdown(f'**{metode}** · {fase.lower()}' + ('' if kel == 'Bobot W' else f', skenario {skenario[0]}'))
                fh = fig_heatmap(mat, bertanda, batas, satuan, PETA['nddi'])
                st.plotly_chart(gaya(fh, fh.layout.height, legenda=False), key=f'hm_{metode}', config=CFG_GRAFIK)
        st.caption(PENJELASAN_BOBOT[tamp] + ' Baris = kecamatan penerima (ikut slicer kecamatan), '
                   'kolom = kecamatan sumber. Kedua matriks memakai skala warna yang sama.')

    # ---- koefisien lokal GWR / MGWR per titik uji
    st.markdown(f'#### Koefisien lokal GWR / MGWR · {fase.lower()}, skenario {skenario[0]}')
    if 'model_lokal' not in st.session_state:
        st.session_state['model_lokal'] = model if model in MODEL_LOKAL else MODEL_LOKAL[0]
    kl_semua = tb['koefisien_lokal']
    l1, l2 = st.columns([3.2, 2.8], vertical_alignment='bottom')
    with l1:
        m_lok = slicer('Model lokal', MODEL_LOKAL, 'model_lokal')
    kl = (kl_semua[(kl_semua['model'] == m_lok) & (kl_semua['fase'] == fase) & (kl_semua['skenario'] == skenario)]
          .dropna(axis=1, how='all'))
    opsi_koef = [c for c in kl.columns if c not in ('model', 'fase', 'skenario', 'pid')]
    pilihan_aman('koef_lokal', opsi_koef, 'riwayat_nddi')
    with l2:
        koef = st.selectbox('Koefisien', opsi_koef, format_func=nama_fitur, key='koef_lokal')
    v_all = kl[koef].to_numpy(float)
    skala_koef = None                                          # None -> skala divergen penuh PETA['nddi']
    if koef == 'intersep':                                     # intersep = NDDI lokal saat fitur di rata-rata
        rentang = tuple(np.nanpercentile(v_all, [2, 98]))
        judul_cb = 'Intersep · NDDI lokal (cokelat = lebih kering)'
    else:
        p2, p98 = np.nanpercentile(v_all, [2, 98])
        lebar = float(max(abs(p2), abs(p98))) or 1e-6
        judul_cb = 'Δ NDDI per +1 SD · cokelat = menaikkan NDDI'
        if p2 >= 0:                                            # semua positif -> skala 0 (netral) s.d. cokelat
            rentang, skala_koef = (0.0, lebar), separuh_skala(PETA['nddi'], atas=True)
        elif p98 <= 0:                                         # semua negatif -> hijau-biru s.d. 0 (netral)
            rentang, skala_koef = (-lebar, 0.0), separuh_skala(PETA['nddi'], atas=False)
        else:
            rentang = (-lebar, lebar)
    dk = d[['pid', 'kecamatan', 'lon', 'lat']].merge(kl[['pid', koef]].rename(columns={koef: 'nilai'}), on='pid')
    p3, p4 = st.columns([3.2, 1.8], gap='medium')
    with p3:
        pusat_k, zoom_k = pusat_zoom(batas_kecamatan(data['kec'], kec_aktif), lebar_px=760)
        st.plotly_chart(fig_peta_koefisien(dk, data['kec'], kec_aktif, PETA, pusat_k, zoom_k, TINGGI_PETA, rentang,
                                           judul_cb, uirev, skala_koef), key='peta_koef', config=CFG_PETA,
                        theme=None)
    with p4:
        bw = tb['bandwidth_lokal']
        bw = bw[(bw['model'] == m_lok) & (bw['fase'] == fase) & (bw['skenario'] == skenario)]
        bw_k = bw.loc[bw['koefisien'].isin([koef, 'semua']), 'bandwidth_m']
        st.markdown(f'**Median per kecamatan** · {nama_fitur(koef)}')
        ringkas = (dk.groupby('kecamatan')['nilai'].agg(['median', 'size']).reset_index()
                   .rename(columns={'kecamatan': 'Kecamatan', 'median': 'Median', 'size': 'Titik'})
                   .sort_values('Median', ascending=False))
        st.dataframe(ringkas, hide_index=True, height=min(460, 35 * len(ringkas) + 38),
                     column_config={'Median': st.column_config.NumberColumn(format='%+.4f')})
        if len(bw_k):
            st.caption(f'Bandwidth {m_lok}: {float(bw_k.iloc[0]):,.0f} m'
                       + (' (semua koefisien).' if (bw['koefisien'] == 'semua').any() else ' untuk koefisien ini.'))
    st.caption('Koefisien = perubahan NDDI bila fitur naik 1 SD (fitur dibakukan seperti di notebook). '
               'Cokelat = fitur menaikkan NDDI (lebih kering), hijau-biru = menurunkan. '
               'Skala warna tetap untuk semua kecamatan pada pilihan ini.')

# ---- tabel & unduh
with st.expander('Tabel per kecamatan, metrik semua model, dan unduh data'):
    f3 = st.column_config.NumberColumn(format='%.3f')
    st.markdown(f'**Per kecamatan** · {model}, {fase.lower()}, skenario {skenario[0]}')
    tk = k_kec.sort_values('obs', ascending=False).rename(columns={
        'kecamatan': 'Kecamatan', 'titik': 'Titik', 'obs': 'Median observasi', 'pred': 'Median prediksi',
        'galat': 'Selisih', 'rmse': 'RMSE titik'})
    st.dataframe(tk, hide_index=True, column_config={c: f3 for c in tk.columns[2:]})
    st.markdown(f'**Metrik semua model** · {fase.lower()}, skenario {skenario[0]}, {len(kec_aktif)} kecamatan')
    st.dataframe(tab, hide_index=True, column_config={c: f3 for c in tab.columns[1:]})
    u1, u2 = st.columns(2)
    nama = f'{fase}_{skenario[0]}_{model}'.lower().replace(' ', '_')
    u1.download_button('Unduh data titik (CSV)', icon=':material/download:',
                       data=d.to_csv(index=False).encode('utf-8-sig'), file_name=f'nddi_titik_{nama}.csv',
                       mime='text/csv')
    u2.download_button('Unduh ringkasan kecamatan (CSV)', icon=':material/download:',
                       data=tk.to_csv(index=False).encode('utf-8-sig'), file_name=f'nddi_kecamatan_{nama}.csv',
                       mime='text/csv')

with st.expander('Tentang data & metode'):
    st.markdown(f"""
- **NDDI** = (NDVI − NDWI) / (NDVI + NDWI), dengan NDWI Gao = (B8 − B11) / (B8 + B11) dari Sentinel-2.
  Nilai tinggi = sawah lebih kering. Dihitung dari median citra bersih dalam jendela 30 hari
  (minimal 2 citra, |NDVI + NDWI| ≥ 0,10, outlier ekstrem 3×IQR per fase × musim dibuang).
- **Fase tanam**: *awal tanam* = T0 s.d. T0 + 30 hari, T0 dideteksi dari genangan (aturan Xiao: LSWI + 0,05 ≥ EVI/NDVI);
  *menjelang panen* = puncak EVI s.d. puncak + 30 hari.
- **Data uji**: musim {label_uji}; model dilatih pada semua musim sebelumnya (2019–2026).
- **Skenario**: A tanpa hujan; B menambah hujan CHIRPS 30 hari sebelum & selama jendela.
- **Model**: Random Forest, XGBoost, LightGBM (tanpa tuning) dan versi Optuna untuk XGBoost & LightGBM
  (50 trial, validasi musim MT2 2026); SLX, SLM (GMM), dan SAR (maximum likelihood) dengan W = KNN-8 atau Queen
  (ketetanggaan antarkecamatan); GWR & MGWR (kernel Gaussian, versi Queen dibatasi ke kecamatan sendiri &
  tetangganya); Baseline = rata-rata NDDI data latih.
- **Model PKL**: 64 file (16 model × 2 fase × 2 skenario) di `data/model_pkl`. Simulasi memuat file ini langsung;
  prediksinya dengan fitur asli sama persis dengan hasil notebook.
- **Pengaruh fitur**: Random Forest = penurunan impurity, XGBoost/LightGBM = gain, SLX = |koefisien × SD|,
  SLM/SAR = respons total rata-rata per +1 SD, GWR/MGWR = rata-rata |koefisien lokal| per +1 SD.
- **Metrik**: R² = 1 − SSE/SST, RMSE, Bias = rata-rata (prediksi − observasi), dihitung ulang untuk titik yang
  sedang tersaring. Dengan semua kecamatan terpilih, angkanya sama dengan `perbandingan_model.csv` di notebook.
- **Sumber**: [notebook Kaggle]({meta.get('notebook', '#')}) · [dataset Kaggle]({meta.get('dataset', '#')}) ·
  batas kecamatan, kanal & sungai dari OpenStreetMap.
""")

st.caption(f'Data diperbarui {meta.get("diperbarui", "-")} · versi output notebook '
           f'{meta.get("versi_output_notebook", "-")} · jalankan `python siapkan_data_pkl.py` untuk memperbarui.')

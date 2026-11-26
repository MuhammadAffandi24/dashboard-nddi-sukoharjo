# =====================================================================================
# DASHBOARD PETA NDDI SAWAH SUKOHARJO - MUSIM UJI MT3 2026
# Slicer  : fase tanam, skenario fitur, model, kecamatan -> semua peta, KPI & grafik ikut slicer
# Data    : folder data/ (dibuat siapkan_data.py dari output notebook Kaggle)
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

st.set_page_config(page_title='Peta NDDI Sawah Sukoharjo', page_icon='🌾', layout='wide',
                   initial_sidebar_state='collapsed')

DATA = Path(__file__).resolve().parent / 'data'
FASE = ['Awal tanam', 'Menjelang panen']
SKENARIO = ['A tanpa hujan', 'B dengan hujan']
MODEL = ['Random Forest', 'XGBoost', 'LightGBM', 'SLX', 'SLM', 'Baseline']
MODE_PETA = ['Titik sampel', 'Median per kecamatan']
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
    # waktu ubah file di data/ -> cache otomatis diperbarui setelah siapkan_data.py dijalankan ulang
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
        r2k, rmsek, _ = metrik(k['nddi_observasi'], k['nddi_prediksi']) if len(k) >= 3 else (np.nan,) * 3
        baris.append({'Model': m, 'R² titik': r2, 'RMSE titik': rmse, 'Bias titik': bias,
                      'R² kecamatan': r2k, 'RMSE kecamatan': rmsek})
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


def fig_model(tab, model):
    s = tab.sort_values('R² titik', na_position='first')     # terbaik di atas
    v = s['R² titik'].fillna(0)
    lo, hi = min(0.0, v.min()), max(0.0, v.max())
    ruang = (hi - lo) * 0.16 or 0.1                           # ruang untuk label angka di ujung batang
    pilih = (s['Model'] == model).values
    fig = go.Figure(go.Bar(
        x=s['R² titik'], y=s['Model'], orientation='h', width=0.55, cliponaxis=False,
        marker=dict(color=np.where(pilih, AKSEN, NETRAL), opacity=np.where(pilih, 1.0, 0.45), cornerradius=4),
        text=[angka(x) for x in s['R² titik']], textposition='outside',
        customdata=s[['RMSE titik', 'Bias titik']].values,
        hovertemplate='<b>%{y}</b><br>R² titik: %{x:.3f}<br>RMSE: %{customdata[0]:.3f}<br>'
                      'Bias: %{customdata[1]:+.3f}<extra></extra>'))
    gaya(fig, 290, legenda=False)
    fig.update_xaxes(title_text='R² per titik (lebih tinggi = lebih baik)', showgrid=True,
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
             'Jalankan dulu `python siapkan_data.py` untuk mengunduh hasil notebook dari Kaggle.')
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
        model = slicer('Model', MODEL, 'model',
                       help='SLX & SLM = regresi spasial; Baseline = rata-rata NDDI data latih (acuan).')
    kec_pilih = st.pills('Kecamatan · kosongkan untuk semua', semua_kec, selection_mode='multi', key='kecamatan',
                         help='Klik satu atau beberapa kecamatan. Tanpa pilihan = semua 12 kecamatan.')

kec_aktif = list(kec_pilih) or semua_kec
d_fs = pred[(pred['fase'] == fase) & (pred['skenario'] == skenario) & pred['kecamatan'].isin(kec_aktif)]
d = d_fs[d_fs['model'] == model]
r2, rmse, bias = metrik(d['nddi_observasi'], d['nddi_prediksi'])
med_obs, med_pred = d['nddi_observasi'].median(), d['nddi_prediksi'].median()
sk = skala[fase]

# ---- KPI
k = st.columns(6)
k[0].metric('Titik uji', f'{len(d)}', border=True,
            help=f'Titik sawah dengan NDDI valid di musim uji {label_uji} ({len(kec_aktif)} kecamatan).')
k[1].metric('Median NDDI observasi', angka(med_obs), border=True)
k[2].metric('Median NDDI prediksi', angka(med_pred), border=True,
            help=f'Selisih terhadap median observasi: {med_pred - med_obs:+.3f}.')
k[3].metric('R² per titik', angka(r2), border=True,
            help='1 − SSE/SST pada titik terpilih (rumus sama dengan notebook, M4).')
k[4].metric('RMSE per titik', angka(rmse), border=True)
k[5].metric('Bias', angka(bias, tanda=True), border=True,
            help='Rata-rata (prediksi − observasi). Positif = model menduga lebih kering.')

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
    st.plotly_chart(fig_model(tab, model), key='g_model', config=CFG_GRAFIK)
    mb = data['metrik']
    mb = mb[(mb['fase'] == fase) & (mb['model'] != 'Baseline')].sort_values('rmse_titik')
    if len(mb):
        st.caption(f'Model terbaik di notebook untuk fase ini (RMSE titik terendah, semua kecamatan): '
                   f'**{mb.iloc[0]["model"]}**, skenario {mb.iloc[0]["skenario"]}.')
with g4:
    st.markdown(f'**Tren NDDI per musim 2019–2026** · {fase.lower()}, {len(kec_aktif)} kecamatan')
    t = tren[(tren['fase'] == fase) & tren['kecamatan'].isin(kec_aktif)]
    st.plotly_chart(fig_tren(t, med_pred, label_uji, model), key='g_tren', config=CFG_GRAFIK)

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
- **Model**: Random Forest, XGBoost, LightGBM (tanpa tuning); SLX & SLM (regresi spasial, W = KNN-8);
  Baseline = rata-rata NDDI data latih.
- **Metrik**: R² = 1 − SSE/SST, RMSE, Bias = rata-rata (prediksi − observasi), dihitung ulang untuk titik yang
  sedang tersaring. Dengan semua kecamatan terpilih, angkanya sama dengan `metrik.csv` di notebook.
- **Sumber**: [notebook Kaggle]({meta.get('notebook', '#')}) · [dataset Kaggle]({meta.get('dataset', '#')}) ·
  batas kecamatan, kanal & sungai dari OpenStreetMap.
""")

st.caption(f'Data diperbarui {meta.get("diperbarui", "-")} · versi output notebook '
           f'{meta.get("versi_output_notebook", "-")} · jalankan `python siapkan_data.py` untuk memperbarui.')

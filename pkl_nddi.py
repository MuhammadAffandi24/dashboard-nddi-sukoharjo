"""Model PKL hasil notebook: muat file, susun fitur titik uji, prediksi ulang & simulasi titik,
serta grafik bagian tambahan (pengaruh fitur, kurva respons, bobot spasial, koefisien lokal)."""
from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.sparse as sps
from scipy.sparse.linalg import splu

KODE_FASE = {'Awal tanam': 'tanam', 'Menjelang panen': 'panen'}

# Fitur yang bisa diubah di simulasi: kolom mentah (satuan asli) -> fitur model (aturan siapkan_X notebook M1)
MENTAH = [
    dict(kol='elevation_m', fitur='ketinggian', label='Ketinggian', satuan='m', step=1.0, log=False),
    dict(kol='hand_m', fitur='log_hand', label='HAND', satuan='m', step=0.1, log=True,
         bantuan='Tinggi di atas drainase terdekat (Height Above Nearest Drainage).'),
    dict(kol='dist_canal_m', fitur='log_jarak_kanal', label='Jarak ke kanal', satuan='m', step=10.0, log=True),
    dict(kol='dist_river_m', fitur='log_jarak_sungai', label='Jarak ke sungai', satuan='m', step=10.0, log=True),
    dict(kol='slope_deg', fitur='kemiringan', label='Kemiringan', satuan='°', step=0.1, log=False),
    dict(kol='riwayat_nddi', fitur='riwayat_nddi', label='Riwayat NDDI titik', satuan='NDDI', step=0.01,
         log=False, bantuan='Rata-rata NDDI titik yang sama di semua musim latih (2019–2026).'),
    dict(kol='nddi_tanam', fitur='nddi_tanam', label='NDDI awal tanam', satuan='NDDI', step=0.01, log=False,
         bantuan='NDDI fase awal tanam di musim yang sama (hanya dipakai model menjelang panen).'),
    dict(kol='hujan_30h_sebelum_mm', fitur='hujan_30h_sebelum', label='Hujan 30 hari sebelum', satuan='mm',
         step=1.0, log=False, bantuan='Total hujan CHIRPS 30 hari sebelum jendela (hanya skenario B).'),
    dict(kol='hujan_jendela_mm', fitur='hujan_jendela', label='Hujan selama jendela', satuan='mm', step=1.0,
         log=False, bantuan='Total hujan CHIRPS selama jendela 30 hari (hanya skenario B).'),
]
NAMA_FITUR = {m['fitur']: m['label'] for m in MENTAH}
NAMA_FITUR.update({'mt2': 'Musim tanam 2', 'mt3': 'Musim tanam 3', 'intersep': 'Intersep'})
NAMA_FITUR.update({f'W_{k}': f'{v} tetangga (W)' for k, v in list(NAMA_FITUR.items())})


def nama_fitur(f):
    return NAMA_FITUR.get(f, f)


def nama_pkl(model, fase, skenario):
    return f"{model.lower().replace(' ', '_')}_{KODE_FASE[fase]}_{skenario[0]}.pkl"


class _BoosterTertunda:
    """Pengganti xgboost Booster saat membuka PKL: isi biner booster dilewati, model dimuat dari file JSON."""

    def __setstate__(self, state):
        self.state = state


class _UnpicklerTanpaBooster(pickle.Unpickler):
    def find_class(self, modul, nama):
        if (modul, nama) == ('xgboost.core', 'Booster'):
            return _BoosterTertunda
        return super().find_class(modul, nama)


def muat_pkl(path: Path) -> dict:
    # PKL dibuat dengan scikit-learn 1.6.1; versi lebih baru sudah diuji memberi prediksi identik,
    # jadi peringatan beda versi tidak perlu ditampilkan di terminal.
    path = Path(path)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Trying to unpickle estimator')
        try:
            with open(path, 'rb') as f:
                return pickle.load(f)
        except Exception:
            # xgboost di sebagian Windows gagal membaca booster biner di dalam pickle ("input stream corrupted").
            # Model yang sama tersimpan sebagai JSON (format resmi xgboost) di samping file PKL.
            cadangan = path.with_suffix('.json')
            if not cadangan.exists():
                raise
            import xgboost as xgb
            with open(path, 'rb') as f:
                info = _UnpicklerTanpaBooster(f).load()
            info['estimator']._Booster = xgb.Booster(model_file=str(cadangan))
            return info


def ke_fitur(mentah: pd.DataFrame, info: dict) -> pd.DataFrame:
    """Nilai mentah -> fitur model (urutan fitur_input), kosong diisi median data latih seperti notebook."""
    x = pd.DataFrame(index=mentah.index)
    for m in MENTAH:
        if m['kol'] in mentah:
            v = mentah[m['kol']].astype(float)
            x[m['fitur']] = np.log1p(v.clip(lower=0) if m['kol'] == 'hand_m' else v) if m['log'] else v
    x['mt2'] = (mentah['mt'] == 2).astype(float)
    x['mt3'] = (mentah['mt'] == 3).astype(float)
    kolom = info['fitur_input']
    return x.reindex(columns=kolom).fillna(info['median_imputasi_latih'][kolom])


def jenis_model(info: dict) -> str:
    nama = info['model']
    if nama == 'Baseline':
        return 'konstan'
    if nama.startswith(('Random Forest', 'XGBoost', 'LightGBM')):
        return 'pohon'
    if nama.startswith('SLX'):
        return 'slx'
    if nama.startswith(('SLM', 'SAR')):
        return 'lag'
    if nama.startswith(('GWR', 'MGWR')):
        return 'lokal'
    raise ValueError(f'Jenis model tidak dikenal: {nama}')


class ModelPKL:
    """Prediksi ulang titik uji dari isi PKL, dan prediksi satu titik bila fiturnya diubah.

    SLX   : lag fitur tetangga (W·X) titik tersebut tetap, karena hanya fitur titik itu yang diubah.
    SLM/SAR: prediksi = (I − ρW)⁻¹ Xβ; perubahan fitur titik i mengubah prediksi titik i sebesar
             [(I − ρW)⁻¹]ᵢᵢ · Δ(xᵢβ) (pengaruh langsung, termasuk umpan balik lewat tetangga).
    GWR/MGWR: koefisien lokal titik tersebut (beta_uji) tetap.
    """

    def __init__(self, info: dict, mentah_uji: pd.DataFrame):
        self.info, self.jenis = info, jenis_model(info)
        urut = pd.Index(mentah_uji['pid']).get_indexer(info['pid_uji'])
        if (urut < 0).any():
            raise ValueError('Ada pid uji di PKL yang tidak ada di fitur_titik_uji.csv.')
        self.mentah = mentah_uji.iloc[urut].reset_index(drop=True)
        self.pid = np.asarray(info['pid_uji'])
        self.X = ke_fitur(self.mentah, info)
        if self.jenis == 'slx':
            b = info['koefisien']
            wx = info['W_uji'] @ self.X[info['fitur_wx']].to_numpy(float)
            self.WX = pd.DataFrame(wx, columns=['W_' + c for c in info['fitur_wx']])
            self.b_x = b.reindex(self.X.columns).fillna(0.0).to_numpy(float)
            self.b_w = b.reindex(self.WX.columns).fillna(0.0).to_numpy(float)
            self.c = float(b.get('const', 0.0))
        elif self.jenis == 'lag':
            self.beta = np.asarray(info['koefisien'], float).ravel()
            w = sps.csc_matrix(info['W_uji'])
            self.lu = splu(sps.identity(w.shape[0], format='csc') - info['rho'] * w)
            self.dasar = self.lu.solve(self._xb(self.X))
        elif self.jenis == 'lokal':
            self.f_lokal = list(info['fitur'])
            self.beta = np.asarray(info['beta_uji'], float)
        self.asli = self.prediksi_semua()

    def _xb(self, x):
        return self.beta[0] + x.to_numpy(float) @ self.beta[1:]

    def _z_lokal(self, x):
        z = (x[self.f_lokal] - self.info['pusat'][self.f_lokal]) / self.info['skala'][self.f_lokal]
        return np.column_stack([np.ones(len(x)), z.to_numpy(float)])

    def indeks(self, pid) -> int:
        return int(np.flatnonzero(self.pid == pid)[0])

    def prediksi_semua(self) -> np.ndarray:
        """Prediksi seluruh titik uji dengan fitur asli (harus sama dengan prediksi_uji di PKL)."""
        x = self.X
        if self.jenis == 'konstan':
            return np.full(len(x), self.info['rata_rata_latih'])
        if self.jenis == 'pohon':
            return np.asarray(self.info['estimator'].predict(x), float)
        if self.jenis == 'slx':
            return self.c + x.to_numpy(float) @ self.b_x + self.WX.to_numpy(float) @ self.b_w
        if self.jenis == 'lag':
            return self.dasar.copy()
        return np.sum(self._z_lokal(x) * self.beta, axis=1)

    def prediksi_titik(self, i: int, x_baru: pd.DataFrame) -> np.ndarray:
        """Prediksi titik ke-i untuk satu atau beberapa baris fitur pengganti (kolom = fitur_input)."""
        x_baru = x_baru[self.info['fitur_input']]
        if self.jenis == 'konstan':
            return np.full(len(x_baru), self.info['rata_rata_latih'])
        if self.jenis == 'pohon':
            return np.asarray(self.info['estimator'].predict(x_baru), float)
        if self.jenis == 'slx':
            return self.c + x_baru.to_numpy(float) @ self.b_x + float(self.WX.iloc[i].to_numpy(float) @ self.b_w)
        if self.jenis == 'lag':
            e = np.zeros(len(self.X))
            e[i] = 1.0
            pengali = self.lu.solve(e)[i]
            return self.dasar[i] + pengali * (self._xb(x_baru) - self._xb(self.X.iloc[[i]])[0])
        return self._z_lokal(x_baru) @ self.beta[i]


# ================================================================ grafik bagian tambahan
KERING, BASAH = '#bf812d', '#008c80'          # arah pengaruh: + = NDDI naik (lebih kering), − = lebih basah
SEKUENSIAL = [[0, '#f4f3f0'], [0.35, '#bcd3f0'], [0.7, '#5f97dd'], [1, '#1c4f91']]   # proporsi bobot


def fig_importance(t: pd.DataFrame, aksen: str) -> go.Figure:
    """Batang horizontal % pengaruh fitur; diwarnai arah bila model linear/lokal (kolom arah)."""
    t = t.sort_values('persen_dalam_model').assign(nama=lambda x: x['fitur'].map(nama_fitur))
    fig = go.Figure()
    bertanda = bool(t['arah'].notna().all())
    kelompok = ([('Mendorong lebih kering (+)', t['arah'] > 0, KERING),
                 ('Mendorong lebih basah (−)', t['arah'] <= 0, BASAH)] if bertanda
                else [('Pengaruh', np.ones(len(t), bool), aksen)])
    for nama, pilih, warna in kelompok:
        g = t[np.asarray(pilih)]
        if g.empty:
            continue
        fig.add_trace(go.Bar(
            x=g['persen_dalam_model'], y=g['nama'], orientation='h', name=nama, width=0.6,
            marker=dict(color=warna, cornerradius=4), cliponaxis=False,
            text=[f'{v:.0f}%' for v in g['persen_dalam_model']], textposition='outside',
            customdata=np.c_[g['skor'], g['arah'].fillna(np.nan)],
            hovertemplate='<b>%{y}</b><br>%{x:.1f}% dari total skor<br>Skor: %{customdata[0]:.4f}'
                          + ('<br>Arah: %{customdata[1]:+.4f}' if bertanda else '') + '<extra></extra>'))
    fig.update_layout(barmode='overlay', height=max(260, 27 * len(t) + 80), showlegend=bertanda)
    fig.update_xaxes(title_text='% dari total skor pengaruh', showgrid=True,
                     range=[0, float(t['persen_dalam_model'].max()) * 1.18])
    fig.update_yaxes(showgrid=False, categoryorder='array', categoryarray=t['nama'].tolist())
    return fig


def fig_respons(grid, nilai, x_sim, y_sim, x_asli, obs, label, satuan, aksen, netral) -> go.Figure:
    """Kurva respons satu titik: prediksi saat satu fitur digeser, fitur lain tetap pada nilai simulasi."""
    fig = go.Figure()
    fig.add_hline(y=obs, line=dict(color=netral, width=1.5, dash='dash'),
                  annotation_text=f'observasi {obs:.3f}', annotation_position='top left',
                  annotation_font=dict(size=11, color=netral))
    fig.add_vline(x=x_asli, line=dict(color=netral, width=1, dash='dot'),
                  annotation_text='nilai asli', annotation_position='bottom right',
                  annotation_font=dict(size=11, color=netral))
    fig.add_trace(go.Scatter(x=grid, y=nilai, mode='lines', name='Prediksi saat fitur digeser',
                             line=dict(color=aksen, width=2),
                             hovertemplate=f'{label}: %{{x:,.3f}} {satuan}<br>Prediksi: %{{y:.3f}}<extra></extra>'))
    fig.add_trace(go.Scatter(x=[x_sim], y=[y_sim], mode='markers', name='Nilai simulasi sekarang',
                             marker=dict(size=12, symbol='diamond', color=aksen, line=dict(color='#ffffff', width=1.5)),
                             hovertemplate=f'Simulasi: %{{x:,.3f}} {satuan}<br>Prediksi: %{{y:.3f}}<extra></extra>'))
    fig.update_xaxes(title_text=f'{label} ({satuan})', showgrid=False)
    fig.update_yaxes(title_text='Prediksi NDDI', showgrid=True)
    return fig


def fig_heatmap(m: pd.DataFrame, bertanda: bool, batas: float, satuan: str, skala_nddi) -> go.Figure:
    """Matriks penerima (baris) × sumber (kolom) antarkecamatan."""
    lo, hi = (-batas, batas) if bertanda else (0.0, batas)
    fig = go.Figure(go.Heatmap(
        z=m.values, x=m.columns.tolist(), y=m.index.tolist(), zmin=lo, zmax=hi, xgap=2, ygap=2,
        colorscale=skala_nddi if bertanda else SEKUENSIAL,
        text=[['' if not np.isfinite(v) or abs(v) < 5e-4 else f'{v:.3f}' for v in r] for r in m.values],
        texttemplate='%{text}', textfont=dict(size=10),            # ≈0 dikosongkan agar sel bernilai terbaca
        colorbar=dict(thickness=9, len=0.9, outlinewidth=0, tickformat='.2g',
                      title=dict(text=satuan, side='right', font=dict(size=11))),
        hovertemplate='Penerima <b>%{y}</b> ← sumber <b>%{x}</b><br>' + satuan + ': %{z:.4g}<extra></extra>'))
    fig.update_xaxes(title_text='Sumber', tickangle=-45, showgrid=False, side='bottom')
    fig.update_yaxes(title_text='Penerima', autorange='reversed', showgrid=False)
    fig.update_layout(height=34 * len(m) + 170, plot_bgcolor='rgba(0,0,0,0)')
    return fig


def separuh_skala(skala, atas=True):
    """Separuh skala divergen (netral -> kutub) untuk nilai yang semuanya bertanda sama; 0 tetap netral."""
    if atas:
        return [[(t - 0.5) * 2, c] for t, c in skala if t >= 0.5]
    return [[t * 2, c] for t, c in skala if t <= 0.5]


def fig_peta_koefisien(d: pd.DataFrame, geo: dict, kec_aktif: list, peta: dict, pusat, zoom, tinggi,
                       rentang, judul_cb, uirev, skala=None) -> go.Figure:
    """Titik uji diwarnai koefisien lokal; kecamatan di luar slicer diredupkan."""
    lo, hi = rentang
    semua = [ft['properties']['kecamatan'] for ft in geo['features']]
    luar = [k for k in semua if k not in kec_aktif]
    fig = go.Figure()
    if luar:
        fig.add_trace(go.Choroplethmap(
            geojson=geo, featureidkey='properties.kecamatan', locations=luar, z=[0] * len(luar), showscale=False,
            colorscale=[[0, peta['redup_kec']], [1, peta['redup_kec']]],
            marker=dict(line=dict(width=0.6, color=peta['axis'])), hoverinfo='skip'))
    fig.add_trace(go.Choroplethmap(
        geojson=geo, featureidkey='properties.kecamatan', locations=kec_aktif, z=[0] * len(kec_aktif),
        colorscale=[[0, 'rgba(0,0,0,0)'], [1, 'rgba(0,0,0,0)']], showscale=False,
        marker=dict(line=dict(width=1.2, color=peta['garis_kec'])), hoverinfo='skip'))
    fig.add_trace(go.Scattermap(lon=d['lon'], lat=d['lat'], mode='markers', hoverinfo='skip', showlegend=False,
                                marker=dict(size=9, color=peta['cincin'])))
    fig.add_trace(go.Scattermap(
        lon=d['lon'], lat=d['lat'], mode='markers', showlegend=False,
        marker=dict(size=6.5, color=d['nilai'], colorscale=skala or peta['nddi'], cmin=lo, cmax=hi,
                    colorbar=dict(orientation='h', x=0.015, xanchor='left', y=0.015, yanchor='bottom', len=0.5,
                                  thickness=9, bgcolor=peta['kartu'], outlinewidth=0, xpad=12, ypad=8,
                                  tickformat='.3f', nticks=5, tickfont=dict(size=11, color=peta['ink2']),
                                  title=dict(side='top', text=judul_cb, font=dict(size=12, color=peta['ink2'])))),
        customdata=d[['kecamatan', 'pid']].values,
        hovertemplate='<b>%{customdata[0]}</b> · titik %{customdata[1]}<br>Koefisien: %{marker.color:+.4f}'
                      '<extra></extra>'))
    lab = pd.DataFrame([ft['properties'] for ft in geo['features']])
    lab = lab[lab['kecamatan'].isin(kec_aktif)]
    fig.add_trace(go.Scattermap(lon=lab['label_lon'], lat=lab['label_lat'], mode='text', text=lab['kecamatan'],
                                below='', hoverinfo='skip', showlegend=False,
                                textfont=dict(size=12, color=peta['ink'], family='Open Sans Bold')))
    fig.update_layout(
        map=dict(style=peta['gaya'], center=pusat, zoom=zoom), height=tinggi, uirevision=uirev,
        margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family=peta['font'], color=peta['ink2']),
        hoverlabel=dict(bgcolor=peta['surface'], bordercolor=peta['axis'],
                        font=dict(family=peta['font'], size=12, color=peta['ink'])))
    return fig

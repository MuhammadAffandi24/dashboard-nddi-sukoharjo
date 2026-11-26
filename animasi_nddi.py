"""Animasi observasi musiman; prediksi hanya digunakan sebagai referensi lokasi titik."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go


HOVER_MEDIAN = ('<b>%{location}</b><br>%{customdata[1]}<br>Median observasi: %{z:.3f}'
                '<br>%{customdata[0]} titik valid<extra></extra>')


def haluskan_frame_median(frames, langkah=20):
    """Sisipkan warna perantara dengan easing; frame musim tetap berisi median asli.

    Choropleth digambar ulang per frame. Jangan mengandalkan transition.duration
    untuk menginterpolasi warna peta. Seperempat interval ditahan pada observasi asli.
    """
    if not frames:
        return []
    hasil = [frames[0]]
    tahan = langkah // 4
    gerak = langkah - tahan
    for asal, tujuan in zip(frames, frames[1:]):
        for i in range(tahan):
            diam = go.Frame(asal.to_plotly_json())
            diam.name = f'{asal.name}__diam_{i}'
            hasil.append(diam)
        a, b = asal.data[0], tujuan.data[0]
        label_a, label_b = a.customdata[0][1], b.customdata[0][1]
        for i in range(1, gerak):
            t = i / gerak
            bobot = t * t * (3 - 2 * t)  # smoothstep: awal/akhir transisi melambat
            nilai = [x + (y - x) * bobot if x is not None and y is not None else None
                     for x, y in zip(a.z, b.z)]
            layout = go.Layout(asal.layout.to_plotly_json())
            layout.annotations[0].text = (f'<b>{label_a} → {label_b}</b> · Transisi warna '
                                           '(interpolasi visual)')
            hasil.append(go.Frame(
                name=f'{asal.name}__transisi_{i}', traces=asal.traces, layout=layout,
                data=[go.Choroplethmap(
                    locations=a.locations, z=nilai,
                    customdata=[[label_a, x, label_b, y] for x, y in zip(a.z, b.z)],
                    hovertemplate='<b>%{location}</b><br>Transisi warna (interpolasi visual)'
                                  '<br>%{customdata[0]}: %{customdata[1]:.3f}'
                                  '<br>%{customdata[2]}: %{customdata[3]:.3f}<extra></extra>')]))
        hasil.append(tujuan)
    return hasil


def lokasi_observasi(tren, pred):
    """Pertahankan semua observasi, termasuk yang belum memiliki koordinat."""
    kunci = ['pid', 'kecamatan']
    lokasi = pred[kunci + ['lon', 'lat']].drop_duplicates()
    # Jangan memilih lokasi secara arbitrer jika satu titik memiliki koordinat berbeda.
    lokasi = lokasi[~lokasi.duplicated(kunci, keep=False)]
    t = tren.merge(lokasi, on=kunci, how='left', validate='many_to_one', suffixes=('', '_ref'))
    for kol in ['lon', 'lat']:
        if f'{kol}_ref' in t:
            t[kol] = t[kol].fillna(t.pop(f'{kol}_ref'))
    return t


def skala_observasi(t, per_titik):
    """Rentang seluruh musim/fase terpilih, dihitung sebelum filter kecamatan."""
    nilai = t['nddi'] if per_titik else t.groupby(['musim', 'kecamatan'])['nddi'].median()
    nilai = nilai[np.isfinite(nilai)]
    if nilai.empty:
        return -1.0, 1.0
    lo, hi = float(nilai.min()), float(nilai.max())
    if lo == hi:
        return lo - 0.05, hi + 0.05
    return lo, hi


def fig_animasi(t, musim, geo, air, kec_aktif, per_titik, rentang, peta, pusat, zoom,
                durasi=1200):
    """Frame hanya memperbarui observasi; batas, perairan, kamera, dan skala tetap."""
    lo, hi = rentang
    fig = go.Figure()
    semua = [f['properties']['kecamatan'] for f in geo['features']]
    fig.add_trace(go.Choroplethmap(
        geojson=geo, featureidkey='properties.kecamatan', locations=semua,
        z=[0] * len(semua), showscale=False,
        colorscale=[[0, peta['redup_kec']], [1, peta['redup_kec']]],
        marker=dict(line=dict(width=1, color=peta['garis_kec'])), hoverinfo='skip'))
    cb = dict(orientation='h', x=0.015, xanchor='left', y=0.015, yanchor='bottom',
              len=0.48, thickness=9, bgcolor=peta['kartu'], outlinewidth=0,
              tickformat='.2f', title=dict(text='NDDI · cokelat = lebih kering', side='top'))
    indeks_data = len(fig.data)
    if per_titik:
        fig.add_trace(go.Scattermap(
            mode='markers', showlegend=False,
            marker=dict(size=8, colorscale=peta['nddi'], cmin=lo, cmax=hi, colorbar=cb),
            hovertemplate='<b>%{customdata[0]}</b> · titik %{customdata[1]}<br>'
                          '%{customdata[2]}<br>NDDI observasi: %{marker.color:.3f}<extra></extra>'))
    else:
        fig.add_trace(go.Choroplethmap(
            geojson=geo, featureidkey='properties.kecamatan', locations=kec_aktif,
            colorscale=peta['nddi'], zmin=lo, zmax=hi, colorbar=cb,
            marker=dict(opacity=0.92, line=dict(width=1.2, color=peta['garis_kec'])),
            hovertemplate=HOVER_MEDIAN))
    for jenis, (lon, lat) in (air or {}).items():
        fig.add_trace(go.Scattermap(
            lon=lon, lat=lat, mode='lines', name=jenis, hoverinfo='skip',
            line=dict(width=1.3, color=peta['air'].get(jenis, '#2a78d6'))))
    lab = pd.DataFrame([f['properties'] for f in geo['features']])
    lab = lab[lab['kecamatan'].isin(kec_aktif)]
    # Satu trace label tetap; nama dan nilai juga tersedia melalui hover poligon.
    fig.add_trace(go.Scattermap(
        lon=lab['label_lon'], lat=lab['label_lat'], mode='text', text=lab['kecamatan'],
        below='', hoverinfo='skip', showlegend=False,
        textfont=dict(size=12, color=peta['ink'], family='Open Sans Bold')))
    frames = []
    for m in musim.itertuples(index=False):
        d = t[(t['musim'] == m.musim) & t['kecamatan'].isin(kec_aktif)]
        d = d[np.isfinite(d['nddi'])]
        if per_titik:
            titik = d[np.isfinite(d['lon']) & np.isfinite(d['lat'])].sort_values('pid')
            # Seluruh array diganti setiap frame agar titik musim sebelumnya tidak tertinggal.
            trace = go.Scattermap(
                lon=titik['lon'].tolist(), lat=titik['lat'].tolist(),
                ids=titik['pid'].astype(str).tolist(),
                marker=dict(color=titik['nddi'].tolist()),
                customdata=titik[['kecamatan', 'pid', 'musim_label']].values.tolist())
            cakupan = f'{len(titik):,} / {len(d):,} titik valid dipetakan'
        else:
            ringkas = d.groupby('kecamatan')['nddi'].agg(['median', 'count']).reindex(kec_aktif)
            trace = go.Choroplethmap(
                locations=kec_aktif,
                z=[float(v) if pd.notna(v) else None for v in ringkas['median']],
                hovertemplate=HOVER_MEDIAN,
                customdata=[[int(n) if pd.notna(n) else 0, m.musim_label] for n in ringkas['count']])
            cakupan = f'{len(d):,} titik valid · {ringkas["median"].notna().sum()} kecamatan'
        teks = f'<b>{m.musim_label}</b> · {cakupan}'
        if d.empty:
            teks += ' · Tidak ada observasi pada pilihan ini'
        frames.append(go.Frame(
            name=m.musim, data=[trace], traces=[indeks_data],
            layout=go.Layout(annotations=[dict(
                text=teks, x=0, y=1.035, xref='paper', yref='paper',
                xanchor='left', yanchor='bottom', showarrow=False,
                font=dict(size=14, color=peta['ink']))])))
    if not frames:
        return fig
    fig.data[indeks_data].update(frames[0].data[0].to_plotly_json())
    fig.frames = frames if per_titik else haluskan_frame_median(frames)
    durasi_frame = durasi if per_titik else durasi / 20
    langsung = dict(mode='immediate', frame=dict(duration=0, redraw=True), transition=dict(duration=0))
    fig.update_layout(
        map=dict(style=peta['gaya'], center=pusat, zoom=zoom), height=640,
        margin=dict(l=0, r=0, t=56, b=105), paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family=peta['font'], color=peta['ink2']),
        uirevision='animasi|' + '|'.join(sorted(kec_aktif)),
        annotations=frames[0].layout.annotations,
        hoverlabel=dict(bgcolor=peta['surface'], font=dict(color=peta['ink'])),
        showlegend=bool(air), legend=dict(x=0.99, y=0.99, xanchor='right', bgcolor=peta['kartu']),
        updatemenus=[dict(
            type='buttons', direction='left', x=1, y=1.02, xanchor='right', yanchor='bottom',
            showactive=False, bgcolor=peta['surface'], buttons=[
                dict(label='▶ Putar', method='animate', args=[None, dict(
                    fromcurrent=True, mode='immediate', frame=dict(duration=durasi_frame, redraw=True),
                    transition=dict(duration=0))]),
                dict(label='Ⅱ Jeda', method='animate', args=[[None], langsung]),
                dict(label='↺ Awal', method='animate', args=[[frames[0].name], langsung])])],
        sliders=[dict(
            active=0, x=0.025, len=0.95, y=-0.115, xanchor='left', yanchor='top',
            currentvalue=dict(visible=False), pad=dict(t=0, b=0),
            tickcolor=peta['axis'], font=dict(size=10),
            steps=[dict(label=m.musim_label, method='animate', args=[[m.musim], langsung])
                   for m in musim.itertuples(index=False)])])
    return fig

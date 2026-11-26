"""Jalankan: python -m unittest test_animasi_nddi.py"""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from animasi_nddi import fig_animasi, lokasi_observasi, skala_observasi


class AnimasiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parent
        cls.pred = pd.read_csv(root / 'data/prediksi_titik.csv')
        cls.tren = pd.read_csv(root / 'data/tren_musim.csv')
        cls.geo = json.loads((root / 'data/kecamatan.geojson').read_text(encoding='utf-8'))
        cls.musim = cls.tren[['urut', 'musim', 'musim_label']].drop_duplicates().sort_values('urut')
        cls.peta = dict(redup_kec='#aaaaaa', garis_kec='#555555', kartu='#ffffff', axis='#aaaaaa',
                        surface='#ffffff', ink='#111111', ink2='#444444', font='Arial',
                        gaya='carto-positron', air={}, nddi=[[0, '#01665e'], [1, '#8c510a']])

    def figure(self, t, titik=False):
        return fig_animasi(t, self.musim, self.geo, None, ['Baki'], titik,
                           skala_observasi(t, titik), self.peta, dict(lon=110.8, lat=-7.65), 10)

    def test_location_join_preserves_history_and_source_coordinates(self):
        t = lokasi_observasi(self.tren, self.pred)
        self.assertEqual(len(t), len(self.tren))
        self.assertTrue(t['lon'].isna().any())
        source = self.tren.head(1).assign(lon=110.0, lat=-7.0)
        merged = lokasi_observasi(source, self.pred)
        self.assertEqual(merged.iloc[0]['lon'], 110.0)
        self.assertEqual(merged.iloc[0]['lat'], -7.0)

    def test_medians_use_all_observations_and_clear_empty_season(self):
        t = lokasi_observasi(self.tren[self.tren.fase == 'Awal tanam'], self.pred)
        fig = self.figure(t)
        asli = [f for f in fig.frames if f.name in set(self.musim.musim)]
        self.assertEqual([f.name for f in asli], self.musim.musim.tolist())
        for frame in asli:
            expected = t[(t.musim == frame.name) & (t.kecamatan == 'Baki')]['nddi'].median()
            self.assertAlmostEqual(frame.data[0].z[0], expected)
            self.assertIsNone(frame.data[0].zmin)  # inherit the one fixed scale
        first = self.musim.iloc[0].musim
        gap = self.figure(t[t.musim != first])
        self.assertIsNone(gap.frames[0].data[0].z[0])
        self.assertIn('Tidak ada observasi', gap.frames[0].layout.annotations[0].text)

    def test_smooth_colors_preserve_season_values_and_missing_data(self):
        t = lokasi_observasi(self.tren[self.tren.fase == 'Awal tanam'], self.pred)
        fig = self.figure(t)
        self.assertEqual(len(fig.frames), 1 + (len(self.musim) - 1) * 20)
        first, second = self.musim.musim.iloc[:2]
        transisi = [f for f in fig.frames if f.name.startswith(first + '__transisi_')]
        awal = next(f for f in fig.frames if f.name == first).data[0].z[0]
        akhir = next(f for f in fig.frames if f.name == second).data[0].z[0]
        values = [awal] + [f.data[0].z[0] for f in transisi] + [akhir]
        changes = np.diff(values)
        self.assertTrue(np.all(changes >= 0) or np.all(changes <= 0))
        self.assertLess(abs(changes[0]), abs(changes[len(changes) // 2]))
        self.assertTrue(all('interpolasi visual' in f.layout.annotations[0].text for f in transisi))
        self.assertTrue(all('customdata[3]' in f.data[0].hovertemplate for f in transisi))
        self.assertIn('Median observasi', next(f for f in fig.frames if f.name == second).data[0].hovertemplate)
        steps = fig.layout.sliders[0].steps
        self.assertEqual([s.args[0][0] for s in steps], self.musim.musim.tolist())
        interval = fig.layout.updatemenus[0].buttons[0].args[1]['frame']['duration']
        self.assertEqual(interval * 20, 1200)
        gap = self.figure(t[t.musim != second])
        for f in gap.frames:
            if f.name.startswith(first + '__transisi_'):
                self.assertIsNone(f.data[0].z[0])
        json.loads(fig.to_json())

    def test_points_match_each_season_without_carrying_previous_values(self):
        t = lokasi_observasi(self.tren[self.tren.fase == 'Menjelang panen'], self.pred)
        fig = self.figure(t, True)
        for frame in fig.frames:
            expected = t[(t.musim == frame.name) & (t.kecamatan == 'Baki')].dropna(subset=['lon', 'lat'])
            self.assertEqual(set(frame.data[0].ids), set(expected.pid.astype(str)))
            np.testing.assert_allclose(frame.data[0].marker.color, expected.sort_values('pid').nddi)
        empty = self.figure(t.iloc[:0], True)
        self.assertEqual(len(empty.frames[0].data[0].lon), 0)
        self.assertEqual(len(empty.frames[0].data[0].marker.color), 0)
        json.loads(fig.to_json())  # Plotly serialization, including animation frames

    def test_dashboard_filters(self):
        app_path = str(Path(__file__).with_name('app.py'))
        at = AppTest.from_file(app_path).run(timeout=40)
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get('plotly_chart')), 5)
        # Streamlit 1.52 AppTest belum mendukung rerun segmented_control dengan benar.
        # Jalankan konfigurasi baru dari session state sebelum widget dibuat.
        at = AppTest.from_file(app_path)
        at.session_state['fase'] = 'Menjelang panen'
        at.session_state['kecamatan'] = ['Baki']
        at.session_state['mode_animasi'] = 'Titik sampel'
        at.run(timeout=40)
        self.assertFalse(at.exception)
        self.assertTrue(any('koordinat' in i.value for i in at.info))
        spec = json.loads(at.get('plotly_chart')[0].proto.spec)
        self.assertEqual(len(spec['frames']), len(self.musim))
        self.assertEqual(spec['layout']['updatemenus'][0]['buttons'][0]['args'][1]['frame']['duration'], 2200)
        at = AppTest.from_file(app_path)
        at.session_state['kecamatan'] = ['Baki']
        at.session_state['mode_animasi'] = 'Median per kecamatan'
        at.session_state['air_animasi'] = True
        at.run(timeout=40)
        self.assertFalse(at.exception)
        spec = json.loads(at.get('plotly_chart')[0].proto.spec)
        self.assertEqual(spec['data'][1]['locations'], ['Baki'])


if __name__ == '__main__':
    unittest.main()

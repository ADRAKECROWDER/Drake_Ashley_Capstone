"""Contracts for data, pipeline, persistence, API, dashboard and the serving-time-training guard."""
import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline
from src.config import MODEL, FEATURES, NUMERIC, DATA, ROOT, TARGET, ID
from src.components import validate_data, split_data, file_hash
from src.service import create_app, dashboard_html


class DataContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = pd.read_csv(DATA)

    def test_valid_data_passes_audit(self):
        audit = validate_data(self.frame)
        self.assertEqual(audit['rows'], 1200)
        self.assertEqual(set(audit['target_counts']), {'0', '1'})

    def test_bad_data_rejected(self):
        bad_target = self.frame.copy(); bad_target.loc[0, TARGET] = None
        bad_range = self.frame.copy(); bad_range.loc[0, 'load_percent'] = 140.0
        bad_type = self.frame.copy(); bad_type.loc[0, 'machine_type'] = 'spaceship'
        bad_ids = self.frame.copy(); bad_ids.loc[1, ID] = bad_ids.loc[0, ID]
        for bad in [bad_target, bad_range, bad_type, bad_ids, self.frame.drop(columns=[TARGET])]:
            with self.assertRaises(ValueError):
                validate_data(bad)

    def test_split_is_disjoint_and_stratified(self):
        train, test = split_data(self.frame)
        self.assertEqual((len(train), len(test)), (900, 300))
        self.assertTrue(set(train[ID]).isdisjoint(test[ID]))
        self.assertAlmostEqual(train[TARGET].mean(), test[TARGET].mean(), delta=0.02)


class ReleaseContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(MODEL)  # only this project's locally created artifact
        cls.pipeline, cls.metadata = cls.bundle['pipeline'], cls.bundle['metadata']
        cls.client = TestClient(create_app(MODEL))
        cls.payload = json.loads((ROOT / 'example_request.json').read_text())

    def direct(self, payload):
        row = pd.DataFrame([{k: np.nan if payload[k] is None else payload[k] for k in FEATURES}], columns=FEATURES)
        return float(self.pipeline.predict_proba(row)[0, list(self.pipeline.classes_).index(1)])

    def test_metadata_matches_release(self):
        self.assertEqual(self.metadata['features'], FEATURES)
        self.assertEqual(self.metadata['dataset_sha256'], file_hash(DATA))
        self.assertEqual(json.loads((ROOT / 'artifacts' / 'metadata.json').read_text()), self.metadata)

    def test_fresh_process_reload_agrees(self):
        code = ("import sys,joblib,pandas as pd; b=joblib.load(sys.argv[1]); p=b['pipeline']; "
                "d=pd.read_csv(sys.argv[2])[b['metadata']['features']].head(20); "
                "print(','.join(str(v) for v in p.predict_proba(d)[:, list(p.classes_).index(1)]))")
        out = subprocess.run([sys.executable, '-c', code, str(MODEL), str(DATA)], capture_output=True, text=True, check=True)
        fresh = np.array([float(v) for v in out.stdout.strip().split(',')])
        here = self.pipeline.predict_proba(pd.read_csv(DATA)[FEATURES].head(20))[:, list(self.pipeline.classes_).index(1)]
        self.assertTrue(np.allclose(fresh, here))

    def test_imputer_learned_from_training_rows_only(self):
        train, _ = split_data(pd.read_csv(DATA))
        imputer = self.pipeline.named_steps['preprocess'].named_transformers_['numeric'].named_steps['impute']
        self.assertTrue(np.allclose(imputer.statistics_, train[NUMERIC].median().to_numpy()))

    def test_health_and_model_info(self):
        response = self.client.get('/health'); self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['model_version'], self.metadata['model_version'])
        info = self.client.get('/model-info').json()
        self.assertEqual(info['features'], FEATURES)
        self.assertEqual(info['dataset_sha256'], self.metadata['dataset_sha256'])

    def test_prediction_agrees_with_direct_and_expected(self):
        response = self.client.post('/predict', json=self.payload); self.assertEqual(response.status_code, 200)
        body = response.json(); direct = self.direct(self.payload)
        self.assertTrue(np.isclose(body['probability_needs_service'], direct))
        self.assertEqual(body['prediction'], int(direct >= self.metadata['threshold']))
        self.assertEqual(body['model_version'], self.metadata['model_version'])
        expected = json.loads((ROOT / 'expected_prediction.json').read_text())
        self.assertEqual(body['prediction'], expected['prediction'])
        self.assertAlmostEqual(body['probability_needs_service'], expected['probability_needs_service'], places=8)

    def test_invalid_requests_rejected(self):
        missing = self.payload.copy(); missing.pop('temperature_c')
        for bad in [missing, {**self.payload, 'temperature_c': 'hot'}, {**self.payload, 'temperature_c': '72.0'},
                    {**self.payload, 'load_percent': 140.0}, {**self.payload, 'machine_type': 'spaceship'},
                    {**self.payload, 'needs_service': 1}, {}]:
            with self.subTest(bad=bad):
                self.assertEqual(self.client.post('/predict', json=bad).status_code, 422)

    def test_nonfinite_rejected_without_server_error(self):
        for value in ['NaN', 'Infinity', '-Infinity']:
            body = json.dumps(self.payload).replace('70.0', value, 1)
            response = self.client.post('/predict', content=body, headers={'Content-Type': 'application/json'})
            self.assertEqual(response.status_code, 422)

    def test_explicit_null_uses_saved_imputer(self):
        payload = {**self.payload, 'temperature_c': None, 'machine_type': None}
        response = self.client.post('/predict', json=payload); self.assertEqual(response.status_code, 200)
        self.assertTrue(np.isclose(response.json()['probability_needs_service'], self.direct(payload)))

    def test_no_training_while_serving(self):
        before = MODEL.read_bytes()
        with patch.object(Pipeline, 'fit', side_effect=AssertionError('Serving attempted training')):
            client = TestClient(create_app(MODEL))
            self.assertEqual(client.post('/predict', json=self.payload).status_code, 200)
            self.assertEqual(client.get('/dashboard').status_code, 200)
        self.assertEqual(before, MODEL.read_bytes())

    def test_dashboard_shows_saved_values_and_escapes_text(self):
        response = self.client.get('/dashboard'); self.assertEqual(response.status_code, 200)
        self.assertIn('text/html', response.headers['content-type'])
        html = response.text
        self.assertIn(str(self.metadata['model_version']), html)
        self.assertIn(f"{self.metadata['training_summary']['rows']} rows", html)
        self.assertIn(f"{self.metadata['final_test']['roc_auc']:.3f}", html)
        changed = copy.deepcopy(self.metadata); changed['model_version'] = '<script>alert(1)</script>'
        escaped = dashboard_html(changed)
        self.assertNotIn('<script>', escaped); self.assertIn('&lt;script&gt;', escaped)

    def test_release_route(self):
        from app import app
        response = TestClient(app).get('/release')
        self.assertEqual(response.status_code, 200); self.assertIn('commit', response.json())


if __name__ == '__main__':
    unittest.main()

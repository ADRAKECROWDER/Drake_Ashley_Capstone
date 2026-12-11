"""Orchestrate stages. Importing this module must not train or write files."""
import json
import platform
import joblib
import numpy as np
import pandas as pd
import sklearn
from .config import (DATA, ARTIFACT_DIR, MODEL, METADATA, REPORTS, ROOT, SEED, FEATURES, TARGET, ID,
                     THRESHOLD, MODEL_VERSION, CLASS_MEANINGS, SELECTION_METRIC, TEST_SIZE, CV_FOLDS)
from .components import (file_hash, validate_data, split_data, compare_candidates, evaluation_report,
                         summarize_training, positive_probability)
from .entities import Release


def train_release(data_path=DATA):
    """Read config/data; validate; protect holdout; CV; select; freeze; test once; save pipeline+metadata."""
    frame = pd.read_csv(data_path)
    audit = validate_data(frame)
    train, test = split_data(frame)
    model, selected, table = compare_candidates(train)
    final_test = evaluation_report(model, test[FEATURES], test[TARGET], THRESHOLD)
    metadata = {
        'model_version': MODEL_VERSION, 'selected_candidate': selected,
        'features': FEATURES, 'target': TARGET, 'positive_class': 1, 'class_meanings': CLASS_MEANINGS,
        'threshold': THRESHOLD, 'seed': SEED, 'selection_metric': SELECTION_METRIC,
        'tie_rule': 'listed candidate order', 'cv_folds': CV_FOLDS,
        'split': f'stratified {int((1 - TEST_SIZE) * 100)}% training / {int(TEST_SIZE * 100)}% final test',
        'dataset_filename': data_path.name, 'dataset_sha256': file_hash(data_path), 'audit': audit,
        'cv_results': table.to_dict(orient='records'),
        'training_summary': summarize_training(train), 'final_test': final_test,
        'versions': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                     'numpy': np.__version__, 'pandas': pd.__version__, 'joblib': joblib.__version__}}
    ARTIFACT_DIR.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    joblib.dump({'pipeline': model, 'metadata': metadata}, MODEL)
    METADATA.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    table.to_csv(REPORTS / 'cv_results.csv', index=False)
    (REPORTS / 'final_test.json').write_text(json.dumps(final_test, indent=2), encoding='utf-8')
    pd.concat([train[[ID]].assign(partition='train'), test[[ID]].assign(partition='test')]).sort_values(ID) \
        .to_csv(REPORTS / 'split_ids.csv', index=False)
    request = json.loads((ROOT / 'example_request.json').read_text())
    probability = float(positive_probability(model, pd.DataFrame([request], columns=FEATURES))[0])
    expected = {'prediction': int(probability >= THRESHOLD), 'probability_needs_service': probability,
                'model_version': MODEL_VERSION}
    (ROOT / 'expected_prediction.json').write_text(json.dumps(expected, indent=2), encoding='utf-8')
    return Release(MODEL, METADATA, MODEL_VERSION)


def load_release(model_path=MODEL):
    """Load only this project's locally created, trusted bundle."""
    bundle = joblib.load(model_path)
    return bundle['pipeline'], bundle['metadata']


def predict_frame(frame, model_path=MODEL):
    """Predict with the saved pipeline, threshold and class meaning. No fitting happens here."""
    pipeline, metadata = load_release(model_path)
    probability = positive_probability(pipeline, frame)
    return pd.DataFrame({'probability_needs_service': probability,
                         'prediction': (probability >= metadata['threshold']).astype(int)}, index=frame.index)

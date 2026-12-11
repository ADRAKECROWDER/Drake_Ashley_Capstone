"""Typed inference app. Importing this module performs no training or file writes."""
from html import escape
from pathlib import Path
from typing import Literal
import math
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from .config import FEATURES


class EquipmentInput(BaseModel):
    """All six keys are required. An explicit null means a missing reading and goes to the saved imputer.
    Strings are not converted to numbers, values must be finite and in range, and extra fields are rejected."""
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    temperature_c: float | None = Field(ge=-20, le=160)
    vibration_mm_s: float | None = Field(ge=0, le=60)
    pressure_kpa: float | None = Field(ge=0, le=1000)
    hours_since_service: float | None = Field(ge=0, le=30000)
    load_percent: float | None = Field(ge=0, le=100)
    machine_type: Literal['compressor', 'fan', 'pump'] | None


def as_row(payload):
    values = payload.model_dump()
    return pd.DataFrame([{k: np.nan if values[k] is None else values[k] for k in FEATURES}], columns=FEATURES)


def dashboard_html(metadata):
    """Escape text at the presentation boundary. All numbers come from the saved release."""
    summary, test = metadata['training_summary'], metadata['final_test']
    hist = summary['temperature_histogram']
    maximum = max(hist['counts']) or 1
    bars = []
    for i, count in enumerate(hist['counts']):
        label = f"{hist['edges'][i]:g} to {hist['edges'][i + 1]:g}"
        width = 100 * count / maximum
        bars.append(f'<tr><th scope="row">{escape(label)}</th><td><div style="background:#207f91;'
                    f'width:{width:.1f}%;height:18px"></div></td><td>{count}</td></tr>')
    rows = []
    for field, stats in summary['numeric'].items():
        rows.append(f'<tr><th scope="row">{escape(field)}</th><td>{int(stats["count"])}</td><td>{stats["mean"]:.2f}</td>'
                    f'<td>{stats["std"]:.2f}</td><td>{stats["min"]:.2f}</td><td>{stats["max"]:.2f}</td></tr>')
    classes = ''.join(f'<tr><th scope="row">{escape(k)} ({escape(str(metadata["class_meanings"].get(k, "")))})</th>'
                      f'<td>{v}</td></tr>' for k, v in summary['class_counts'].items())
    scores = ''.join(f'<tr><th scope="row">{escape(k)}</th><td>{test[k]:.3f}</td></tr>'
                     for k in ['roc_auc', 'accuracy', 'precision', 'recall', 'f1', 'log_loss'])
    cm = test['confusion_matrix']
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Equipment model evidence</title>
<style>body{{font:17px Arial;max-width:1000px;margin:35px auto;padding:0 20px;color:#173343;line-height:1.55}}table{{border-collapse:collapse;width:100%;margin-bottom:28px}}td,th{{padding:8px;border-bottom:1px solid #c4d2d8;text-align:left}}h1,h2{{color:#175467}}caption{{text-align:left;font-weight:bold}}.note{{background:#eef6f6;padding:16px}}</style>
<h1>Equipment model evidence</h1><p>Version: <strong>{escape(str(metadata["model_version"]))}</strong>. Selected model: {escape(str(metadata["selected_candidate"]))}. Data SHA-256: {escape(str(metadata["dataset_sha256"]))}.</p>
<p class="note">Educational simulation. These are fictional equipment readings and do not support real maintenance or safety decisions.</p>
<h2>Training data</h2><p>{summary["rows"]} rows. Service-needed proportion: {summary["positive_rate"]:.1%}. Source: {escape(str(summary["population"]))}.</p>
<table><caption>Class counts in training rows</caption><thead><tr><th scope="col">Class</th><th scope="col">Rows</th></tr></thead><tbody>{classes}</tbody></table>
<table><caption>Descriptive statistics from training rows</caption><thead><tr><th scope="col">Feature</th><th scope="col">Observed n</th><th scope="col">Mean</th><th scope="col">SD</th><th scope="col">Minimum</th><th scope="col">Maximum</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<table><caption>Temperature distribution in training rows, degrees Celsius</caption><thead><tr><th scope="col">Temperature bin</th><th scope="col">Frequency bar</th><th scope="col">Count</th></tr></thead><tbody>{''.join(bars)}</tbody></table>
<h2>Frozen final-test report</h2><p>{test["n"]} held-out rows, including {test["positive_cases"]} service-needed cases. Classification threshold: {test["threshold"]:.2f}. These results describe the held-out sample, not the training rows.</p>
<table><caption>Saved final-test metrics, computed before release</caption><thead><tr><th scope="col">Metric</th><th scope="col">Value</th></tr></thead><tbody>{scores}</tbody></table>
<table><caption>Final-test confusion matrix counts</caption><thead><tr><th scope="col"></th><th scope="col">Predicted 0</th><th scope="col">Predicted 1</th></tr></thead><tbody><tr><th scope="row">Actual 0</th><td>{cm[0][0]}</td><td>{cm[0][1]}</td></tr><tr><th scope="row">Actual 1</th><td>{cm[1][0]}</td><td>{cm[1][1]}</td></tr></tbody></table>
<p>The API uses the complete saved preprocessing and model pipeline. This page reads release metadata and performs no training.</p></html>'''


def create_app(model_path):
    """Load one trusted release once and serve /health, /model-info, /predict and /dashboard."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError('Run python -m src.train before creating the service.')
    bundle = joblib.load(path)  # only this project's locally created artifact
    pipeline, metadata = bundle['pipeline'], bundle['metadata']
    if metadata['features'] != FEATURES:
        raise ValueError('The saved feature contract does not match this service.')
    if set(pipeline.classes_) != {0, 1}:
        raise ValueError('Expected binary classes 0 and 1.')
    positive = list(pipeline.classes_).index(1)
    app = FastAPI(title='Equipment service classifier', version=str(metadata['model_version']))
    app.state.pipeline = pipeline
    app.state.metadata = metadata

    @app.exception_handler(RequestValidationError)
    async def safe_validation_error(request, exc):
        def clean(value):
            if isinstance(value, float) and not math.isfinite(value):
                return str(value)
            if isinstance(value, dict):
                return {str(k): clean(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [clean(v) for v in value]
            if isinstance(value, (str, int, float, bool)) or value is None:
                return value
            return str(value)
        return JSONResponse(status_code=422, content={'detail': clean(exc.errors())})

    @app.get('/health')
    def health():
        return {'status': 'ok', 'model_version': metadata['model_version']}

    @app.get('/model-info')
    def model_info():
        return {'model_version': metadata['model_version'], 'selected_candidate': metadata['selected_candidate'],
                'features': FEATURES, 'threshold': metadata['threshold'], 'positive_class': 1,
                'class_meanings': metadata['class_meanings'], 'dataset_sha256': metadata['dataset_sha256']}

    @app.post('/predict')
    def predict(payload: EquipmentInput):
        probability = float(pipeline.predict_proba(as_row(payload))[0, positive])
        return {'prediction': int(probability >= metadata['threshold']),
                'probability_needs_service': probability, 'model_version': metadata['model_version']}

    @app.get('/dashboard', response_class=HTMLResponse)
    def dashboard():
        return dashboard_html(metadata)

    return app

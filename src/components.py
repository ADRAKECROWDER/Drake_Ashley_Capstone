"""Focused, testable functions. Importing this module never trains a model."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from .config import (FEATURES, NUMERIC, CATEGORICAL, TARGET, ID, MACHINE_TYPES, LIMITS,
                     SEED, TEST_SIZE, CV_FOLDS, THRESHOLD)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_data(frame):
    """Return an audit dict; reject bad target/schema/IDs/ranges; permit documented missing predictors."""
    expected = [ID] + FEATURES + [TARGET]
    if list(frame.columns) != expected:
        raise ValueError(f'Expected ordered columns {expected}')
    if frame[ID].isna().any() or frame[ID].duplicated().any():
        raise ValueError('record_id must be present and unique')
    if frame[TARGET].isna().any() or set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError('The target must contain both 0 and 1, with no missing labels')
    for field, (low, high) in LIMITS.items():
        values = pd.to_numeric(frame[field], errors='raise').dropna()
        if not np.isfinite(values).all() or not values.between(low, high).all():
            raise ValueError(f'{field} contains a nonfinite or out-of-range value')
    if not set(frame['machine_type'].dropna()).issubset(MACHINE_TYPES):
        raise ValueError('An undeclared machine_type was found')
    return {'rows': int(len(frame)), 'columns': int(len(frame.columns)),
            'missing': frame.isna().sum().astype(int).to_dict(),
            'duplicate_ids': int(frame[ID].duplicated().sum()),
            'duplicate_feature_rows': int(frame[FEATURES].duplicated().sum()),
            'target_counts': {str(k): int(v) for k, v in frame[TARGET].value_counts().sort_index().items()},
            'machine_types': {str(k): int(v) for k, v in frame['machine_type'].value_counts(dropna=False).items()}}


def split_data(frame, seed=SEED):
    """Protect a stratified holdout before learned preprocessing or selection."""
    train, test = train_test_split(frame, test_size=TEST_SIZE, stratify=frame[TARGET], random_state=seed)
    if not set(train[ID]).isdisjoint(test[ID]):
        raise AssertionError('Training and test IDs overlap')
    return train.copy(), test.copy()


def build_pipeline(estimator):
    """Return an unfitted preprocessing+estimator Pipeline; fit statistics inside training folds."""
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    category = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                         ('encode', OneHotEncoder(handle_unknown='ignore'))])
    preprocess = ColumnTransformer([('numeric', numeric, NUMERIC), ('category', category, CATEGORICAL)])
    return Pipeline([('preprocess', preprocess), ('model', estimator)])


def candidate_models(seed=SEED):
    """Return (name, pipeline) pairs: Dummy plus three families incl ensemble. Listed order breaks exact ties."""
    candidates = [('dummy_prior', DummyClassifier(strategy='prior'))]
    candidates += [(f'logistic_C{c}', LogisticRegression(C=c, max_iter=2000)) for c in (0.1, 1.0, 10.0)]
    candidates += [(f'tree_depth{d}', DecisionTreeClassifier(max_depth=d, min_samples_leaf=8, random_state=seed))
                   for d in (3, 6)]
    candidates += [(f'forest_leaf{leaf}', RandomForestClassifier(n_estimators=100, min_samples_leaf=leaf,
                                                                 random_state=seed, n_jobs=1)) for leaf in (2, 8)]
    return [(name, build_pipeline(estimator)) for name, estimator in candidates]


def compare_candidates(train, seed=SEED):
    """Score every candidate on the same training folds, pick by mean ROC-AUC, refit on all training rows.
    Never receives the test partition."""
    folds = list(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=seed).split(train[FEATURES], train[TARGET]))
    candidates = candidate_models(seed)
    rows = []
    for order, (name, pipeline) in enumerate(candidates):
        scores = cross_val_score(pipeline, train[FEATURES], train[TARGET], cv=folds,
                                 scoring='roc_auc', error_score='raise', n_jobs=1)
        rows.append({'candidate': name, 'family': type(pipeline.named_steps['model']).__name__,
                     'mean_cv_roc_auc': float(scores.mean()), 'sd_cv_roc_auc': float(scores.std()),
                     'order': order, **{f'fold_{i + 1}': float(v) for i, v in enumerate(scores)}})
    table = pd.DataFrame(rows)
    selected = table.sort_values(['mean_cv_roc_auc', 'order'], ascending=[False, True]).iloc[0]
    name = str(selected['candidate'])
    model = clone(dict(candidates)[name]).fit(train[FEATURES], train[TARGET])
    return model, name, table


def positive_probability(pipeline, frame):
    return pipeline.predict_proba(frame[FEATURES])[:, list(pipeline.classes_).index(1)]


def evaluation_report(model, X, y, threshold=THRESHOLD):
    """A single report on a frozen model. Class 1 means needs service."""
    probability = positive_probability(model, X)
    prediction = (probability >= threshold).astype(int)
    return {'n': int(len(y)), 'positive_cases': int(np.sum(y)), 'threshold': threshold,
            'roc_auc': float(roc_auc_score(y, probability)),
            'accuracy': float(accuracy_score(y, prediction)),
            'precision': float(precision_score(y, prediction, zero_division=0)),
            'recall': float(recall_score(y, prediction, zero_division=0)),
            'f1': float(f1_score(y, prediction, zero_division=0)),
            'log_loss': float(log_loss(y, np.column_stack([1 - probability, probability]), labels=[0, 1])),
            'confusion_matrix': confusion_matrix(y, prediction, labels=[0, 1]).tolist()}


def summarize_training(train):
    """Return actual training-only counts/statistics/histogram for dashboard metadata."""
    counts, edges = np.histogram(train['temperature_c'].dropna().to_numpy(), bins=8)
    return {'rows': int(len(train)), 'positive_rate': float(train[TARGET].mean()),
            'class_counts': {str(k): int(v) for k, v in train[TARGET].value_counts().sort_index().items()},
            'missing': train[FEATURES].isna().sum().astype(int).to_dict(),
            'numeric': train[NUMERIC].describe().round(3).to_dict(),
            'machine_types': {str(k): int(v) for k, v in train['machine_type'].value_counts().items()},
            'temperature_histogram': {'counts': counts.tolist(), 'edges': edges.round(2).tolist()},
            'population': 'Training partition of a fictional equipment simulation'}


def monitor_numeric(reference, current, fields=NUMERIC):
    """Descriptive shifts, without labels, do not establish predictive degradation."""
    rows = []
    for field in fields:
        ref, cur = reference[field], current[field]
        sd = float(ref.std(ddof=0))
        shift = float((cur.mean() - ref.mean()) / sd) if sd > 0 else None
        delta_missing = float(cur.isna().mean() - ref.isna().mean())
        rows.append({'feature': field, 'reference_mean': float(ref.mean()), 'current_mean': float(cur.mean()),
                     'reference_sd': sd, 'standardized_mean_shift': shift,
                     'reference_missing_rate': float(ref.isna().mean()),
                     'current_missing_rate': float(cur.isna().mean()), 'missing_rate_change': delta_missing,
                     'review_flag': bool((shift is not None and abs(shift) > 0.5) or abs(delta_missing) > 0.05)})
    return pd.DataFrame(rows)

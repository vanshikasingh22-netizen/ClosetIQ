"""Train ClosetIQ's usage-category classifier and save the fitted pipeline."""
import json
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

DATA = 'styles.csv'
TARGET = 'usage'
FEATURES = ['gender', 'masterCategory', 'subCategory', 'articleType', 'baseColour', 'season', 'year']

def main():
    # Some source rows contain malformed extra delimiters; skip only those rows.
    df = pd.read_csv(DATA, engine='python', on_bad_lines='skip')
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(str).str.strip()
    # Avoid claiming reliable prediction for labels with too few examples.
    counts = df[TARGET].value_counts()
    supported = counts[counts >= 100].index
    df = df[df[TARGET].isin(supported)].copy()
    X = df[FEATURES].copy()
    X['year'] = pd.to_numeric(X['year'], errors='coerce')
    y = df[TARGET]
    cat = [c for c in FEATURES if c != 'year']
    numeric = ['year']
    prep = ColumnTransformer([
        ('categorical', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                                  ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat),
        ('numeric', Pipeline([('imputer', SimpleImputer(strategy='median')),
                             ('scale', StandardScaler())]), numeric)
    ])
    model = Pipeline([('preprocess', prep), ('classifier', RandomForestClassifier(
        n_estimators=180, max_depth=22, min_samples_leaf=2, class_weight='balanced_subsample',
        random_state=42, n_jobs=-1
    ))])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    metrics = {
        'dataset_rows_used': int(len(df)), 'train_rows': int(len(X_train)), 'test_rows': int(len(X_test)),
        'features': FEATURES, 'target': TARGET, 'supported_classes': sorted(y.unique().tolist()),
        'accuracy': float(accuracy_score(y_test, pred)),
        'macro_f1': float(f1_score(y_test, pred, average='macro')),
        'weighted_f1': float(f1_score(y_test, pred, average='weighted')),
        'classification_report': report,
        'confusion_matrix': confusion_matrix(y_test, pred, labels=sorted(y.unique())).tolist(),
        'class_order': sorted(y.unique().tolist()),
        'note': 'Held-out 20% stratified test split. Rare labels with fewer than 100 examples and rows with missing usage were excluded.'
    }
    joblib.dump(model, 'usage_classifier.joblib')
    with open('model_metrics.json', 'w') as f: json.dump(metrics, f, indent=2)
    print(json.dumps({k: metrics[k] for k in ['dataset_rows_used','train_rows','test_rows','supported_classes','accuracy','macro_f1','weighted_f1']}, indent=2))

if __name__ == '__main__': main()

"""Stage 4 — tune the notebook's selected classifiers on the baseline split."""
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer, f1_score
from sklearn.svm import SVC

from src.config import CLEAN_DATA, MODEL_DIR, RUN_OUTPUT, RANDOM_STATE
from src.io_utils import save_table, save_json
from src.modeling import split_customers, make_preprocessor, make_pipeline, evaluate_predictions


def tuning_specs():
    return {
        "Random Forest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
            {"model__n_estimators": [50, 100, 200, 300], "model__max_depth": [5, 10, 15, None],
             "model__min_samples_split": [2, 5, 10, 15, 20], "model__min_samples_leaf": [1, 2, 4, 6, 8, 10]},
        ),
        "SVM": (
            SVC(class_weight="balanced", probability=True, random_state=RANDOM_STATE),
            {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", "auto", 0.01, 0.1, 1],
             "model__kernel": ["linear", "poly", "rbf", "sigmoid"]},
        ),
        "Logistic Regression": (
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE),
            [{"model__C": [0.01, 0.1, 1, 10, 100], "model__solver": ["lbfgs", "newton-cg", "sag"], "model__penalty": ["l2"]},
             {"model__C": [0.01, 0.1, 1, 10, 100], "model__solver": ["liblinear", "saga"], "model__penalty": ["l1", "l2"]}],
        ),
    }


def search_model(name, estimator, grid, train, y_train, output, model_dir):
    search = GridSearchCV(
        make_pipeline(make_preprocessor(train), estimator), grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring=make_scorer(f1_score, pos_label="Yes"), n_jobs=-1,
    )
    search.fit(train, y_train)
    slug = name.lower().replace(" ", "_")
    save_json(search.best_params_, output / f"{slug}_best_params.json")
    save_table(pd.DataFrame(search.cv_results_), output / f"{slug}_cv_results.csv")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, model_dir / f"{slug}.joblib")
    return search.best_estimator_


def optimize_churn_models(clean_path=CLEAN_DATA, output=RUN_OUTPUT / "tuning", model_dir=MODEL_DIR / "tuned"):
    """Run hyperparameter searches for the DAG. These grids can be expensive."""
    train, test, y_train, y_test = split_customers(pd.read_csv(clean_path))
    scores = []
    for name, (estimator, grid) in tuning_specs().items():
        best = search_model(name, estimator, grid, train, y_train, output, model_dir)
        scores.append(evaluate_predictions(name, y_test, best.predict(test), best.predict_proba(test)[:, 1]))
    save_table(pd.DataFrame(scores), output / "optimized_model_scores.csv")
    return str(output)

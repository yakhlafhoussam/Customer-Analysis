"""Stage 3 — compare churn classifiers with and without customer segments."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import CLEAN_DATA, CLUSTERED_DATA, MODEL_DIR, RUN_OUTPUT, RANDOM_STATE
from src.io_utils import save_table, save_figure


def split_customers(frame):
    features = frame.drop(columns=["customerID", "Churn"])
    target = frame["Churn"]
    return train_test_split(features, target, test_size=0.2, random_state=RANDOM_STATE, stratify=target)


def make_preprocessor(features):
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])


def make_estimators():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced",
                                                random_state=RANDOM_STATE, n_jobs=-1),
        "SVM": SVC(class_weight="balanced", probability=True, random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, random_state=RANDOM_STATE,
                                eval_metric="logloss", n_jobs=-1),
    }


def make_pipeline(preprocessor, estimator):
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def evaluate_predictions(name, actual, predicted, probability):
    return {"Model": name,
            "Precision": precision_score(actual, predicted, pos_label="Yes", zero_division=0) * 100,
            "Recall": recall_score(actual, predicted, pos_label="Yes", zero_division=0) * 100,
            "F1-score": f1_score(actual, predicted, pos_label="Yes", zero_division=0) * 100,
            "ROC-AUC": roc_auc_score((actual == "Yes").astype(int), probability) * 100}


def plot_confusion_matrices(predictions, output):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, (name, actual, predicted) in zip(axes.flat, predictions):
        matrix = confusion_matrix(actual, predicted, labels=["No", "Yes"])
        sns.heatmap(matrix, annot=True, fmt="d", ax=ax, xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
        ax.set(xlabel="Predicted", ylabel="Actual", title=name)
    for ax in list(axes.flat)[len(predictions):]:
        fig.delaxes(ax)
    fig.tight_layout()
    save_figure(fig, output)


def fit_comparison(frame, output, model_dir=None):
    train, test, y_train, y_test = split_customers(frame)
    scores, predictions = [], []
    for name, estimator in make_estimators().items():
        pipeline = make_pipeline(make_preprocessor(train), estimator)
        # XGBoost requires integer targets.
        encoded = name == "XGBoost"
        pipeline.fit(train, y_train.map({"No": 0, "Yes": 1}) if encoded else y_train)
        predicted = pipeline.predict(test)
        if encoded:
            predicted = pd.Series(predicted).map({0: "No", 1: "Yes"})
        probability = pipeline.predict_proba(test)[:, 1]
        scores.append(evaluate_predictions(name, y_test, predicted, probability))
        predictions.append((name, y_test, predicted))
        if model_dir is not None:
            model_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipeline, model_dir / (name.lower().replace(" ", "_") + ".joblib"))
    save_table(pd.DataFrame(scores), output / "model_scores.csv")
    plot_confusion_matrices(predictions, output / "confusion_matrices.png")
    return scores


def train_churn_models(clean_path=CLEAN_DATA, clustered_path=CLUSTERED_DATA,
                       output=RUN_OUTPUT / "modeling", model_dir=MODEL_DIR / "baseline"):
    """Run baseline and cluster-feature comparisons for the DAG."""
    fit_comparison(pd.read_csv(clean_path), output / "baseline", model_dir)
    fit_comparison(pd.read_csv(clustered_path), output / "with_cluster")
    return str(output)

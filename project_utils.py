"""DS 4021 Final Project: shared helpers (you do not need to edit this file, but read it if you are curious).

Everything here is routine code that every group needs: making the train/test split, loading the training data,
the cross-validation folds, the metrics, the preprocessing and saving your results. The modelling decisions (which
hyperparameters to try, how to train the neural network, what the results mean) are in your notebook.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn import metrics as skm

SEED = 4021          # the same seed everywhere, so every member of the group gets exactly the same split
MAX_ROWS = 10_000    # larger datasets are sampled down to this (with the seed) so every search runs in a couple of minutes
TEST_SIZE = 0.20     # the reporting (test) set: 20 % of the rows, untouched until 99_final_evaluation

KIT = Path(__file__).resolve().parent
DATA, WORK, RESULTS = KIT / "data", KIT / "project", KIT / "results"

MENU = {   # name: (file, target, task)
    "bank_marketing": ("bank_marketing.csv", "subscribed", "classification"),
    "adult_income": ("adult_income.csv", "income", "classification"),
    "credit_default": ("credit_default.csv", "default", "classification"),
    "california_housing": ("california_housing.csv", "median_house_value", "regression"),
    "bike_sharing_hourly": ("bike_sharing_hourly.csv", "rentals", "regression"),
    "wine_quality": ("wine_quality.csv", "quality", "regression"),
    "concrete_strength": ("concrete_strength.csv", "strength_mpa", "regression"),
}

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*did not converge.*")
warnings.filterwarnings("ignore", message=".*Maximum number of iteration.*")
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")


# ---------------------------------------------------------------------------------------------- the split (once)
def setup_project(dataset, question, group, main_metric="accuracy", target=None, task=None, csv_path=None, drop_columns=()):
    """Load the dataset, sample it down to MAX_ROWS, split 80/20 and save project/train.csv, project/test.csv and
    project/config.json. Every member of the group runs this with the SAME arguments and gets the SAME files.
    main_metric (classification only): "accuracy" or "mean_recall" (the recall of each class, averaged: Lab 7).
    Regression always uses RMSE."""
    if dataset in MENU:
        file, target, task = MENU[dataset]
        df = pd.read_csv(DATA / file)
    else:
        if not (csv_path and target and task):
            raise ValueError("For your own dataset give csv_path=..., target=... and task='classification' or 'regression'.")
        df = pd.read_csv(csv_path)
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'")
    if task == "classification" and main_metric not in ("accuracy", "mean_recall"):
        raise ValueError("main_metric must be 'accuracy' or 'mean_recall'")
    if target not in df.columns:
        raise ValueError(f"target '{target}' is not a column; the columns are: {list(df.columns)}")
    df = df.drop(columns=list(drop_columns)).dropna(subset=[target])
    if len(df) > MAX_ROWS:
        df = df.sample(n=MAX_ROWS, random_state=SEED)
    classes = None
    if task == "classification":
        classes = sorted(df[target].astype(str).unique())
        if len(classes) > 10:
            raise ValueError(f"'{target}' has {len(classes)} classes: is this really a classification task?")
        df[target] = df[target].astype(str).map({c: i for i, c in enumerate(classes)})
    train, test = train_test_split(df, test_size=TEST_SIZE, random_state=SEED,
                                   stratify=df[target] if task == "classification" else None)
    WORK.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    train.to_csv(WORK / "train.csv", index=False)
    test.to_csv(WORK / "test.csv", index=False)
    cfg = {"dataset": dataset, "question": question, "group": group, "target": target, "task": task,
           "main_metric": main_metric if task == "classification" else "rmse",
           "classes": classes, "n_train": len(train), "n_test": len(test), "fingerprint": fingerprint(train)}
    (WORK / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"Dataset: {dataset} | task: {task} | target: {target}" + (f" | classes 0..{len(classes)-1} = {classes}" if classes else ""))
    print(f"Train: {len(train)} rows | Test (reporting set): {len(test)} rows | features: {df.shape[1] - 1} | main metric: {cfg['main_metric']}")
    if classes:
        share = df[target].value_counts(normalize=True).sort_index()
        print("Share of each class:", {c: f"{share.iloc[i]:.0%}" for i, c in enumerate(classes)})
    print(f"Fingerprint: {cfg['fingerprint']}  <- check that everyone in the group sees the same one")
    return cfg


def fingerprint(df):
    return format(int(pd.util.hash_pandas_object(df, index=False).sum()) % 16**8, "08x")


def load_config():
    if not (WORK / "config.json").exists():
        raise FileNotFoundError("Run the setup cell of 00_setup_and_EDA.ipynb first (it creates project/config.json).")
    return json.loads((WORK / "config.json").read_text())


def load_train():
    """X, y of the TRAINING set (80 %). This is the only data you use for exploring, tuning and comparing models."""
    cfg = load_config()
    df = pd.read_csv(WORK / "train.csv")
    if fingerprint(df) != cfg["fingerprint"]:
        raise RuntimeError("project/train.csv has changed since the setup: run the setup cell again.")
    return df.drop(columns=[cfg["target"]]), df[cfg["target"]]


def load_test(i_am_the_final_evaluation=False):
    """X, y of the reporting (test) set. Only 99_final_evaluation.ipynb uses it, once, for the chosen model."""
    if not i_am_the_final_evaluation:
        raise PermissionError("The reporting set is only for 99_final_evaluation.ipynb. Use load_train() for everything else.")
    cfg = load_config()
    df = pd.read_csv(WORK / "test.csv")
    return df.drop(columns=[cfg["target"]]), df[cfg["target"]]


# ------------------------------------------------------------------------------- folds, metrics, preprocessing
def get_cv():
    """The same 5 folds for every model of the group, so the comparison is fair."""
    if load_config()["task"] == "classification":
        return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return KFold(n_splits=5, shuffle=True, random_state=SEED)


def get_scoring():
    """(scoring dict for GridSearchCV, name of the main metric). Always more than one metric.
    Classification: accuracy and mean recall (the recall of each class, averaged; Lab 7); the group chose the main one in
    step 1 of 00. Regression: RMSE (main), MAE and R² (Sessions 2 and 16, Lab 5)."""
    cfg = load_config()
    if cfg["task"] == "regression":
        return {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}, "rmse"
    main = cfg.get("main_metric", "accuracy")
    return ({"mean_recall": "recall_macro", "accuracy": "accuracy"} if main == "mean_recall"
            else {"accuracy": "accuracy", "mean_recall": "recall_macro"}), main


def make_preprocessor(X, scale=True):
    """Numbers: fill missing with the median, then standardise (scale=False skips it, e.g. for trees).
    Text categories: fill missing with the most frequent value, then one-hot encode. It is fitted inside each
    cross-validation fold (it is the first step of the pipeline), so no information leaks from the validation fold."""
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    num_steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")),
                 ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False))]
    return ColumnTransformer([("num", Pipeline(num_steps), num), ("cat", Pipeline(cat_steps), cat)])


def make_pipeline(model_key, X):
    """Preprocessing + model, ready for GridSearchCV. model_key: penalized_linear, svm, random_forest, boosting."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                                  RandomForestClassifier, RandomForestRegressor)
    from sklearn.linear_model import ElasticNet, LogisticRegression
    from sklearn.svm import SVC, SVR
    clf = load_config()["task"] == "classification"
    models = {
        "penalized_linear": (LogisticRegression(solver="saga", l1_ratio=0.5, max_iter=3000, random_state=SEED) if clf
                             else ElasticNet(max_iter=5000, random_state=SEED)),
        # regression: the SVM learns a standardised target (y - mean) / sd and predictions are converted back
        "svm": SVC(random_state=SEED) if clf else TransformedTargetRegressor(regressor=SVR(), transformer=StandardScaler()),
        "random_forest": (RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=SEED) if clf
                          else RandomForestRegressor(n_estimators=200, n_jobs=1, random_state=SEED)),
        "boosting": (HistGradientBoostingClassifier(random_state=SEED) if clf
                     else HistGradientBoostingRegressor(random_state=SEED)),
    }
    if model_key not in models:
        raise ValueError(f"model_key must be one of {list(models)}")
    trees = model_key in ("random_forest", "boosting")
    return Pipeline([("prep", make_preprocessor(X, scale=not trees)), ("model", models[model_key])])


# ------------------------------------------------------------------------------------------- search and results
def run_search(model_key, param_grid, X, y):
    """Grid search with 5-fold cross-validation on the training set; refits the best setting on all of it.
    The search runs the settings in parallel on all CPU cores (n_jobs=-1), so each model itself uses one core."""
    scoring, main = get_scoring()
    search = GridSearchCV(make_pipeline(model_key, X), param_grid, cv=get_cv(), scoring=scoring, refit=main,
                          n_jobs=-1, return_train_score=False)
    search.fit(X, y)
    best = {short_name(k): v for k, v in search.best_params_.items()}
    print(f"{len(search.cv_results_['params'])} settings x 5 folds. Best {main}: {cv_mean(search, main):.4f} with {best}")
    return search


def cv_mean(search, metric):
    v = search.cv_results_[f"mean_test_{metric}"][search.best_index_]
    return -v if metric in ("rmse", "mae") else v


def cv_table(search):
    """One row per hyperparameter setting, best first: mean and standard deviation over the 5 folds for every metric."""
    scoring, main = get_scoring()
    r = search.cv_results_
    rows = []
    for i, p in enumerate(r["params"]):
        row = {short_name(k): ("None" if v is None else v) for k, v in p.items()}
        for m in scoring:
            sign = -1 if m in ("rmse", "mae") else 1
            row[m] = round(sign * r[f"mean_test_{m}"][i], 4)
            row[m + "_sd"] = round(r[f"std_test_{m}"][i], 4)
        rows.append(row)
    t = pd.DataFrame(rows)
    return t.sort_values(main, ascending=main in ("rmse",)).reset_index(drop=True)


def short_name(param):
    return param.replace("model__", "").replace("regressor__", "")


def save_result(student, model_key, search=None, scores=None, params=None):
    """Write results/<model_key>.csv (one row): the best setting and its cross-validated metrics. The group collects
    these files in 99_final_evaluation.ipynb. For a GridSearchCV pass search=...; for the neural network pass
    scores={'accuracy': (mean, sd), ...} and params={...}."""
    scoring, main = get_scoring()
    row = {"student": student, "model": model_key}
    if search is not None:
        best = cv_table(search).iloc[0]
        for m in scoring:
            row[m], row[m + "_sd"] = best[m], best[m + "_sd"]
        params = search.best_params_    # full names (model__C ...), so 99_final_evaluation can rebuild the model
    else:
        for m in scoring:
            row[m], row[m + "_sd"] = round(scores[m][0], 4), round(scores[m][1], 4)
    row["main_metric"] = main
    row["best_params"] = json.dumps(params, default=str)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame([row]).to_csv(RESULTS / f"{model_key}.csv", index=False)
    print(f"Saved results/{model_key}.csv:", {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                                               for k, v in row.items() if k != "best_params"})


def score_predictions(y_true, pred, score=None):
    """Metrics for predictions you made yourself (the neural network): pred are the predicted classes (classification)
    or values (regression). `score` is not needed any more and is ignored."""
    scoring, _ = get_scoring()
    out = {}
    for m in scoring:
        if m == "rmse":
            out[m] = skm.root_mean_squared_error(y_true, pred)
        elif m == "mae":
            out[m] = skm.mean_absolute_error(y_true, pred)
        elif m == "r2":
            out[m] = skm.r2_score(y_true, pred)
        elif m == "mean_recall":
            out[m] = skm.recall_score(y_true, pred, average="macro")
        elif m == "accuracy":
            out[m] = skm.accuracy_score(y_true, pred)
    return out


def collect_results():
    """All results/*.csv of the group in one table, best first by the main metric."""
    files = sorted(RESULTS.glob("*.csv"))
    if not files:
        raise FileNotFoundError("No results yet: copy every member's results/<model>.csv into this kit's results/ folder.")
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    main = t["main_metric"].iloc[0]
    return t.sort_values(main, ascending=main == "rmse").reset_index(drop=True)


def recall_per_class(y_true, pred):
    """The recall of each class (Lab 7): the share of its true members that the model predicted correctly."""
    cfg = load_config()
    r = skm.recall_score(y_true, pred, average=None, labels=list(range(len(cfg["classes"]))), zero_division=0)
    return pd.Series(r, index=cfg["classes"], name="recall").round(4)

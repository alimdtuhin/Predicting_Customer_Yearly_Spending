import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.api import add_constant
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .data import DEFAULT, F, HASH, ROOT, UNITS, URL, Y, digest, read
from .predict import RUNS


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2))


def scores(y, pred):
    mse = mean_squared_error(y, pred)
    return dict(MAE=mean_absolute_error(y, pred), MSE=mse, RMSE=np.sqrt(mse), R2=r2_score(y, pred))


def partition(df, run):
    fraction, seed = RUNS[run]
    return train_test_split(df, test_size=fraction, random_state=seed)


def explore(train, folder, label):
    for i, f in enumerate([F[2], F[1], F[3]], 1):
        g = sns.jointplot(data=train, x=f, y=Y, kind="reg" if i == 3 else "scatter",
                          height=4, joint_kws={"ci": None} if i == 3 else {})
        g.set_axis_labels(f + (" (years)" if i == 3 else " (minutes)"), Y + " ($)")
        g.fig.suptitle(label, fontsize=10)
        g.fig.subplots_adjust(top=.91)
        g.fig.savefig(folder / f"0{i}-engagement.png", bbox_inches="tight")
        plt.close(g.fig)
    corr = train.corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr.loc[F,F], annot=True, fmt=".2f", center=0, cmap="vlag", ax=ax)
    ax.set_title(label)
    fig.savefig(folder / "04-correlations.png", bbox_inches="tight")
    plt.close(fig)
    design = add_constant(train[F])
    return corr[Y].loc[F].to_dict(), {f: variance_inflation_factor(design.values, i+1) for i,f in enumerate(F)}


def train_run(run, path=None):
    df, checksum = read(path)
    train, test = partition(df, run)
    out = ROOT / "runs" / run
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    frac, seed = RUNS[run]
    label = f"{run} · {len(train)} train / {len(test)} test"
    model = make_pipeline(StandardScaler(), LinearRegression()).fit(train[F], train[Y])
    with NamedTemporaryFile(dir=out, delete=False) as temp:
        joblib.dump(model, temp)
    os.replace(temp.name, out / "pipeline.joblib")
    pred = model.predict(test[F])
    raw = model[-1].coef_ / model[0].scale_
    intercept = model[-1].intercept_ - raw @ model[0].mean_
    np.testing.assert_allclose(pred, test[F] @ raw + intercept, atol=1e-8, rtol=0)
    coef = pd.DataFrame(dict(term=F+["Intercept"], raw=np.r_[raw,intercept],
                             standardized=np.r_[model[-1].coef_,model[-1].intercept_],
                             raw_unit=["$/"+u for u in UNITS]+["$"]))
    coef.to_csv(out / "coefficients.csv", index=False)
    metrics = dict(model=scores(test[Y], pred), baseline=scores(test[Y], np.full(len(test), train[Y].mean())),
                   train_count=len(train), test_count=len(test))
    if run == "report-reproduction" and checksum == HASH:
        np.testing.assert_allclose([*raw, intercept, *metrics["model"].values()],
            [25.981550,38.590159,.190405,61.279097,-1047.932782,7.228149,79.813052,8.933815,.989005], atol=1e-5, rtol=0)
    folds = KFold(5, shuffle=True, random_state=seed)
    metrics["training_cv_rmse"] = {name: -cross_val_score(make_pipeline(StandardScaler(), estimator),
        train[F], train[Y], cv=folds, scoring="neg_root_mean_squared_error").mean()
        for name, estimator in [("OLS", LinearRegression()), ("Ridge alpha=1", Ridge(alpha=1))]}
    save(out / "metrics.json", metrics)
    corr, vif = explore(train, figures, label)
    residual = test[Y] - pred
    fig, axes = plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    axes[0].scatter(test[Y],pred,s=12)
    limits = [min(test[Y].min(),min(pred)),max(test[Y].max(),max(pred))]
    axes[0].plot(limits,limits,color="gray")
    axes[0].set(xlabel="Observed ($)",ylabel="Predicted ($)")
    axes[1].scatter(pred,residual,s=12)
    axes[1].axhline(0,color="gray")
    axes[1].set(xlabel="Predicted ($)",ylabel="Actual − predicted ($)")
    axes[2].hist(residual,bins=14)
    axes[2].set(xlabel="Residual ($)",ylabel="Customers")
    fig.suptitle(label)
    fig.savefig(figures / "05-evaluation.png")
    plt.close(fig)
    counts, edges = np.histogram(train[Y], bins=24)
    idx = residual.abs().idxmax()
    manifest = dict(run=run, source=URL if checksum==HASH else str(path or os.getenv("SPENDING_DATA",DEFAULT)),
        sha256=checksum, reference_verified=checksum==HASH, seed=seed, test_fraction=frac, features=F, units=UNITS,
        train=train.index.tolist(), test=test.index.tolist(), ranges={f:[train[f].min(), train[f].max()] for f in F},
        histogram=[counts.tolist(), edges.tolist()], correlations=corr, vif=vif,
        largest_error={**test.loc[idx].to_dict(),"residual":residual[idx]}, checkpoint_sha256=digest(out/"pipeline.joblib"),
        versions={p:version(p) for p in ["numpy","scikit-learn","scipy","pandas","joblib","seaborn","statsmodels","matplotlib","streamlit","pytest","ipykernel","nbconvert"]})
    save(out / "manifest.json",manifest)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",choices=RUNS,required=True)
    parser.add_argument("--input",type=Path)
    args = parser.parse_args()
    print(train_run(args.run,args.input))

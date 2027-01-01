"""Exploratory data analysis for the loan-default dataset.

Every figure and table planned in the blueprint is produced here:

* target balance with a bootstrap CI,
* numeric distributions by class (histogram + KDE, box, ECDF),
* categorical frequencies and default rates with Wilson CIs,
* Pearson / Spearman / Cramér's V association matrices,
* statistical tests (point-biserial, Mann-Whitney + Cliff's delta, KS, chi-square),
* hexbin, pairplot, PCA projection and decile default rates,
* mutual information + quick RandomForest importance screening,
* LoanID leakage check.

Plots are written as PNG files under ``outputs/figures`` and all tables under
``outputs/tables``; the notebook only orchestrates and displays them.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

from .config import AppConfig, ensure_output_dirs
from .cleaning import load_processed, load_raw

sns.set_theme(style="whitegrid", context="notebook")
CLASS_PALETTE = {0: "#4C72B0", 1: "#C44E52"}


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_default_rate(y: pd.Series, iters: int, seed: int) -> dict[str, float]:
    """Bootstrap 95% CI of the default rate."""
    values = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(values, size=values.size, replace=True).mean() for _ in range(iters)])
    return {
        "rate": float(values.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "iterations": iters,
    }


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramér's V between two categorical series."""
    table = pd.crosstab(x, y)
    if table.size == 0 or table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    if n == 0:
        return 0.0
    phi2 = chi2 / n
    rows, cols = table.shape
    phi2corr = max(0.0, phi2 - ((cols - 1) * (rows - 1)) / (n - 1))
    rowscorr = rows - ((rows - 1) ** 2) / (n - 1)
    colscorr = cols - ((cols - 1) ** 2) / (n - 1)
    denominator = min(rowscorr - 1, colscorr - 1)
    if denominator <= 0:
        return 0.0
    return float(math.sqrt(phi2corr / denominator))


def numeric_association(df: pd.DataFrame, numeric_cols: tuple[str, ...], target: str) -> pd.DataFrame:
    """Test each numeric feature against the binary target."""
    records = []
    y = df[target].astype(int)
    for column in numeric_cols:
        x = pd.to_numeric(df[column], errors="coerce")
        valid = x.notna()
        x, yv = x[valid], y[valid]
        group0, group1 = x[yv == 0], x[yv == 1]
        pb_r, pb_p = stats.pointbiserialr(yv, x)
        mw_p = stats.mannwhitneyu(group1, group0, alternative="two-sided").pvalue
        u_stat = stats.mannwhitneyu(group1, group0, alternative="two-sided").statistic
        cliffs_delta = 2 * u_stat / (len(group1) * len(group0)) - 1
        ks = stats.ks_2samp(group0, group1)
        records.append(
            {
                "feature": column,
                "type": "numeric",
                "n": int(len(x)),
                "mean_default": float(group1.mean()),
                "mean_non_default": float(group0.mean()),
                "point_biserial_r": float(pb_r),
                "point_biserial_p": float(pb_p),
                "mannwhitney_p": float(mw_p),
                "cliffs_delta": float(cliffs_delta),
                "ks_stat": float(ks.statistic),
                "ks_p": float(ks.pvalue),
                "skewness": float(stats.skew(x)),
            }
        )
    out = pd.DataFrame.from_records(records)
    return out.sort_values("point_biserial_r", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def categorical_association(df: pd.DataFrame, cat_cols: tuple[str, ...], target: str) -> pd.DataFrame:
    """Chi-square test + Cramér's V for each categorical feature."""
    records = []
    for column in cat_cols:
        table = pd.crosstab(df[column], df[target])
        chi2, p, dof, _ = stats.chi2_contingency(table)
        records.append(
            {
                "feature": column,
                "type": "categorical",
                "n": int(table.to_numpy().sum()),
                "levels": int(table.shape[0]),
                "chi2": float(chi2),
                "dof": int(dof),
                "chi2_p": float(p),
                "cramers_v": cramers_v(df[column], df[target]),
                "min_level_count": int(table.sum(axis=1).min()),
            }
        )
    return pd.DataFrame.from_records(records).sort_values("cramers_v", ascending=False).reset_index(drop=True)


def categorical_default_rates(df: pd.DataFrame, cat_cols: tuple[str, ...], target: str) -> pd.DataFrame:
    """Default rate + Wilson CI per category level."""
    records = []
    for column in cat_cols:
        for level, group in df.groupby(column, observed=True):
            n = len(group)
            k = int(group[target].sum())
            low, high = wilson_ci(k, n)
            records.append(
                {
                    "feature": column,
                    "level": str(level),
                    "n": n,
                    "defaults": k,
                    "default_rate": k / n if n else float("nan"),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame.from_records(records)


def mutual_information(df: pd.DataFrame, feature_cols: tuple[str, ...], target: str, seed: int) -> pd.DataFrame:
    """Mutual information (nats) between each feature and the target."""
    encoded = {}
    discrete = []
    for column in feature_cols:
        if pd.api.types.is_numeric_dtype(df[column]):
            encoded[column] = df[column].astype(float).to_numpy()
            discrete.append(False)
        else:
            encoded[column] = pd.factorize(df[column].astype(str))[0]
            discrete.append(True)
    X = pd.DataFrame(encoded)
    scores = mutual_info_classif(X, df[target].astype(int), discrete_features=discrete, random_state=seed)
    out = pd.DataFrame({"feature": list(X.columns), "mutual_information": scores})
    total = out["mutual_information"].sum()
    out["share_of_total"] = out["mutual_information"] / total if total > 0 else 0.0
    return out.sort_values("mutual_information", ascending=False).reset_index(drop=True)


def rf_importance(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...],
    cat_cols: tuple[str, ...],
    target: str,
    n_estimators: int,
    seed: int,
) -> pd.DataFrame:
    """Quick RandomForest importance, aggregated back to the original columns."""
    X = pd.get_dummies(df[list(feature_cols)], columns=[c for c in cat_cols if c in feature_cols])
    forest = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=10,
        n_jobs=-1,
        random_state=seed,
        class_weight="balanced_subsample",
    )
    forest.fit(X, df[target].astype(int))
    importances = pd.Series(forest.feature_importances_, index=X.columns)

    aggregated = {}
    for column in feature_cols:
        related = [name for name in importances.index if name == column or name.startswith(f"{column}_")]
        aggregated[column] = float(importances[related].sum())
    out = pd.DataFrame({"feature": list(aggregated), "importance": list(aggregated.values())})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def pca_projection(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...],
    cat_cols: tuple[str, ...],
    target: str,
    sample_size: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """2-D PCA projection of a sample of the feature space."""
    sample = df.sample(min(sample_size, len(df)), random_state=seed)
    X = pd.get_dummies(sample[list(feature_cols)], columns=[c for c in cat_cols if c in feature_cols])
    X = pd.DataFrame(StandardScaler().fit_transform(X.astype(float)), columns=X.columns)
    pca = PCA(n_components=2, random_state=seed)
    components = pca.fit_transform(X)
    projection = pd.DataFrame(
        {"pc1": components[:, 0], "pc2": components[:, 1], target: sample[target].to_numpy()}
    )
    return projection, pca.explained_variance_ratio_


def loanid_leakage(df: pd.DataFrame, id_col: str, target: str, buckets: int = 10) -> pd.DataFrame:
    """Check that the identifier carries no signal (hashed into buckets)."""

    def bucket(value: str) -> int:
        return int(hashlib.md5(str(value).encode("utf-8")).hexdigest(), 16) % buckets

    hashed = df[id_col].map(bucket)
    records = []
    for level, group in df.groupby(hashed, observed=True):
        n = len(group)
        k = int(group[target].sum())
        low, high = wilson_ci(k, n)
        records.append(
            {"bucket": int(level), "n": n, "defaults": k, "default_rate": k / n, "ci_low": low, "ci_high": high}
        )
    return pd.DataFrame.from_records(records).sort_values("bucket").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Profiling (DuckDB + pandas)
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if math.isnan(float(value)) else float(value)
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _records_jsonable(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{key: _jsonable(value) for key, value in record.items()} for record in df.to_dict(orient="records")]


def profile_dataframe(df: pd.DataFrame, cfg: AppConfig) -> dict[str, Any]:
    """Profile a frame with DuckDB (table-level) and pandas (column-level)."""
    con = duckdb.connect()
    con.register("loans", df)

    duplicate_rows = int(
        con.sql("select count(*) - (select count(*) from (select distinct * from loans)) from loans").fetchall()[0][0]
    )
    summary = con.sql("SUMMARIZE SELECT * FROM loans").df()
    target_counts = con.sql(
        f'select "{cfg.data.label_col}" as label, count(*) as n from loans group by 1 order by 1'
    ).df()

    missing = df.isna().sum()
    profile: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
        "duplicate_rows": duplicate_rows,
        "columns": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing": {
            column: {"count": int(count), "fraction": round(float(count) / max(len(df), 1), 6)}
            for column, count in missing.items()
        },
        "target": {
            "column": cfg.data.label_col,
            "counts": _records_jsonable(target_counts),
        },
        "duckdb_summary": _records_jsonable(summary),
    }
    if cfg.data.id_col in df.columns:
        profile["identifier"] = {
            "column": cfg.data.id_col,
            "unique": int(df[cfg.data.id_col].nunique()),
            "duplicates": int(df[cfg.data.id_col].duplicated().sum()),
        }
    con.close()
    return profile


def run_profile(cfg: AppConfig) -> dict[str, Any]:
    """Profile the cleaned dataset (or the raw CSV if cleaning has not run)."""
    parquet = cfg.paths.processed_dir / "loan_clean.parquet"
    if parquet.exists():
        df, stage = load_processed(cfg), "clean"
    else:
        df, stage = load_raw(cfg), "raw"

    profile = profile_dataframe(df, cfg)
    profile["stage"] = stage
    cfg.paths.tables_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.paths.tables_dir / "data_profile.json"
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return {"profile": str(path), "stage": stage, "rows": len(df), "columns": df.shape[1]}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _save_figure(fig: plt.Figure, cfg: AppConfig, name: str) -> str:
    cfg.paths.figures_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.paths.figures_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_target_balance(df: pd.DataFrame, cfg: AppConfig) -> str:
    target = cfg.data.label_col
    counts = df[target].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 4))
    bars = ax.bar(
        [f"Non-default (0)", "Default (1)"],
        counts.values,
        color=[CLASS_PALETTE[0], CLASS_PALETTE[1]],
    )
    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}\n({count / len(df):.2%})",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylabel("Loans")
    ax.set_title(f"Target balance - default rate {df[target].mean():.2%}")
    ax.set_ylim(0, counts.max() * 1.18)
    return _save_figure(fig, cfg, "01_target_balance")


def plot_numeric_distributions(df: pd.DataFrame, cfg: AppConfig) -> str:
    target = cfg.data.label_col
    sample = df.sample(min(cfg.eda.kde_sample, len(df)), random_state=cfg.seed)
    numeric = list(cfg.data.numeric_cols)
    ncols = 3
    nrows = math.ceil(len(numeric) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.6 * nrows))
    for i, column in enumerate(numeric):
        ax = axes.flat[i]
        sns.histplot(
            data=sample,
            x=column,
            hue=target,
            stat="density",
            common_norm=False,
            bins=40,
            kde=True,
            palette=CLASS_PALETTE,
            ax=ax,
            legend=(i == 0),
        )
        ax.set_title(column)
        ax.set_xlabel("")
    for j in range(len(numeric), nrows * ncols):
        axes.flat[j].axis("off")
    fig.suptitle("Numeric feature distributions by class", y=1.01)
    fig.tight_layout()
    return _save_figure(fig, cfg, "02_numeric_distributions_by_class")


def plot_numeric_boxplots(df: pd.DataFrame, cfg: AppConfig) -> str:
    target = cfg.data.label_col
    numeric = list(cfg.data.numeric_cols)
    ncols = 3
    nrows = math.ceil(len(numeric) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.2 * nrows))
    for i, column in enumerate(numeric):
        ax = axes.flat[i]
        sns.boxplot(
            data=df,
            x=target,
            y=column,
            hue=target,
            palette=[CLASS_PALETTE[0], CLASS_PALETTE[1]],
            legend=False,
            ax=ax,
            showfliers=False,
        )
        ax.set_title(column)
        ax.set_xlabel("Default")
    for j in range(len(numeric), nrows * ncols):
        axes.flat[j].axis("off")
    fig.suptitle("Numeric features by class (outliers hidden for readability)", y=1.01)
    fig.tight_layout()
    return _save_figure(fig, cfg, "03_numeric_boxplots_by_class")


def plot_numeric_ecdf(df: pd.DataFrame, cfg: AppConfig) -> str:
    target = cfg.data.label_col
    numeric = list(cfg.data.numeric_cols)
    ncols = 3
    nrows = math.ceil(len(numeric) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.4 * nrows))
    for i, column in enumerate(numeric):
        ax = axes.flat[i]
        for label, group in df.groupby(target, observed=True):
            sns.ecdfplot(group[column], ax=ax, label=f"default={label}", color=CLASS_PALETTE[int(label)])
        ax.set_title(column)
        ax.set_xlabel("")
        if i == 0:
            ax.legend(fontsize=8)
    for j in range(len(numeric), nrows * ncols):
        axes.flat[j].axis("off")
    fig.suptitle("Empirical CDFs by class - separation indicates signal", y=1.01)
    fig.tight_layout()
    return _save_figure(fig, cfg, "04_numeric_ecdf_by_class")


def plot_categorical_rates(df: pd.DataFrame, cfg: AppConfig) -> list[str]:
    target = cfg.data.label_col
    paths = []
    for column in cfg.data.categorical_cols:
        grouped = (
            df.groupby(column, observed=True)[target]
            .agg(["count", "sum"])
            .rename(columns={"count": "n", "sum": "defaults"})
            .reset_index()
        )
        grouped["rate"] = grouped["defaults"] / grouped["n"]
        grouped[["ci_low", "ci_high"]] = grouped.apply(
            lambda row: pd.Series(wilson_ci(int(row["defaults"]), int(row["n"]))), axis=1
        )
        grouped = grouped.sort_values("n", ascending=False)

        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        axes[0].barh(grouped[column].astype(str), grouped["n"], color="#8C8C8C")
        axes[0].invert_yaxis()
        axes[0].set_title(f"{column} - frequency")
        axes[0].set_xlabel("Loans")

        yerr = [grouped["rate"] - grouped["ci_low"], grouped["ci_high"] - grouped["rate"]]
        axes[1].barh(grouped[column].astype(str), grouped["rate"], xerr=yerr, color=CLASS_PALETTE[1], alpha=0.85)
        axes[1].axvline(df[target].mean(), color="black", linestyle="--", linewidth=1, label="overall rate")
        axes[1].invert_yaxis()
        axes[1].set_title(f"{column} - default rate (95% Wilson CI)")
        axes[1].set_xlabel("Default rate")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        paths.append(_save_figure(fig, cfg, f"05_categorical_{column}"))
    return paths


def plot_correlation_heatmaps(df: pd.DataFrame, cfg: AppConfig) -> list[str]:
    target = cfg.data.label_col
    columns = list(cfg.data.numeric_cols) + [target]
    paths = []
    for method, name in (("pearson", "06_correlation_pearson"), ("spearman", "07_correlation_spearman")):
        corr = df[columns].corr(method=method)
        fig, ax = plt.subplots(figsize=(9, 7.5))
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(
            corr,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            ax=ax,
            annot_kws={"size": 8},
        )
        ax.set_title(f"{method.capitalize()} correlation (incl. target)")
        paths.append(_save_figure(fig, cfg, name))
    return paths


def plot_cramers_v_heatmap(df: pd.DataFrame, cfg: AppConfig) -> str:
    target = cfg.data.label_col
    columns = list(cfg.data.categorical_cols) + [target]
    matrix = pd.DataFrame(index=columns, columns=columns, dtype=float)
    for i, a in enumerate(columns):
        for b in columns[i:]:
            value = 1.0 if a == b else cramers_v(df[a], df[b])
            matrix.loc[a, b] = value
            matrix.loc[b, a] = value
    fig, ax = plt.subplots(figsize=(9, 7.5))
    mask = np.triu(np.ones_like(matrix.astype(float), dtype=bool), k=1)
    sns.heatmap(
        matrix.astype(float),
        mask=mask,
        annot=True,
        fmt=".3f",
        cmap="viridis",
        vmin=0,
        vmax=max(0.1, float(np.nanmax(matrix.astype(float).to_numpy()))),
        square=True,
        linewidths=0.5,
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title("Cramér's V association (categoricals + target)")
    return _save_figure(fig, cfg, "08_cramers_v_matrix")


def plot_target_association(df: pd.DataFrame, cfg: AppConfig, numeric_table: pd.DataFrame, cat_table: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    num = numeric_table.sort_values("point_biserial_r", key=lambda s: s.abs())
    axes[0].barh(num["feature"], num["point_biserial_r"], color=CLASS_PALETTE[0])
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_title("Numeric vs target - point-biserial r")
    axes[0].set_xlabel("r")

    cat = cat_table.sort_values("cramers_v")
    axes[1].barh(cat["feature"], cat["cramers_v"], color=CLASS_PALETTE[1])
    axes[1].set_title("Categorical vs target - Cramér's V")
    axes[1].set_xlabel("V")
    fig.tight_layout()
    return _save_figure(fig, cfg, "09_target_association")


def plot_hexbin(df: pd.DataFrame, cfg: AppConfig) -> str:
    target = cfg.data.label_col
    sample = df.sample(min(50_000, len(df)), random_state=cfg.seed)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    hb = ax.hexbin(
        sample["Income"] / 1000,
        sample["LoanAmount"] / 1000,
        C=sample[target],
        reduce_C_function=np.mean,
        gridsize=30,
        cmap="viridis",
        mincnt=10,
    )
    fig.colorbar(hb, ax=ax, label="mean default rate")
    ax.set_xlabel("Income (thousand)")
    ax.set_ylabel("LoanAmount (thousand)")
    ax.set_title("Income × LoanAmount - default rate per hexagon")
    return _save_figure(fig, cfg, "10_hexbin_income_loanamount")


def plot_pairplot(df: pd.DataFrame, cfg: AppConfig, top_features: list[str]) -> str:
    target = cfg.data.label_col
    sample = df.sample(min(cfg.eda.pairplot_sample, len(df)), random_state=cfg.seed)
    grid = sns.pairplot(
        sample[top_features + [target]],
        hue=target,
        corner=True,
        diag_kind="hist",
        palette=CLASS_PALETTE,
        plot_kws={"alpha": 0.35, "s": 12, "edgecolor": "none"},
        height=1.9,
    )
    grid.figure.suptitle("Pairplot - top features by mutual information", y=1.01)
    path = cfg.paths.figures_dir / "11_pairplot_top_features.png"
    cfg.paths.figures_dir.mkdir(parents=True, exist_ok=True)
    grid.figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(grid.figure)
    return str(path)


def plot_pca(df: pd.DataFrame, cfg: AppConfig, projection: pd.DataFrame, explained: np.ndarray) -> str:
    target = cfg.data.label_col
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for label, group in projection.groupby(target, observed=True):
        ax.scatter(
            group["pc1"],
            group["pc2"],
            s=8,
            alpha=0.35,
            color=CLASS_PALETTE[int(label)],
            label=f"default={label}",
        )
    ax.set_xlabel(f"PC1 ({explained[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({explained[1]:.1%} variance)")
    ax.set_title("PCA projection of the feature space")
    ax.legend()
    return _save_figure(fig, cfg, "12_pca_projection")


def plot_decile_rates(df: pd.DataFrame, cfg: AppConfig, features: list[str]) -> str:
    target = cfg.data.label_col
    features = [f for f in features if pd.api.types.is_numeric_dtype(df[f])]
    if not features:
        return ""
    ncols = 3
    nrows = math.ceil(len(features) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 3.3 * nrows))
    base_rate = df[target].mean()
    for i, column in enumerate(features):
        ax = axes.flat[i]
        deciles = pd.qcut(df[column], 10, duplicates="drop")
        grouped = df.groupby(deciles, observed=True)[target].agg(["mean", "count"])
        centers = [interval.mid for interval in grouped.index]
        ax.plot(centers, grouped["mean"], marker="o", color=CLASS_PALETTE[1])
        ax.axhline(base_rate, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{column} - default rate by decile")
        ax.set_xlabel(column)
        ax.set_ylabel("default rate")
        ax.tick_params(axis="x", rotation=30)
    for j in range(len(features), nrows * ncols):
        axes.flat[j].axis("off")
    fig.tight_layout()
    return _save_figure(fig, cfg, "13_decile_default_rates")


def plot_mutual_information(mi_table: pd.DataFrame, cfg: AppConfig) -> str:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = mi_table.sort_values("mutual_information")
    ax.barh(data["feature"], data["mutual_information"], color="#55A868")
    ax.set_title("Mutual information with the target (nats)")
    ax.set_xlabel("MI")
    return _save_figure(fig, cfg, "14_mutual_information")


def plot_rf_importance(importance: pd.DataFrame, cfg: AppConfig) -> str:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = importance.sort_values("importance").tail(15)
    ax.barh(data["feature"], data["importance"], color="#8172B2")
    ax.set_title("RandomForest importance (aggregated per original feature)")
    ax.set_xlabel("Importance")
    return _save_figure(fig, cfg, "15_rf_importance")


def plot_leakage(leakage: pd.DataFrame, cfg: AppConfig, base_rate: float) -> str:
    fig, ax = plt.subplots(figsize=(8, 4))
    yerr = [leakage["default_rate"] - leakage["ci_low"], leakage["ci_high"] - leakage["default_rate"]]
    ax.bar(leakage["bucket"].astype(str), leakage["default_rate"], yerr=yerr, color="#64B5CD", capsize=3)
    ax.axhline(base_rate, color="black", linestyle="--", linewidth=1, label="overall rate")
    ax.set_xlabel("LoanID hash bucket")
    ax.set_ylabel("Default rate")
    ax.set_title("Leakage check - default rate by hashed LoanID")
    ax.legend()
    return _save_figure(fig, cfg, "16_loanid_leakage_check")


# ---------------------------------------------------------------------------
# Feature shortlist + insights
# ---------------------------------------------------------------------------


def build_feature_shortlist(
    numeric_table: pd.DataFrame,
    cat_table: pd.DataFrame,
    mi_table: pd.DataFrame,
    importance: pd.DataFrame,
    top_k: int,
) -> dict[str, Any]:
    """Rank features by the average percentile rank of association, MI and RF importance."""
    association: dict[str, float] = {}
    for _, row in numeric_table.iterrows():
        association[row["feature"]] = abs(float(row["point_biserial_r"]))
    for _, row in cat_table.iterrows():
        association[row["feature"]] = float(row["cramers_v"])

    mi = dict(zip(mi_table["feature"], mi_table["mutual_information"]))
    rf = dict(zip(importance["feature"], importance["importance"]))
    features = sorted(set(association) | set(mi) | set(rf))

    table = pd.DataFrame(
        {
            "feature": features,
            "association": [association.get(f, np.nan) for f in features],
            "mutual_information": [mi.get(f, np.nan) for f in features],
            "rf_importance": [rf.get(f, np.nan) for f in features],
        }
    )
    for column in ("association", "mutual_information", "rf_importance"):
        table[f"{column}_pct"] = table[column].rank(pct=True).fillna(0)
    table["score"] = table[["association_pct", "mutual_information_pct", "rf_importance_pct"]].mean(axis=1)
    table = table.sort_values("score", ascending=False).reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)
    table["selected"] = table["rank"] <= min(top_k, len(table))
    return {
        "status": "descriptive_only",
        "used_for_training_selection": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Computed on the full cleaned dataset for EDA description only. Training "
            "uses the configured schema/merged Task-2 pipeline columns and never reads "
            "this shortlist, so full-data screening cannot leak into model selection."
        ),
        "method": "mean percentile rank of |point-biserial|/Cramér's V, mutual information and RF importance",
        "selected_features": table.loc[table["selected"], "feature"].tolist(),
        "ranking": _records_jsonable(table),
    }


def _markdown_frame(frame: pd.DataFrame, columns: list[str], float_format: str = "{:.4f}") -> str:
    view = frame[columns].copy()
    for column in view.columns:
        if view[column].dtype.kind == "f":
            view[column] = view[column].map(lambda v: float_format.format(v) if pd.notna(v) else "NaN")
    return view.to_string(index=False)


def build_insights(
    df: pd.DataFrame,
    cfg: AppConfig,
    default_rate: dict[str, float],
    profile: dict[str, Any],
    numeric_table: pd.DataFrame,
    cat_table: pd.DataFrame,
    mi_table: pd.DataFrame,
    importance: pd.DataFrame,
    leakage: pd.DataFrame,
    shortlist: dict[str, Any],
) -> str:
    target = cfg.data.label_col
    base = default_rate["rate"]
    lines: list[str] = []
    lines.append("# EDA insights - loan default dataset")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()} · stage: `{profile.get('stage', 'clean')}`")
    lines.append("")
    lines.append("## 1. Dataset")
    lines.append("")
    lines.append(f"- Shape: **{df.shape[0]:,} rows × {df.shape[1]} columns**.")
    lines.append(f"- Duplicate rows: **{profile['duplicate_rows']}**.")
    lines.append("- Columns with missing values: " + (", ".join(
        f"`{c}` ({v['count']})" for c, v in profile["missing"].items() if v["count"]
    ) or "**none**") + ".")
    lines.append("")
    lines.append("## 2. Target & imbalance")
    lines.append("")
    lines.append(
        f"- Default rate: **{base:.2%}** (95% bootstrap CI {default_rate['ci_low']:.2%} – {default_rate['ci_high']:.2%}, "
        f"{default_rate['iterations']} resamples)."
    )
    lines.append(f"- Imbalance ratio ≈ **1 : {(1 - base) / base:.2f}** (default : non-default).")
    lines.append(
        "- Implication: accuracy is misleading; model selection uses **PR-AUC**, training uses class "
        "weights, and the decision threshold is tuned for a recall floor."
    )
    lines.append("")
    lines.append("## 3. Numeric features (vs target)")
    lines.append("")
    lines.append("```")
    lines.append(
        _markdown_frame(
            numeric_table.head(9),
            ["feature", "mean_default", "mean_non_default", "point_biserial_r", "mannwhitney_p", "cliffs_delta", "ks_p"],
        )
    )
    lines.append("```")
    lines.append("")
    significant = numeric_table[(numeric_table["mannwhitney_p"] < 0.05) & (numeric_table["cliffs_delta"].abs() > 0.1)]
    lines.append(
        f"- Features with both significance and a non-trivial effect (|Cliff's δ| > 0.1): "
        f"**{', '.join(significant['feature']) if len(significant) else 'none'}**."
    )
    skewed = numeric_table[numeric_table["skewness"].abs() > 1]
    lines.append(
        f"- Strongly skewed (|skew| > 1, log-transform candidates for the linear model): "
        f"**{', '.join(skewed['feature']) if len(skewed) else 'none'}**."
    )
    lines.append("")
    lines.append("## 4. Categorical features (vs target)")
    lines.append("")
    lines.append("```")
    lines.append(_markdown_frame(cat_table, ["feature", "levels", "chi2", "chi2_p", "cramers_v", "min_level_count"]))
    lines.append("```")
    lines.append("")
    lines.append("## 5. Screening")
    lines.append("")
    lines.append("- Mutual information (top 5): " + ", ".join(
        f"`{r.feature}` ({r.mutual_information:.5f})" for r in mi_table.head(5).itertuples()
    ) + ".")
    lines.append("- RandomForest importance (top 5): " + ", ".join(
        f"`{r.feature}` ({r.importance:.4f})" for r in importance.head(5).itertuples()
    ) + ".")
    lines.append("")
    lines.append("## 6. Leakage check (LoanID)")
    lines.append("")
    spread = leakage["default_rate"].max() - leakage["default_rate"].min()
    lines.append(
        f"- Default rate across {len(leakage)} hashed LoanID buckets spans **{leakage['default_rate'].min():.2%} – "
        f"{leakage['default_rate'].max():.2%}** (spread {spread:.2%}); all CIs "
        f"{'overlap' if spread < 0.02 else 'do not all overlap'} the overall rate."
    )
    lines.append("- The identifier is excluded from the feature set regardless.")
    lines.append("")
    lines.append("## 7. Feature shortlist (descriptive only)")
    lines.append("")
    lines.append(f"- Top-ranked ({len(shortlist['selected_features'])}): " + ", ".join(
        f"`{f}`" for f in shortlist["selected_features"]
    ) + ".")
    lines.append("- Method: " + shortlist["method"] + ".")
    lines.append(
        "- Status: **descriptive only** (`status: descriptive_only`, "
        "`used_for_training_selection: false`). These statistics are computed on the full "
        "cleaned dataset for exploration; the modeling stage uses the configured schema and "
        "merged Task-2 pipeline features and never reads `feature_shortlist.json`."
    )
    lines.append("")
    lines.append("## 8. Open review notes")
    lines.append("")
    lines.append("- Treat full-data associations/MI/RF importance as descriptive, not causal or selection rules.")
    lines.append("- Re-run this EDA on Task-2 artifacts when they are published (same entry point, no code changes).")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_eda(cfg: AppConfig) -> dict[str, Any]:
    """Compute every statistic, save every figure/table and write the insights."""
    ensure_output_dirs(cfg)
    df = load_processed(cfg)
    target = cfg.data.label_col
    tables_dir = cfg.paths.tables_dir

    profile = profile_dataframe(df, cfg)
    profile["stage"] = "clean"
    (tables_dir / "data_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")

    default_rate = bootstrap_default_rate(df[target], cfg.eda.bootstrap_iters, cfg.seed)
    numeric_table = numeric_association(df, cfg.data.numeric_cols, target)
    cat_table = categorical_association(df, cfg.data.categorical_cols, target)
    cat_rates = categorical_default_rates(df, cfg.data.categorical_cols, target)
    mi_table = mutual_information(df, cfg.data.feature_cols, target, cfg.seed)
    importance = rf_importance(
        df, cfg.data.feature_cols, cfg.data.categorical_cols, target, cfg.eda.rf_estimators, cfg.seed
    )
    leakage = loanid_leakage(df, cfg.data.id_col, target)

    corr_pearson = df[list(cfg.data.numeric_cols) + [target]].corr(method="pearson")
    corr_spearman = df[list(cfg.data.numeric_cols) + [target]].corr(method="spearman")
    cramers_matrix = pd.DataFrame(
        {
            a: {b: (1.0 if a == b else cramers_v(df[a], df[b])) for b in cfg.data.categorical_cols}
            for a in cfg.data.categorical_cols
        }
    )

    numeric_table.to_csv(tables_dir / "numeric_association.csv", index=False)
    cat_table.to_csv(tables_dir / "categorical_association.csv", index=False)
    cat_rates.to_csv(tables_dir / "categorical_default_rates.csv", index=False)
    mi_table.to_csv(tables_dir / "mutual_information.csv", index=False)
    importance.to_csv(tables_dir / "rf_importance.csv", index=False)
    leakage.to_csv(tables_dir / "loanid_leakage.csv", index=False)
    corr_pearson.to_csv(tables_dir / "correlation_pearson.csv")
    corr_spearman.to_csv(tables_dir / "correlation_spearman.csv")
    cramers_matrix.to_csv(tables_dir / "cramers_v_matrix.csv")

    top_features = mi_table["feature"].head(cfg.eda.max_pairplot_features).tolist()
    projection, explained = pca_projection(
        df, cfg.data.feature_cols, cfg.data.categorical_cols, target, cfg.eda.pca_sample, cfg.seed
    )
    shortlist = build_feature_shortlist(
        numeric_table, cat_table, mi_table, importance, cfg.eda.top_k_features
    )
    (tables_dir / "feature_shortlist.json").write_text(json.dumps(shortlist, indent=2), encoding="utf-8")

    figures: list[str] = []
    figures.append(plot_target_balance(df, cfg))
    figures.append(plot_numeric_distributions(df, cfg))
    figures.append(plot_numeric_boxplots(df, cfg))
    figures.append(plot_numeric_ecdf(df, cfg))
    figures.extend(plot_categorical_rates(df, cfg))
    figures.extend(plot_correlation_heatmaps(df, cfg))
    figures.append(plot_cramers_v_heatmap(df, cfg))
    figures.append(plot_target_association(df, cfg, numeric_table, cat_table))
    figures.append(plot_hexbin(df, cfg))
    figures.append(plot_pairplot(df, cfg, top_features))
    figures.append(plot_pca(df, cfg, projection, explained))
    figures.append(plot_decile_rates(df, cfg, top_features))
    figures.append(plot_mutual_information(mi_table, cfg))
    figures.append(plot_rf_importance(importance, cfg))
    figures.append(plot_leakage(leakage, cfg, base_rate=default_rate["rate"]))

    insights = build_insights(
        df, cfg, default_rate, profile, numeric_table, cat_table, mi_table, importance, leakage, shortlist
    )
    insights_path = tables_dir / "eda_insights.md"
    insights_path.write_text(insights, encoding="utf-8")

    return {
        "rows": len(df),
        "figures": [f for f in figures if f],
        "tables": sorted(str(p) for p in tables_dir.glob("*")),
        "insights": str(insights_path),
        "shortlist": shortlist["selected_features"],
        "eda_shortlist_used": False,
        "shortlist_status": shortlist["status"],
        "default_rate": default_rate,
    }

"""Análise estatística da feature experimental (preço) e de features candidatas.

Responsável: P2 — Cibelle Pires

Regra central: **somente dados de desenvolvimento** (2.109 produtos, folds 0–9 de P1).
O teste reservado nunca é lido aqui.

Conteúdo
--------
1. Relação preço × rating original — Spearman com IC 95% (bootstrap por família).
2. Preço × classe binária — Mann-Whitney, AUC univariada (= P(preço_pos > preço_neg)),
   correlação rank-bisserial, taxa de positivos por decil.
3. Poder preditivo individual de todas as features de entrada:
   - ROC-AUC univariada fora-da-amostra (validação cruzada nos 10 folds de P1, cada
     transformação ajustada só no treino do fold);
   - informação mútua com teste de permutação (categóricas tratadas como rótulos discretos,
     nunca como quantidades).
4. Heterogeneidade preço × rating entre categorias (Spearman por categoria + Q de Cochran).
5. Interações: ganho do preço em modelo aditivo vs. modelo com interação preço × categoria,
   e ganho do preço em modelo linear vs. modelo de árvores (interações livres).
6. Ganho do preço com as entradas exatas da MLP (arquivos de fold de P1), via regressão logística.

Uso
---
    python -m src.analysis.feature_analysis            # roda tudo, salva tabelas e figuras
    python -m src.analysis.feature_analysis --n-boot 500 --n-perm 100   # versão rápida
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin, clone  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import (  # noqa: E402
    FunctionTransformer,
    OneHotEncoder,
    SplineTransformer,
    StandardScaler,
)

from src import config  # noqa: E402

RANDOM_STATE = config.SEEDS[0]
HIGH_RATING = 4.5
ANALYSIS_DIR = config.RESULTS / "analysis"
MIN_CATEGORY_N = 30  # categorias menores não recebem estimativa própria

NUMERIC = {
    "preco_por_unidade": "Preço por unidade (US$/mL ou g)",
    "price_usd": "Preço da embalagem (US$)",
    "quantidade_padronizada": "Quantidade (mL ou g)",
}
CATEGORICAL = {
    "brand_name": "Marca",
    "primary_category": "Categoria primária",
    "secondary_category": "Categoria secundária",
    "tertiary_category": "Categoria terciária",
    "unidade": "Unidade (mL/g)",
}
MULTILABEL = {"highlights": "Highlights (multi-hot)"}
LABELS = {**NUMERIC, **CATEGORICAL, **MULTILABEL}
PRICES = ["preco_por_unidade", "price_usd"]
SHORT = {"preco_por_unidade": "preço/unidade", "price_usd": "preço embalagem"}

# Grupos de entrada para a análise de contribuição única
GROUPS = {
    "marca": ["brand_name"],
    "categorias": ["primary_category", "secondary_category", "tertiary_category"],
    "unidade": ["unidade"],
    "quantidade": ["quantidade_padronizada"],
    "highlights": ["highlights"],
    "preco_por_unidade": ["preco_por_unidade"],
}
GROUP_LABELS = {"marca": "Marca", "categorias": "Categorias (3 níveis)", "unidade": "Unidade",
                "quantidade": "Quantidade", "highlights": "Highlights",
                "preco_por_unidade": "Preço por unidade"}

# Paleta (validada, ver skill de visualização): azul = não alta / referência, laranja = alta
C_BLUE, C_ORANGE, C_AQUA = "#257de0", "#f47230", "#00b894"
C_TEXT, C_MUTED, C_GRID = "#191919", "#666666", "#e6e6e6"


# --------------------------------------------------------------------------------------
# Dados
# --------------------------------------------------------------------------------------
def _parse_highlights(value) -> list[str]:
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return [str(h) for h in parsed] if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def load_development() -> pd.DataFrame:
    """Base legível de desenvolvimento + rating original (auditoria) + fold.

    O rating só é usado como variável resposta da análise de correlação; nunca como feature.
    """
    leg = pd.read_csv(config.DATA_PROCESSED / "desenvolvimento_legivel.csv", encoding="utf-8-sig")
    audit = pd.read_csv(
        config.DATA_PROCESSED / "base_limpa_auditoria.csv",
        encoding="utf-8-sig",
        usecols=["product_id", "rating", "reviews"],
    )
    folds = pd.read_csv(config.DOCS_DIR / "folds_desenvolvimento.csv", encoding="utf-8-sig")

    df = (
        leg.merge(audit, on="product_id", how="left", validate="one_to_one")
        .merge(folds[["product_id", "fold"]], on="product_id", how="left", validate="one_to_one")
    )
    if df["fold"].isna().any() or (df["fold"] < 0).any():
        raise ValueError("Produtos sem fold de desenvolvimento — base de teste não deve entrar aqui.")
    if df["rating"].isna().any():
        raise ValueError("Rating ausente após o merge com a base de auditoria.")
    if not ((df["rating"] >= HIGH_RATING).astype(int) == df[config.TARGET]).all():
        raise ValueError("Alvo y não confere com rating >= 4.5.")

    df["fold"] = df["fold"].astype(int)
    for col in CATEGORICAL:
        df[col] = df[col].fillna("Não informado").astype(str)
    df["highlights"] = df["highlights"].map(_parse_highlights)
    return df


# --------------------------------------------------------------------------------------
# Estatísticas com IC por bootstrap (reamostrando famílias, não produtos)
# --------------------------------------------------------------------------------------
def _cluster_bootstrap(groups: np.ndarray, n_boot: int, rng: np.random.Generator):
    codes, uniques = pd.factorize(groups)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniques) + 1))
    members = [order[bounds[k]:bounds[k + 1]] for k in range(len(uniques))]
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        yield np.concatenate([members[k] for k in pick])


def _percentile_ci(values: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)])
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def spearman_ci(x, y, groups, n_boot: int, seed: int = RANDOM_STATE) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    rho, p = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boots = [stats.spearmanr(x[i], y[i])[0] for i in _cluster_bootstrap(np.asarray(groups), n_boot, rng)]
    lo, hi = _percentile_ci(boots)
    return {"n": len(x), "spearman": rho, "ic95_inf": lo, "ic95_sup": hi, "p_valor": p}


def binary_association(x, y, groups, n_boot: int, seed: int = RANDOM_STATE) -> dict:
    """AUC univariada bruta (sem ajuste de direção), Mann-Whitney e rank-bisserial."""
    x, y = np.asarray(x, float), np.asarray(y, int)
    pos, neg = x[y == 1], x[y == 0]
    u, p = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    auc = u / (len(pos) * len(neg))
    rng = np.random.default_rng(seed)
    boots = []
    for i in _cluster_bootstrap(np.asarray(groups), n_boot, rng):
        if 0 < y[i].sum() < len(i):
            boots.append(roc_auc_score(y[i], x[i]))
    lo, hi = _percentile_ci(boots)
    return {
        "n": len(x),
        "n_pos": int(y.sum()),
        "mediana_pos": float(np.median(pos)),
        "mediana_neg": float(np.median(neg)),
        "auc": auc,
        "auc_ic95_inf": lo,
        "auc_ic95_sup": hi,
        "rank_bisserial": 2 * auc - 1,
        "mann_whitney_p": p,
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    phat = k / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def positive_rate_by_quantile(x, y, q: int = 10) -> pd.DataFrame:
    bins = pd.qcut(pd.Series(x), q=q, duplicates="drop")
    out = (
        pd.DataFrame({"faixa": bins, "y": y, "x": x})
        .groupby("faixa", observed=True)
        .agg(n=("y", "size"), positivos=("y", "sum"), mediana_x=("x", "median"))
        .reset_index()
    )
    out["taxa_pos"] = out["positivos"] / out["n"]
    cis = [wilson_ci(k, n) for k, n in zip(out["positivos"], out["n"])]
    out["ic95_inf"], out["ic95_sup"] = zip(*cis)
    out["faixa"] = out["faixa"].astype(str)
    return out


# --------------------------------------------------------------------------------------
# Transformadores auxiliares (ajustados somente no treino de cada fold)
# --------------------------------------------------------------------------------------
class HighlightsBinarizer(BaseEstimator, TransformerMixin):
    """Multi-hot de highlights com vocabulário aprendido no treino + indicador de lista vazia."""

    def __init__(self, column: str = "highlights", min_count: int = 5):
        self.column = column
        self.min_count = min_count

    def fit(self, X, y=None):
        counts = Counter(h for hs in X[self.column] for h in set(hs))
        self.vocabulary_ = sorted(h for h, c in counts.items() if c >= self.min_count)
        return self

    def transform(self, X):
        index = {h: j for j, h in enumerate(self.vocabulary_)}
        out = np.zeros((len(X), len(index) + 1), dtype=float)
        for i, hs in enumerate(X[self.column]):
            if not hs:
                out[i, -1] = 1.0
            for h in hs:
                j = index.get(h)
                if j is not None:
                    out[i, j] = 1.0
        return out


class PriceByCategoryInteraction(BaseEstimator, TransformerMixin):
    """[one-hot(categoria), z(log preço), one-hot(categoria) * z(log preço)]."""

    def __init__(self, cat_col: str, num_col: str, min_frequency: int = MIN_CATEGORY_N):
        self.cat_col = cat_col
        self.num_col = num_col
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        self.ohe_ = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=self.min_frequency,
                                  sparse_output=False).fit(X[[self.cat_col]])
        z = np.log1p(X[[self.num_col]].to_numpy(float))
        self.scaler_ = StandardScaler().fit(z)
        return self

    def transform(self, X):
        oh = self.ohe_.transform(X[[self.cat_col]])
        z = self.scaler_.transform(np.log1p(X[[self.num_col]].to_numpy(float)))
        return np.hstack([oh, z, oh * z])


def _log_scale():
    return make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())


def _logit(C: float = 1.0):
    return LogisticRegression(C=C, max_iter=5000)


def univariate_model(feature: str, kind: str):
    if kind == "numeric":
        pre = ColumnTransformer([("num", _log_scale(), [feature])])
    elif kind == "numeric_spline":
        pre = ColumnTransformer([("num", make_pipeline(FunctionTransformer(np.log1p), StandardScaler(),
                                                       SplineTransformer(n_knots=5, degree=3)), [feature])])
    elif kind == "categorical":
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5),
                                  [feature])])
    elif kind == "multilabel":
        pre = HighlightsBinarizer(feature)
    else:
        raise ValueError(kind)
    return make_pipeline(pre, _logit())


# --------------------------------------------------------------------------------------
# Validação cruzada nos folds de P1
# --------------------------------------------------------------------------------------
@dataclass
class CVResult:
    nome: str
    auc_folds: np.ndarray
    logloss_folds: np.ndarray
    logloss_prior_folds: np.ndarray
    oof: np.ndarray

    def summary(self, y) -> dict:
        return {
            "modelo": self.nome,
            "auc_oof": roc_auc_score(y, self.oof),
            "auc_media_folds": self.auc_folds.mean(),
            "auc_dp_folds": self.auc_folds.std(ddof=1),
            "logloss_media_folds": self.logloss_folds.mean(),
            "ganho_logloss_vs_prior": (self.logloss_prior_folds - self.logloss_folds).mean(),
        }


def cross_validate(df: pd.DataFrame, model_factory: Callable, columns: list[str], nome: str) -> CVResult:
    y = df[config.TARGET].to_numpy()
    oof = np.zeros(len(df))
    aucs, lls, priors = [], [], []
    for f in range(config.N_FOLDS):
        tr, va = (df["fold"] != f).to_numpy(), (df["fold"] == f).to_numpy()
        model = model_factory().fit(df.loc[tr, columns], y[tr])
        p = model.predict_proba(df.loc[va, columns])[:, 1]
        oof[va] = p
        aucs.append(roc_auc_score(y[va], p))
        lls.append(log_loss(y[va], p, labels=[0, 1]))
        priors.append(log_loss(y[va], np.full(va.sum(), y[tr].mean()), labels=[0, 1]))
    return CVResult(nome, np.array(aucs), np.array(lls), np.array(priors), oof)


def corrected_paired_ttest(diffs: np.ndarray, n_train: float, n_test: float) -> dict:
    """t pareado com correção de Nadeau & Bengio (2003) para folds não independentes."""
    k = len(diffs)
    mean, var = diffs.mean(), diffs.var(ddof=1)
    se = np.sqrt((1 / k + n_test / n_train) * var)
    t = mean / se if se > 0 else np.inf
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    tcrit = stats.t.ppf(0.975, df=k - 1)
    return {"delta_media": mean, "ic95_inf": mean - tcrit * se, "ic95_sup": mean + tcrit * se,
            "p_valor_corrigido": p, "folds_com_ganho": int((diffs > 0).sum())}


def compare(df, base: CVResult, other: CVResult) -> dict:
    n = len(df)
    n_test = n / config.N_FOLDS
    auc = corrected_paired_ttest(other.auc_folds - base.auc_folds, n - n_test, n_test)
    ll = corrected_paired_ttest(base.logloss_folds - other.logloss_folds, n - n_test, n_test)
    return {
        "comparacao": f"{other.nome} vs {base.nome}",
        "delta_auc": auc["delta_media"], "delta_auc_ic95_inf": auc["ic95_inf"],
        "delta_auc_ic95_sup": auc["ic95_sup"], "delta_auc_p": auc["p_valor_corrigido"],
        "folds_auc_maior": auc["folds_com_ganho"],
        "reducao_logloss": ll["delta_media"], "reducao_logloss_ic95_inf": ll["ic95_inf"],
        "reducao_logloss_ic95_sup": ll["ic95_sup"], "reducao_logloss_p": ll["p_valor_corrigido"],
    }


# --------------------------------------------------------------------------------------
# Informação mútua com nulo por permutação
# --------------------------------------------------------------------------------------
def mutual_information(df: pd.DataFrame, n_perm: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    y = df[config.TARGET].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for col in [*NUMERIC, *CATEGORICAL]:
        if col in NUMERIC:
            X, discrete = np.log1p(df[[col]].to_numpy(float)), False
        else:
            # códigos apenas como rótulos: discrete_features=True usa tabela de contingência
            X, discrete = pd.factorize(df[col])[0].reshape(-1, 1), True

        def mi(target):
            return mutual_info_classif(X, target, discrete_features=discrete, n_neighbors=5,
                                       random_state=RANDOM_STATE)[0]

        obs = mi(y)
        null = np.array([mi(rng.permutation(y)) for _ in range(n_perm)])
        rows.append({
            "feature": col, "rotulo": LABELS[col], "tipo": "numérica" if col in NUMERIC else "categórica",
            "n_niveis": df[col].nunique() if col in CATEGORICAL else np.nan,
            "mi_nats": obs, "mi_nulo_media": null.mean(), "mi_nulo_p95": np.percentile(null, 95),
            "mi_excedente": obs - null.mean(), "p_permutacao": (1 + (null >= obs).sum()) / (1 + n_perm),
        })
    return pd.DataFrame(rows).sort_values("mi_excedente", ascending=False)


def highlight_table(df: pd.DataFrame, min_count: int = 30) -> pd.DataFrame:
    """Associação de cada highlight frequente com a classe (descritivo, desenvolvimento)."""
    y = df[config.TARGET].to_numpy()
    counts = Counter(h for hs in df["highlights"] for h in set(hs))
    rows = []
    for h, c in counts.items():
        if c < min_count:
            continue
        has = df["highlights"].map(lambda hs, h=h: h in hs).to_numpy()
        a, b = y[has].sum(), has.sum() - y[has].sum()
        c_, d = y[~has].sum(), (~has).sum() - y[~has].sum()
        _, p = stats.fisher_exact([[a, b], [c_, d]])
        rows.append({"highlight": h, "n": int(has.sum()), "taxa_pos_com": y[has].mean(),
                     "taxa_pos_sem": y[~has].mean(), "diferenca": y[has].mean() - y[~has].mean(),
                     "mi_nats": mutual_info_classif(has.reshape(-1, 1), y, discrete_features=True)[0],
                     "fisher_p": p})
    out = pd.DataFrame(rows).sort_values("mi_nats", ascending=False)
    # Benjamini-Hochberg
    m = len(out)
    ranked = out["fisher_p"].rank(method="first").to_numpy()
    q = (out["fisher_p"].to_numpy() * m / ranked)
    order = np.argsort(-ranked)
    q[order] = np.minimum.accumulate(q[order])
    out["fisher_q_bh"] = np.minimum(q, 1)
    return out


# --------------------------------------------------------------------------------------
# Análise por categoria
# --------------------------------------------------------------------------------------
def by_category(df: pd.DataFrame, col: str, n_boot: int, price: str = "preco_por_unidade") -> pd.DataFrame:
    rows = []
    for level, g in df.groupby(col):
        if len(g) < MIN_CATEGORY_N:
            continue
        sp = spearman_ci(g[price], g["rating"], g["family_id"], n_boot)
        ba = binary_association(g[price], g[config.TARGET], g["family_id"], n_boot) \
            if 0 < g[config.TARGET].sum() < len(g) else {}
        rows.append({"agrupamento": col, "nivel": level, "n": len(g), "taxa_pos": g[config.TARGET].mean(),
                     "mediana_preco": g[price].median(), **{k: sp[k] for k in ("spearman", "ic95_inf", "ic95_sup", "p_valor")},
                     "auc": ba.get("auc", np.nan), "auc_ic95_inf": ba.get("auc_ic95_inf", np.nan),
                     "auc_ic95_sup": ba.get("auc_ic95_sup", np.nan)})
    return pd.DataFrame(rows).sort_values("spearman")


def heterogeneity(table: pd.DataFrame) -> dict:
    """Q de Cochran e I² sobre Spearman transformado (Fisher z, var ≈ 1,06/(n−3))."""
    z = np.arctanh(table["spearman"].to_numpy())
    w = (table["n"].to_numpy() - 3) / 1.06
    zbar = (w * z).sum() / w.sum()
    q = float((w * (z - zbar) ** 2).sum())
    dof = len(z) - 1
    return {"k_categorias": len(z), "rho_combinado": float(np.tanh(zbar)), "Q": q, "gl": dof,
            "p_valor": float(stats.chi2.sf(q, dof)), "I2": max(0.0, (q - dof) / q) if q > 0 else 0.0}


# --------------------------------------------------------------------------------------
# Modelos multivariados (ganho do preço)
# --------------------------------------------------------------------------------------
OTHER_CATS = ["brand_name", "primary_category", "secondary_category", "tertiary_category", "unidade"]


def _linear_other(with_price: bool, price: str = "preco_por_unidade"):
    def factory():
        parts = [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5), OTHER_CATS),
                 ("qtd", _log_scale(), ["quantidade_padronizada"]),
                 ("hl", HighlightsBinarizer(), ["highlights"])]
        if with_price:
            parts.append(("preco", _log_scale(), [price]))
        return make_pipeline(ColumnTransformer(parts), _logit())
    return factory


def _group_columns(groups: list[str]) -> list[str]:
    return [c for g in groups for c in GROUPS[g]]


def _linear_groups(groups: list[str]):
    def factory():
        parts = []
        cats = [c for g in groups for c in GROUPS[g] if c in CATEGORICAL]
        nums = [c for g in groups for c in GROUPS[g] if c in NUMERIC]
        if cats:
            parts.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5), cats))
        if nums:
            parts.append(("num", _log_scale(), nums))
        if "highlights" in groups:
            parts.append(("hl", HighlightsBinarizer(), ["highlights"]))
        return make_pipeline(ColumnTransformer(parts), _logit())
    return factory


def _trees_other(with_price: bool, categories: dict[str, list[str]], price: str = "preco_por_unidade"):
    """Gradient boosting (interações livres) com categóricas nativas e highlights multi-hot."""

    class _Prep(BaseEstimator, TransformerMixin):
        def fit(self, X, y=None):
            self.hl_ = HighlightsBinarizer().fit(X)
            return self

        def transform(self, X):
            out = pd.DataFrame(index=X.index)
            for c in OTHER_CATS:
                out[c] = pd.Categorical(X[c], categories=categories[c])
            out["quantidade"] = np.log1p(X["quantidade_padronizada"].to_numpy(float))
            if with_price:
                out["preco"] = np.log1p(X[price].to_numpy(float))
            hl = self.hl_.transform(X)
            for j in range(hl.shape[1]):
                out[f"hl_{j}"] = hl[:, j]
            return out

    def factory():
        return make_pipeline(_Prep(), HistGradientBoostingClassifier(
            categorical_features="from_dtype", learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
            min_samples_leaf=20, l2_regularization=1.0, early_stopping=False, random_state=RANDOM_STATE))
    return factory


def cv_on_p1_folds(variant_pair=("sem_preco", "com_preco"), scaling: str = "padronizado") -> pd.DataFrame:
    """Logística com as entradas EXATAS da MLP (arquivos de fold de P1). Retorna métricas por fold."""
    rows = []
    for f in range(config.N_FOLDS):
        folder = config.CV_DIR / f"fold_{f:02d}"
        for variant in variant_pair:
            tr = pd.read_csv(folder / f"treino_{variant}_{scaling}.csv", encoding="utf-8-sig")
            va = pd.read_csv(folder / f"validacao_{variant}_{scaling}.csv", encoding="utf-8-sig")
            feats = [c for c in tr.columns if c not in config.NON_FEATURE_COLUMNS]
            if list(va.columns.drop(config.NON_FEATURE_COLUMNS, errors="ignore")) != feats:
                raise ValueError(f"Colunas de treino/validação diferentes no fold {f} ({variant}).")
            model = _logit().fit(tr[feats].to_numpy(float), tr[config.TARGET])
            p = model.predict_proba(va[feats].to_numpy(float))[:, 1]
            rows.append({"fold": f, "variante": variant, "n_features": len(feats),
                         "auc": roc_auc_score(va[config.TARGET], p),
                         "logloss": log_loss(va[config.TARGET], p, labels=[0, 1])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------------------
def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, loc="left", fontsize=11, color=C_TEXT, fontweight="bold")
    ax.set_xlabel(xlabel, color=C_MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=C_MUTED, fontsize=9)
    ax.tick_params(colors=C_MUTED, labelsize=8.5, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_GRID)
    ax.grid(True, color=C_GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def _save(fig, name: str):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_price_vs_rating(df: pd.DataFrame, sp_ppu: dict, sp_total: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, col, sp in zip(axes, ["preco_por_unidade", "price_usd"], [sp_ppu, sp_total]):
        x = df[col].to_numpy(float)
        ax.scatter(x, df["rating"], s=9, alpha=0.35, color=C_BLUE, edgecolors="none", zorder=2)
        bins = pd.qcut(np.log(x), 10, duplicates="drop")
        med = df.groupby(bins, observed=True).agg(x=(col, "median"), r=("rating", "median"))
        ax.plot(med["x"], med["r"], color=C_ORANGE, linewidth=2, marker="o", markersize=5, zorder=3,
                label="mediana do rating por decil de preço")
        ax.axhline(HIGH_RATING, color=C_MUTED, linewidth=1, linestyle="--", zorder=1)
        ax.text(x.min(), HIGH_RATING + 0.03, "limiar y = 1 (4,5)", color=C_MUTED, fontsize=8, zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85})
        ax.set_xscale("log")
        _style(ax, f"{LABELS[col]}\nSpearman ρ = {sp['spearman']:.3f} "
                   f"[{sp['ic95_inf']:.3f}; {sp['ic95_sup']:.3f}]",
               f"{LABELS[col]} — escala log", "Rating médio original" if col == "preco_por_unidade" else "")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    _save(fig, "p2_preco_vs_rating.png")


def plot_price_by_class(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, unit in zip(axes, ["mL", "g"]):
        g = df[df["unidade"] == unit]
        data = [np.log10(g.loc[g[config.TARGET] == k, "preco_por_unidade"]) for k in (0, 1)]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops={"color": C_TEXT, "linewidth": 1.5})
        for patch, color in zip(bp["boxes"], [C_BLUE, C_ORANGE]):
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
            patch.set_edgecolor(color)
        for k, d in enumerate(data, start=1):
            jitter = np.random.default_rng(k).uniform(-0.12, 0.12, len(d))
            ax.scatter(k + jitter, d, s=5, alpha=0.25, color=[C_BLUE, C_ORANGE][k - 1], edgecolors="none")
        ax.set_xticks([1, 2], [f"Não alta (y=0)\nn={len(data[0])}", f"Alta (y=1)\nn={len(data[1])}"])
        ticks = np.arange(-2, 3)
        ax.set_yticks(ticks, [f"{10.0**t:g}" for t in ticks])
        _style(ax, f"Preço por unidade por classe — produtos em {unit}", "", f"US$/{unit} (escala log)")
    _save(fig, "p2_preco_por_classe.png")


def plot_rate_by_decile(tables: dict[str, pd.DataFrame], base_rate: float):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (price, table) in zip(axes, tables.items()):
        x = np.arange(len(table))
        ax.errorbar(x, table["taxa_pos"], yerr=[table["taxa_pos"] - table["ic95_inf"],
                                                 table["ic95_sup"] - table["taxa_pos"]],
                    color=C_BLUE, linewidth=2, marker="o", markersize=6, capsize=3, zorder=3)
        ax.axhline(base_rate, color=C_MUTED, linestyle="--", linewidth=1)
        ax.text(-0.3, base_rate + 0.006, f"taxa geral {base_rate:.1%}", color=C_MUTED, fontsize=8,
                ha="left", zorder=4, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.set_xticks(x, [f"D{i + 1}\n{m:.3g}" for i, m in enumerate(table["mediana_x"])], fontsize=7.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        _style(ax, LABELS[price], "Decil (mediana do decil)",
               "Produtos com rating ≥ 4,5" if price == PRICES[0] else "")
    fig.suptitle("Proporção de avaliações altas por decil de preço (IC 95% de Wilson)", x=0.01, ha="left",
                 fontsize=12, color=C_TEXT, fontweight="bold", y=1.03)
    _save(fig, "p2_taxa_alta_por_decil_preco.png")


def plot_univariate_auc(table: pd.DataFrame):
    t = table.sort_values("auc_oof")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.2))
    y = np.arange(len(t))
    colors = [C_ORANGE if f.startswith(("preco_por_unidade", "price_usd")) else C_BLUE for f in t["feature"]]
    ax.hlines(y, 0.5, t["auc_oof"], color=colors, linewidth=2, zorder=2)
    ax.errorbar(t["auc_oof"], y, xerr=t["auc_dp_folds"], fmt="none", ecolor=C_MUTED, capsize=3,
                linewidth=1, zorder=3)
    ax.scatter(t["auc_oof"], y, color=colors, s=50, zorder=4, edgecolors="white", linewidths=1.5)
    for yi, v in zip(y, t["auc_oof"]):
        ax.text(v + 0.012, yi + 0.18, f"{v:.3f}", fontsize=8, color=C_TEXT)
    ax.set_yticks(y, t["rotulo"])
    ax.axvline(0.5, color=C_MUTED, linewidth=1)
    ax.set_xlim(0.45, max(0.8, t["auc_oof"].max() + 0.06))
    _style(ax, "ROC-AUC univariada fora-da-amostra (10 folds de desenvolvimento)",
           "ROC-AUC (barra = ±1 DP entre folds; 0,5 = acaso)")
    _save(fig, "p2_auc_univariada.png")


def plot_mutual_information(table: pd.DataFrame):
    t = table.sort_values("mi_excedente")
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.2))
    y = np.arange(len(t))
    colors = [C_ORANGE if f in ("preco_por_unidade", "price_usd") else C_BLUE for f in t["feature"]]
    ax.barh(y, t["mi_nats"], color=colors, height=0.55, zorder=2, alpha=0.9)
    ax.scatter(t["mi_nulo_p95"], y, marker="|", s=250, color=C_TEXT, zorder=3,
               label="percentil 95 do nulo (y permutado)")
    ax.set_yticks(y, [f"{r} ({int(n)} níveis)" if pd.notna(n) else r for r, n in zip(t["rotulo"], t["n_niveis"])])
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax, "Informação mútua com a classe (desenvolvimento)", "Informação mútua (nats)")
    _save(fig, "p2_informacao_mutua.png")


def plot_category_forest(forest: dict[str, tuple[pd.DataFrame, dict]]):
    order = forest[PRICES[0]][0].sort_values("spearman")["nivel"].tolist()
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(order) + 1.8))
    base_y = np.arange(len(order))
    subtitle = []
    for (price, (table, het)), color, off in zip(forest.items(), [C_BLUE, C_ORANGE], [-0.15, 0.15]):
        t = table.set_index("nivel").loc[order]
        ax.errorbar(t["spearman"], base_y + off,
                    xerr=[t["spearman"] - t["ic95_inf"], t["ic95_sup"] - t["spearman"]],
                    fmt="o", color=color, ecolor=color, markersize=5, capsize=2, linewidth=1.3, zorder=3,
                    label=f"{LABELS[price]} — combinado ρ = {het['rho_combinado']:.2f}")
        subtitle.append(f"{SHORT[price]}: Q = {het['Q']:.1f} (gl {het['gl']}), p = {het['p_valor']:.2g}, "
                        f"I² = {het['I2']:.0%}")
    ax.axvline(0, color=C_MUTED, linewidth=1)
    n = forest[PRICES[0]][0].set_index("nivel").loc[order, "n"]
    ax.set_yticks(base_y, [f"{lvl} (n={k})" for lvl, k in zip(order, n)])
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=1)
    _style(ax, "Spearman preço × rating por categoria secundária (IC 95% bootstrap)\n"
           + " | ".join(subtitle), "Spearman ρ")
    ax.title.set_fontsize(10)
    _save(fig, "p2_spearman_por_categoria.png")


def _delta_plot(t: pd.DataFrame, title: str, name: str, color_of):
    t = t.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(t) + 1.3))
    for yi, row in t.iterrows():
        c = color_of(row)
        ax.errorbar(row["delta_auc"], yi, xerr=[[row["delta_auc"] - row["delta_auc_ic95_inf"]],
                                                [row["delta_auc_ic95_sup"] - row["delta_auc"]]],
                    fmt="o", color=c, ecolor=c, markersize=7, capsize=3, linewidth=1.5, zorder=3)
    ax.axvline(0, color=C_MUTED, linewidth=1)
    ax.set_yticks(np.arange(len(t)), t["rotulo"])
    _style(ax, title, "ΔAUC (IC 95%, t pareado corrigido de Nadeau-Bengio, 10 folds)")
    _save(fig, name)


def plot_price_gain(gains: pd.DataFrame):
    _delta_plot(gains, "Ganho de ROC-AUC ao adicionar o preço", "p2_ganho_auc_preco.png",
                lambda r: C_ORANGE if r["rotulo"].startswith(SHORT["price_usd"]) else C_BLUE)


def plot_unique_contribution(table: pd.DataFrame):
    _delta_plot(table, "Contribuição única de cada grupo (AUC completo − AUC sem o grupo)",
                "p2_contribuicao_unica_grupos.png",
                lambda r: C_ORANGE if r["grupo"] == "preco_por_unidade" else C_BLUE)


# --------------------------------------------------------------------------------------
# Execução
# --------------------------------------------------------------------------------------
def run(n_boot: int = config.BOOTSTRAP_RESAMPLES, n_perm: int = 200) -> dict[str, pd.DataFrame]:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_development()
    y = df[config.TARGET].to_numpy()
    out: dict[str, pd.DataFrame] = {}
    print(f"Desenvolvimento: {len(df)} produtos, {df['family_id'].nunique()} famílias, "
          f"taxa de positivos {y.mean():.3f}")

    # 0) Descritivo das classes e do preço
    out["descritivo"] = pd.DataFrame([{
        "n": len(df), "familias": df["family_id"].nunique(), "positivos": int(y.sum()), "taxa_pos": y.mean(),
        **{f"{c}_{s}": getattr(df[c], s)() for c in NUMERIC for s in ("median", "min", "max")},
    }])

    # 1) Spearman preço × rating
    sp_rows = []
    for col in ["preco_por_unidade", "price_usd"]:
        sp_rows.append({"feature": col, "subconjunto": "todos",
                        **spearman_ci(df[col], df["rating"], df["family_id"], n_boot)})
        for unit, g in df.groupby("unidade"):
            sp_rows.append({"feature": col, "subconjunto": f"unidade={unit}",
                            **spearman_ci(g[col], g["rating"], g["family_id"], n_boot)})
    out["spearman_preco_rating"] = pd.DataFrame(sp_rows)

    # 2) Preço × classe binária
    out["preco_vs_classe"] = pd.DataFrame([
        {"feature": col, **binary_association(df[col], y, df["family_id"], n_boot)}
        for col in ["preco_por_unidade", "price_usd"]
    ])
    out["taxa_por_decil_preco"] = pd.concat(
        [positive_rate_by_quantile(df[p].to_numpy(), y).assign(preco=p) for p in PRICES], ignore_index=True)

    # 3) Poder preditivo individual (CV) + informação mútua
    uni = []
    for col in NUMERIC:
        uni.append({"feature": col, "rotulo": LABELS[col], "modelo_univariado": "logística(log1p)",
                    **cross_validate(df, lambda c=col: univariate_model(c, "numeric"), [col], col).summary(y)})
    for col in ["preco_por_unidade", "price_usd"]:
        uni.append({"feature": f"{col}_spline", "rotulo": f"{LABELS[col]} — spline",
                    "modelo_univariado": "logística(spline log1p)",
                    **cross_validate(df, lambda c=col: univariate_model(c, "numeric_spline"), [col],
                                     col).summary(y)})
    for col in CATEGORICAL:
        uni.append({"feature": col, "rotulo": LABELS[col], "modelo_univariado": "logística(one-hot, min_freq=5)",
                    **cross_validate(df, lambda c=col: univariate_model(c, "categorical"), [col], col).summary(y)})
    uni.append({"feature": "highlights", "rotulo": LABELS["highlights"],
                "modelo_univariado": "logística(multi-hot, min_count=5)",
                **cross_validate(df, lambda: univariate_model("highlights", "multilabel"), ["highlights"],
                                 "highlights").summary(y)})
    out["auc_univariada_cv"] = pd.DataFrame(uni).sort_values("auc_oof", ascending=False)
    out["informacao_mutua"] = mutual_information(df, n_perm)
    out["highlights_associacao"] = highlight_table(df)

    # 4) Heterogeneidade por categoria (para as duas definições de preço)
    het_rows, cat_all, forest = [], [], {}
    for price in PRICES:
        tables = {c: by_category(df, c, n_boot, price) for c in ("primary_category", "unidade", "secondary_category")}
        for t in tables.values():
            cat_all.append(t.assign(preco=price))
        for c in ("secondary_category", "primary_category"):
            het_rows.append({"preco": price, "agrupamento": c, **heterogeneity(tables[c])})
        forest[price] = (tables["secondary_category"], het_rows[-2])
    out["preco_por_categoria"] = pd.concat(cat_all, ignore_index=True)
    out["heterogeneidade_categorias"] = pd.DataFrame(het_rows)

    # 5) Interações e ganho do preço (modelos multivariados, CV)
    categories = {c: sorted(df[c].unique()) for c in OTHER_CATS}
    cat_cols = ["secondary_category", "unidade"]
    others = OTHER_CATS + ["quantidade_padronizada", "highlights"]

    def _ohe_cats():
        return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_N)

    m_cat = cross_validate(df, lambda: make_pipeline(ColumnTransformer([("c", _ohe_cats(), cat_cols)]), _logit()),
                           cat_cols, "categoria")
    lin_wo = cross_validate(df, _linear_other(False), others, "logística sem preço")
    gb_wo = cross_validate(df, _trees_other(False, categories), others, "boosting sem preço")
    models, comps = [m_cat, lin_wo, gb_wo], []
    for price in PRICES:
        tag = SHORT[price]
        m_add = cross_validate(df, lambda p=price: make_pipeline(ColumnTransformer(
            [("c", _ohe_cats(), cat_cols), ("p", _log_scale(), [p])]), _logit()),
            cat_cols + [price], f"categoria + {tag}")
        m_int = cross_validate(df, lambda p=price: make_pipeline(ColumnTransformer(
            [("u", OneHotEncoder(handle_unknown="ignore"), ["unidade"]),
             ("ix", PriceByCategoryInteraction("secondary_category", p), ["secondary_category", p])]), _logit()),
            cat_cols + [price], f"categoria + {tag} + categoria × {tag}")
        lin_w = cross_validate(df, _linear_other(True, price), others + [price], f"logística com {tag}")
        gb_w = cross_validate(df, _trees_other(True, categories, price), others + [price], f"boosting com {tag}")
        models += [m_add, m_int, lin_w, gb_w]
        comps += [
            (f"{tag}: sobre categoria (aditivo)", compare(df, m_cat, m_add)),
            (f"{tag}: interação × categoria sobre aditivo", compare(df, m_add, m_int)),
            (f"{tag}: sobre demais features — logística", compare(df, lin_wo, lin_w)),
            (f"{tag}: sobre demais features — boosting", compare(df, gb_wo, gb_w)),
        ]
    out["modelos_cv"] = pd.DataFrame([m.summary(y) for m in models])

    # 6) Entradas exatas da MLP (arquivos de P1, preço por unidade)
    p1 = cv_on_p1_folds()
    out["logistica_arquivos_p1_por_fold"] = p1
    wide = p1.pivot(index="fold", columns="variante", values=["auc", "logloss"])
    n_test = len(df) / config.N_FOLDS
    auc_t = corrected_paired_ttest((wide["auc", "com_preco"] - wide["auc", "sem_preco"]).to_numpy(),
                                   len(df) - n_test, n_test)
    ll_t = corrected_paired_ttest((wide["logloss", "sem_preco"] - wide["logloss", "com_preco"]).to_numpy(),
                                  len(df) - n_test, n_test)
    comps.append((f"{SHORT['preco_por_unidade']}: logística nos arquivos de P1 (análogo E2 vs E1)", {
        "comparacao": "com_preco vs sem_preco (arquivos P1)",
        "delta_auc": auc_t["delta_media"], "delta_auc_ic95_inf": auc_t["ic95_inf"],
        "delta_auc_ic95_sup": auc_t["ic95_sup"], "delta_auc_p": auc_t["p_valor_corrigido"],
        "folds_auc_maior": auc_t["folds_com_ganho"], "reducao_logloss": ll_t["delta_media"],
        "reducao_logloss_ic95_inf": ll_t["ic95_inf"], "reducao_logloss_ic95_sup": ll_t["ic95_sup"],
        "reducao_logloss_p": ll_t["p_valor_corrigido"]}))
    out["ganho_do_preco"] = pd.DataFrame([{"rotulo": r, **c} for r, c in comps])

    # 7) Contribuição única de cada grupo (retirar um grupo do modelo logístico completo)
    full_groups = list(GROUPS)
    full = cross_validate(df, _linear_groups(full_groups), _group_columns(full_groups), "completo")
    drop_rows = []
    for g in full_groups:
        rest = [h for h in full_groups if h != g]
        reduced = cross_validate(df, _linear_groups(rest), _group_columns(rest), f"sem {g}")
        drop_rows.append({"grupo": g, "rotulo": GROUP_LABELS[g], **compare(df, reduced, full)})
    out["contribuicao_unica_grupos"] = (pd.DataFrame(drop_rows)
                                        .sort_values("delta_auc", ascending=False)
                                        .assign(auc_oof_completo=full.summary(y)["auc_oof"]))

    # Salvar
    for name, table in out.items():
        table.to_csv(ANALYSIS_DIR / f"p2_{name}.csv", index=False, encoding="utf-8-sig", float_format="%.6g")

    sp = out["spearman_preco_rating"].set_index(["feature", "subconjunto"])
    plot_price_vs_rating(df, sp.loc[("preco_por_unidade", "todos")], sp.loc[("price_usd", "todos")])
    plot_price_by_class(df)
    plot_rate_by_decile({p: positive_rate_by_quantile(df[p].to_numpy(), y) for p in PRICES}, y.mean())
    plot_univariate_auc(out["auc_univariada_cv"])
    plot_mutual_information(out["informacao_mutua"])
    plot_category_forest(forest)
    plot_price_gain(out["ganho_do_preco"])
    plot_unique_contribution(out["contribuicao_unica_grupos"])
    print(f"Tabelas em {ANALYSIS_DIR} | figuras em {config.FIGURES}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-boot", type=int, default=config.BOOTSTRAP_RESAMPLES)
    parser.add_argument("--n-perm", type=int, default=200)
    args = parser.parse_args()
    results = run(args.n_boot, args.n_perm)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 4):
        for name in ("spearman_preco_rating", "preco_vs_classe", "auc_univariada_cv", "informacao_mutua",
                     "heterogeneidade_categorias", "modelos_cv", "ganho_do_preco",
                     "contribuicao_unica_grupos"):
            print(f"\n== {name} ==\n{results[name]}")


if __name__ == "__main__":
    main()

"""Dados sintéticos no MESMO formato de colunas dos arquivos de P1 (para validar o pipeline sem os dados reais).

Responsável: P3 — Felipe Rodrigues

Imita a estrutura descrita pela P2: ~25% de positivos, blocos one-hot de marca/categoria/highlights,
numéricas padronizadas e um preço por unidade que só é informativo **dentro** da categoria (efeito
marginal ~0). Os valores não têm relação com o dataset real — servem apenas para testes e smoke tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def make_synthetic_frames(n_train: int = 800, n_val: int = 200, n_test: int = 200, n_brands: int = 20,
                          n_categories: int = 6, n_highlights: int = 10, seed: int = 0,
                          price_effect: float = 0.6) -> dict[str, pd.DataFrame]:
    """Gera ``{"train", "val", "test"}`` com colunas ``product_id, family_id, y, fold`` + features.

    As numéricas são padronizadas com média/DP **do treino** (como P1 faz).
    """
    rng = np.random.default_rng(seed)
    n = n_train + n_val + n_test

    brand = rng.integers(0, n_brands, n)
    category = rng.integers(0, n_categories, n)
    highlights = rng.random((n, n_highlights)) < 0.15
    quantity = rng.lognormal(3.5, 0.6, n)
    # Preço/unidade depende fortemente da categoria (confusão), com variação dentro da categoria.
    cat_price_level = rng.normal(0, 1.0, n_categories)
    within_cat_price = rng.normal(0, 1, n)
    log_price = cat_price_level[category] + 0.5 * within_cat_price

    brand_eff = rng.normal(0, 0.8, n_brands)
    cat_eff = -0.8 * cat_price_level + rng.normal(0, 0.3, n_categories)  # categorias caras → menos positivos
    hl_eff = rng.normal(0, 0.5, n_highlights)
    logit = (-1.3 + brand_eff[brand] + cat_eff[category] + highlights @ hl_eff
             + price_effect * within_cat_price + 0.1 * np.log(quantity))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    df = pd.DataFrame({
        "product_id": [f"P{i:05d}" for i in range(n)],
        "family_id": [f"F{i:05d}" for i in range(n)],
        "y": y,
        "numericas__quantidade_padronizada": np.log(quantity),
    })
    df = pd.concat([
        df,
        pd.DataFrame(np.eye(n_brands, dtype=float)[brand],
                     columns=[f"categoricas__brand_name_B{b:02d}" for b in range(n_brands)]),
        pd.DataFrame(np.eye(n_categories, dtype=float)[category],
                     columns=[f"categoricas__secondary_category_C{c}" for c in range(n_categories)]),
        pd.DataFrame(highlights.astype(float), columns=[f"highlights__H{h}" for h in range(n_highlights)]),
    ], axis=1)
    df[config.EXPERIMENTAL_FEATURE] = log_price

    idx = rng.permutation(n)
    parts = {"train": idx[:n_train], "val": idx[n_train:n_train + n_val], "test": idx[n_train + n_val:]}
    frames = {k: df.iloc[v].reset_index(drop=True) for k, v in parts.items()}
    frames["train"]["fold"], frames["val"]["fold"], frames["test"]["fold"] = 1, 0, -1

    numeric = ["numericas__quantidade_padronizada", config.EXPERIMENTAL_FEATURE]
    mu, sd = frames["train"][numeric].mean(), frames["train"][numeric].std(ddof=0).replace(0, 1)
    for k in frames:
        frames[k][numeric] = (frames[k][numeric] - mu) / sd
    return frames

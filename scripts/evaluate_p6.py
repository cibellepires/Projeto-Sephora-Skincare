"""P6 — avaliação final: métricas, bootstrap pareado, matrizes de confusão e figuras.

Uso: python scripts/evaluate_p6.py --package <pasta extraída de results/entrega_p5_p6_preco.zip>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.bootstrap import contrasts_table  # noqa: E402
from src.evaluation.metrics import confusion, metrics_table  # noqa: E402
from src.evaluation.plots import plot_confusions, plot_deltas, plot_roc  # noqa: E402

MLPS = ["E1", "E2", "E3", "E4-10"]
BASE = {"E0_DUMMY": "Dummy", "E0_LOGREG_SEM_PRECO": "Logística s/ preço",
        "E0_LOGREG_COM_PRECO": "Logística c/ preço"}
CONTRASTS = [("E4-10", "E2"), ("E3", "E2"), ("E2", "E1")]
# Análise complementar (exploratória, sem correção para comparações múltiplas): todos os pares
ALL_PAIRS = [("E2", "E1"), ("E3", "E1"), ("E4-10", "E1"), ("E3", "E2"), ("E4-10", "E2"), ("E4-10", "E3")]
LABELS = {"E4-10 - E2": "E4-10 − E2 (primário)", "E3 - E2": "E3 − E2", "E2 - E1": "E2 − E1 (preço)"}


def load(pkg: Path, pattern: str) -> pd.DataFrame:
    return pd.concat([pd.read_csv(f) for f in sorted((pkg / "predictions").glob(pattern))],
                     ignore_index=True)


def wide_from(preds: pd.DataFrame) -> pd.DataFrame:
    w = preds.pivot_table(index="product_id", columns="experiment", values="y_prob")
    y = preds.groupby("product_id")["y_true"].first()
    assert (preds.groupby("product_id")["y_true"].nunique() == 1).all()
    w.insert(0, "y_true", y)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True, type=Path)
    ap.add_argument("--resamples", type=int, default=2000)
    args = ap.parse_args()
    pkg = args.package
    out_a, out_f = ROOT / "results/analysis", ROOT / "results/figures"
    out_a.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)

    # ---------- Teste reservado ----------
    test = pd.concat([load(pkg, f"{e}_final_ensemble_seed-1_predictions.csv") for e in MLPS]
                     + [load(pkg, f"{b}_final_seed42_predictions.csv") for b in BASE])
    assert (test["split"] == "test").all()
    test["experiment"] = test["experiment"].replace(BASE)
    w = wide_from(test)
    assert len(w) == 528 and w.notna().all().all()
    fam = pd.read_csv(pkg / "test_families.csv").set_index("product_id").loc[w.index, "family_id"]

    m = metrics_table(test)
    # variação entre seeds no teste (AUC por seed)
    seeds = load(pkg, "E*_final_seed*_fixed_predictions.csv")
    from sklearn.metrics import roc_auc_score
    sd = seeds.groupby(["experiment", "seed"]).apply(
        lambda g: roc_auc_score(g.y_true, g.y_prob), include_groups=False).groupby(level=0).agg(["mean", "std"])
    m = m.merge(sd.rename(columns={"mean": "roc_auc_seed_media", "std": "roc_auc_seed_dp"}),
                left_on="experiment", right_index=True, how="left")
    m.to_csv(out_a / "p6_teste_metricas.csv", index=False)

    ct = contrasts_table(w, CONTRASTS, families=fam.values, n_resamples=args.resamples, seed=2026)
    ct["rotulo"] = ct["contraste"].map(LABELS)
    ct.to_csv(out_a / "p6_teste_bootstrap.csv", index=False)

    cms = []
    for e in MLPS + list(BASE.values()):
        tn, fp, fn, tp = confusion(w["y_true"], w[e]).ravel()
        cms.append({"experiment": e, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                    "recall_alta": tp / (tp + fn), "precisao_alta": tp / (tp + fp) if tp + fp else np.nan})
    pd.DataFrame(cms).to_csv(out_a / "p6_teste_confusao.csv", index=False)

    plot_roc(w, MLPS + ["Logística c/ preço"], out_f / "p6_teste_roc.png")
    plot_confusions(w, MLPS + ["Logística c/ preço"], out_f / "p6_teste_confusao.png")
    plot_deltas(ct, out_f / "p6_teste_delta_auc.png")

    # ---------- Desenvolvimento (OOF, mesmas 6 épocas) ----------
    oof = load(pkg, "E*_fold*_seed*_fixed_predictions.csv")
    oof = oof[oof.experiment.isin(MLPS)]
    oof_mean = oof.groupby(["experiment", "product_id"], as_index=False).agg(
        y_true=("y_true", "first"), y_prob=("y_prob", "mean"), n=("seed", "nunique"))
    assert (oof_mean.n == 5).all()
    wd = wide_from(oof_mean)
    dev = pd.read_csv(ROOT / "data/processed/treino_com_preco_padronizado.csv",
                      usecols=["product_id", "family_id"]).set_index("product_id")
    ctd = contrasts_table(wd, CONTRASTS, families=dev.loc[wd.index, "family_id"].values,
                          n_resamples=args.resamples, seed=2026)
    ctd["rotulo"] = ctd["contraste"].map(LABELS)
    ctd.to_csv(out_a / "p6_dev_bootstrap.csv", index=False)
    plot_deltas(ctd, out_f / "p6_dev_delta_auc.png",
                title="ΔROC-AUC OOF (desenvolvimento) com IC 95%")

    # ---------- Complementar: todos os pares (teste e desenvolvimento) ----------
    fam_dev = dev.loc[wd.index, "family_id"].values
    pt = contrasts_table(w, ALL_PAIRS, families=fam.values, n_resamples=args.resamples, seed=2026)
    pdv = contrasts_table(wd, ALL_PAIRS, families=fam_dev, n_resamples=args.resamples, seed=2026)
    cols = ["contraste", "delta", "ci_low", "ci_high", "p_delta_pos", "interpretacao"]
    allp = pt[cols].merge(pdv[cols], on="contraste", suffixes=("_teste", "_dev"))
    allp.to_csv(out_a / "p6_todos_pares_bootstrap.csv", index=False)
    pt["rotulo"] = pt["contraste"].str.replace(" - ", " − ")
    plot_deltas(pt, out_f / "p6_teste_todos_pares_delta_auc.png",
                title="ΔROC-AUC de todos os pares no teste (IC 95%, exploratório)")

    # ---------- Complexidade e gap ----------
    rows = []
    for e in MLPS:
        meta = [json.loads(p.read_text()) for p in (pkg / "histories").glob(f"{e}_final_seed*_fixed_metadata.json")]
        tr = np.mean([x["final_train_loss"] for x in meta])
        test_ll = float(m.loc[m.experiment == e, "log_loss"].iloc[0])
        rows.append({"experiment": e, "parametros": meta[0]["num_trainable_params"],
                     "epocas": meta[0]["epochs_trained"],
                     "tempo_s_media": np.mean([x["training_time_seconds"] for x in meta]),
                     "train_loss_epoca6_media": tr, "test_log_loss": test_ll,
                     "gap_teste_menos_treino": test_ll - tr})
    pd.DataFrame(rows).to_csv(out_a / "p6_complexidade_gap.csv", index=False)

    pd.set_option("display.width", 200)
    for f in ["p6_teste_metricas", "p6_teste_bootstrap", "p6_dev_bootstrap", "p6_todos_pares_bootstrap", "p6_teste_confusao", "p6_complexidade_gap"]:
        print(f"\n== {f}\n", pd.read_csv(out_a / f"{f}.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    main()

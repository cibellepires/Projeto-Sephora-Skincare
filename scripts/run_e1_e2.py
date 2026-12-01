"""Executa E1 (MLP sem preço) e/ou E2 (Early Fusion) a partir da linha de comando.

Responsável: P3 — Felipe Rodrigues

Fontes de dados (escolha uma):
  --synthetic                        dados sintéticos no formato de P1 (validação do pipeline)
  --fold K                           fold K de desenvolvimento de P1 (data/processed/validacao_cruzada/fold_KK)
  --train-csv A --val-csv B [--test-csv C]   caminhos explícitos (ex.: partição final de P1)

Exemplos:
  python scripts/run_e1_e2.py --synthetic --experiment both --seed 42 123 2024
  python scripts/run_e1_e2.py --fold 0 --experiment E2 --dropout 0.2
  python scripts/run_e1_e2.py --train-csv treino.csv --val-csv val.csv --test-csv teste.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.training.data import SplitData, load_csv_splits, load_p1_fold, p1_fold_paths, splits_from_frames  # noqa: E402
from src.training.synthetic import make_synthetic_frames  # noqa: E402
from src.training.trainer import TrainConfig, predict_split, save_predictions, train_model  # noqa: E402


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Treina E1 / E2 (P3) com early stopping por Log Loss de validação.")
    p.add_argument("--experiment", choices=["E1", "E2", "both"], default="both")
    p.add_argument("--seed", type=int, nargs="+", default=[config.SEEDS[0]], help="uma ou mais seeds")
    p.add_argument("--dropout", type=float, default=config.DROPOUT)
    p.add_argument("--activation", default="relu")
    p.add_argument("--epochs", type=int, default=config.MAX_EPOCHS, help="máximo de épocas")
    p.add_argument("--patience", type=int, default=config.PATIENCE)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", type=Path, default=config.RESULTS)
    p.add_argument("--exp-feature", nargs="+", default=[config.EXPERIMENTAL_FEATURE],
                   help="coluna(s) da feature experimental")
    p.add_argument("--predict-splits", nargs="+", choices=["train", "val", "test"],
                   default=["train", "val", "test"], help="partições para salvar previsões (se disponíveis)")
    p.add_argument("--verbose", action="store_true")

    src = p.add_mutually_exclusive_group()
    src.add_argument("--synthetic", action="store_true")
    src.add_argument("--fold", type=int)
    src.add_argument("--train-csv", type=Path)
    p.add_argument("--val-csv", type=Path)
    p.add_argument("--test-csv", type=Path)
    p.add_argument("--variant", default="com_preco", help="variante dos arquivos de fold de P1")
    p.add_argument("--scaling", default="padronizado", help="escala dos arquivos de fold de P1")
    args = p.parse_args(argv)
    if args.train_csv is not None and args.val_csv is None:
        p.error("--train-csv exige --val-csv")
    if args.train_csv is None and (args.val_csv or args.test_csv):
        p.error("--val-csv/--test-csv só podem ser usados com --train-csv")
    if not (args.synthetic or args.fold is not None or args.train_csv):
        p.error("escolha a fonte de dados: --synthetic, --fold K ou --train-csv/--val-csv")
    return args


def load_data(args: argparse.Namespace) -> tuple[dict[str, SplitData], Optional[str]]:
    """Retorna as partições e uma tag para o nome da execução."""
    if args.synthetic:
        return splits_from_frames(make_synthetic_frames(seed=0), args.exp_feature), "synthetic"
    if args.fold is not None:
        paths = p1_fold_paths(args.fold, args.variant, args.scaling)
        if not paths["train"].exists():
            sys.exit(f"Arquivos de P1 não encontrados ({paths['train']}). "
                     "Coloque os dados em data/processed/ ou use --synthetic.")
        return load_p1_fold(args.fold, args.variant, args.scaling, args.exp_feature), f"fold{args.fold:02d}"
    return load_csv_splits(args.train_csv, args.val_csv, args.test_csv, args.exp_feature), None


def main(argv: Optional[list[str]] = None) -> pd.DataFrame:
    args = parse_args(argv)
    splits, tag = load_data(args)
    train_cfg = TrainConfig(lr=args.lr, weight_decay=args.weight_decay, batch_size=args.batch_size,
                            max_epochs=args.epochs, patience=args.patience, device=args.device,
                            verbose=args.verbose)
    model_kwargs = {"dropout": args.dropout, "activation": args.activation}
    experiments = ["E1", "E2"] if args.experiment == "both" else [args.experiment]

    print(f"Dados: treino={len(splits['train'])}  val={len(splits['val'])}  "
          f"teste={len(splits['test']) if 'test' in splits else '—'}  "
          f"in_base={splits['train'].in_base}  in_exp={splits['train'].in_exp}")

    summary = []
    for experiment in experiments:
        for seed in args.seed:
            # O teste NÃO é passado ao treino: só train/val participam do early stopping e do checkpoint.
            result = train_model(experiment, splits["train"], splits["val"], seed, train_cfg, model_kwargs,
                                 args.output_dir, tag)
            preds = pd.concat([predict_split(result.model, splits[s], experiment, seed)
                               for s in args.predict_splits if s in splits], ignore_index=True)
            pred_path = save_predictions(preds, args.output_dir / "predictions"
                                         / f"{result.metadata['run']}_predictions.csv")
            m = result.metadata
            summary.append({"run": m["run"], "params": m["num_trainable_params"], "best_epoch": m["best_epoch"],
                            "epochs": m["epochs_trained"], "best_val_loss": round(m["best_val_loss"], 4),
                            "time_s": round(m["training_time_seconds"], 1), "predictions": str(pred_path)})

    table = pd.DataFrame(summary)
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(table.to_string(index=False))
    return table


if __name__ == "__main__":
    main()

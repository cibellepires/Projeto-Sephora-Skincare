"""Engine de treinamento reutilizável (P3). Ver docs/p3_mlp_trainer.md."""
from src.training.data import (FusionDataset, SplitData, load_csv_splits, load_p1_fold, make_dataloader,
                               p1_fold_paths, split_from_frame, splits_from_frames)
from src.training.trainer import (EarlyStopping, TrainConfig, Trainer, TrainResult, load_checkpoint,
                                  predict_from_checkpoint, predict_proba, predict_split, run_name,
                                  save_predictions, set_seed, train_model, train_model_fixed)

__all__ = [
    "EarlyStopping", "FusionDataset", "SplitData", "TrainConfig", "TrainResult", "Trainer", "load_checkpoint",
    "load_csv_splits", "load_p1_fold", "make_dataloader", "p1_fold_paths", "predict_from_checkpoint",
    "predict_proba", "predict_split", "run_name", "save_predictions", "set_seed", "split_from_frame",
    "splits_from_frames", "train_model", "train_model_fixed",
]

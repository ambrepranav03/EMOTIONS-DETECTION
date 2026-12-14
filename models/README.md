# Models Directory

Place locally trained checkpoints here so VoxSense AI automatically discovers them in the sidebar:

- `acoustic_mlp_ser.pt` — Produced by `python train_model.py --backend acoustic_mlp ...`
- `sklearn_ser.joblib` — Produced by `python train_model.py --backend sklearn ...`
- `wav2vec2_ser/` — Produced by `python train_model.py --backend wav2vec2 ...`
- `evaluation/` — Automatically stores speaker-independent accuracy, Macro-F1, precision/recall reports, and confusion matrix heatmaps.

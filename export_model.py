# Run in a NEW Colab cell after training. Saves the forest as plain NumPy arrays.
import numpy as np, joblib
from google.colab import files

saved = joblib.load("fall_model.joblib")
arrays = {"threshold": saved["threshold"], "n_trees": len(saved["model"].estimators_)}
for i, est in enumerate(saved["model"].estimators_):
    t = est.tree_
    v = t.value[:, 0, :]
    arrays[f"left{i}"] = t.children_left
    arrays[f"right{i}"] = t.children_right
    arrays[f"feat{i}"] = t.feature
    arrays[f"thr{i}"] = t.threshold
    arrays[f"prob{i}"] = v[:, 1] / v.sum(axis=1)
np.savez_compressed("fall_model_np.npz", **arrays)
files.download("fall_model_np.npz")

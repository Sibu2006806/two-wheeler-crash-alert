# Fall-detection training on SisFall Enhanced (Google Colab, run as one cell)

# Step 1: connect Google Drive and unzip the dataset
import zipfile
from google.colab import drive
drive.mount("/content/drive")
ZIP_PATH = "/content/drive/MyDrive/SISFALL DATASET.zip"
with zipfile.ZipFile(ZIP_PATH) as z:
    z.extractall("/content/data")
print("Unzipped")

# Step 2: load data, train, test, save
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

FOLDER = "/content/data/Three Classes"

def load_split(split):
    x = np.memmap(f"{FOLDER}/x_{split}_3", dtype=np.float32, mode="r").reshape(-1, 256, 6)
    y = np.fromfile(f"{FOLDER}/y_{split}_3", dtype=np.uint8).reshape(-1, 3).argmax(axis=1)
    assert len(x) == len(y), "x and y sizes do not match"
    return x, y

def features(x, chunk=5000):
    out = []
    for i in range(0, len(x), chunk):
        a = np.asarray(x[i:i + chunk])
        mag = np.sqrt((a[:, :, :3] ** 2).sum(axis=2))
        jerk = np.abs(np.diff(mag, axis=1))
        cols = [mag.max(1), mag.min(1), mag.mean(1), mag.std(1),
                jerk.max(1), jerk.mean(1)]
        for k in range(6):
            cols += [a[:, :, k].mean(1), a[:, :, k].std(1),
                     np.ptp(a[:, :, k], axis=1)]
        out.append(np.column_stack(cols))
    return np.vstack(out)

print("Preparing data...")
raw_train, y_train = load_split("train")
raw_val,   y_val   = load_split("val")
raw_test,  y_test  = load_split("test")
X_train, X_val, X_test = features(raw_train), features(raw_val), features(raw_test)

counts = np.bincount(y_train, minlength=3)
peaks = [float(np.median(X_train[y_train == c, 0])) for c in range(3)]
background = int(counts.argmax())
FALL_CLASS = max((c for c in range(3) if c != background), key=lambda c: peaks[c])
print("Windows per class:", counts.tolist())
print("Median peak per class:", [round(p, 3) for p in peaks])
print("Background class:", background, "| FALL class:", FALL_CLASS)

t_train, t_val, t_test = [(y == FALL_CLASS).astype(int) for y in (y_train, y_val, y_test)]

print("Training...")
model = RandomForestClassifier(n_estimators=40, max_depth=12,
                               class_weight="balanced", n_jobs=-1, random_state=42)
model.fit(X_train, t_train)

def f1(pred, truth):
    return precision_recall_fscore_support(truth, pred, average="binary", zero_division=0)[2]

# Thresholds are chosen on validation data only
p_val = model.predict_proba(X_val)[:, 1]
threshold = float(max(np.arange(0.1, 0.91, 0.05), key=lambda t: f1(p_val >= t, t_val)))
cut = max(np.quantile(X_val[:, 0], np.linspace(0.5, 0.999, 100)),
          key=lambda c: f1(X_val[:, 0] >= c, t_val))

def report(title, pred):
    tn, fp, fn, tp = confusion_matrix(t_test, pred, labels=[0, 1]).ravel()
    print(f"\n{title} (test windows)")
    print(f"Falls detected: {tp}   Falls missed: {fn}   False alarms: {fp}")
    print(f"Recall: {tp / max(tp + fn, 1):.3f}   Precision: {tp / max(tp + fp, 1):.3f}")

report("Random forest", model.predict_proba(X_test)[:, 1] >= threshold)
report("Impact rule", X_test[:, 0] >= cut)

joblib.dump({"model": model, "threshold": threshold}, "fall_model.joblib", compress=3)
idx = np.concatenate([np.where(t_test == 1)[0][:5], np.where(t_test == 0)[0][:5]])
np.savez("demo_windows.npz", x=np.asarray(raw_test[idx]), y=t_test[idx])

from google.colab import files
files.download("fall_model.joblib")
files.download("demo_windows.npz")

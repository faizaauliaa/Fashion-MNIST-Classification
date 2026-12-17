"""
utils.py — Fungsi bersama untuk Proyek klasifikasi Fashion-MNIST (Kaggle klasifikasi-2026-genap).

Semua fungsi di sini hanya memakai NumPy, pandas (untuk baca/tulis CSV),
dan matplotlib (untuk grafik). Dipakai oleh keempat notebook supaya
cara baca data, split, dan evaluasi SAMA untuk MLP dan ELM (reproducible).
"""
import os
import numpy as np
import pandas as pd

SEED = 42
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
N_CLASSES = 10


# ---------------------------------------------------------------------------
# 1. Lokasi & pembacaan data
# ---------------------------------------------------------------------------
def find_data_dir():
    """Cari folder yang berisi train.csv (lokal 'data/', folder ini, atau Kaggle)."""
    candidates = ["data", ".", "../data", "/kaggle/input/klasifikasi-2026-genap"]
    if os.path.isdir("/kaggle/input"):
        for d in os.listdir("/kaggle/input"):
            candidates.append(os.path.join("/kaggle/input", d))
    for c in candidates:
        if os.path.exists(os.path.join(c, "train.csv")):
            return c
    raise FileNotFoundError(
        "train.csv tidak ditemukan. Taruh train.csv, test.csv, sample_submission.csv "
        "di folder 'data/' di sebelah notebook ini.")


def load_raw(data_dir=None):
    """Baca CSV mentah. Return: X_train (uint8), y_train, X_test (uint8), sample_submission."""
    data_dir = data_dir or find_data_dir()
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test = pd.read_csv(os.path.join(data_dir, "test.csv"))
    sub = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"))
    pixel_cols = [f"pixel{i}" for i in range(784)]
    X_train = train[pixel_cols].values.astype(np.float32)
    y_train = train["label"].values.astype(np.int64)
    X_test = test[pixel_cols].values.astype(np.float32)
    return X_train, y_train, X_test, sub


# ---------------------------------------------------------------------------
# 2. Preprocessing & split
# ---------------------------------------------------------------------------
def stratified_split(y, val_ratio=0.2, seed=SEED):
    """Bagi indeks menjadi train/val secara stratified (proporsi kelas sama)."""
    rng = np.random.default_rng(seed)
    tr_idx, va_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_ratio))
        va_idx.append(idx[:n_val])
        tr_idx.append(idx[n_val:])
    tr_idx = np.concatenate(tr_idx)
    va_idx = np.concatenate(va_idx)
    rng.shuffle(tr_idx)
    rng.shuffle(va_idx)
    return tr_idx, va_idx


class Standardizer:
    """Normalisasi 0-1 lalu standarisasi per-piksel (mean/std dihitung HANYA dari data train)."""

    def fit(self, X):
        X = X / 255.0
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-6
        return self

    def transform(self, X):
        return ((X / 255.0) - self.mean) / self.std


def get_splits(val_ratio=0.2, seed=SEED, data_dir=None):
    """
    Pipeline standar yang dipakai SEMUA anggota:
      - baca data
      - split stratified 80/20 (seed=42)
      - standarisasi (fit di train saja, agar tidak bocor ke val/test)
    """
    X, y, X_test, sub = load_raw(data_dir)
    tr, va = stratified_split(y, val_ratio, seed)
    scaler = Standardizer().fit(X[tr])
    return dict(
        X_tr=scaler.transform(X[tr]).astype(np.float32), y_tr=y[tr],
        X_va=scaler.transform(X[va]).astype(np.float32), y_va=y[va],
        X_full=scaler.transform(X).astype(np.float32), y_full=y,
        X_test=scaler.transform(X_test).astype(np.float32),
        sample_sub=sub, tr_idx=tr, va_idx=va, scaler=scaler,
    )


def one_hot(y, k=N_CLASSES):
    Y = np.zeros((len(y), k), dtype=np.float32)
    Y[np.arange(len(y)), y] = 1.0
    return Y


# ---------------------------------------------------------------------------
# 3. Evaluasi
# ---------------------------------------------------------------------------
def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, k=N_CLASSES):
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_report(y_true, y_pred, k=N_CLASSES):
    """Precision, recall, F1 per kelas + macro average (tanpa sklearn)."""
    cm = confusion_matrix(y_true, y_pred, k)
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    df = pd.DataFrame({"kelas": CLASS_NAMES[:k], "precision": precision,
                       "recall": recall, "f1": f1, "support": cm.sum(axis=1)})
    df.loc[len(df)] = ["macro avg", precision.mean(), recall.mean(), f1.mean(), cm.sum()]
    return df.round(4)


def plot_confusion_matrix(cm, title="Confusion matrix", normalize=True, ax=None):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    M = cm / cm.sum(axis=1, keepdims=True) if normalize else cm
    im = ax.imshow(M, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label asli")
    ax.set_title(title)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            txt = f"{v:.2f}" if normalize else str(v)
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="white" if v > M.max() / 2 else "black")
    return ax


def save_submission(pred_test, sample_sub, path):
    """Tulis CSV sesuai format sample_submission (kolom id, label)."""
    sub = sample_sub.copy()
    assert len(sub) == len(pred_test), "Jumlah prediksi tidak sama dengan sample_submission"
    sub["label"] = np.asarray(pred_test).astype(int)
    sub.to_csv(path, index=False)
    return sub


# ---------------------------------------------------------------------------
# 4. Preprocessing lanjutan (versi final, untuk menaikkan akurasi)
# ---------------------------------------------------------------------------
# Temuan EDA: gambar kompetisi DIGESER (±2 piksel) dan diberi NOISE.
# MLP/ELM fully-connected tidak tahan pergeseran, jadi kita:
#   (a) menengahkan kembali tiap gambar (recentering, bounding box),
#   (b) menambah fitur HOG (histogram arah gradien) yang lebih tahan noise & geser kecil,
#   (c) untuk MLP: augmentasi geser acak ±1 piksel saat training.

def shift_images(imgs, dy, dx):
    """Geser gambar (N,28,28) sejauh (dy,dx) piksel, bagian kosong diisi 0 (bukan wrap)."""
    out = np.zeros_like(imgs)
    H, W = imgs.shape[-2:]
    ys, yd = slice(max(dy, 0), H + min(dy, 0)), slice(max(-dy, 0), H + min(-dy, 0))
    xs, xd = slice(max(dx, 0), W + min(dx, 0)), slice(max(-dx, 0), W + min(-dx, 0))
    out[..., ys, xs] = imgs[..., yd, xd]
    return out


def recenter(X, thr=60):
    """Tengahkan objek: cari bounding box piksel > thr (abaikan noise), geser agar pusat box di (13.5, 13.5)."""
    imgs = X.reshape(-1, 28, 28)
    m = imgs > thr
    rows, cols = m.any(axis=2), m.any(axis=1)

    def mid(a):
        first = a.argmax(axis=1)
        last = a.shape[1] - 1 - a[:, ::-1].argmax(axis=1)
        return (first + last) / 2

    dy = np.rint(13.5 - mid(rows)).astype(int)
    dx = np.rint(13.5 - mid(cols)).astype(int)
    out = np.empty_like(imgs)
    for s in set(zip(dy, dx)):
        sel = (dy == s[0]) & (dx == s[1])
        out[sel] = shift_images(imgs[sel], *s)
    return out.reshape(len(X), -1)


def hog_features(X, cell=4, bins=9):
    """
    HOG sederhana dengan NumPy.
    1) gradien gx, gy  2) magnitude & orientasi (0-180°)  3) histogram 9 arah per sel 4x4
    4) normalisasi L2 per blok 2x2 sel  -> 6*6 blok * 4 sel * 9 bin = 1296 fitur
    """
    im = X.reshape(-1, 28, 28).astype(np.float32) / 255.0
    gx = np.zeros_like(im); gy = np.zeros_like(im)
    gx[:, :, 1:-1] = im[:, :, 2:] - im[:, :, :-2]
    gy[:, 1:-1, :] = im[:, 2:, :] - im[:, :-2, :]
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * bins
    b0 = np.floor(ang).astype(int) % bins
    w1 = ang - np.floor(ang)
    b1 = (b0 + 1) % bins
    n, c = im.shape[0], 28 // cell
    Hc = np.zeros((n, c, c, bins), np.float32)
    for b in range(bins):
        m = mag * ((b0 == b) * (1 - w1) + (b1 == b) * w1)
        Hc[..., b] = m.reshape(n, c, cell, c, cell).sum(axis=(2, 4))
    blocks = np.stack([Hc[:, i:i + 2, j:j + 2].reshape(n, -1)
                       for i in range(c - 1) for j in range(c - 1)], axis=1)
    blocks = blocks / np.sqrt((blocks ** 2).sum(axis=2, keepdims=True) + 1e-6)
    return blocks.reshape(n, -1).astype(np.float32)


def make_features(X_centered):
    """Fitur final = 784 piksel (sudah ditengahkan) + 1296 fitur HOG = 2080 fitur."""
    return np.hstack([X_centered.astype(np.float32) / 255.0, hog_features(X_centered)])


class FeatureScaler:
    """Standarisasi per fitur; mean/std dihitung dari data train saja."""

    def fit(self, F):
        self.mean = F.mean(axis=0)
        self.std = F.std(axis=0) + 1e-3
        return self

    def transform(self, F):
        return ((F - self.mean) / self.std).astype(np.float32)


def get_final_splits(val_ratio=0.2, seed=SEED, data_dir=None):
    """
    Pipeline FINAL (dipakai MLP final & ELM final):
      baca data -> recentering -> split stratified 80/20 (seed 42, SAMA dengan get_splits)
      -> fitur piksel+HOG -> standarisasi (fit di train split).
    Juga mengembalikan gambar hasil recentering (uint8-like float) untuk augmentasi MLP.
    """
    X, y, X_test, sub = load_raw(data_dir)
    Xc, Xc_test = recenter(X), recenter(X_test)
    tr, va = stratified_split(y, val_ratio, seed)
    F, F_test = make_features(Xc), make_features(Xc_test)
    sc_split = FeatureScaler().fit(F[tr])
    sc_full = FeatureScaler().fit(F)
    return dict(
        Xc=Xc, Xc_test=Xc_test, y=y, tr_idx=tr, va_idx=va,
        F_tr=sc_split.transform(F[tr]), F_va=sc_split.transform(F[va]),
        y_tr=y[tr], y_va=y[va], scaler_split=sc_split,
        F_full=sc_full.transform(F), F_test=sc_full.transform(F_test), scaler_full=sc_full,
        sample_sub=sub,
    )

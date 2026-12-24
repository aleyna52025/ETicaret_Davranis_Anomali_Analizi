"""
Karşılaştırma modelleri: çoğunluk sınıfı ve iki özellikli Lojistik Regresyon
(prefix uzunluğu, addtocart sayısı).

Çıktı: outputs/model_karsilastirma.csv
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

df = pd.read_pickle("outputs/gru_egitim_verisi.pkl")

# --- Lojistik regresyon için özellik çıkarımı ---
# addtocart kodu = 1 (bkz. script 08: EVENT_KODU = {"view":0,"addtocart":1,"transaction":2})
df["addtocart_sayisi"] = df["event_dizisi"].apply(lambda dizi: sum(1 for kod in dizi if kod == 1))

train_df = df[df["split"] == "train"]
test_df = df[df["split"] == "test"]

X_train = train_df[["prefix_uzunluk", "addtocart_sayisi"]]
y_train = train_df["etiket"]
X_test = test_df[["prefix_uzunluk", "addtocart_sayisi"]]
y_test = test_df["etiket"]

sonuclar = {}

def degerlendir(isim, y_true, y_pred):
    sonuclar[isim] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

# 1) Çoğunluk sınıfı baseline
tahmin_cogunluk = np.zeros(len(y_test))  # hep 0 (satın almadı) tahmin et
degerlendir("Çoğunluk sınıfı (hep '0')", y_test, tahmin_cogunluk)

# 2) Lojistik regresyon
lr = LogisticRegression(class_weight="balanced", max_iter=1000)
lr.fit(X_train, y_train)
tahmin_lr = lr.predict(X_test)
degerlendir("Lojistik Regresyon", y_test, tahmin_lr)
print("Lojistik regresyon katsayıları:")
print(f"  prefix_uzunluk katsayısı  : {lr.coef_[0][0]:.4f}")
print(f"  addtocart_sayisi katsayısı: {lr.coef_[0][1]:.4f}")
print()

# 3) GRU sonuçları (script 09'dan elle taşındı, karşılaştırma için)
sonuclar["GRU"] = {"accuracy": 0.8317, "precision": 0.2065, "recall": 0.5323, "f1": 0.2976}

# Karşılaştırma tablosu
karsilastirma = pd.DataFrame(sonuclar).T
karsilastirma = karsilastirma[["accuracy", "precision", "recall", "f1"]].round(4)
print("=" * 60)
print("KARŞILAŞTIRMA TABLOSU (test seti)")
print("=" * 60)
print(karsilastirma.to_string())

karsilastirma.to_csv("outputs/model_karsilastirma.csv")
print("\nKaydedildi -> outputs/model_karsilastirma.csv")

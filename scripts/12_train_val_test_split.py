"""
Veriyi zaman bazlı %70 train / %15 validation / %15 test olarak yeniden böler.
Test dilimi değişmez; bundan sonraki model seçimleri validation ile yapılır.
"""

import pandas as pd
import numpy as np

df = pd.read_pickle("outputs/gru_egitim_verisi.pkl")

kesme_1 = df["baslangic_ts"].quantile(0.70)   # train/val sınırı
kesme_2 = df["baslangic_ts"].quantile(0.85)   # val/test sınırı

def split_ata(ts):
    if ts <= kesme_1:
        return "train"
    elif ts <= kesme_2:
        return "val"
    else:
        return "test"

df["split"] = df["baslangic_ts"].apply(split_ata)

print("Split dağılımı:")
print(df["split"].value_counts())
print()
print("Split içi etiket dağılımı (oranların birbirine yakın olması lazım):")
print(df.groupby("split")["etiket"].mean())

df.to_pickle("outputs/gru_egitim_verisi.pkl")
print("\nGüncellenmiş split kaydedildi -> outputs/gru_egitim_verisi.pkl")

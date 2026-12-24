"""
Oturum başlangıcından satın almaya kadar geçen sürenin dağılımı; script 03'teki
güvenlik tamponunun seçiminde kullanılır.
"""

import pandas as pd

df = pd.read_pickle("capraz_dogrulama/veri/yoochoose/yoochoose_egitim_verisi.pkl")
satin_alanlar = df[df["etiket"] == 1].drop_duplicates("session_id").copy()
print("baslangic_ts dtype:", satin_alanlar["baslangic_ts"].dtype)

buys = pd.read_csv("capraz_dogrulama/veri/yoochoose/buys_subset.csv")
buys["timestamp"] = pd.to_datetime(buys["timestamp"], format="mixed", utc=True)
ilk_buy = buys.groupby("session_id")["timestamp"].min().rename("buy_ts")

birlesik = satin_alanlar.merge(ilk_buy, on="session_id", how="left")
birlesik["gecikme_saat"] = (birlesik["buy_ts"] - birlesik["baslangic_ts"]).dt.total_seconds() / 3600
print(birlesik["gecikme_saat"].describe())
print()
for yuzde in [0.5, 0.75, 0.90, 0.95, 0.99]:
    print(f"{int(yuzde*100)}. yuzdelik: {birlesik['gecikme_saat'].quantile(yuzde):.2f} saat")

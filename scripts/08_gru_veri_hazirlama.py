"""
Davranış modeli için prefix örnekleri üretir. Diziler ilk transaction'dan önce
kesildiği için hiçbir girdi hedef olayı içermez. Tek event'lik oturumlar elenir.
İlk bölünme zaman bazlı %85 train / %15 test'tir (validation: script 12).

Çıktı: outputs/gru_egitim_verisi.pkl
"""

import pandas as pd
import numpy as np

df = pd.read_csv("outputs/events_with_sessions.csv")
df_oturum = pd.read_csv("outputs/session_features.csv")

# sadece 2+ event'li oturumlarla ilgileniyoruz
gecerli_session_id = df_oturum[df_oturum["event_sayisi"] > 1]["session_id"]
df = df[df["session_id"].isin(gecerli_session_id)].copy()

# emniyet için sırayı tekrar garanti altına al
df = df.sort_values(["session_id", "timestamp", "orijinal_sira"])

# event türünü sayısal koda çevir (embedding için gerekecek)
EVENT_KODU = {"view": 0, "addtocart": 1, "transaction": 2}
df["event_kod"] = df["event"].map(EVENT_KODU)

kayitlar = []

for session_id, grup in df.groupby("session_id", sort=False):
    event_kodlari = grup["event_kod"].tolist()
    item_idler = grup["itemid"].tolist()
    n = len(event_kodlari)

    # ilk transaction'ın konumunu bul (0-indexed), yoksa None
    t = None
    for i, kod in enumerate(event_kodlari):
        if kod == 2:  # transaction
            t = i
            break

    if t is not None:
        max_uzunluk = t          # 0..t-1 -> prefix uzunlukları 1..t
        etiket = 1
    else:
        max_uzunluk = n - 1       # 1..n-1
        etiket = 0

    for uzunluk in range(1, max_uzunluk + 1):
        kayitlar.append({
            "session_id": session_id,
            "visitorid": grup["visitorid"].iloc[0],
            "prefix_uzunluk": uzunluk,
            "event_dizisi": event_kodlari[:uzunluk],
            "item_dizisi": item_idler[:uzunluk],
            "etiket": etiket,
        })

df_egitim = pd.DataFrame(kayitlar)
print(f"Toplam prefix örneği: {len(df_egitim):,}")
print(f"Kullanılan oturum sayısı: {df_egitim['session_id'].nunique():,}")
print(f"Etiket dağılımı:\n{df_egitim['etiket'].value_counts(normalize=True) * 100}")
print()

# --- zaman bazlı split ---
df_egitim = df_egitim.merge(
    df_oturum[["session_id", "baslangic_ts"]], on="session_id", how="left"
)
kesme_noktasi = df_egitim["baslangic_ts"].quantile(0.85)
df_egitim["split"] = np.where(df_egitim["baslangic_ts"] > kesme_noktasi, "test", "train")

print("Split dağılımı:")
print(df_egitim["split"].value_counts())
print()
print("Split içi etiket dağılımı:")
print(df_egitim.groupby("split")["etiket"].mean())

df_egitim.to_pickle("outputs/gru_egitim_verisi.pkl")
print("\nKaydedildi -> outputs/gru_egitim_verisi.pkl")

print("\nÖrnek 5 satır:")
print(df_egitim[["session_id", "prefix_uzunluk", "event_dizisi", "etiket", "split"]].head())

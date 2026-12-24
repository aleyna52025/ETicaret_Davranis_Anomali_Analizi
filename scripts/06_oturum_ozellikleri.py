"""
Her oturumu tek satıra indirger (event sayısı, süre, benzersiz ürün vb.).

Çıktı: outputs/session_features.csv
"""

import pandas as pd

GIRDI_YOLU = "outputs/events_with_sessions.csv"
CIKTI_YOLU = "outputs/session_features.csv"

df = pd.read_csv(GIRDI_YOLU)

# --- Temel oturum bilgileri ---
df_oturum = df.groupby("session_id").agg(
    visitorid=("visitorid", "first"),
    baslangic_ts=("timestamp", "min"),
    bitis_ts=("timestamp", "max"),
    event_sayisi=("event", "count"),
    benzersiz_urun_sayisi=("itemid", "nunique"),
).reset_index()

# --- event türü bazında sayım (view/addtocart/transaction) ---
event_pivot = df.pivot_table(
    index="session_id", columns="event", values="timestamp",
    aggfunc="count", fill_value=0
)
event_pivot.columns = [f"{col}_sayisi" for col in event_pivot.columns]
df_oturum = df_oturum.merge(event_pivot, on="session_id", how="left")

# --- türetilmiş özellikler ---
df_oturum["sure_ms"] = df_oturum["bitis_ts"] - df_oturum["baslangic_ts"]
df_oturum["sure_dk"] = df_oturum["sure_ms"] / 60000
df_oturum["satin_aldi_mi"] = (df_oturum["transaction_sayisi"] > 0).astype(int)

# başlangıç zamanını okunabilir yap
df_oturum["baslangic_zamani"] = pd.to_datetime(df_oturum["baslangic_ts"], unit="ms")

print(f"Toplam oturum sayısı: {len(df_oturum):,}\n")

print("=" * 60)
print("OTURUM SÜRESİ (dakika) İSTATİSTİKLERİ")
print("=" * 60)
print(df_oturum["sure_dk"].describe())
print()

print("=" * 60)
print("OTURUM BAŞINA EVENT SAYISI İSTATİSTİKLERİ")
print("=" * 60)
print(df_oturum["event_sayisi"].describe())
print()

tek_eventli_oran = (df_oturum["event_sayisi"] == 1).mean() * 100
print(f"Tek event'lik (hemen çıkan) oturum oranı: %{tek_eventli_oran:.1f}")
print()

satin_alma_orani = df_oturum["satin_aldi_mi"].mean() * 100
print(f"Transaction ile biten oturum oranı: %{satin_alma_orani:.2f}")
print()

print("İlk 5 oturum:")
print(df_oturum.head().to_string(index=False))

df_oturum.to_csv(CIKTI_YOLU, index=False)
print(f"\nKaydedildi -> {CIKTI_YOLU}")

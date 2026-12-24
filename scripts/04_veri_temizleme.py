"""
Birebir tekrar eden 460 satırı siler. Aynı timestamp'e sahip event'lerin sırası
bozulmasın diye dosyadaki orijinal sırayı ayrı bir sütunda saklar.

Çıktı: outputs/events_clean.csv
"""

import os

import pandas as pd

VERI_YOLU = "veri_seti/events.csv"
CIKTI_YOLU = "outputs/events_clean.csv"

df = pd.read_csv(VERI_YOLU)
once = len(df)

# orijinal sırayı korumak için bir "orijinal_sira" sütunu ekliyoruz
# (ileride aynı timestamp'e sahip event'leri sıralarken tie-breaker olarak kullanacağız)
df["orijinal_sira"] = df.index

df_temiz = df.drop_duplicates(
    subset=["timestamp", "visitorid", "event", "itemid", "transactionid"]
).reset_index(drop=True)

sonra = len(df_temiz)
print(f"Temizlik öncesi : {once:,} satır")
print(f"Temizlik sonrası: {sonra:,} satır")
print(f"Kaldırılan      : {once - sonra} satır")

os.makedirs(os.path.dirname(CIKTI_YOLU), exist_ok=True)
df_temiz.to_csv(CIKTI_YOLU, index=False)
print(f"\nTemiz veri kaydedildi -> {CIKTI_YOLU}")

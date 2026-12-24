"""
Event'leri 30 dakika hareketsizlik kuralıyla oturumlara böler.

Çıktı: outputs/events_with_sessions.csv
"""

import pandas as pd

GIRDI_YOLU = "outputs/events_clean.csv"
CIKTI_YOLU = "outputs/events_with_sessions.csv"

OTURUM_ESIGI_DK = 30
OTURUM_ESIGI_MS = OTURUM_ESIGI_DK * 60 * 1000  # timestamp milisaniye cinsinden

df = pd.read_csv(GIRDI_YOLU)

# 1) Sıralama: kullanıcı -> zaman -> orijinal sıra (tie-breaker)
df = df.sort_values(["visitorid", "timestamp", "orijinal_sira"]).reset_index(drop=True)

# 2) Aynı kullanıcı içinde, bir önceki event'e göre zaman farkı
#    groupby("visitorid") ile her kullanıcı ayrı ayrı ele alınır,
#    ilk event'in "önceki"si olmadığı için fark NaN çıkar.
df["onceki_fark_ms"] = df.groupby("visitorid")["timestamp"].diff()

# 3) Yeni oturum başlangıcı mı?
#    - NaN ise (kullanıcının ilk event'i) -> True
#    - fark > eşik ise -> True
df["yeni_oturum"] = (df["onceki_fark_ms"].isna()) | (df["onceki_fark_ms"] > OTURUM_ESIGI_MS)

# 4) session_id: kümülatif toplam
df["session_id"] = df["yeni_oturum"].cumsum()

print(f"Toplam event sayısı : {len(df):,}")
print(f"Toplam oturum sayısı: {df['session_id'].nunique():,}")
print(f"Kullanıcı başına ortalama oturum: {df.groupby('visitorid')['session_id'].nunique().mean():.2f}")
print()

# Örnek: birden fazla oturumu olan bir kullanıcıyı gösterelim
coklu_oturum_kullanicilar = df.groupby("visitorid")["session_id"].nunique()
ornek_visitor = coklu_oturum_kullanicilar[coklu_oturum_kullanicilar >= 3].index[0]
print(f"Örnek kullanıcı ({ornek_visitor}) event dökümü:")
print(df[df["visitorid"] == ornek_visitor][
    ["visitorid", "timestamp", "event", "itemid", "onceki_fark_ms", "session_id"]
].head(15).to_string(index=False))

df.to_csv(CIKTI_YOLU, index=False)
print(f"\nSonuç kaydedildi -> {CIKTI_YOLU}")

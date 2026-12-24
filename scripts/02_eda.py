"""
Keşifsel veri analizi: event dağılımı, tarih aralığı, kullanıcı/ürün sayıları,
kullanıcı başına event sayısı ve eksik değerler.
"""

import pandas as pd

VERI_YOLU = "veri_seti/events.csv"

df = pd.read_csv(VERI_YOLU)

# --- 1) event türü dağılımı ---
print("=" * 60)
print("1) EVENT TÜRÜ DAĞILIMI")
print("=" * 60)
event_sayilari = df["event"].value_counts()
event_yuzdeleri = df["event"].value_counts(normalize=True) * 100
for tur in event_sayilari.index:
    print(f"  {tur:12s}: {event_sayilari[tur]:>10,}  (%{event_yuzdeleri[tur]:.3f})")
print()

# --- 2) gerçek tarih aralığı ---
print("=" * 60)
print("2) TARİH ARALIĞI")
print("=" * 60)
# timestamp milisaniye cinsinden -> saniyeye çevirip datetime yapıyoruz
df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
print(f"  Başlangıç : {df['datetime'].min()}")
print(f"  Bitiş     : {df['datetime'].max()}")
print(f"  Toplam süre: {df['datetime'].max() - df['datetime'].min()}")
print()

# --- 3) kullanıcı / ürün sayısı ---
print("=" * 60)
print("3) BENZERSİZ KULLANICI / ÜRÜN SAYISI")
print("=" * 60)
print(f"  Benzersiz visitorid : {df['visitorid'].nunique():,}")
print(f"  Benzersiz itemid    : {df['itemid'].nunique():,}")
print()

# --- 4) kullanıcı başına event sayısı dağılımı ---
print("=" * 60)
print("4) KULLANICI BAŞINA EVENT SAYISI DAĞILIMI")
print("=" * 60)
kullanici_event_sayisi = df.groupby("visitorid").size()
print(kullanici_event_sayisi.describe())
print()
print("  En aktif 10 kullanıcı (event sayısına göre):")
print(kullanici_event_sayisi.sort_values(ascending=False).head(10).to_string())
print()

# --- 5) eksik veri ve mantık kontrolü ---
print("=" * 60)
print("5) EKSİK VERİ VE MANTIK KONTROLÜ")
print("=" * 60)
print("Eksik değer sayıları:")
print(df.isnull().sum())
print()

# transactionid sadece "transaction" event'lerinde dolu olmalı -- doğrulayalım
transaction_disi_dolu = df[(df["event"] != "transaction") & (df["transactionid"].notnull())]
transaction_ici_bos = df[(df["event"] == "transaction") & (df["transactionid"].isnull())]
print(f"  'transaction' olmayıp transactionid'si dolu olan satır sayısı: {len(transaction_disi_dolu)}")
print(f"  'transaction' olup transactionid'si boş olan satır sayısı   : {len(transaction_ici_bos)}")

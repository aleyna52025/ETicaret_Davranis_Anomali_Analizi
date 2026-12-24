"""
Veri kalitesi kontrolü: tekrar eden satırlar, aynı anda gerçekleşen event'ler,
geçersiz id'ler ve aralık dışı tarihler.
"""

import pandas as pd

VERI_YOLU = "veri_seti/events.csv"
df = pd.read_csv(VERI_YOLU)
df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")

# --- 1) Tam duplicate satırlar ---
print("=" * 60)
print("1) TAM DUPLICATE SATIRLAR")
print("=" * 60)
duplicate_sayisi = df.duplicated().sum()
print(f"  Tam duplicate satır sayısı: {duplicate_sayisi}")
print()

# --- 2) Aynı kullanıcı + aynı timestamp'te birden fazla event ---
print("=" * 60)
print("2) AYNI KULLANICI + AYNI TIMESTAMP'TE ÇOKLU EVENT")
print("=" * 60)
cakisma = df.groupby(["visitorid", "timestamp"]).size()
cakisan_gruplar = cakisma[cakisma > 1]
print(f"  Çakışan (visitorid, timestamp) grubu sayısı: {len(cakisan_gruplar)}")
print(f"  Bu gruplara dahil toplam satır sayısı       : {cakisan_gruplar.sum()}")
if len(cakisan_gruplar) > 0:
    print("\n  Örnek bir çakışma:")
    ornek_visitor, ornek_ts = cakisan_gruplar.index[0]
    print(df[(df["visitorid"] == ornek_visitor) & (df["timestamp"] == ornek_ts)].to_string(index=False))
print()

# --- 3) Negatif/geçersiz id'ler ---
print("=" * 60)
print("3) NEGATİF / GEÇERSİZ ID KONTROLÜ")
print("=" * 60)
print(f"  Negatif visitorid sayısı : {(df['visitorid'] < 0).sum()}")
print(f"  Negatif itemid sayısı    : {(df['itemid'] < 0).sum()}")
print(f"  Negatif timestamp sayısı : {(df['timestamp'] < 0).sum()}")
print()

# --- 4) timestamp uç-değer taraması ---
print("=" * 60)
print("4) TIMESTAMP UÇ-DEĞER TARAMASI")
print("=" * 60)
beklenen_min = pd.Timestamp("2015-01-01")
beklenen_max = pd.Timestamp("2015-12-31")
uc_deger = df[(df["datetime"] < beklenen_min) | (df["datetime"] > beklenen_max)]
print(f"  2015 yılı dışında kalan satır sayısı: {len(uc_deger)}")

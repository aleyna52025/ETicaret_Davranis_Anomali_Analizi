"""
events.csv dosyasını yükler; boyut, sütun tipleri ve bellek kullanımına bakar.
"""

import pandas as pd

# Veri setinin yolu
VERI_YOLU = "veri_seti/events.csv"

# 1) Veriyi yükle
print("Veri yükleniyor...")
df = pd.read_csv(VERI_YOLU)
print("Yükleme tamamlandı.\n")

# 2) Boyut bilgisi
print(f"Satır sayısı: {df.shape[0]:,}")
print(f"Sütun sayısı: {df.shape[1]}")
print()

# 3) Sütun isimleri ve veri tipleri
print("Sütun tipleri:")
print(df.dtypes)
print()

# 4) İlk 5 satır
print("İlk 5 satır:")
print(df.head())
print()

# 5) Bellek kullanımı
bellek_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
print(f"Bellek kullanımı: {bellek_mb:.1f} MB")

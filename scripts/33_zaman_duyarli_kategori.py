"""
Her event'e, o andaki geçerli kategoriyi atar (merge_asof) ve basit eşlemeyle farkını ölçer.
"""

import numpy as np
import pandas as pd

# 1) TÜM categoryid kayıtlarını (sadece en sonuncusu değil) topla
kategori_zaman_serisi = []
for dosya in ["item_properties_part1.csv", "item_properties_part2.csv"]:
    for parca in pd.read_csv(f"veri_seti/{dosya}", chunksize=1_000_000):
        kategori_zaman_serisi.append(parca[parca["property"] == "categoryid"][["timestamp", "itemid", "value"]])

kategori_zaman_serisi = pd.concat(kategori_zaman_serisi, ignore_index=True)
kategori_zaman_serisi = kategori_zaman_serisi.rename(columns={"value": "categoryid"})
kategori_zaman_serisi["categoryid"] = kategori_zaman_serisi["categoryid"].astype(int)
kategori_zaman_serisi = kategori_zaman_serisi.sort_values(["itemid", "timestamp"]).reset_index(drop=True)
print(f"Toplam categoryid zaman serisi kaydı: {len(kategori_zaman_serisi):,}")

# 2) events ile merge_asof (her event kendi zamanındaki kategoriyi alır)
df_events = pd.read_csv("outputs/events_with_sessions.csv")[["session_id", "timestamp", "itemid"]].copy()
df_events = df_events.sort_values("timestamp")

# merge_asof, 'by' sütununa göre gruplu, 'on' sütununa göre sıralı olmalı
zaman_duyarli = pd.merge_asof(
    df_events.sort_values("timestamp"),
    kategori_zaman_serisi.sort_values("timestamp"),
    on="timestamp", by="itemid", direction="backward"
)
print(f"Zaman-duyarlı eşleme sonrası eksik (NaN) kategori oranı: %{zaman_duyarli['categoryid'].isna().mean()*100:.1f}")

# 3) Basit ("en son") yaklaşımla karşılaştır
basit_eslesme = pd.read_csv("outputs/item_kategori_eslemesi.csv")
itemid_to_kategori_basit = dict(zip(basit_eslesme["itemid"], basit_eslesme["categoryid"]))
zaman_duyarli["categoryid_basit"] = zaman_duyarli["itemid"].map(itemid_to_kategori_basit)

karsilastirilabilir = zaman_duyarli.dropna(subset=["categoryid", "categoryid_basit"])
farkli = (karsilastirilabilir["categoryid"] != karsilastirilabilir["categoryid_basit"]).mean()
print(f"\nKarşılaştırılabilir {len(karsilastirilabilir):,} event içinde, "
      f"iki yöntemin FARKLI kategori verdiği event oranı: %{farkli*100:.2f}")

if farkli < 0.01:
    print("\n-> Fark ihmal edilebilir düzeyde (%1'in altında). Modelleri yeniden eğitmeye GEREK YOK,")
    print("   bu, basit yaklaşımın yeterli olduğunun ölçülmüş bir doğrulamasıdır.")
else:
    print(f"\n-> Fark %{farkli*100:.2f} -- gözden geçirilmeye değer, modeller zaman-duyarlı eşlemeyle yeniden çalıştırılabilir.")

zaman_duyarli[["session_id", "timestamp", "itemid", "categoryid"]].to_csv(
    "outputs/events_kategori_zaman_duyarli.csv", index=False)
print("\nKaydedildi -> outputs/events_kategori_zaman_duyarli.csv")

"""
item_properties dosyalarından ürün -> kategori eşlemesini çıkarır (her ürünün son
kategorisi alınır). Büyük dosyalar parça parça okunur.

Çıktı: outputs/item_kategori_eslemesi.csv
"""

import pandas as pd

kategori_parcalari = []
for dosya in ["item_properties_part1.csv", "item_properties_part2.csv"]:
    for parca in pd.read_csv(f"veri_seti/{dosya}", chunksize=1_000_000):
        kategori_parcalari.append(parca[parca["property"] == "categoryid"])

kategori_df = pd.concat(kategori_parcalari, ignore_index=True)
print(f"Toplam categoryid kaydı: {len(kategori_df):,}")

# her item için en son (timestamp'e göre) kaydı al
kategori_df = kategori_df.sort_values("timestamp")
eslesme = kategori_df.drop_duplicates(subset="itemid", keep="last")[["itemid", "value"]]
eslesme = eslesme.rename(columns={"value": "categoryid"})
eslesme["categoryid"] = eslesme["categoryid"].astype(int)

print(f"Benzersiz item -> kategori eşlemesi: {len(eslesme):,}")
print(f"Benzersiz kategori sayısı: {eslesme['categoryid'].nunique():,}")

eslesme.to_csv("outputs/item_kategori_eslemesi.csv", index=False)
print("\nKaydedildi -> outputs/item_kategori_eslemesi.csv")
print("\nÖrnek satırlar:")
print(eslesme.head(10).to_string(index=False))

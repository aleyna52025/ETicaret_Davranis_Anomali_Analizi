"""
Sepete ekleme anındaki stok durumunun satın almaya dönüşümle ilişkisini inceler.
"""

import numpy as np
import pandas as pd

# 1) available zaman serisini çıkar
stok_zaman_serisi = []
for dosya in ["item_properties_part1.csv", "item_properties_part2.csv"]:
    for parca in pd.read_csv(f"veri_seti/{dosya}", chunksize=1_000_000):
        stok_zaman_serisi.append(parca[parca["property"] == "available"][["timestamp", "itemid", "value"]])

stok_zaman_serisi = pd.concat(stok_zaman_serisi, ignore_index=True)
stok_zaman_serisi = stok_zaman_serisi.rename(columns={"value": "available"})
stok_zaman_serisi["available"] = stok_zaman_serisi["available"].astype(int)
stok_zaman_serisi = stok_zaman_serisi.sort_values(["itemid", "timestamp"]).reset_index(drop=True)
print(f"Toplam 'available' kaydı: {len(stok_zaman_serisi):,}")
print(f"Benzersiz item: {stok_zaman_serisi['itemid'].nunique():,}")
print(f"available=1 (stokta) oranı: %{(stok_zaman_serisi['available']==1).mean()*100:.1f}")

# 2) addtocart event'lerini al, her birine kendi zamanındaki stok durumunu bağla
df_events = pd.read_csv("outputs/events_with_sessions.csv")
addtocart_events = df_events[df_events["event"] == "addtocart"][
    ["session_id", "timestamp", "itemid"]
].copy().sort_values("timestamp")

zaman_duyarli_stok = pd.merge_asof(
    addtocart_events, stok_zaman_serisi.sort_values("timestamp"),
    on="timestamp", by="itemid", direction="backward"
)
print(f"\naddtocart event sayısı: {len(addtocart_events):,}")
print(f"Stok bilgisi bulunan addtocart oranı: %{zaman_duyarli_stok['available'].notna().mean()*100:.1f}")

# 3) Bu addtocart'ın aynı oturumda transaction'a dönüşüp dönüşmediğini işaretle
session_transaction_var_mi = df_events[df_events["event"] == "transaction"]["session_id"].unique()
zaman_duyarli_stok["donustu_mu"] = zaman_duyarli_stok["session_id"].isin(session_transaction_var_mi).astype(int)

gecerli = zaman_duyarli_stok.dropna(subset=["available"])
print(f"\nStok bilgisi olan {len(gecerli):,} addtocart event'i üzerinden analiz:")

print("\nStok durumuna göre dönüşüm oranı:")
print(gecerli.groupby("available")["donustu_mu"].agg(["mean", "count"]).rename(
    columns={"mean": "donusum_orani", "count": "n"}).to_string())

stokta_yok = gecerli[gecerli["available"] == 0]
stokta_var = gecerli[gecerli["available"] == 1]
print(f"\nStokta YOK iken sepete eklenen: {len(stokta_yok):,} (%{len(stokta_yok)/len(gecerli)*100:.2f} tümünden)")
print(f"  Bunların dönüşüm oranı: %{stokta_yok['donustu_mu'].mean()*100:.2f}")
print(f"Stokta VAR iken sepete eklenen: {len(stokta_var):,}")
print(f"  Bunların dönüşüm oranı: %{stokta_var['donustu_mu'].mean()*100:.2f}")

fark_kat = (stokta_var['donustu_mu'].mean() / stokta_yok['donustu_mu'].mean()) if stokta_yok['donustu_mu'].mean() > 0 else float('inf')
print(f"\nStokta olan ürünlerin dönüşüm oranı, stokta olmayanın {fark_kat:.1f} katı")

zaman_duyarli_stok.to_csv("outputs/addtocart_stok_analizi.csv", index=False)
print("\nKaydedildi -> outputs/addtocart_stok_analizi.csv")

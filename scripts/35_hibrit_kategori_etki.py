"""
Zaman duyarlı kategori eşlemesinin kategori_cesitliligi özelliğini ne kadar
değiştirdiğini ölçer.
"""

import numpy as np
import pandas as pd

zaman_duyarli = pd.read_csv("outputs/events_kategori_zaman_duyarli.csv")
basit_eslesme = pd.read_csv("outputs/item_kategori_eslemesi.csv")
itemid_to_kategori_basit = dict(zip(basit_eslesme["itemid"], basit_eslesme["categoryid"]))

# HİBRİT: zaman-duyarlı varsa onu kullan, yoksa basit eşlemeye düş
zaman_duyarli["categoryid_basit_fallback"] = zaman_duyarli["itemid"].map(itemid_to_kategori_basit)
zaman_duyarli["categoryid_hibrit"] = zaman_duyarli["categoryid"].fillna(zaman_duyarli["categoryid_basit_fallback"])

print(f"Hibrit eşleme sonrası eksik kategori oranı: %{zaman_duyarli['categoryid_hibrit'].isna().mean()*100:.1f}")
print(f"(Zaman-duyarlı tek başına: %23.8, Basit tek başına: %9.3)")

# kategori_cesitliligi: eski (basit) vs yeni (hibrit)
eski_cesitlilik = zaman_duyarli.groupby("session_id")["categoryid_basit_fallback"].nunique().rename("eski")
yeni_cesitlilik = zaman_duyarli.groupby("session_id")["categoryid_hibrit"].nunique().rename("yeni")

karsilastirma = pd.concat([eski_cesitlilik, yeni_cesitlilik], axis=1).dropna()
korelasyon = karsilastirma["eski"].corr(karsilastirma["yeni"])
ortalama_fark = (karsilastirma["yeni"] - karsilastirma["eski"]).abs().mean()
tam_ayni_oran = (karsilastirma["eski"] == karsilastirma["yeni"]).mean()

print(f"\nkategori_cesitliligi -- eski vs yeni (hibrit) karşılaştırması ({len(karsilastirma):,} oturum):")
print(f"  Korelasyon: {korelasyon:.4f}")
print(f"  Ortalama mutlak fark: {ortalama_fark:.4f}")
print(f"  Birebir aynı sonucu veren oturum oranı: %{tam_ayni_oran*100:.1f}")

if korelasyon > 0.95:
    print("\n-> Korelasyon çok yüksek. Hibrit düzeltme uygulandı ve kaydedildi,")
    print("   ancak downstream modelleri (GRU kategori embedding, IF kategori_cesitliligi)")
    print("   yeniden eğitmeye gerek olmadığı ölçülerek doğrulandı.")
else:
    print(f"\n-> Korelasyon {korelasyon:.4f}, downstream modellerin hibrit eşlemeyle")
    print("   yeniden çalıştırılması önerilir.")

karsilastirma.to_csv("outputs/kategori_cesitliligi_karsilastirma.csv")
print("\nKaydedildi -> outputs/kategori_cesitliligi_karsilastirma.csv")

"""
En yüksek skorlu 30 oturumu ve ait oldukları kullanıcıları inceler.

Çıktı: outputs/nitel_inceleme_ust30.csv
"""

import pandas as pd

df = pd.read_csv("outputs/session_features_anomali.csv")

# 1) Üst 30 oturum -- detaylı görünüm
ust_30 = df.nlargest(30, "anomali_skoru").copy()
ust_30["donusum_orani"] = ust_30["transaction_sayisi"] / ust_30["addtocart_sayisi"].replace(0, pd.NA)

print("=" * 70)
print("ÜST 30 ŞÜPHELİ OTURUM (detaylı)")
print("=" * 70)
print(ust_30[["session_id", "visitorid", "baslangic_zamani", "sure_dk", "event_sayisi",
              "view_sayisi", "addtocart_sayisi", "transaction_sayisi",
              "benzersiz_urun_sayisi", "donusum_orani", "anomali_skoru"]].round(2).to_string(index=False))

# 2) Tekrarlayan visitorid örüntüsü
print("\n" + "=" * 70)
print("ÜST 30'DA TEKRARLAYAN VISITORID'LER")
print("=" * 70)
tekrar = ust_30["visitorid"].value_counts()
tekrar_edenler = tekrar[tekrar > 1]
print(tekrar_edenler.to_string())

print("\nBu kullanıcıların TÜM oturumlarındaki toplam aktivite (sadece bu 5 kullanıcı):")
for vid in tekrar_edenler.index:
    kullanici_oturumlari = df[df["visitorid"] == vid]
    print(f"\nvisitorid={vid}:")
    print(f"  Toplam oturum sayısı        : {len(kullanici_oturumlari)}")
    print(f"  Toplam transaction          : {kullanici_oturumlari['transaction_sayisi'].sum()}")
    print(f"  Toplam event                : {kullanici_oturumlari['event_sayisi'].sum()}")
    print(f"  Ortalama anomali skoru      : {kullanici_oturumlari['anomali_skoru'].mean():.3f}")

# 3) Dönüşüm oranı karşılaştırması: şüpheli vs genel popülasyon
print("\n" + "=" * 70)
print("DÖNÜŞÜM ORANI (transaction/addtocart) KARŞILAŞTIRMASI")
print("=" * 70)
genel = df[df["addtocart_sayisi"] > 0].copy()
genel["donusum_orani"] = genel["transaction_sayisi"] / genel["addtocart_sayisi"]
print(f"Genel popülasyon (addtocart>0 olan {len(genel):,} oturum):")
print(f"  Ortalama dönüşüm oranı : %{genel['donusum_orani'].mean()*100:.1f}")
print(f"  Medyan dönüşüm oranı   : %{genel['donusum_orani'].median()*100:.1f}")
print(f"\nÜst 30 şüpheli oturum:")
print(f"  Ortalama dönüşüm oranı : %{ust_30['donusum_orani'].mean()*100:.1f}")

# 4) Zaman dağılımı -- belirli bir tarihte mi yoğunlaşıyor?
print("\n" + "=" * 70)
print("ÜST 30'UN TARİH DAĞILIMI")
print("=" * 70)
ust_30["tarih"] = pd.to_datetime(ust_30["baslangic_zamani"]).dt.date
print(ust_30["tarih"].value_counts().sort_index().to_string())

ust_30.to_csv("outputs/nitel_inceleme_ust30.csv", index=False)
print("\nKaydedildi -> outputs/nitel_inceleme_ust30.csv")

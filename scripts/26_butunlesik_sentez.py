"""
Satın alma örneklerinin ne kadarının şüpheli oturum ve kullanıcılardan geldiğini ölçer.
"""

import pandas as pd

egitim = pd.read_pickle("outputs/gru_egitim_verisi.pkl")
anomali = pd.read_csv("outputs/session_features_anomali_final.csv")

# session_id bazında anomali bilgisini eğitim verisine bağla
egitim = egitim.merge(anomali[["session_id", "anomali_skoru", "if_anomali_mi"]],
                       on="session_id", how="left")

print(f"Toplam prefix örneği: {len(egitim):,}")
print(f"'if_anomali_mi' bilgisi eşleşmeyen (2+ event olmayan session_features'tan gelen): "
      f"{egitim['if_anomali_mi'].isna().sum()}")

# 1) Etiket=1 (satın alma) örneklerinin ne kadarı IF-şüpheli oturumlardan geliyor?
pozitif = egitim[egitim["etiket"] == 1]
negatif = egitim[egitim["etiket"] == 0]

pozitif_supheli_orani = pozitif["if_anomali_mi"].mean()
negatif_supheli_orani = negatif["if_anomali_mi"].mean()

print("\n" + "=" * 60)
print("ETİKET vs ANOMALİ İŞARETİ İLİŞKİSİ")
print("=" * 60)
print(f"Pozitif (satın alma) örneklerde IF-şüpheli oranı: %{pozitif_supheli_orani*100:.2f}")
print(f"Negatif örneklerde IF-şüpheli oranı              : %{negatif_supheli_orani*100:.2f}")
print(f"Oran farkı (kaç kat)                             : {pozitif_supheli_orani/negatif_supheli_orani:.1f}x")

# 2) Bilinen 5 şüpheli kullanıcının katkısı
SUPHELI_VISITORID = [1150086, 861299, 757355, 350566, 684514, 890980, 152963, 530559, 76757, 994820]
egitim_supheli_kullanicidan = egitim[egitim["visitorid"].isin(SUPHELI_VISITORID)]

print(f"\nBilinen 10 tekrarlayan şüpheli kullanıcıdan gelen TOPLAM prefix örneği: "
      f"{len(egitim_supheli_kullanicidan):,} (%{len(egitim_supheli_kullanicidan)/len(egitim)*100:.2f} toplam veri)")
print(f"Bunların etiket dağılımı:")
print(egitim_supheli_kullanicidan["etiket"].value_counts(normalize=True).round(4).to_string())
print(f"\n(Karşılaştırma -- genel veri etiket dağılımı: {egitim['etiket'].value_counts(normalize=True).round(4).to_dict()})")

pozitif_kac_supheli_kullanicidan = (pozitif["visitorid"].isin(SUPHELI_VISITORID)).sum()
print(f"\nTüm pozitif (satın alma) örneklerin {pozitif_kac_supheli_kullanicidan:,}/{len(pozitif):,} "
      f"(%{pozitif_kac_supheli_kullanicidan/len(pozitif)*100:.2f}) tanesi sadece bu 10 kullanıcıdan geliyor.")

# 3) "Temiz" veriyle hızlı bir kıyas: bu kullanıcılar çıkarılırsa etiket oranı nasıl değişir?
egitim_temiz = egitim[~egitim["visitorid"].isin(SUPHELI_VISITORID)]
print(f"\nBu kullanıcılar çıkarılınca pozitif oran: %{egitim['etiket'].mean()*100:.2f} -> "
      f"%{egitim_temiz['etiket'].mean()*100:.2f}")

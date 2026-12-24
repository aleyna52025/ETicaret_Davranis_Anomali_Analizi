"""
Tip A tespitini iyileştirir: event_hizi yalnızca 2+ event'li oturumlarda hesaplanır
ve tekil_urun_orani özelliği eklenir.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_score, recall_score

RNG = np.random.default_rng(42)

df = pd.read_csv("outputs/session_features.csv")
SUPHELI_VISITORID = [1150086, 861299, 757355, 350566, 684514]
df_temiz = df[~df["visitorid"].isin(SUPHELI_VISITORID)].copy()

# 1) Düzeltilmiş özellikler
def ozellik_ekle(d):
    d = d.copy()
    d["event_hizi"] = np.where(
        d["event_sayisi"] > 1,
        d["event_sayisi"] / np.maximum(d["sure_dk"], 1 / 60),  # çoklu event'te 1sn taban makul
        0.0  # tek event'te "hız" kavramı anlamsız -> sinyal yok
    )
    d["tekil_urun_orani"] = d["benzersiz_urun_sayisi"] / d["event_sayisi"]
    return d

df_temiz = ozellik_ekle(df_temiz)

print("Düzeltilmiş event_hizi dağılımı:")
print(df_temiz["event_hizi"].describe().round(2).to_string())
print(f"\nevent_hizi=0 olan oturum oranı (tek event'likler): %{(df_temiz['event_hizi']==0).mean()*100:.1f}")

# 2) Sentetik anomaliler (aynı Tip A / Tip B, düzeltilmiş özelliklerle)
N_TIP_A, N_TIP_B = 500, 500

event_sayisi_a = RNG.integers(50, 300, N_TIP_A)
sure_dk_a = RNG.uniform(1, 10, N_TIP_A)
benzersiz_urun_a = (event_sayisi_a * RNG.uniform(0.7, 1.0, N_TIP_A)).astype(int)
addtocart_a = RNG.integers(0, 5, N_TIP_A)
transaction_a = np.zeros(N_TIP_A, dtype=int)
view_a = event_sayisi_a - addtocart_a - transaction_a
tip_a = pd.DataFrame({
    "event_sayisi": event_sayisi_a, "sure_dk": sure_dk_a,
    "benzersiz_urun_sayisi": benzersiz_urun_a, "view_sayisi": view_a,
    "addtocart_sayisi": addtocart_a, "transaction_sayisi": transaction_a,
})
tip_a["senaryo"] = "hizli_tarama_botu"

event_sayisi_b = RNG.integers(50, 250, N_TIP_B)
sure_dk_b = RNG.uniform(100, 700, N_TIP_B)
addtocart_b = RNG.integers(10, 35, N_TIP_B)
transaction_b = (addtocart_b * RNG.uniform(0.7, 1.0, N_TIP_B)).astype(int)
benzersiz_urun_b = (event_sayisi_b * RNG.uniform(0.6, 0.9, N_TIP_B)).astype(int)
view_b = np.maximum(event_sayisi_b - addtocart_b - transaction_b, 0)
tip_b = pd.DataFrame({
    "event_sayisi": event_sayisi_b, "sure_dk": sure_dk_b,
    "benzersiz_urun_sayisi": benzersiz_urun_b, "view_sayisi": view_b,
    "addtocart_sayisi": addtocart_b, "transaction_sayisi": transaction_b,
})
tip_b["senaryo"] = "toplu_satinalma_botu"

sentetik = pd.concat([tip_a, tip_b], ignore_index=True)
sentetik = ozellik_ekle(sentetik)
sentetik["gercek_anomali"] = 1
df_temiz["gercek_anomali"] = 0

tip_a_hiz = sentetik[sentetik["senaryo"] == "hizli_tarama_botu"]["event_hizi"]
print(f"\nTip A düzeltilmiş event_hizi -> min={tip_a_hiz.min():.1f}, max={tip_a_hiz.max():.1f}")
print(f"Gerçek verinin (event_sayisi>1) event_hizi çeyreklikleri:")
print(df_temiz[df_temiz['event_sayisi']>1]['event_hizi'].describe().round(2).to_string())

# 3) Isolation Forest -- genişletilmiş özellik seti
OZELLIKLER = ["event_sayisi", "sure_dk", "benzersiz_urun_sayisi", "view_sayisi",
              "addtocart_sayisi", "transaction_sayisi", "event_hizi", "tekil_urun_orani"]

df_birlesik = pd.concat([df_temiz[OZELLIKLER + ["gercek_anomali"]],
                          sentetik[OZELLIKLER + ["gercek_anomali"]]], ignore_index=True)
X = df_birlesik[OZELLIKLER].fillna(0)
y_true = df_birlesik["gercek_anomali"]

model = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
model.fit(X)
df_birlesik["anomali_skoru"] = -model.decision_function(X)
df_birlesik["if_tahmin"] = (model.predict(X) == -1).astype(int)

# 4) Değerlendirme -- öncekiyle karşılaştırmalı
print("\n" + "=" * 60)
print("DÜZELTME SONRASI DEĞERLENDİRME")
print("=" * 60)
ap = average_precision_score(y_true, df_birlesik["anomali_skoru"])
print(f"Average Precision: {ap:.4f}  (önceki: 0.5683)")

toplam_enjekte = len(sentetik)
sentetik_baslangic = len(df_temiz)
for K in [500, 1000, 2000]:
    ust_k_idx = df_birlesik.nlargest(K, "anomali_skoru").index
    ust_k = df_birlesik.loc[ust_k_idx]
    yakalanan = ust_k["gercek_anomali"].sum()
    sentetik_yakalanan_idx = ust_k_idx[ust_k_idx >= sentetik_baslangic] - sentetik_baslangic
    tip_dagilim = sentetik.iloc[sentetik_yakalanan_idx]["senaryo"].value_counts()
    print(f"\nÜst {K}: {yakalanan}/{toplam_enjekte} yakalandı (recall=%{yakalanan/toplam_enjekte*100:.1f}, "
          f"precision=%{yakalanan/K*100:.1f})")
    print(f"  Tip dağılımı: {tip_dagilim.to_dict()}")

df_birlesik.to_csv("outputs/sentetik_anomali_sonuclari_v2.csv", index=False)
print("\nKaydedildi -> outputs/sentetik_anomali_sonuclari_v2.csv")

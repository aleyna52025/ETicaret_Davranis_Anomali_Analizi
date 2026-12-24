"""
Gerçek veriye iki tür sentetik bot oturumu ekleyip modelin bunları ayırt edip
edemediğini ölçer.

Tip A: hızlı tarama botu (çok event, çok kısa süre)
Tip B: toplu satın alma botu (çok addtocart, yüksek dönüşüm)
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_score, recall_score

RNG = np.random.default_rng(42)

df = pd.read_csv("outputs/session_features.csv")

# 1) Bilinen şüpheli kullanıcıları temiz popülasyondan çıkar
SUPHELI_VISITORID = [1150086, 861299, 757355, 350566, 684514]
df_temiz = df[~df["visitorid"].isin(SUPHELI_VISITORID)].copy()
print(f"Temiz popülasyon: {len(df_temiz):,} oturum (şüpheli 5 kullanıcı çıkarıldı)")

EPSILON_DK = 1 / 60
df_temiz["event_hizi"] = df_temiz["event_sayisi"] / np.maximum(df_temiz["sure_dk"], EPSILON_DK)
df_temiz["gercek_anomali"] = 0

# 2) Sentetik anomali üretimi
N_TIP_A = 500
N_TIP_B = 500

# Tip A: hızlı tarama botu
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
tip_a["event_hizi"] = tip_a["event_sayisi"] / np.maximum(tip_a["sure_dk"], EPSILON_DK)
tip_a["senaryo"] = "hizli_tarama_botu"

# Tip B: toplu satın alma botu (3a'daki gerçek örüntüye benzer)
event_sayisi_b = RNG.integers(50, 250, N_TIP_B)
sure_dk_b = RNG.uniform(100, 700, N_TIP_B)
addtocart_b = RNG.integers(10, 35, N_TIP_B)
transaction_b = (addtocart_b * RNG.uniform(0.7, 1.0, N_TIP_B)).astype(int)
benzersiz_urun_b = (event_sayisi_b * RNG.uniform(0.6, 0.9, N_TIP_B)).astype(int)
view_b = event_sayisi_b - addtocart_b - transaction_b
view_b = np.maximum(view_b, 0)

tip_b = pd.DataFrame({
    "event_sayisi": event_sayisi_b, "sure_dk": sure_dk_b,
    "benzersiz_urun_sayisi": benzersiz_urun_b, "view_sayisi": view_b,
    "addtocart_sayisi": addtocart_b, "transaction_sayisi": transaction_b,
})
tip_b["event_hizi"] = tip_b["event_sayisi"] / np.maximum(tip_b["sure_dk"], EPSILON_DK)
tip_b["senaryo"] = "toplu_satinalma_botu"

sentetik = pd.concat([tip_a, tip_b], ignore_index=True)
sentetik["gercek_anomali"] = 1
sentetik["session_id"] = -1  # sahte, gerçek id ile karışmasın
sentetik["visitorid"] = -1
print(f"Sentetik anomali sayısı: {len(sentetik):,} (Tip A: {N_TIP_A}, Tip B: {N_TIP_B})")

# 3) Birleştir + Isolation Forest'ı yeniden eğit (unsupervised, her zamanki gibi)
OZELLIKLER = ["event_sayisi", "sure_dk", "benzersiz_urun_sayisi",
              "view_sayisi", "addtocart_sayisi", "transaction_sayisi", "event_hizi"]

df_birlesik = pd.concat([df_temiz[OZELLIKLER + ["gercek_anomali"]],
                          sentetik[OZELLIKLER + ["gercek_anomali"]]], ignore_index=True)
X = df_birlesik[OZELLIKLER].fillna(0)
y_true = df_birlesik["gercek_anomali"]

model = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
model.fit(X)
df_birlesik["anomali_skoru"] = -model.decision_function(X)
df_birlesik["if_tahmin"] = (model.predict(X) == -1).astype(int)

# 4) Değerlendirme
print("\n" + "=" * 60)
print("SENTETİK ENJEKSİYON DEĞERLENDİRMESİ")
print("=" * 60)

ap = average_precision_score(y_true, df_birlesik["anomali_skoru"])
print(f"Average Precision (eşiksiz, sıralama kalitesi): {ap:.4f}")
print("(1.0 = mükemmel sıralama, rastgele bir sıralamada bu değer ~injection oranına yakın çıkar)")

print(f"\nIsolation Forest'ın kendi ('auto') eşiğine göre:")
print(f"  Precision: {precision_score(y_true, df_birlesik['if_tahmin']):.4f}")
print(f"  Recall   : {recall_score(y_true, df_birlesik['if_tahmin']):.4f}")

toplam_enjekte = len(sentetik)
for K in [500, 1000, 2000]:
    ust_k = df_birlesik.nlargest(K, "anomali_skoru")
    yakalanan = ust_k["gercek_anomali"].sum()
    print(f"\nÜst {K} (skora göre): {yakalanan}/{toplam_enjekte} sentetik anomali yakalandı "
          f"(recall=%{yakalanan/toplam_enjekte*100:.1f}, precision=%{yakalanan/K*100:.1f})")

# tip bazlı recall (üst 1000 içinde)
ust_1000 = df_birlesik.nlargest(1000, "anomali_skoru").copy()
sentetik_idx_map = sentetik.reset_index(drop=True)
sentetik_baslangic = len(df_temiz)
ust_1000_sentetik_indeksleri = ust_1000.index[ust_1000.index >= sentetik_baslangic] - sentetik_baslangic
if len(ust_1000_sentetik_indeksleri) > 0:
    yakalanan_senaryolar = sentetik.iloc[ust_1000_sentetik_indeksleri]["senaryo"].value_counts()
    print(f"\nÜst 1000 içindeki yakalanan sentetik örneklerin tip dağılımı:")
    print(yakalanan_senaryolar.to_string())
    print(f"\n(Referans: enjekte edilen dağılım -> hizli_tarama_botu: {N_TIP_A}, toplu_satinalma_botu: {N_TIP_B})")

df_birlesik.to_csv("outputs/sentetik_anomali_sonuclari.csv", index=False)
print("\nKaydedildi -> outputs/sentetik_anomali_sonuclari.csv")

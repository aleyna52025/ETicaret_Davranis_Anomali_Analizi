"""
Anomali özelliklerine kategori_cesitliligi'ni (oturumdaki benzersiz kategori sayısı)
ekler ve sentetik testi tekrarlar.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

RNG = np.random.default_rng(42)

# 1) Oturum başına kategori çeşitliliği hesapla
kategori_eslesme = pd.read_csv("outputs/item_kategori_eslemesi.csv")
itemid_to_kategori = dict(zip(kategori_eslesme["itemid"], kategori_eslesme["categoryid"]))

df_events = pd.read_csv("outputs/events_with_sessions.csv")
df_events["categoryid"] = df_events["itemid"].map(itemid_to_kategori)
kategori_cesitliligi = df_events.groupby("session_id")["categoryid"].nunique().rename("kategori_cesitliligi")

df = pd.read_csv("outputs/session_features.csv")
df = df.merge(kategori_cesitliligi, on="session_id", how="left")
df["kategori_cesitliligi"] = df["kategori_cesitliligi"].fillna(0)

print("kategori_cesitliligi dağılımı:")
print(df["kategori_cesitliligi"].describe().round(2).to_string())

SUPHELI_VISITORID = [1150086, 861299, 757355, 350566, 684514]
df_temiz = df[~df["visitorid"].isin(SUPHELI_VISITORID)].copy()

def ozellik_ekle(d, kategori_bilgisi_var=True):
    d = d.copy()
    d["event_hizi"] = np.where(d["event_sayisi"] > 1, d["event_sayisi"] / np.maximum(d["sure_dk"], 1/60), 0.0)
    d["event_hizi_log"] = np.log1p(d["event_hizi"])
    d["tekil_urun_orani"] = d["benzersiz_urun_sayisi"] / d["event_sayisi"]
    return d

df_temiz = ozellik_ekle(df_temiz)

# 2) Sentetik anomaliler -- Tip A'ya kategori çeşitliliği ekliyoruz
#    (gerçek bot senaryosu: sistematik olarak MANY farklı kategoriyi tarar)
N_TIP_A, N_TIP_B = 500, 500

event_sayisi_a = RNG.integers(50, 300, N_TIP_A)
sure_dk_a = RNG.uniform(1, 10, N_TIP_A)
benzersiz_urun_a = (event_sayisi_a * RNG.uniform(0.7, 1.0, N_TIP_A)).astype(int)
addtocart_a = RNG.integers(0, 5, N_TIP_A)
transaction_a = np.zeros(N_TIP_A, dtype=int)
view_a = event_sayisi_a - addtocart_a - transaction_a
# Tip A: sistematik tarama -> kategori çeşitliliği yüksek (benzersiz ürünün çoğu farklı kategoride)
kategori_cesitliligi_a = (benzersiz_urun_a * RNG.uniform(0.4, 0.8, N_TIP_A)).astype(int).clip(min=1)
tip_a = pd.DataFrame({
    "event_sayisi": event_sayisi_a, "sure_dk": sure_dk_a,
    "benzersiz_urun_sayisi": benzersiz_urun_a, "view_sayisi": view_a,
    "addtocart_sayisi": addtocart_a, "transaction_sayisi": transaction_a,
    "kategori_cesitliligi": kategori_cesitliligi_a,
})
tip_a["senaryo"] = "hizli_tarama_botu"

event_sayisi_b = RNG.integers(50, 250, N_TIP_B)
sure_dk_b = RNG.uniform(100, 700, N_TIP_B)
addtocart_b = RNG.integers(10, 35, N_TIP_B)
transaction_b = (addtocart_b * RNG.uniform(0.7, 1.0, N_TIP_B)).astype(int)
benzersiz_urun_b = (event_sayisi_b * RNG.uniform(0.6, 0.9, N_TIP_B)).astype(int)
view_b = np.maximum(event_sayisi_b - addtocart_b - transaction_b, 0)
# Tip B: toplu alıcı -> genelde daha az kategori (belirli ürün gruplarına odaklı alım)
kategori_cesitliligi_b = (benzersiz_urun_b * RNG.uniform(0.1, 0.3, N_TIP_B)).astype(int).clip(min=1)
tip_b = pd.DataFrame({
    "event_sayisi": event_sayisi_b, "sure_dk": sure_dk_b,
    "benzersiz_urun_sayisi": benzersiz_urun_b, "view_sayisi": view_b,
    "addtocart_sayisi": addtocart_b, "transaction_sayisi": transaction_b,
    "kategori_cesitliligi": kategori_cesitliligi_b,
})
tip_b["senaryo"] = "toplu_satinalma_botu"

sentetik = pd.concat([tip_a, tip_b], ignore_index=True)
sentetik = ozellik_ekle(sentetik)
sentetik["gercek_anomali"] = 1
df_temiz["gercek_anomali"] = 0

# 3) Isolation Forest -- kategori_cesitliligi dahil
OZELLIKLER = ["event_sayisi", "sure_dk", "benzersiz_urun_sayisi", "view_sayisi",
              "addtocart_sayisi", "transaction_sayisi", "event_hizi_log",
              "tekil_urun_orani", "kategori_cesitliligi"]

df_birlesik = pd.concat([df_temiz[OZELLIKLER + ["gercek_anomali"]],
                          sentetik[OZELLIKLER + ["gercek_anomali"]]], ignore_index=True)
X = df_birlesik[OZELLIKLER].fillna(0)
y_true = df_birlesik["gercek_anomali"]

model = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
model.fit(X)
df_birlesik["anomali_skoru"] = -model.decision_function(X)

print("\n" + "=" * 60)
print("KATEGORİ ÇEŞİTLİLİĞİ EKLENMİŞ DEĞERLENDİRME")
print("=" * 60)
ap = average_precision_score(y_true, df_birlesik["anomali_skoru"])
print(f"Average Precision: {ap:.4f}  (önceki en iyi -- log1p: 0.6769)")

toplam_enjekte = len(sentetik)
sentetik_baslangic = len(df_temiz)
for K in [500, 1000, 2000]:
    ust_k_idx = df_birlesik.nlargest(K, "anomali_skoru").index
    ust_k = df_birlesik.loc[ust_k_idx]
    yakalanan = ust_k["gercek_anomali"].sum()
    sentetik_yakalanan_idx = ust_k_idx[ust_k_idx >= sentetik_baslangic] - sentetik_baslangic
    tip_dagilim = sentetik.iloc[sentetik_yakalanan_idx]["senaryo"].value_counts()
    print(f"\nÜst {K}: {yakalanan}/{toplam_enjekte} yakalandı (recall=%{yakalanan/toplam_enjekte*100:.1f})")
    print(f"  Tip dağılımı: {tip_dagilim.to_dict()}")

# gerçek veri üzerinde nihai model + kayıt
model_gercek = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
X_gercek = df_temiz[OZELLIKLER].fillna(0)
# not: df_temiz burada şüpheli 5 kullanıcı çıkarılmış hali; tam veri için ayrı çalıştırılabilir
print("\n(Not: tam veri seti üzerindeki nihai model, rapor scriptinde ayrıca çalıştırılacak)")

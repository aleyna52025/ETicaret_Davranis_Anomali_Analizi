"""
Isolation Forest'ı 5 seed ile eğitip skor sıralamasının ve ilk 30 listesinin
ne kadar değiştiğini ölçer.
"""

import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest

BASLANGIC = time.time()
SEEDLER = [42, 43, 44, 45, 46]
ODAK_VISITORID = 1150086  # nitel incelemede ve leave-one-out'ta tutarlı en şüpheli kullanıcı

# --- script 25 ile birebir aynı veri hazırlığı ---
kategori_eslesme = pd.read_csv("outputs/item_kategori_eslemesi.csv")
itemid_to_kategori = dict(zip(kategori_eslesme["itemid"], kategori_eslesme["categoryid"]))

df_events = pd.read_csv("outputs/events_with_sessions.csv")
df_events["categoryid"] = df_events["itemid"].map(itemid_to_kategori)
kategori_cesitliligi = df_events.groupby("session_id")["categoryid"].nunique().rename("kategori_cesitliligi")

df = pd.read_csv("outputs/session_features.csv")
df = df.merge(kategori_cesitliligi, on="session_id", how="left")
df["kategori_cesitliligi"] = df["kategori_cesitliligi"].fillna(0)

df["event_hizi"] = np.where(df["event_sayisi"] > 1, df["event_sayisi"] / np.maximum(df["sure_dk"], 1/60), 0.0)
df["event_hizi_log"] = np.log1p(df["event_hizi"])
df["tekil_urun_orani"] = df["benzersiz_urun_sayisi"] / df["event_sayisi"]

OZELLIKLER = ["event_sayisi", "sure_dk", "benzersiz_urun_sayisi", "view_sayisi",
              "addtocart_sayisi", "transaction_sayisi", "event_hizi_log",
              "tekil_urun_orani", "kategori_cesitliligi"]
X = df[OZELLIKLER].fillna(0)

# --- her seed için ayrı model eğit ---
skor_sutunlari = {}
ust30_setleri = {}
odak_persentil = {}

for seed in SEEDLER:
    t0 = time.time()
    model = IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1)
    model.fit(X)
    skorlar = -model.decision_function(X)
    skor_sutunlari[seed] = skorlar
    df[f"skor_seed{seed}"] = skorlar

    ust30 = set(df.nlargest(30, f"skor_seed{seed}")["session_id"])
    ust30_setleri[seed] = ust30

    # visitorid=1150086'nın oturumlarının persentil sıralaması (bu seed'de)
    persentil_tum = pd.Series(skorlar).rank(pct=True).values
    odak_maske = (df["visitorid"] == ODAK_VISITORID).values
    odak_persentil[seed] = persentil_tum[odak_maske].mean()

    print(f"seed={seed} tamamlandı ({time.time()-t0:.1f}sn) - "
          f"visitorid={ODAK_VISITORID} ort. persentil: %{odak_persentil[seed]*100:.2f}")

# --- 1) Üst-30 örtüşmesi (referans: seed=42) ---
print("\n" + "=" * 70)
print("1) ÜST-30 ŞÜPHELİ OTURUM LİSTESİ - SEED'LER ARASI ÖRTÜŞME")
print("=" * 70)
referans = ust30_setleri[42]
for seed in SEEDLER:
    ortak = len(referans & ust30_setleri[seed])
    print(f"seed=42 vs seed={seed}: {ortak}/30 örtüşme (Jaccard={ortak/(60-ortak):.3f})" if seed != 42
          else f"seed=42 (referans)")

tum_ustler = set.union(*ust30_setleri.values())
her_seedde_var = set.intersection(*ust30_setleri.values())
print(f"\n5 seed'in TAMAMINDA üst-30'a giren oturum sayısı: {len(her_seedde_var)}/30")
print(f"En az 1 seed'de üst-30'a giren toplam benzersiz oturum sayısı: {len(tum_ustler)}")

# --- 2) Spearman rank korelasyonu (tüm oturumlar) ---
print("\n" + "=" * 70)
print("2) ANOMALİ SKORU SIRALAMASININ SEED'LER ARASI SPEARMAN KORELASYONU")
print("=" * 70)
for seed in SEEDLER:
    if seed == 42:
        continue
    rho, p = spearmanr(skor_sutunlari[42], skor_sutunlari[seed])
    print(f"seed=42 vs seed={seed}: Spearman rho={rho:.4f} (p<0.001 varsayılabilir, n=1.76M)")

# --- 3) Odak kullanıcının persentil kararlılığı ---
print("\n" + "=" * 70)
print(f"3) visitorid={ODAK_VISITORID} ORTALAMA PERSENTİL - SEED'LER ARASI")
print("=" * 70)
persentil_degerleri = np.array(list(odak_persentil.values()))
for seed, p in odak_persentil.items():
    print(f"seed={seed}: %{p*100:.2f}")
print(f"\nOrtalama: %{persentil_degerleri.mean()*100:.2f} ± %{persentil_degerleri.std()*100:.2f}")
print(f"Min-Max aralık: %{persentil_degerleri.min()*100:.2f} - %{persentil_degerleri.max()*100:.2f}")

# --- sonuçları kaydet ---
ozet = pd.DataFrame({
    "seed": SEEDLER,
    "ust30_orneklem_ile_ortusme_referans42": [len(referans & ust30_setleri[s]) for s in SEEDLER],
    f"visitorid_{ODAK_VISITORID}_ort_persentil": [odak_persentil[s] for s in SEEDLER],
})
ozet.to_csv("outputs/isolation_forest_seed_kararliligi.csv", index=False)
print("\nÖzet kaydedildi -> outputs/isolation_forest_seed_kararliligi.csv")
print(f"\nToplam süre: {(time.time()-BASLANGIC)/60:.1f} dk")

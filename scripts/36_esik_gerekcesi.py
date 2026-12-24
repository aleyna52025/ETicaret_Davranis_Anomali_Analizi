"""
Isolation Forest için F1-optimal eşiği sentetik veriden türetir ve gerçek veriye uygular.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve, f1_score

RNG = np.random.default_rng(42)

kategori_eslesme = pd.read_csv("outputs/item_kategori_eslemesi.csv")
itemid_to_kategori = dict(zip(kategori_eslesme["itemid"], kategori_eslesme["categoryid"]))
df_events = pd.read_csv("outputs/events_with_sessions.csv")
df_events["categoryid"] = df_events["itemid"].map(itemid_to_kategori)
kategori_cesitliligi = df_events.groupby("session_id")["categoryid"].nunique().rename("kategori_cesitliligi")

df = pd.read_csv("outputs/session_features.csv")
df = df.merge(kategori_cesitliligi, on="session_id", how="left")
df["kategori_cesitliligi"] = df["kategori_cesitliligi"].fillna(0)
SUPHELI_10 = [1150086, 861299, 757355, 350566, 684514, 152963, 530559, 890980, 76757, 994820]
df_temiz = df[~df["visitorid"].isin(SUPHELI_10)].copy()

def ozellik_ekle(d):
    d = d.copy()
    d["event_hizi"] = np.where(d["event_sayisi"] > 1, d["event_sayisi"] / np.maximum(d["sure_dk"], 1/60), 0.0)
    d["event_hizi_log"] = np.log1p(d["event_hizi"])
    d["tekil_urun_orani"] = d["benzersiz_urun_sayisi"] / d["event_sayisi"]
    return d

df_temiz = ozellik_ekle(df_temiz)

N_TIP_A, N_TIP_B = 500, 500
event_sayisi_a = RNG.integers(50, 300, N_TIP_A)
sure_dk_a = RNG.uniform(1, 10, N_TIP_A)
benzersiz_urun_a = (event_sayisi_a * RNG.uniform(0.7, 1.0, N_TIP_A)).astype(int)
addtocart_a = RNG.integers(0, 5, N_TIP_A)
transaction_a = np.zeros(N_TIP_A, dtype=int)
view_a = event_sayisi_a - addtocart_a - transaction_a
kategori_cesitliligi_a = (benzersiz_urun_a * RNG.uniform(0.4, 0.8, N_TIP_A)).astype(int).clip(min=1)
tip_a = pd.DataFrame({"event_sayisi": event_sayisi_a, "sure_dk": sure_dk_a, "benzersiz_urun_sayisi": benzersiz_urun_a,
                       "view_sayisi": view_a, "addtocart_sayisi": addtocart_a, "transaction_sayisi": transaction_a,
                       "kategori_cesitliligi": kategori_cesitliligi_a})

event_sayisi_b = RNG.integers(50, 250, N_TIP_B)
sure_dk_b = RNG.uniform(100, 700, N_TIP_B)
addtocart_b = RNG.integers(10, 35, N_TIP_B)
transaction_b = (addtocart_b * RNG.uniform(0.7, 1.0, N_TIP_B)).astype(int)
benzersiz_urun_b = (event_sayisi_b * RNG.uniform(0.6, 0.9, N_TIP_B)).astype(int)
view_b = np.maximum(event_sayisi_b - addtocart_b - transaction_b, 0)
kategori_cesitliligi_b = (benzersiz_urun_b * RNG.uniform(0.1, 0.3, N_TIP_B)).astype(int).clip(min=1)
tip_b = pd.DataFrame({"event_sayisi": event_sayisi_b, "sure_dk": sure_dk_b, "benzersiz_urun_sayisi": benzersiz_urun_b,
                       "view_sayisi": view_b, "addtocart_sayisi": addtocart_b, "transaction_sayisi": transaction_b,
                       "kategori_cesitliligi": kategori_cesitliligi_b})

sentetik = pd.concat([tip_a, tip_b], ignore_index=True)
sentetik = ozellik_ekle(sentetik)
sentetik["gercek_anomali"] = 1
df_temiz["gercek_anomali"] = 0

OZELLIKLER = ["event_sayisi", "sure_dk", "benzersiz_urun_sayisi", "view_sayisi",
              "addtocart_sayisi", "transaction_sayisi", "event_hizi_log",
              "tekil_urun_orani", "kategori_cesitliligi"]

df_birlesik = pd.concat([df_temiz[OZELLIKLER + ["gercek_anomali"]], sentetik[OZELLIKLER + ["gercek_anomali"]]], ignore_index=True)
X = df_birlesik[OZELLIKLER].fillna(0)
y_true = df_birlesik["gercek_anomali"]

model = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
model.fit(X)
df_birlesik["anomali_skoru"] = -model.decision_function(X)

# Precision-Recall eğrisi + F1-optimal eşik
precision, recall, esikler = precision_recall_curve(y_true, df_birlesik["anomali_skoru"])
f1_degerleri = 2 * precision * recall / (precision + recall + 1e-12)
en_iyi_idx = np.argmax(f1_degerleri[:-1])  # son eleman esiksiz (recall=0)
en_iyi_esik = esikler[en_iyi_idx]
en_iyi_f1 = f1_degerleri[en_iyi_idx]
en_iyi_precision = precision[en_iyi_idx]
en_iyi_recall = recall[en_iyi_idx]

print(f"F1-optimal eşik (sentetik veriden türetildi): {en_iyi_esik:.4f}")
print(f"Bu eşikte: F1={en_iyi_f1:.4f}, Precision={en_iyi_precision:.4f}, Recall={en_iyi_recall:.4f}")

# birkaç farklı eşiği de gösterelim (rapor için)
print("\nPR eğrisinden örnek noktalar:")
for hedef_recall in [0.3, 0.5, 0.7, 0.9]:
    idx = np.argmin(np.abs(recall - hedef_recall))
    print(f"  recall≈{recall[idx]:.2f} -> precision={precision[idx]:.3f}, eşik={esikler[min(idx, len(esikler)-1)]:.4f}")

# Bu eşiği GERÇEK veriye uygula
df_gercek = ozellik_ekle(df)  # şüpheli kullanıcılar dahil TÜM veri
X_gercek = df_gercek[OZELLIKLER].fillna(0)
df_gercek["anomali_skoru"] = -model.decision_function(X_gercek)
df_gercek["f1_optimal_anomali_mi"] = (df_gercek["anomali_skoru"] >= en_iyi_esik).astype(int)

isaretlenen = df_gercek["f1_optimal_anomali_mi"].sum()
print(f"\nF1-optimal eşiğe göre gerçek veride işaretlenen oturum sayısı: {isaretlenen:,} (%{isaretlenen/len(df_gercek)*100:.3f})")
print(f"(Karşılaştırma: IF'in kendi 'auto' eşiği %11.36 işaretliyordu -- çok daha kaba)")
print(f"(Karşılaştırma: keyfi 'üst %0.1' seçimimiz {int(len(df_gercek)*0.001):,} oturum işaretliyordu)")

df_gercek[["session_id", "visitorid", "anomali_skoru", "f1_optimal_anomali_mi"]].to_csv(
    "outputs/f1_optimal_esik_sonuclari.csv", index=False)
print("\nKaydedildi -> outputs/f1_optimal_esik_sonuclari.csv")

"""
Yanlış alarmın daha maliyetli olduğu durum için F0.5-optimal eşiği türetir.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve, fbeta_score

RNG = np.random.default_rng(42)
SUPHELI_10 = [1150086, 861299, 757355, 350566, 684514, 152963, 530559, 890980, 76757, 994820]

kategori_eslesme = pd.read_csv("outputs/item_kategori_eslemesi.csv")
itemid_to_kategori = dict(zip(kategori_eslesme["itemid"], kategori_eslesme["categoryid"]))
df_events = pd.read_csv("outputs/events_with_sessions.csv")
df_events["categoryid"] = df_events["itemid"].map(itemid_to_kategori)
kategori_cesitliligi = df_events.groupby("session_id")["categoryid"].nunique().rename("kategori_cesitliligi")

df = pd.read_csv("outputs/session_features.csv")
df = df.merge(kategori_cesitliligi, on="session_id", how="left")
df["kategori_cesitliligi"] = df["kategori_cesitliligi"].fillna(0)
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

# F1 vs F0.5 (precision-öncelikli) eşik karşılaştırması
precision, recall, esikler = precision_recall_curve(y_true, df_birlesik["anomali_skoru"])

f1ler = 2 * precision * recall / (precision + recall + 1e-12)
en_iyi_f1_idx = np.argmax(f1ler[:-1])

beta = 0.5  # precision'a 2x agirlik (Fbeta formulunde beta<1 -> precision onceliği)
f05ler = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + 1e-12)
en_iyi_f05_idx = np.argmax(f05ler[:-1])

print("=" * 60)
print("F1-OPTIMAL vs F0.5-OPTIMAL (PRECISION-ÖNCELİKLİ) EŞİK KARŞILAŞTIRMASI")
print("=" * 60)
print(f"F1-optimal  : eşik={esikler[en_iyi_f1_idx]:.4f}, Precision={precision[en_iyi_f1_idx]:.4f}, "
      f"Recall={recall[en_iyi_f1_idx]:.4f}, F1={f1ler[en_iyi_f1_idx]:.4f}")
print(f"F0.5-optimal: eşik={esikler[en_iyi_f05_idx]:.4f}, Precision={precision[en_iyi_f05_idx]:.4f}, "
      f"Recall={recall[en_iyi_f05_idx]:.4f}, F0.5={f05ler[en_iyi_f05_idx]:.4f}")

df_gercek = ozellik_ekle(df)
X_gercek = df_gercek[OZELLIKLER].fillna(0)
df_gercek["anomali_skoru"] = -model.decision_function(X_gercek)

for isim, esik in [("F1-optimal", esikler[en_iyi_f1_idx]), ("F0.5-optimal (precision-öncelikli)", esikler[en_iyi_f05_idx])]:
    isaretlenen = (df_gercek["anomali_skoru"] >= esik).sum()
    print(f"\n{isim} eşiğe göre gerçek veride işaretlenen: {isaretlenen:,} (%{isaretlenen/len(df_gercek)*100:.4f})")

print("\nYORUM: Precision-öncelikli (F0.5) eşik, daha YÜKSEK bir skor gerektirdiği için")
print("daha AZ oturum işaretler ama işaretlenenlerin doğruluğu daha yüksektir --")
print("gerçek müşteriyi yanlışlıkla 'bot' işaretleme riskini azaltan iş-odaklı bir seçim.")

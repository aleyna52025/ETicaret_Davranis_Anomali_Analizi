"""
Nihai Isolation Forest: 9 özellik, 1.76M oturumun tamamı.

Çıktı: outputs/session_features_anomali_final.csv
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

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

model = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
model.fit(X)
df["anomali_skoru"] = -model.decision_function(X)
df["if_anomali_mi"] = (model.predict(X) == -1).astype(int)

print(f"Toplam oturum: {len(df):,}")
print(f"IF 'auto' eşiğine göre işaretlenen: {df['if_anomali_mi'].sum():,} (%{df['if_anomali_mi'].mean()*100:.2f})")

# önceki (script 18) üst-30 listesiyle karşılaştırma
onceki_ust30 = pd.read_csv("outputs/nitel_inceleme_ust30.csv")["session_id"].tolist()
yeni_ust30 = df.nlargest(30, "anomali_skoru")["session_id"].tolist()
ortak = set(onceki_ust30) & set(yeni_ust30)
print(f"\nÖnceki üst-30 ile yeni üst-30 örtüşmesi: {len(ortak)}/30")

print("\n" + "=" * 70)
print("YENİ ÜST 30 ŞÜPHELİ OTURUM (final özellik seti)")
print("=" * 70)
ust_30 = df.nlargest(30, "anomali_skoru")
print(ust_30[["session_id", "visitorid", "event_sayisi", "sure_dk", "benzersiz_urun_sayisi",
              "addtocart_sayisi", "transaction_sayisi", "kategori_cesitliligi", "anomali_skoru"]]
      .round(2).to_string(index=False))

tekrar = ust_30["visitorid"].value_counts()
print(f"\nTekrarlayan visitorid'ler (üst-30 içinde):")
print(tekrar[tekrar > 1].to_string())

df.to_csv("outputs/session_features_anomali_final.csv", index=False)
print("\nKaydedildi -> outputs/session_features_anomali_final.csv")

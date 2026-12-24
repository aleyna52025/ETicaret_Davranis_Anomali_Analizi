"""
İlk Isolation Forest denemesi (tüm oturumlar). İkili etiket yerine sürekli
anomali skoru kullanılır.

Çıktı: outputs/session_features_anomali.csv
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

df = pd.read_csv("outputs/session_features.csv")
print(f"Toplam oturum: {len(df):,}")

# 1) Özellik hazırlığı
EPSILON_DK = 1 / 60  # 1 saniye -- sure_dk=0 olan oturumlarda bölme patlamasın
df["event_hizi"] = df["event_sayisi"] / np.maximum(df["sure_dk"], EPSILON_DK)

ozellikler = ["event_sayisi", "sure_dk", "benzersiz_urun_sayisi",
              "view_sayisi", "addtocart_sayisi", "transaction_sayisi", "event_hizi"]
X = df[ozellikler].fillna(0)

print("\nÖzellik istatistikleri:")
print(X.describe().round(2).to_string())

# 2) Isolation Forest eğitimi
model = IsolationForest(
    n_estimators=200,
    contamination="auto",
    random_state=42,
    n_jobs=-1,
)
model.fit(X)

# decision_function: DÜŞÜK değer = daha anormal. Sezgisel olması için ters çeviriyoruz:
# yüksek anomali_skoru = daha şüpheli
df["anomali_skoru"] = -model.decision_function(X)
df["if_anomali_mi"] = (model.predict(X) == -1).astype(int)  # sklearn'ün kendi eşiği (referans için)

print(f"\nIsolation Forest'ın kendi eşiğine göre işaretlediği oturum sayısı: {df['if_anomali_mi'].sum():,} "
      f"(%{df['if_anomali_mi'].mean()*100:.2f})")

# 3) Basit baseline (Hafta 2'deki eşik kuralı) ile karşılaştırma
esik_basit = df["event_sayisi"].quantile(0.999)  # üst %0.1 (Hafta 2 ile aynı mantık)
df["basit_supheli_mi"] = (df["event_sayisi"] >= esik_basit).astype(int)

# İki yöntemin üst %0.1'lik dilimlerinin örtüşmesine bakalım
n_ust = int(len(df) * 0.001)
if_ust = set(df.nlargest(n_ust, "anomali_skoru")["session_id"])
basit_ust = set(df.nlargest(n_ust, "event_sayisi")["session_id"])
ortusme = len(if_ust & basit_ust) / n_ust

print(f"\nÜst %0.1'lik dilimde (n={n_ust}) iki yöntemin örtüşmesi: %{ortusme*100:.1f}")
print("(Düşük örtüşme = Isolation Forest, tek değişkenli eşiğin kaçırdığı çok değişkenli örüntüleri yakalıyor demektir)")

# 4) En şüpheli 25 oturum -- nitel inceleme için
print("\n" + "=" * 60)
print("EN ŞÜPHELİ 25 OTURUM (nitel inceleme için)")
print("=" * 60)
en_supheli = df.nlargest(25, "anomali_skoru")[
    ["session_id", "visitorid", "event_sayisi", "sure_dk", "benzersiz_urun_sayisi",
     "addtocart_sayisi", "transaction_sayisi", "event_hizi", "anomali_skoru"]
]
print(en_supheli.round(2).to_string(index=False))

df.to_csv("outputs/session_features_anomali.csv", index=False)
print("\nKaydedildi -> outputs/session_features_anomali.csv")

"""
visitorid=1150086 dışarıda bırakılarak tasarlanan Tip B senaryosuyla, bu kullanıcının
gerçek oturumlarının nasıl sıralandığına bakar.

Not: Kullanıcı yalnızca sentetik senaryonun tasarımından çıkarılır; oturumları
Isolation Forest'ın eğitildiği veride kalır.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

RNG = np.random.default_rng(42)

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

# 1) Tip B parametrelerini SADECE diğer 4 kullanıcıdan çıkar (1150086 HARİÇ)
DIGER_4_KULLANICI = [861299, 757355, 350566, 684514]
GIZLI_TEST_KULLANICI = 1150086

diger_4_oturumlar = df[df["visitorid"].isin(DIGER_4_KULLANICI) & (df["addtocart_sayisi"] > 0)]
print(f"Diğer 4 kullanıcının addtocart>0 olan oturum sayısı: {len(diger_4_oturumlar)}")
print("\nBu kullanıcıların gerçek istatistikleri (Tip B parametreleri BUNDAN türetilecek):")
istatistikler = diger_4_oturumlar[["event_sayisi", "sure_dk", "addtocart_sayisi", "transaction_sayisi", "benzersiz_urun_sayisi"]].describe()
print(istatistikler.round(1).to_string())

# min-max aralıklarını al (1150086'ya hiç bakmadan)
e_min, e_max = diger_4_oturumlar["event_sayisi"].quantile([0.1, 0.9])
s_min, s_max = diger_4_oturumlar["sure_dk"].quantile([0.1, 0.9])
a_min, a_max = diger_4_oturumlar["addtocart_sayisi"].quantile([0.1, 0.9])
donusum_min, donusum_max = 0.6, 0.95  # gözlemlenen yüksek dönüşüm aralığı (genel gözlemden, spesifik kullanıcıdan değil)

print(f"\nTip B için türetilen aralıklar (1150086 KULLANILMADI):")
print(f"  event_sayisi: {e_min:.0f}-{e_max:.0f}")
print(f"  sure_dk: {s_min:.0f}-{s_max:.0f}")
print(f"  addtocart_sayisi: {a_min:.0f}-{a_max:.0f}")

# 2) Sentetik Tip B üretimi (bu parametrelerle)
N_TIP_B = 500
event_sayisi_b = RNG.integers(int(e_min), int(e_max)+1, N_TIP_B)
sure_dk_b = RNG.uniform(s_min, s_max, N_TIP_B)
addtocart_b = RNG.integers(int(a_min), int(a_max)+1, N_TIP_B)
transaction_b = (addtocart_b * RNG.uniform(donusum_min, donusum_max, N_TIP_B)).astype(int)
benzersiz_urun_b = (event_sayisi_b * RNG.uniform(0.6, 0.9, N_TIP_B)).astype(int)
view_b = np.maximum(event_sayisi_b - addtocart_b - transaction_b, 0)
kategori_cesitliligi_b = (benzersiz_urun_b * RNG.uniform(0.1, 0.3, N_TIP_B)).astype(int).clip(min=1)

sentetik = pd.DataFrame({
    "event_sayisi": event_sayisi_b, "sure_dk": sure_dk_b,
    "benzersiz_urun_sayisi": benzersiz_urun_b, "view_sayisi": view_b,
    "addtocart_sayisi": addtocart_b, "transaction_sayisi": transaction_b,
    "kategori_cesitliligi": kategori_cesitliligi_b,
})
sentetik["event_hizi"] = np.where(sentetik["event_sayisi"]>1, sentetik["event_sayisi"]/np.maximum(sentetik["sure_dk"],1/60), 0.0)
sentetik["event_hizi_log"] = np.log1p(sentetik["event_hizi"])
sentetik["tekil_urun_orani"] = sentetik["benzersiz_urun_sayisi"] / sentetik["event_sayisi"]

# 3) Isolation Forest'ı TÜM gerçek veriyle eğit (1150086 dahil -- unsupervised, etiket kullanmıyor)
OZELLIKLER = ["event_sayisi", "sure_dk", "benzersiz_urun_sayisi", "view_sayisi",
              "addtocart_sayisi", "transaction_sayisi", "event_hizi_log",
              "tekil_urun_orani", "kategori_cesitliligi"]

df_ile_sentetik = pd.concat([df[OZELLIKLER], sentetik[OZELLIKLER]], ignore_index=True)
model = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
model.fit(df_ile_sentetik[OZELLIKLER].fillna(0))

df["anomali_skoru"] = -model.decision_function(df[OZELLIKLER].fillna(0))

# 4) 1150086'nın GERÇEK oturumları nerede sıralanıyor?
df["skor_yuzdelik"] = df["anomali_skoru"].rank(pct=True)

gizli_kullanici_oturumlari = df[df["visitorid"] == GIZLI_TEST_KULLANICI]
print(f"\n{'='*60}")
print(f"visitorid={GIZLI_TEST_KULLANICI} (Tip B tasarımında kullanılmadı)")
print(f"{'='*60}")
print(f"Toplam oturum sayısı: {len(gizli_kullanici_oturumlari)}")
print(f"Ortalama anomali skoru yüzdelik dilimi: %{gizli_kullanici_oturumlari['skor_yuzdelik'].mean()*100:.1f}")
print(f"Üst %1'de olan oturum sayısı: {(gizli_kullanici_oturumlari['skor_yuzdelik']>=0.99).sum()}/{len(gizli_kullanici_oturumlari)}")
print(f"Üst %5'te olan oturum sayısı: {(gizli_kullanici_oturumlari['skor_yuzdelik']>=0.95).sum()}/{len(gizli_kullanici_oturumlari)}")
print(f"\n(Referans: rastgele bir oturumun üst %1'de olma ihtimali %1'dir)")

addtocart_yapmis = gizli_kullanici_oturumlari[gizli_kullanici_oturumlari["addtocart_sayisi"]>0]
print(f"\nSadece addtocart>0 olan oturumlarında (n={len(addtocart_yapmis)}):")
print(f"Ortalama anomali skoru yüzdelik dilimi: %{addtocart_yapmis['skor_yuzdelik'].mean()*100:.1f}")
print(f"Üst %1'de olan oturum sayısı: {(addtocart_yapmis['skor_yuzdelik']>=0.99).sum()}/{len(addtocart_yapmis)}")

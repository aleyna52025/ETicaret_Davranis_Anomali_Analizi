"""
Script 27'deki testi 10 şüpheli kullanıcının her biri için tekrarlar.

Not: Kullanıcılar yalnızca sentetik senaryonun tasarımından çıkarılır, model eğitiminden
değil. Sıradan oturumlarla karşılaştırma için bkz. script 44.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

RNG_SEED = 42
SUPHELI_10 = [1150086, 861299, 757355, 350566, 684514, 152963, 530559, 890980, 76757, 994820]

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

sonuclar = []
for gizli_kullanici in SUPHELI_10:
    RNG = np.random.default_rng(RNG_SEED)
    diger_9 = [v for v in SUPHELI_10 if v != gizli_kullanici]
    diger_9_oturumlar = df[df["visitorid"].isin(diger_9) & (df["addtocart_sayisi"] > 0)]

    if len(diger_9_oturumlar) < 5:
        print(f"visitorid={gizli_kullanici}: diğer 9'da yeterli veri yok, atlanıyor")
        continue

    e_min, e_max = diger_9_oturumlar["event_sayisi"].quantile([0.1, 0.9])
    s_min, s_max = diger_9_oturumlar["sure_dk"].quantile([0.1, 0.9])
    a_min, a_max = diger_9_oturumlar["addtocart_sayisi"].quantile([0.1, 0.9])
    e_min, e_max = max(int(e_min), 3), max(int(e_max), int(e_min) + 5)
    a_min, a_max = max(int(a_min), 1), max(int(a_max), int(a_min) + 2)

    N_TIP_B = 500
    event_sayisi_b = RNG.integers(e_min, e_max + 1, N_TIP_B)
    sure_dk_b = RNG.uniform(max(s_min, 0.5), max(s_max, 5), N_TIP_B)
    addtocart_b = RNG.integers(a_min, a_max + 1, N_TIP_B)
    transaction_b = (addtocart_b * RNG.uniform(0.6, 0.95, N_TIP_B)).astype(int)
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

    df_ile_sentetik = pd.concat([df[OZELLIKLER], sentetik[OZELLIKLER]], ignore_index=True)
    model = IsolationForest(n_estimators=200, contamination="auto", random_state=42, n_jobs=-1)
    model.fit(df_ile_sentetik[OZELLIKLER].fillna(0))

    df_skor = df.copy()
    df_skor["anomali_skoru"] = -model.decision_function(df[OZELLIKLER].fillna(0))
    df_skor["skor_yuzdelik"] = df_skor["anomali_skoru"].rank(pct=True)

    gizli_oturumlar = df_skor[df_skor["visitorid"] == gizli_kullanici]
    addtocart_yapmis = gizli_oturumlar[gizli_oturumlar["addtocart_sayisi"] > 0]

    sonuc = {
        "visitorid": gizli_kullanici,
        "toplam_oturum": len(gizli_oturumlar),
        "ort_yuzdelik_tumu": gizli_oturumlar["skor_yuzdelik"].mean(),
        "addtocart_oturum_sayisi": len(addtocart_yapmis),
        "ort_yuzdelik_addtocart": addtocart_yapmis["skor_yuzdelik"].mean() if len(addtocart_yapmis) > 0 else np.nan,
        "ust_1yuzde_orani_addtocart": (addtocart_yapmis["skor_yuzdelik"] >= 0.99).mean() if len(addtocart_yapmis) > 0 else np.nan,
    }
    sonuclar.append(sonuc)
    print(f"visitorid={gizli_kullanici}: ort_yuzdelik(tumu)=%{sonuc['ort_yuzdelik_tumu']*100:.1f}, "
          f"ort_yuzdelik(addtocart>0)=%{sonuc['ort_yuzdelik_addtocart']*100 if not np.isnan(sonuc['ort_yuzdelik_addtocart']) else float('nan'):.1f}, "
          f"ust%1(addtocart>0)=%{sonuc['ust_1yuzde_orani_addtocart']*100 if not np.isnan(sonuc['ust_1yuzde_orani_addtocart']) else float('nan'):.1f}")

sonuclar_df = pd.DataFrame(sonuclar)
print("\n" + "=" * 60)
print("10 KULLANICI ÜZERİNDE LEAVE-ONE-OUT ÖZET")
print("=" * 60)
print(sonuclar_df.round(3).to_string(index=False))
print(f"\nOrtalama yüzdelik dilim (addtocart>0 oturumlarda), 10 kullanıcı üzerinden: "
      f"%{sonuclar_df['ort_yuzdelik_addtocart'].mean()*100:.1f}")
print("(Sıradan sepetli oturumlarla karşılaştırma için: script 44)")

sonuclar_df.to_csv("outputs/leave_one_out_10_kullanici.csv", index=False)
print("\nKaydedildi -> outputs/leave_one_out_10_kullanici.csv")

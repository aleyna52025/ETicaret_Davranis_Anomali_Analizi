"""
10 şüpheli kullanıcının anomali skorlarını diğer kullanıcıların oturumlarıyla karşılaştırır.
Sepete ekleme içeren oturumlar genel olarak yüksek skor aldığı için, şüpheli kullanıcıların
yüzdelik dilimi tek başına değil bu referansla birlikte yorumlanmalıdır.

Girdi: outputs/session_features_anomali_final.csv (script 25)
"""

import pandas as pd

SUPHELI_10 = [1150086, 861299, 757355, 350566, 684514, 152963, 530559, 890980, 76757, 994820]

df = pd.read_csv("outputs/session_features_anomali_final.csv",
                 usecols=["visitorid", "addtocart_sayisi", "transaction_sayisi", "anomali_skoru"])
df["yuzdelik"] = df["anomali_skoru"].rank(pct=True)

supheli = df["visitorid"].isin(SUPHELI_10)
sepetli = df["addtocart_sayisi"] > 0
satin_alma = df["transaction_sayisi"] > 0

gruplar = {
    "10 şüpheli - tüm oturumlar": supheli,
    "10 şüpheli - sepetli oturumlar": supheli & sepetli,
    "Diğer kullanıcılar - sepetli oturumlar": ~supheli & sepetli,
    "Diğer kullanıcılar - satın almalı oturumlar": ~supheli & satin_alma,
}

tablo = pd.DataFrame({
    isim: {
        "oturum": int(maske.sum()),
        "ort_yuzdelik": round(df.loc[maske, "yuzdelik"].mean() * 100, 1),
        "ust_%1_orani": round((df.loc[maske, "yuzdelik"] >= 0.99).mean() * 100, 1),
    }
    for isim, maske in gruplar.items()
}).T
tablo["oturum"] = tablo["oturum"].astype(int)
print(tablo.to_string())

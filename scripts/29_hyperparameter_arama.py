"""
GRU için 6 konfigürasyonluk rastgele hiperparametre araması (validation F1'e göre).

Çıktı: outputs/en_iyi_hiperparametreler.json
"""

import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.metrics import f1_score

RNG = np.random.default_rng(7)  # arama uzayını örneklemek için ayrı bir seed

SUPHELI_VISITORID = [1150086, 861299, 757355, 350566, 684514, 152963, 530559, 890980, 76757, 994820]

# 1) Veri hazırlığı (v7 ile birebir aynı pipeline)
kategori_eslesme = pd.read_csv("outputs/item_kategori_eslemesi.csv")
itemid_to_kategori = dict(zip(kategori_eslesme["itemid"], kategori_eslesme["categoryid"]))
df_events = pd.read_csv("outputs/events_with_sessions.csv")
df_oturum = pd.read_csv("outputs/session_features.csv")
gecerli_session_id = df_oturum[df_oturum["event_sayisi"] > 1]["session_id"]
df_events = df_events[df_events["session_id"].isin(gecerli_session_id)].copy()
df_events = df_events.sort_values(["session_id", "timestamp", "orijinal_sira"])
EVENT_KODU = {"view": 0, "addtocart": 1, "transaction": 2}
df_events["event_kod"] = df_events["event"].map(EVENT_KODU)

kayitlar = []
for session_id, grup in df_events.groupby("session_id", sort=False):
    event_kodlari = grup["event_kod"].tolist()
    item_idler = grup["itemid"].tolist()
    visitorid = grup["visitorid"].iloc[0]
    n = len(event_kodlari)
    t = None
    for idx, kod in enumerate(event_kodlari):
        if kod == 2:
            t = idx
            break
    max_uzunluk, etiket = (t, 1) if t is not None else (n - 1, 0)
    for uzunluk in range(1, max_uzunluk + 1):
        kayitlar.append({"session_id": session_id, "visitorid": visitorid, "prefix_uzunluk": uzunluk,
                          "event_dizisi": event_kodlari[:uzunluk], "item_dizisi": item_idler[:uzunluk], "etiket": etiket})

df_egitim = pd.DataFrame(kayitlar)
df_egitim = df_egitim.merge(df_oturum[["session_id", "baslangic_ts"]], on="session_id", how="left")
kesme_1 = df_egitim["baslangic_ts"].quantile(0.70)
kesme_2 = df_egitim["baslangic_ts"].quantile(0.85)
df_egitim["split"] = np.where(df_egitim["baslangic_ts"] <= kesme_1, "train",
                        np.where(df_egitim["baslangic_ts"] <= kesme_2, "val", "test"))
supheli_maske = df_egitim["visitorid"].isin(SUPHELI_VISITORID)
df_egitim = df_egitim[~(supheli_maske & (df_egitim["split"] != "test"))].reset_index(drop=True)

train_df = df_egitim[df_egitim["split"] == "train"].reset_index(drop=True)
val_df = df_egitim[df_egitim["split"] == "val"].reset_index(drop=True)
print(f"Train: {len(train_df):,} | Val: {len(val_df):,}")

tum_kategoriler = sorted(set(itemid_to_kategori.values()))
kategori_to_idx = {kat: idx + 2 for idx, kat in enumerate(tum_kategoriler)}
KATEGORI_VOCAB_BOYUTU = len(tum_kategoriler) + 2

def item_dizisini_kategoriye_kodla(dizi):
    return [kategori_to_idx.get(itemid_to_kategori.get(itemid, -1), 1) for itemid in dizi]

class OturumDataset(Dataset):
    def __init__(self, dataframe):
        self.event_diziler = dataframe["event_dizisi"].tolist()
        self.item_diziler = dataframe["item_dizisi"].tolist()
        self.etiketler = dataframe["etiket"].tolist()
    def __len__(self): return len(self.event_diziler)
    def __getitem__(self, idx):
        event_dizi = [kod + 1 for kod in self.event_diziler[idx]]
        kategori_dizi = item_dizisini_kategoriye_kodla(self.item_diziler[idx])
        return (torch.tensor(event_dizi, dtype=torch.long), torch.tensor(kategori_dizi, dtype=torch.long), self.etiketler[idx])

def collate_fn(batch):
    event_diziler, kategori_diziler, etiketler = zip(*batch)
    uzunluklar = torch.tensor([len(d) for d in event_diziler], dtype=torch.long)
    return (pad_sequence(event_diziler, batch_first=True, padding_value=0),
            pad_sequence(kategori_diziler, batch_first=True, padding_value=0),
            uzunluklar, torch.tensor(etiketler, dtype=torch.float32))

BATCH_SIZE = 512
train_loader = DataLoader(OturumDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(OturumDataset(val_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

class GRU_Ayarlanabilir(nn.Module):
    def __init__(self, event_embed, kategori_embed, gizli_boyutu, dropout_orani,
                 event_vocab=3, kategori_vocab=KATEGORI_VOCAB_BOYUTU):
        super().__init__()
        self.event_embedding = nn.Embedding(event_vocab, event_embed, padding_idx=0)
        self.kategori_embedding = nn.Embedding(kategori_vocab, kategori_embed, padding_idx=0)
        self.gru = nn.GRU(event_embed + kategori_embed, gizli_boyutu, batch_first=True)
        self.dropout = nn.Dropout(dropout_orani)
        self.fc = nn.Linear(gizli_boyutu, 1)
    def forward(self, event_dizi, kategori_dizi, uzunluklar):
        e = self.event_embedding(event_dizi)
        k = self.kategori_embedding(kategori_dizi)
        birlesik = torch.cat([e, k], dim=-1)
        paketli = pack_padded_sequence(birlesik, uzunluklar.cpu(), batch_first=True, enforce_sorted=False)
        _, son_gizli = self.gru(paketli)
        return self.fc(self.dropout(son_gizli.squeeze(0))).squeeze(-1)

def degerlendir(model, loader, kayip_fn):
    model.eval()
    tahminler, etiketler_list = [], []
    with torch.no_grad():
        for event_dizi, kategori_dizi, uzunluklar, etiket in loader:
            logit = model(event_dizi, kategori_dizi, uzunluklar)
            tahmin = (torch.sigmoid(logit) >= 0.5).float()
            tahminler.extend(tahmin.tolist())
            etiketler_list.extend(etiket.tolist())
    return f1_score(etiketler_list, tahminler, zero_division=0)

# 2) Arama uzayından rastgele 6 konfigürasyon örnekle
ARAMA_UZAYI = {
    "event_embed": [8, 16, 32],
    "kategori_embed": [8, 16, 32],
    "gizli_boyutu": [32, 64, 128],
    "dropout_orani": [0.1, 0.3, 0.5],
    "lr": [5e-4, 1e-3, 2e-3],
}
N_KONFIG = 6
konfigler = []
for _ in range(N_KONFIG):
    konfigler.append({k: RNG.choice(v).item() if hasattr(RNG.choice(v), "item") else RNG.choice(v)
                       for k, v in ARAMA_UZAYI.items()})

sonuclar = []
for i, konfig in enumerate(konfigler, 1):
    torch.manual_seed(42)
    print(f"\n{'='*60}\nKonfig {i}/{N_KONFIG}: {konfig}\n{'='*60}")
    model = GRU_Ayarlanabilir(int(konfig["event_embed"]), int(konfig["kategori_embed"]),
                               int(konfig["gizli_boyutu"]), float(konfig["dropout_orani"]))
    pos_oran = train_df["etiket"].mean()
    pos_weight = torch.tensor((1 - pos_oran) / pos_oran, dtype=torch.float32)
    kayip_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(konfig["lr"]))

    en_iyi_val_f1_bu_konfig = -1
    for epoch in range(1, 3):  # hız için 2 epoch
        model.train()
        baslangic = time.time()
        for event_dizi, kategori_dizi, uzunluklar, etiket in train_loader:
            optimizer.zero_grad()
            kayip = kayip_fn(model(event_dizi, kategori_dizi, uzunluklar), etiket)
            kayip.backward()
            optimizer.step()
        val_f1 = degerlendir(model, val_loader, kayip_fn)
        print(f"  Epoch {epoch}: val_F1={val_f1:.4f} ({time.time()-baslangic:.1f}sn)")
        en_iyi_val_f1_bu_konfig = max(en_iyi_val_f1_bu_konfig, val_f1)

    sonuclar.append({**konfig, "val_f1": en_iyi_val_f1_bu_konfig})

sonuclar_df = pd.DataFrame(sonuclar).sort_values("val_f1", ascending=False)
print("\n" + "=" * 60)
print("ARAMA SONUÇLARI (val_F1'e göre sıralı)")
print("=" * 60)
print(sonuclar_df.round(4).to_string(index=False))

en_iyi = sonuclar_df.iloc[0].to_dict()
print(f"\nEN İYİ KONFİGÜRASYON: {en_iyi}")

with open("outputs/en_iyi_hiperparametreler.json", "w") as f:
    json.dump(en_iyi, f, indent=2)
sonuclar_df.to_csv("outputs/hyperparameter_arama_sonuclari.csv", index=False)
print("\nKaydedildi -> outputs/en_iyi_hiperparametreler.json, outputs/hyperparameter_arama_sonuclari.csv")

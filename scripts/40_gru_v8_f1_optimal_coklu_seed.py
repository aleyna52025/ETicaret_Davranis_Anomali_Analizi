"""
GRU v8: validation'dan türetilen F1-optimal eşikle eğitim ve test.

Kullanım: python scripts/40_gru_v8_f1_optimal_coklu_seed.py SEED   (42-46 için ayrı ayrı)
Sonuçlar outputs/gru_v8_coklu_seed_f1opt.csv dosyasına eklenir; baştan başlarken bu dosyayı silin.
"""

import sys
import os
import copy
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                              precision_recall_curve)

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
torch.manual_seed(SEED)
np.random.seed(SEED)

def f1_optimal_esik(y_true, y_skor):
    precision, recall, esikler = precision_recall_curve(y_true, y_skor)
    f1ler = 2 * precision * recall / (precision + recall + 1e-12)
    en_iyi_idx = np.argmax(f1ler[:-1])
    return esikler[en_iyi_idx]

with open("outputs/en_iyi_hiperparametreler.json") as f:
    KONFIG = json.load(f)
print(f"Kullanılan konfigürasyon: {KONFIG}, seed={SEED}")

SUPHELI_VISITORID = [1150086, 861299, 757355, 350566, 684514, 152963, 530559, 890980, 76757, 994820]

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
test_df = df_egitim[df_egitim["split"] == "test"].reset_index(drop=True)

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
g = torch.Generator(); g.manual_seed(SEED)
train_loader = DataLoader(OturumDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, generator=g)
val_loader = DataLoader(OturumDataset(val_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(OturumDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

class GRU_Final(nn.Module):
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

model = GRU_Final(int(KONFIG["event_embed"]), int(KONFIG["kategori_embed"]),
                   int(KONFIG["gizli_boyutu"]), float(KONFIG["dropout_orani"]))
pos_oran = train_df["etiket"].mean()
pos_weight = torch.tensor((1 - pos_oran) / pos_oran, dtype=torch.float32)
kayip_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=float(KONFIG["lr"]))

def skor_hesapla(loader):
    model.eval()
    skorlar, etiketler_list = [], []
    with torch.no_grad():
        for event_dizi, kategori_dizi, uzunluklar, etiket in loader:
            logit = model(event_dizi, kategori_dizi, uzunluklar)
            skorlar.extend(torch.sigmoid(logit).tolist())
            etiketler_list.extend(etiket.tolist())
    return np.array(skorlar), np.array(etiketler_list)

def val_f1_hizli(loader):
    """Checkpoint seçimi için hızlı val_F1 (0.5 sabit -- sadece epoch'lar arası KIYASLAMA amaçlı,
    her epoch icin ayrı ayrı F1-optimal esik türetmek gereksiz yavaşlık yaratır)."""
    skorlar, etiketler = skor_hesapla(loader)
    tahmin = (skorlar >= 0.5).astype(int)
    return f1_score(etiketler, tahmin, zero_division=0)

EPOCH_SAYISI = 4
en_iyi_val_f1, en_iyi_agirliklar, en_iyi_epoch = -1, None, None
for epoch in range(1, EPOCH_SAYISI + 1):
    model.train()
    baslangic = time.time()
    for event_dizi, kategori_dizi, uzunluklar, etiket in train_loader:
        optimizer.zero_grad()
        kayip = kayip_fn(model(event_dizi, kategori_dizi, uzunluklar), etiket)
        kayip.backward()
        optimizer.step()
    val_f1 = val_f1_hizli(val_loader)
    print(f"Epoch {epoch}/{EPOCH_SAYISI} - val_F1(0.5 esik): {val_f1:.4f} - süre: {time.time()-baslangic:.1f}sn")
    if val_f1 > en_iyi_val_f1:
        en_iyi_val_f1, en_iyi_agirliklar, en_iyi_epoch = val_f1, copy.deepcopy(model.state_dict()), epoch

model.load_state_dict(en_iyi_agirliklar)

# F1-OPTIMAL EŞİK: validation skorlarından türetilir (bu seed'in KENDİ modeli için)
val_skor, val_etiket = skor_hesapla(val_loader)
esik = f1_optimal_esik(val_etiket, val_skor)
print(f"Bu seed için validation'dan türetilen F1-optimal eşik: {esik:.4f}")

test_skor, test_etiket = skor_hesapla(test_loader)
test_tahmin = (test_skor >= esik).astype(int)
test_f1 = f1_score(test_etiket, test_tahmin, zero_division=0)

print(f"\nSEED={SEED} SONUÇ (en iyi epoch {en_iyi_epoch}, F1-optimal eşik={esik:.4f}):")
print(f"Accuracy : {accuracy_score(test_etiket, test_tahmin):.4f}")
print(f"Precision: {precision_score(test_etiket, test_tahmin, zero_division=0):.4f}")
print(f"Recall   : {recall_score(test_etiket, test_tahmin, zero_division=0):.4f}")
print(f"F1-score : {test_f1:.4f}")

satir = pd.DataFrame([{
    "seed": SEED, "esik": esik, "accuracy": accuracy_score(test_etiket, test_tahmin),
    "precision": precision_score(test_etiket, test_tahmin, zero_division=0),
    "recall": recall_score(test_etiket, test_tahmin, zero_division=0), "f1": test_f1,
}])
dosya = "outputs/gru_v8_coklu_seed_f1opt.csv"
if os.path.exists(dosya):
    satir.to_csv(dosya, mode="a", header=False, index=False)
else:
    satir.to_csv(dosya, index=False)

if SEED == 42:
    pd.DataFrame({"etiket": test_etiket, "gru_v8_skor": test_skor, "gru_v8_tahmin": test_tahmin}).to_csv(
        "outputs/gru_v8_test_tahminleri_f1opt.csv", index=False)
    print("\nseed=42 test skorları kaydedildi -> outputs/gru_v8_test_tahminleri_f1opt.csv")

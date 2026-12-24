"""
GRU v2: event tipine ürün kimliği (itemid) embedding'i ekler.
Train'de 5'ten az geçen ürünler UNK sayılır.
"""

import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

torch.manual_seed(42)

# 1) Veri + item vocab
df = pd.read_pickle("outputs/gru_egitim_verisi.pkl")
train_df = df[df["split"] == "train"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)

MIN_GECME_SAYISI = 5
frekans = {}
for dizi in train_df["item_dizisi"]:
    for itemid in dizi:
        frekans[itemid] = frekans.get(itemid, 0) + 1

sik_gorulen_urunler = [itemid for itemid, sayi in frekans.items() if sayi >= MIN_GECME_SAYISI]
# 0 = padding, 1 = UNK, 2.. = gerçek ürünler
itemid_to_idx = {itemid: idx + 2 for idx, itemid in enumerate(sik_gorulen_urunler)}
ITEM_VOCAB_BOYUTU = len(sik_gorulen_urunler) + 2

toplam_gorulen_ozgün_urun = len(frekans)
kapsanan_event_orani = sum(sayi for itemid, sayi in frekans.items() if sayi >= MIN_GECME_SAYISI) / sum(frekans.values())
print(f"Train'de görülen özgün ürün sayısı : {toplam_gorulen_ozgün_urun:,}")
print(f"Vocab'a giren ürün sayısı (>={MIN_GECME_SAYISI} kez): {len(sik_gorulen_urunler):,}")
print(f"Vocab boyutu (padding+UNK dahil)   : {ITEM_VOCAB_BOYUTU:,}")
print(f"Bu ürünlerin kapsadığı event oranı : %{kapsanan_event_orani*100:.1f}")
print()

def item_dizisini_kodla(dizi):
    return [itemid_to_idx.get(itemid, 1) for itemid in dizi]  # bulunamazsa UNK=1

# 2) Dataset / DataLoader
class OturumDataset(Dataset):
    def __init__(self, dataframe):
        self.event_diziler = dataframe["event_dizisi"].tolist()
        self.item_diziler = dataframe["item_dizisi"].tolist()
        self.etiketler = dataframe["etiket"].tolist()

    def __len__(self):
        return len(self.event_diziler)

    def __getitem__(self, idx):
        event_dizi = [kod + 1 for kod in self.event_diziler[idx]]   # 0 dolgu için ayrılsın
        item_dizi = item_dizisini_kodla(self.item_diziler[idx])
        return (torch.tensor(event_dizi, dtype=torch.long),
                torch.tensor(item_dizi, dtype=torch.long),
                self.etiketler[idx])

def collate_fn(batch):
    event_diziler, item_diziler, etiketler = zip(*batch)
    uzunluklar = torch.tensor([len(d) for d in event_diziler], dtype=torch.long)
    event_dolgulu = pad_sequence(event_diziler, batch_first=True, padding_value=0)
    item_dolgulu = pad_sequence(item_diziler, batch_first=True, padding_value=0)
    etiketler = torch.tensor(etiketler, dtype=torch.float32)
    return event_dolgulu, item_dolgulu, uzunluklar, etiketler

BATCH_SIZE = 512
train_loader = DataLoader(OturumDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(OturumDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# 3) Model: iki embedding (event-tipi + itemid) birleşip GRU'ya girer
class SatinAlmaGRU_v2(nn.Module):
    def __init__(self, event_vocab=3, item_vocab=ITEM_VOCAB_BOYUTU,
                 event_embed=16, item_embed=32, gizli_boyutu=64):
        super().__init__()
        self.event_embedding = nn.Embedding(event_vocab, event_embed, padding_idx=0)
        self.item_embedding = nn.Embedding(item_vocab, item_embed, padding_idx=0)
        self.gru = nn.GRU(event_embed + item_embed, gizli_boyutu, batch_first=True)
        self.fc = nn.Linear(gizli_boyutu, 1)

    def forward(self, event_dizi, item_dizi, uzunluklar):
        e = self.event_embedding(event_dizi)          # [batch, max_len, event_embed]
        i = self.item_embedding(item_dizi)             # [batch, max_len, item_embed]
        birlesik = torch.cat([e, i], dim=-1)            # [batch, max_len, event_embed+item_embed]
        paketli = pack_padded_sequence(birlesik, uzunluklar.cpu(), batch_first=True, enforce_sorted=False)
        _, son_gizli = self.gru(paketli)
        son_gizli = son_gizli.squeeze(0)
        logit = self.fc(son_gizli).squeeze(-1)
        return logit

model = SatinAlmaGRU_v2()
print(f"Model parametre sayısı: {sum(p.numel() for p in model.parameters()):,}")

pos_oran = train_df["etiket"].mean()
pos_weight = torch.tensor((1 - pos_oran) / pos_oran, dtype=torch.float32)
kayip_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 4) Eğitim
EPOCH_SAYISI = 3
for epoch in range(1, EPOCH_SAYISI + 1):
    model.train()
    baslangic = time.time()
    toplam_kayip = 0.0
    for event_dizi, item_dizi, uzunluklar, etiket in train_loader:
        optimizer.zero_grad()
        logit = model(event_dizi, item_dizi, uzunluklar)
        kayip = kayip_fn(logit, etiket)
        kayip.backward()
        optimizer.step()
        toplam_kayip += kayip.item() * len(etiket)
    ortalama_kayip = toplam_kayip / len(train_df)
    sure = time.time() - baslangic
    print(f"Epoch {epoch}/{EPOCH_SAYISI} - kayıp: {ortalama_kayip:.4f} - süre: {sure:.1f}sn")

# 5) Test değerlendirmesi
model.eval()
tum_tahminler, tum_etiketler = [], []
with torch.no_grad():
    for event_dizi, item_dizi, uzunluklar, etiket in test_loader:
        logit = model(event_dizi, item_dizi, uzunluklar)
        olasilik = torch.sigmoid(logit)
        tahmin = (olasilik >= 0.5).float()
        tum_tahminler.extend(tahmin.tolist())
        tum_etiketler.extend(etiket.tolist())

print("\n" + "=" * 60)
print("TEST SETİ SONUÇLARI (GRU v2 - itemid embedding'li)")
print("=" * 60)
print(f"Accuracy : {accuracy_score(tum_etiketler, tum_tahminler):.4f}")
print(f"Precision: {precision_score(tum_etiketler, tum_tahminler):.4f}")
print(f"Recall   : {recall_score(tum_etiketler, tum_tahminler):.4f}")
print(f"F1-score : {f1_score(tum_etiketler, tum_tahminler):.4f}")
print("\nKarmaşıklık matrisi:")
print(confusion_matrix(tum_etiketler, tum_tahminler))

# --- karşılaştırma tablosunu güncelle ---
karsilastirma = pd.read_csv("outputs/model_karsilastirma.csv", index_col=0)
karsilastirma.loc["GRU v2 (itemid embedding)"] = [
    accuracy_score(tum_etiketler, tum_tahminler),
    precision_score(tum_etiketler, tum_tahminler),
    recall_score(tum_etiketler, tum_tahminler),
    f1_score(tum_etiketler, tum_tahminler),
]
karsilastirma.to_csv("outputs/model_karsilastirma.csv")
print("\nGüncellenmiş karşılaştırma tablosu:")
print(karsilastirma.round(4).to_string())

torch.save(model.state_dict(), "outputs/gru_v2_model.pt")
print("\nModel kaydedildi -> outputs/gru_v2_model.pt")

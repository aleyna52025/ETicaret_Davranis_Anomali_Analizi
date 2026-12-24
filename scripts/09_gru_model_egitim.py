"""
GRU v1: yalnızca event tipi (view/addtocart) dizisini kullanır.
"""

import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

torch.manual_seed(42)

# 1) Veri yükleme ve train/test ayrımı
df = pd.read_pickle("outputs/gru_egitim_verisi.pkl")
train_df = df[df["split"] == "train"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)
print(f"Train: {len(train_df):,} | Test: {len(test_df):,}")

# 2) PyTorch Dataset
#    Not: event kodlarını +1 kaydırıyoruz (0 dolgu için ayrılsın diye)
class OturumDataset(Dataset):
    def __init__(self, dataframe):
        self.diziler = dataframe["event_dizisi"].tolist()
        self.etiketler = dataframe["etiket"].tolist()

    def __len__(self):
        return len(self.diziler)

    def __getitem__(self, idx):
        dizi = [kod + 1 for kod in self.diziler[idx]]  # 0->1 (view), 1->2 (addtocart)
        return torch.tensor(dizi, dtype=torch.long), self.etiketler[idx]

def collate_fn(batch):
    diziler, etiketler = zip(*batch)
    uzunluklar = torch.tensor([len(d) for d in diziler], dtype=torch.long)
    # pad_sequence: farklı uzunluktaki dizileri, batch içindeki en uzununa göre 0 ile doldurur
    dolgulu = pad_sequence(diziler, batch_first=True, padding_value=0)
    etiketler = torch.tensor(etiketler, dtype=torch.float32)
    return dolgulu, uzunluklar, etiketler

BATCH_SIZE = 512
train_loader = DataLoader(OturumDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(OturumDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# Sağlamlık kontrolü: bir batch çekip şeklini gösterelim
ornek_dolgulu, ornek_uzunluk, ornek_etiket = next(iter(train_loader))
print(f"\nBir batch şekli -> dizi: {ornek_dolgulu.shape}, uzunluklar: {ornek_uzunluk.shape}, etiket: {ornek_etiket.shape}")
print(f"İlk örnek (dolgulu): {ornek_dolgulu[0].tolist()}  (gerçek uzunluk: {ornek_uzunluk[0].item()})")

# 3) Model: Embedding -> GRU -> FC
class SatinAlmaGRU(nn.Module):
    def __init__(self, vocab_boyutu=3, embed_boyutu=16, gizli_boyutu=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_boyutu, embed_boyutu, padding_idx=0)
        self.gru = nn.GRU(embed_boyutu, gizli_boyutu, batch_first=True)
        self.fc = nn.Linear(gizli_boyutu, 1)

    def forward(self, dizi, uzunluklar):
        gomulu = self.embedding(dizi)                      # [batch, max_len, embed_boyutu]
        paketli = pack_padded_sequence(gomulu, uzunluklar.cpu(), batch_first=True, enforce_sorted=False)
        _, son_gizli = self.gru(paketli)                    # son_gizli: [1, batch, gizli_boyutu]
        son_gizli = son_gizli.squeeze(0)                    # [batch, gizli_boyutu]
        logit = self.fc(son_gizli).squeeze(-1)               # [batch]
        return logit

model = SatinAlmaGRU()
print(f"\nModel parametre sayısı: {sum(p.numel() for p in model.parameters()):,}")

# 4) Kayıp fonksiyonu (dengesizlik için pos_weight) ve optimizer
pos_oran = train_df["etiket"].mean()
pos_weight = torch.tensor((1 - pos_oran) / pos_oran, dtype=torch.float32)
print(f"pos_weight: {pos_weight.item():.2f}")

kayip_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 5) Eğitim döngüsü
EPOCH_SAYISI = 3

for epoch in range(1, EPOCH_SAYISI + 1):
    model.train()
    baslangic = time.time()
    toplam_kayip = 0.0
    for dizi, uzunluklar, etiket in train_loader:
        optimizer.zero_grad()
        logit = model(dizi, uzunluklar)
        kayip = kayip_fn(logit, etiket)
        kayip.backward()
        optimizer.step()
        toplam_kayip += kayip.item() * len(etiket)
    ortalama_kayip = toplam_kayip / len(train_df)
    sure = time.time() - baslangic
    print(f"Epoch {epoch}/{EPOCH_SAYISI} - kayıp: {ortalama_kayip:.4f} - süre: {sure:.1f}sn")

# 6) Test seti değerlendirmesi
model.eval()
tum_tahminler, tum_etiketler = [], []
with torch.no_grad():
    for dizi, uzunluklar, etiket in test_loader:
        logit = model(dizi, uzunluklar)
        olasilik = torch.sigmoid(logit)
        tahmin = (olasilik >= 0.5).float()
        tum_tahminler.extend(tahmin.tolist())
        tum_etiketler.extend(etiket.tolist())

print("\n" + "=" * 60)
print("TEST SETİ SONUÇLARI (GRU)")
print("=" * 60)
print(f"Accuracy : {accuracy_score(tum_etiketler, tum_tahminler):.4f}")
print(f"F1-score : {f1_score(tum_etiketler, tum_tahminler):.4f}")
print("\nKarmaşıklık matrisi:")
print(confusion_matrix(tum_etiketler, tum_tahminler))
print("\nSınıflandırma raporu:")
print(classification_report(tum_etiketler, tum_tahminler, target_names=["satın almadı", "satın aldı"]))

torch.save(model.state_dict(), "outputs/gru_model.pt")
print("Model kaydedildi -> outputs/gru_model.pt")

"""
Sıralı autoencoder (GRU hücreli encoder-decoder): yeniden inşa hatasını anomali skoru
olarak kullanır. 10 şüpheli kullanıcı eğitimden tamamen çıkarılır.
"""

import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from sklearn.metrics import average_precision_score

torch.manual_seed(42)
RNG = np.random.default_rng(42)

SUPHELI_10 = [1150086, 861299, 757355, 350566, 684514, 152963, 530559, 890980, 76757, 994820]

# 1) Veri hazırlığı: TAM diziler (prefix değil -- unsupervised, leakage riski yok)
kategori_eslesme = pd.read_csv("outputs/item_kategori_eslemesi.csv")
itemid_to_kategori = dict(zip(kategori_eslesme["itemid"], kategori_eslesme["categoryid"]))
tum_kategoriler = sorted(set(itemid_to_kategori.values()))
kategori_to_idx = {kat: idx + 2 for idx, kat in enumerate(tum_kategoriler)}
KATEGORI_VOCAB_BOYUTU = len(tum_kategoriler) + 2

def item_dizisini_kategoriye_kodla(dizi):
    return [kategori_to_idx.get(itemid_to_kategori.get(itemid, -1), 1) for itemid in dizi]

df_events = pd.read_csv("outputs/events_with_sessions.csv")
df_oturum = pd.read_csv("outputs/session_features.csv")
gecerli_session_id = df_oturum[df_oturum["event_sayisi"] > 1]["session_id"]
df_events = df_events[df_events["session_id"].isin(gecerli_session_id)].copy()
df_events = df_events.sort_values(["session_id", "timestamp", "orijinal_sira"])
EVENT_KODU = {"view": 0, "addtocart": 1, "transaction": 2}
df_events["event_kod"] = df_events["event"].map(EVENT_KODU)

kayitlar = []
for session_id, grup in df_events.groupby("session_id", sort=False):
    kayitlar.append({
        "session_id": session_id,
        "visitorid": grup["visitorid"].iloc[0],
        "event_dizisi": grup["event_kod"].tolist(),
        "item_dizisi": grup["itemid"].tolist(),
        "baslangic_ts": grup["timestamp"].iloc[0],
    })
df_tum = pd.DataFrame(kayitlar)

kesme_1 = df_tum["baslangic_ts"].quantile(0.70)
kesme_2 = df_tum["baslangic_ts"].quantile(0.85)
df_tum["split"] = np.where(df_tum["baslangic_ts"] <= kesme_1, "train",
                     np.where(df_tum["baslangic_ts"] <= kesme_2, "val", "test"))

supheli_maske = df_tum["visitorid"].isin(SUPHELI_10)
train_df = df_tum[(df_tum["split"] == "train") & ~supheli_maske].reset_index(drop=True)
val_df = df_tum[(df_tum["split"] == "val") & ~supheli_maske].reset_index(drop=True)
test_df = df_tum[(df_tum["split"] == "test") & ~supheli_maske].reset_index(drop=True)
supheli_df = df_tum[supheli_maske].reset_index(drop=True)  # HİÇ eğitimde kullanılmayacak

print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,} | Şüpheli (held-out): {len(supheli_df):,}")

# 2) Dataset
class DiziDataset(Dataset):
    def __init__(self, dataframe):
        self.event_diziler = dataframe["event_dizisi"].tolist()
        self.item_diziler = dataframe["item_dizisi"].tolist()
    def __len__(self): return len(self.event_diziler)
    def __getitem__(self, idx):
        event_dizi = [kod + 1 for kod in self.event_diziler[idx]]  # 0 dolgu icin
        kategori_dizi = item_dizisini_kategoriye_kodla(self.item_diziler[idx])
        return torch.tensor(event_dizi, dtype=torch.long), torch.tensor(kategori_dizi, dtype=torch.long)

def collate_fn(batch):
    event_diziler, kategori_diziler = zip(*batch)
    uzunluklar = torch.tensor([len(d) for d in event_diziler], dtype=torch.long)
    return (pad_sequence(event_diziler, batch_first=True, padding_value=0),
            pad_sequence(kategori_diziler, batch_first=True, padding_value=0), uzunluklar)

BATCH_SIZE = 256
train_loader = DataLoader(DiziDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(DiziDataset(val_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# 3) Encoder-Decoder GRU Autoencoder
EVENT_EMBED, KATEGORI_EMBED, GIZLI = 16, 32, 64

class DiziAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.event_embedding = nn.Embedding(4, EVENT_EMBED, padding_idx=0)  # 0=pad,1=view,2=addtocart,3=transaction
        self.kategori_embedding = nn.Embedding(KATEGORI_VOCAB_BOYUTU, KATEGORI_EMBED, padding_idx=0)
        girdi_boyutu = EVENT_EMBED + KATEGORI_EMBED
        self.encoder = nn.GRU(girdi_boyutu, GIZLI, batch_first=True)
        self.decoder = nn.GRU(girdi_boyutu, GIZLI, batch_first=True)
        self.event_cikis = nn.Linear(GIZLI, 4)          # 0=pad dahil (pad'i tahmin etmesi cezalandirilmayacak)
        self.kategori_cikis = nn.Linear(GIZLI, KATEGORI_VOCAB_BOYUTU)

    def forward(self, event_dizi, kategori_dizi, uzunluklar):
        e = self.event_embedding(event_dizi)
        k = self.kategori_embedding(kategori_dizi)
        girdi = torch.cat([e, k], dim=-1)

        paketli = pack_padded_sequence(girdi, uzunluklar.cpu(), batch_first=True, enforce_sorted=False)
        _, gizli_durum = self.encoder(paketli)  # gizli_durum: [1, batch, GIZLI] -- "sıkıştırılmış" temsil

        # DECODER GİRDİSİ: bir önceki adımın token'ı (shifted-right), başlangıç=0 (pad/SOS embedding'i, sıfır vektör)
        # Bu, modelin girdiyi doğrudan "kopyalamasını" engeller -- gerçekten gizli_durum'a (bottleneck) bağımlı kalır.
        sifir_baslangic_e = torch.zeros_like(e[:, :1, :])
        sifir_baslangic_k = torch.zeros_like(k[:, :1, :])
        kaydirilmis_e = torch.cat([sifir_baslangic_e, e[:, :-1, :]], dim=1)
        kaydirilmis_k = torch.cat([sifir_baslangic_k, k[:, :-1, :]], dim=1)
        dekoder_girdi = torch.cat([kaydirilmis_e, kaydirilmis_k], dim=-1)

        dekoder_paketli_girdi = pack_padded_sequence(dekoder_girdi, uzunluklar.cpu(), batch_first=True, enforce_sorted=False)
        dekoder_paketli, _ = self.decoder(dekoder_paketli_girdi, gizli_durum)
        dekoder_cikti, _ = pad_packed_sequence(dekoder_paketli, batch_first=True)

        event_tahmin = self.event_cikis(dekoder_cikti)        # [batch, max_len, 3]
        kategori_tahmin = self.kategori_cikis(dekoder_cikti)  # [batch, max_len, KATEGORI_VOCAB]
        return event_tahmin, kategori_tahmin

model = DiziAutoencoder()
print(f"Model parametre sayısı: {sum(p.numel() for p in model.parameters()):,}")

# padding_idx=0 olan pozisyonlar loss'a katılmasın diye ignore_index=0
kayip_event = nn.CrossEntropyLoss(ignore_index=0)
kayip_kategori = nn.CrossEntropyLoss(ignore_index=0)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def rekonstruksiyon_hatasi_hesapla(event_dizi, kategori_dizi, uzunluklar, model):
    """Her oturum için ORTALAMA (uzunluğa göre normalize) reconstruction loss döndürür."""
    model.eval()
    with torch.no_grad():
        event_tahmin, kategori_tahmin = model(event_dizi, kategori_dizi, uzunluklar)
        # her pozisyon için ayrı ayrı kayıp (reduction='none'), sonra maskeleyip oturum başına ortalama al
        event_kayip = nn.functional.cross_entropy(
            event_tahmin.reshape(-1, 4), event_dizi.reshape(-1), ignore_index=0, reduction="none"
        ).reshape(event_dizi.shape)
        kategori_kayip = nn.functional.cross_entropy(
            kategori_tahmin.reshape(-1, KATEGORI_VOCAB_BOYUTU), kategori_dizi.reshape(-1), ignore_index=0, reduction="none"
        ).reshape(kategori_dizi.shape)
        toplam_kayip = (event_kayip + kategori_kayip)
        maske = (event_dizi != 0).float()
        oturum_basina = (toplam_kayip * maske).sum(dim=1) / maske.sum(dim=1)
    return oturum_basina.numpy()

# 4) Eğitim
EPOCH_SAYISI = 4
en_iyi_val_kayip, en_iyi_agirliklar, en_iyi_epoch = float("inf"), None, None

for epoch in range(1, EPOCH_SAYISI + 1):
    model.train()
    baslangic = time.time()
    toplam_kayip, toplam_n = 0.0, 0
    for event_dizi, kategori_dizi, uzunluklar in train_loader:
        optimizer.zero_grad()
        event_tahmin, kategori_tahmin = model(event_dizi, kategori_dizi, uzunluklar)
        kayip = (kayip_event(event_tahmin.reshape(-1, 4), event_dizi.reshape(-1)) +
                 kayip_kategori(kategori_tahmin.reshape(-1, KATEGORI_VOCAB_BOYUTU), kategori_dizi.reshape(-1)))
        kayip.backward()
        optimizer.step()
        toplam_kayip += kayip.item() * len(uzunluklar)
        toplam_n += len(uzunluklar)

    # validation kaybı
    model.eval()
    val_kayip_toplam, val_n = 0.0, 0
    with torch.no_grad():
        for event_dizi, kategori_dizi, uzunluklar in val_loader:
            event_tahmin, kategori_tahmin = model(event_dizi, kategori_dizi, uzunluklar)
            kayip = (kayip_event(event_tahmin.reshape(-1, 4), event_dizi.reshape(-1)) +
                     kayip_kategori(kategori_tahmin.reshape(-1, KATEGORI_VOCAB_BOYUTU), kategori_dizi.reshape(-1)))
            val_kayip_toplam += kayip.item() * len(uzunluklar)
            val_n += len(uzunluklar)
    val_kayip_ort = val_kayip_toplam / val_n
    print(f"Epoch {epoch}/{EPOCH_SAYISI} - train_kayip: {toplam_kayip/toplam_n:.4f} - "
          f"val_kayip: {val_kayip_ort:.4f} - süre: {time.time()-baslangic:.1f}sn")
    if val_kayip_ort < en_iyi_val_kayip:
        en_iyi_val_kayip, en_iyi_agirliklar, en_iyi_epoch = val_kayip_ort, copy.deepcopy(model.state_dict()), epoch

print(f"\nEn iyi epoch: {en_iyi_epoch} (val_kayip={en_iyi_val_kayip:.4f})")
model.load_state_dict(en_iyi_agirliklar)
torch.save(en_iyi_agirliklar, "outputs/lstm_autoencoder_model.pt")

# 5) Held-out şüpheli kullanıcı testi (temiz leave-one-out, sentetik gerek yok!)
def tum_veri_icin_hata_hesapla(dataframe):
    ds = DiziDataset(dataframe)
    loader = DataLoader(ds, batch_size=256, shuffle=False, collate_fn=collate_fn)
    hatalar = []
    for event_dizi, kategori_dizi, uzunluklar in loader:
        hatalar.extend(rekonstruksiyon_hatasi_hesapla(event_dizi, kategori_dizi, uzunluklar, model))
    return np.array(hatalar)

print("\n" + "=" * 60)
print("HELD-OUT ŞÜPHELİ KULLANICI TESTİ (sentetik veri YOK, doğrudan gerçek diziler)")
print("=" * 60)
test_hatalari = tum_veri_icin_hata_hesapla(test_df)
supheli_hatalari = tum_veri_icin_hata_hesapla(supheli_df)

# yüzdelik dilim: şüpheli kullanıcıların hatası, normal test dağılımına göre nerede?
tum_referans = np.concatenate([test_hatalari, supheli_hatalari])
yuzdelikler_supheli = np.array([(tum_referans < h).mean() for h in supheli_hatalari])

print(f"Test seti (normal) reconstruction error: ortalama={test_hatalari.mean():.4f}, medyan={np.median(test_hatalari):.4f}")
print(f"Şüpheli kullanıcılar (HİÇ eğitimde görülmedi) reconstruction error: ortalama={supheli_hatalari.mean():.4f}")
print(f"Şüpheli kullanıcıların ortalama yüzdelik dilimi: %{yuzdelikler_supheli.mean()*100:.1f}")
print(f"(Referans: rastgele beklenti %50; Isolation Forest'ta bu %99.7 idi)")
print(f"Üst %10'da olan şüpheli oturum oranı: %{(yuzdelikler_supheli>=0.90).mean()*100:.1f}")

pd.DataFrame({"reconstruction_error": supheli_hatalari, "yuzdelik_dilim": yuzdelikler_supheli,
              "visitorid": supheli_df["visitorid"].values}).to_csv(
    "outputs/lstm_ae_supheli_sonuclari.csv", index=False)
print("\nKaydedildi -> outputs/lstm_ae_supheli_sonuclari.csv")

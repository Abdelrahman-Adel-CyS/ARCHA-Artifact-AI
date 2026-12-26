import random
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from classification import config as C
from classification.dataset import load_split
from preprocessing.preprocessing import load_image, train_transform, eval_transform
from siamese_network.siamese_network import SiameseNetwork, save_checkpoint


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.2):
        super().__init__()
        self.margin = margin

    def forward(self, e1, e2, label):
        e1, e2, label = e1.float(), e2.float(), label.float()
        dist = torch.sqrt(((e1 - e2) ** 2).sum(dim=1) + 1e-6)
        pos_loss = label * (dist ** 2)
        neg_loss = (1.0 - label) * (F.relu(self.margin - dist) ** 2)
        return (pos_loss + neg_loss).mean()


class SiamesePairDataset(Dataset):
    def __init__(self, df, transform, fixed_pairs=False, seed=42):
        self.paths = df["path"].tolist()
        self.labels = df["label"].tolist()
        self.transform = transform
        self.fixed_pairs = fixed_pairs

        self.by_label = defaultdict(list)
        for idx, lbl in enumerate(self.labels):
            self.by_label[lbl].append(idx)
        self.unique_labels = sorted(self.by_label.keys())

        self.pairs = []
        if fixed_pairs:
            rng = random.Random(seed)
            for i in range(len(self.paths)):
                is_pos = (i % 2 == 0)
                lbl = self.labels[i]
                if is_pos:
                    cands = self.by_label[lbl]
                    j = rng.choice(cands)
                    if len(cands) > 1:
                        while j == i:
                            j = rng.choice(cands)
                    self.pairs.append((i, j, 1.0))
                else:
                    other_lbl = rng.choice([l for l in self.unique_labels if l != lbl])
                    j = rng.choice(self.by_label[other_lbl])
                    self.pairs.append((i, j, 0.0))

    def __len__(self):
        return len(self.paths)

    def _safe_load(self, idx):
        try:
            return self.transform(load_image(self.paths[idx]))
        except Exception:
            return self.transform(load_image(self.paths[(idx + 1) % len(self.paths)]))

    def __getitem__(self, i):
        if self.fixed_pairs:
            i1, i2, target = self.pairs[i]
        else:
            i1 = i
            lbl = self.labels[i1]
            if random.random() < 0.5:
                cands = self.by_label[lbl]
                i2 = random.choice(cands)
                if len(cands) > 1:
                    while i2 == i1:
                        i2 = random.choice(cands)
                target = 1.0
            else:
                other_lbl = random.choice([l for l in self.unique_labels if l != lbl])
                i2 = random.choice(self.by_label[other_lbl])
                target = 0.0
        return self._safe_load(i1), self._safe_load(i2), torch.tensor(target, dtype=torch.float32)


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None):
    train = optimizer is not None
    use_amp = scaler is not None
    model.train(train)

    loss_sum, n = 0.0, 0
    pos_sims, neg_sims = [], []

    with torch.set_grad_enabled(train):
        for img1, img2, y in loader:
            img1 = img1.to(device, non_blocking=True)
            img2 = img2.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", enabled=use_amp):
                e1, e2 = model(img1, img2)
                loss = criterion(e1, e2, y)

            if train:
                optimizer.zero_grad()
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            bs = len(y)
            loss_sum += loss.item() * bs
            n += bs
            sims = (e1.float() * e2.float()).sum(dim=1).detach().cpu().numpy()
            y_np = y.cpu().numpy()
            if (y_np == 1).any():
                pos_sims.extend(sims[y_np == 1].tolist())
            if (y_np == 0).any():
                neg_sims.extend(sims[y_np == 0].tolist())

    return loss_sum / max(n, 1), float(np.mean(pos_sims)), float(np.mean(neg_sims))


def main():
    torch.manual_seed(C.SEED)
    random.seed(C.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Siamese Training Device (From Scratch):", device)
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_split("train")
    val_df = load_split("validation")

    train_ds = SiamesePairDataset(train_df, train_transform, fixed_pairs=False)
    val_ds = SiamesePairDataset(val_df, eval_transform, fixed_pairs=True, seed=C.SEED)

    loader_args = dict(
        num_workers=C.NUM_WORKERS,
        pin_memory=(device == "cuda"),
        persistent_workers=C.NUM_WORKERS > 0,
    )
    train_loader = DataLoader(train_ds, batch_size=C.BATCH_SIZE, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, batch_size=C.BATCH_SIZE, shuffle=False, **loader_args)

    clf_ckpt = C.MODELS_DIR / "best_model.pth"
    model = SiameseNetwork(
        embedding_dim=128,
        classifier_ckpt=clf_ckpt if clf_ckpt.exists() else None,
    ).to(device)

    optimizer = torch.optim.AdamW([
        {"params": model.embedding_head.parameters(), "lr": 1e-3},
        {"params": model.backbone.parameters(), "lr": 1e-4},
    ], weight_decay=5e-4)

    epochs = 18
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = ContrastiveLoss(margin=1.2)
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None

    best_val_loss = float("inf")
    bad_epochs = 0
    patience = 5

    for epoch in range(1, epochs + 1):
        tl, t_pos, t_neg = run_epoch(model, train_loader, device, criterion, optimizer, scaler)
        vl, v_pos, v_neg = run_epoch(model, val_loader, device, criterion)
        scheduler.step()
        print(
            f"Epoch {epoch:02d}/{epochs}: train loss {tl:.4f} (pos_sim {t_pos:.3f}, neg_sim {t_neg:.3f}) | "
            f"val loss {vl:.4f} (pos_sim {v_pos:.3f}, neg_sim {v_neg:.3f})"
        )
        if vl < best_val_loss:
            best_val_loss = vl
            bad_epochs = 0
            save_checkpoint(model, str(C.MODELS_DIR / "siamese_best.pth"))
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print("Early stopping.")
                break


if __name__ == "__main__":
    main()

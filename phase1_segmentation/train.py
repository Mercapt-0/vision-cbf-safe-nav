"""
CARLA Segmentation — 20K DATASET VERSION
Copy each CELL into separate Colab cells.
"""

# =====================================================
# CELL 1: MOUNT + UNZIP
# =====================================================

from google.colab import drive
drive.mount('/content/drive')

!rm -rf /content/dataset
!unzip -q "/content/drive/MyDrive/Vision_CBF/carla_dataset_20k.zip" -d "/content/dataset"
!ls /content/dataset/
print("Ready!")


# =====================================================
# CELL 2: CHECK DATASET PATH
# =====================================================
# Run this cell, check the output, then fix DATASET path in Cell 3 if needed

!find /content/dataset -type d -maxdepth 3


# =====================================================
# CELL 3: IMPORTS + CONFIG
# =====================================================

import os, json, time, warnings
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision.models.segmentation import deeplabv3_resnet101
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

# ── CHANGE THIS IF Cell 2 SHOWS A DIFFERENT PATH ──
DATASET = "/content/dataset/carla_dataset"
OUTPUT = "/content/drive/MyDrive/Vision_CBF/max_accuracy_20k"
os.makedirs(f"{OUTPUT}/checkpoints", exist_ok=True)
os.makedirs(f"{OUTPUT}/predictions", exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# 9 classes — no pedestrian (0% pixels)
LABEL_MAP = {0:0, 1:1, 3:2, 5:3, 6:4, 7:5, 8:6, 9:7, 10:8}
CLASS_NAMES = ["unlabeled","building","wall/fence","pole/sign",
               "road","sidewalk","vegetation","vehicle","sky"]
CLASS_COLORS = [(0,0,0),(70,70,70),(156,102,102),(153,153,153),
                (0,0,255),(255,255,0),(107,142,35),(255,0,0),(70,130,180)]
NUM_CLASSES = 9
IMG_H, IMG_W = 512, 768


# =====================================================
# CELL 4: DICE + CE LOSS
# =====================================================

class DiceCELoss(nn.Module):
    def __init__(self, weight=None, ignore_index=255):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weight, ignore_index=ignore_index)
        self.ignore_index = ignore_index

    def dice_loss(self, pred, target):
        pred = F.softmax(pred, dim=1)
        smooth = 1.0
        total_dice, valid = 0, 0
        for c in range(pred.shape[1]):
            mask = target != self.ignore_index
            t = ((target == c) & mask).float()
            p = pred[:, c] * mask.float()
            if t.sum() == 0:
                continue
            inter = (p * t).sum()
            total_dice += (2 * inter + smooth) / (p.sum() + t.sum() + smooth)
            valid += 1
        return 1.0 - total_dice / max(valid, 1)

    def forward(self, pred, target):
        return self.ce(pred, target) + self.dice_loss(pred, target)

print("Loss function ready")


# =====================================================
# CELL 5: PREPROCESSING + DATALOADER
# =====================================================

def remap_labels(mask):
    out = np.full(mask.shape, 255, dtype=np.uint8)
    for k, v in LABEL_MAP.items():
        out[mask == k] = v
    return out

train_transform = A.Compose([
    A.Resize(IMG_H, IMG_W),
    A.RandomResizedCrop(size=(IMG_H, IMG_W), scale=(0.3, 1.0), ratio=(0.75, 1.33), p=0.7),
    A.HorizontalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=15,
                       border_mode=cv2.BORDER_CONSTANT, p=0.5),
    A.OneOf([
        A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15),
        A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25),
        A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20),
    ], p=0.8),
    A.OneOf([
        A.GaussianBlur(blur_limit=(3, 7)),
        A.MotionBlur(blur_limit=7),
    ], p=0.3),
    A.GaussNoise(p=0.2),
    A.CoarseDropout(max_holes=8, max_height=60, max_width=60,
                    min_holes=2, min_height=20, min_width=20, fill_value=0, p=0.3),
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
    A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(IMG_H, IMG_W),
    A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ToTensorV2(),
])

class CARLADataset(Dataset):
    def __init__(self, root, split, transform):
        self.rgb_dir = f"{root}/{split}/rgb"
        self.sem_dir = f"{root}/{split}/semantic"
        self.transform = transform
        self.files = sorted([
            f[:-4] for f in os.listdir(self.rgb_dir)
            if f.endswith(".png") and os.path.exists(f"{self.sem_dir}/{f}")
        ])
        print(f"  {split}: {len(self.files)} images")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        img = cv2.imread(f"{self.rgb_dir}/{name}.png")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(f"{self.sem_dir}/{name}.png", cv2.IMREAD_GRAYSCALE)
        mask = remap_labels(mask)
        t = self.transform(image=img, mask=mask)
        return t["image"], t["mask"].long()

print("Loading data...")
train_data = CARLADataset(DATASET, "train", train_transform)
val_data = CARLADataset(DATASET, "val", val_transform)

train_loader = DataLoader(train_data, batch_size=4, shuffle=True,
                          num_workers=2, pin_memory=True, drop_last=True)
val_loader = DataLoader(val_data, batch_size=4, shuffle=False,
                        num_workers=2, pin_memory=True)

imgs, masks = next(iter(train_loader))
print(f"  Batch: images {imgs.shape}, masks {masks.shape}")


# =====================================================
# CELL 6: CLASS WEIGHTS (scan 3000 samples, not all 20K)
# =====================================================

print("Computing class weights...")
counts = np.zeros(NUM_CLASSES, dtype=np.int64)
for i in tqdm(range(min(3000, len(train_data))), desc="Scanning"):
    _, m = train_data[i]
    for c in range(NUM_CLASSES):
        counts[c] += (m.numpy() == c).sum()

freq = counts / counts.sum()
median = np.median(freq[freq > 0])
weights = np.clip(median / freq, 0.1, 10.0)

for c in range(NUM_CLASSES):
    print(f"  {CLASS_NAMES[c]:>15}: weight={weights[c]:.2f}  ({freq[c]*100:.1f}%)")

class_weights = torch.FloatTensor(weights).to(DEVICE)


# =====================================================
# CELL 7: MODEL
# =====================================================

print("Building DeepLabV3+...")
model = deeplabv3_resnet101(
    weights="DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1"
)
model.classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
model.aux_classifier[4] = nn.Conv2d(256, NUM_CLASSES, kernel_size=1)
model = model.to(DEVICE)
print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")


# =====================================================
# CELL 8: LOSS + OPTIMIZER (PHASE 1: HEAD ONLY)
# =====================================================

criterion = DiceCELoss(weight=class_weights, ignore_index=255)

for name, param in model.named_parameters():
    if "classifier" not in name:
        param.requires_grad = False

optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=5e-4, weight_decay=1e-4
)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
print("Phase 1 ready (head only)")


# =====================================================
# CELL 9: METRICS
# =====================================================

def compute_miou(pred, target):
    pred = pred.cpu().numpy().flatten()
    target = target.cpu().numpy().flatten()
    valid = target != 255
    pred, target = pred[valid], target[valid]
    ious = []
    for c in range(NUM_CLASSES):
        inter = ((pred == c) & (target == c)).sum()
        union = ((pred == c) | (target == c)).sum()
        if union > 0:
            ious.append(inter / union)
    return np.mean(ious) if ious else 0.0

def compute_per_class_iou(pred, target):
    pred = pred.cpu().numpy().flatten()
    target = target.cpu().numpy().flatten()
    valid = target != 255
    pred, target = pred[valid], target[valid]
    results = {}
    for c in range(NUM_CLASSES):
        inter = ((pred == c) & (target == c)).sum()
        union = ((pred == c) | (target == c)).sum()
        results[CLASS_NAMES[c]] = inter / union if union > 0 else 0.0
    return results


# =====================================================
# CELL 10: TRAINING FUNCTIONS
# =====================================================

def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, total_miou = 0, 0
    for imgs, masks in tqdm(loader, desc="Train", leave=False):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        optimizer.zero_grad()
        out = model(imgs)
        logits = out["out"]
        if logits.shape[2:] != masks.shape[1:]:
            logits = F.interpolate(logits, size=masks.shape[1:], mode="bilinear", align_corners=False)
        loss = criterion(logits, masks)
        if "aux" in out:
            aux = out["aux"]
            if aux.shape[2:] != masks.shape[1:]:
                aux = F.interpolate(aux, size=masks.shape[1:], mode="bilinear", align_corners=False)
            loss = loss + 0.4 * criterion(aux, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        total_miou += compute_miou(logits.argmax(dim=1), masks)
    n = len(loader)
    return total_loss/n, total_miou/n

@torch.no_grad()
def val_epoch(model, loader, criterion):
    model.eval()
    total_loss, total_miou = 0, 0
    for imgs, masks in tqdm(loader, desc="Val", leave=False):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        logits = model(imgs)["out"]
        if logits.shape[2:] != masks.shape[1:]:
            logits = F.interpolate(logits, size=masks.shape[1:], mode="bilinear", align_corners=False)
        total_loss += criterion(logits, masks).item()
        total_miou += compute_miou(logits.argmax(dim=1), masks)
    n = len(loader)
    return total_loss/n, total_miou/n


# =====================================================
# CELL 11: TRAINING LOOP
# =====================================================

NUM_EPOCHS = 50
PHASE2_START = 6
best_miou = 0
patience = 0
history = {"train_loss":[], "val_loss":[], "train_miou":[], "val_miou":[]}

# Auto-resume if Colab crashed
start_epoch = 1
resume_path = f"{OUTPUT}/checkpoints/best_model.pth"
if os.path.exists(resume_path):
    ckpt = torch.load(resume_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model"])
    best_miou = ckpt["miou"]
    start_epoch = ckpt["epoch"] + 1
    print(f"Resuming from epoch {start_epoch}, best mIoU: {best_miou:.4f}")
    if start_epoch > 5:
        for param in model.parameters():
            param.requires_grad = True
        optimizer = optim.AdamW([
            {"params": [p for n, p in model.named_parameters() if "classifier" not in n],
             "lr": 5e-6},
            {"params": [p for n, p in model.named_parameters() if "classifier" in n],
             "lr": 5e-5},
        ], weight_decay=5e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - start_epoch)

print(f"\n{'='*65}")
print(f"  PHASE 1: HEAD only (epochs 1-5)")
print(f"  PHASE 2: EVERYTHING (epochs 6-{NUM_EPOCHS})")
print(f"{'='*65}\n")

for epoch in range(start_epoch, NUM_EPOCHS + 1):
    t0 = time.time()

    if epoch == PHASE2_START:
        print(f"\n{'='*65}")
        print(f"  PHASE 2: Unfreezing backbone")
        print(f"{'='*65}\n")
        for param in model.parameters():
            param.requires_grad = True
        optimizer = optim.AdamW([
            {"params": [p for n, p in model.named_parameters() if "classifier" not in n],
             "lr": 5e-6},
            {"params": [p for n, p in model.named_parameters() if "classifier" in n],
             "lr": 5e-5},
        ], weight_decay=5e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS - PHASE2_START)

    train_loss, train_miou = train_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_miou = val_epoch(model, val_loader, criterion)
    scheduler.step()

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_miou"].append(train_miou)
    history["val_miou"].append(val_miou)

    lr = optimizer.param_groups[-1]["lr"]
    elapsed = time.time() - t0
    phase = "P1" if epoch < PHASE2_START else "P2"

    print(
        f"[{phase}] Epoch {epoch:02d}/{NUM_EPOCHS} | "
        f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
        f"mIoU: {train_miou:.4f}/{val_miou:.4f} | "
        f"LR: {lr:.7f} | {elapsed:.0f}s"
    )

    if val_miou > best_miou:
        best_miou = val_miou
        patience = 0
        torch.save({
            "epoch": epoch, "model": model.state_dict(), "miou": best_miou,
        }, f"{OUTPUT}/checkpoints/best_model.pth")
        print(f"  ★ New best! mIoU: {best_miou:.4f}")
    else:
        patience += 1
        if patience >= 25:
            print("  Early stopping.")
            break

print(f"\nTraining complete! Best mIoU: {best_miou:.4f}")

with open(f"{OUTPUT}/training_history.json", "w") as f:
    json.dump(history, f)


# =====================================================
# CELL 12: TEST TIME AUGMENTATION (TTA)
# =====================================================

print("Loading best model...")
ckpt = torch.load(f"{OUTPUT}/checkpoints/best_model.pth",
                   map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"Loaded epoch {ckpt['epoch']} (mIoU: {ckpt['miou']:.4f})")

@torch.no_grad()
def predict_with_tta(model, image_tensor):
    h, w = image_tensor.shape[2:]

    # Original
    out1 = model(image_tensor.to(DEVICE))["out"]
    out1 = F.interpolate(out1, size=(h, w), mode="bilinear", align_corners=False)
    prob = F.softmax(out1, dim=1)

    # Horizontal flip
    flipped = torch.flip(image_tensor, dims=[3])
    out2 = model(flipped.to(DEVICE))["out"]
    out2 = F.interpolate(out2, size=(h, w), mode="bilinear", align_corners=False)
    out2 = torch.flip(out2, dims=[3])
    prob += F.softmax(out2, dim=1)

    # Scale 0.75
    small = F.interpolate(image_tensor, scale_factor=0.75, mode="bilinear", align_corners=False)
    out3 = model(small.to(DEVICE))["out"]
    out3 = F.interpolate(out3, size=(h, w), mode="bilinear", align_corners=False)
    prob += F.softmax(out3, dim=1)

    # Scale 1.25
    big = F.interpolate(image_tensor, scale_factor=1.25, mode="bilinear", align_corners=False)
    out4 = model(big.to(DEVICE))["out"]
    out4 = F.interpolate(out4, size=(h, w), mode="bilinear", align_corners=False)
    prob += F.softmax(out4, dim=1)

    prob /= 4.0
    return prob.argmax(dim=1)

# Evaluate WITHOUT TTA
print("\nEvaluating without TTA...")
plain_preds, plain_targets = [], []
with torch.no_grad():
    for imgs, masks in tqdm(val_loader, desc="No TTA"):
        logits = model(imgs.to(DEVICE))["out"]
        if logits.shape[2:] != masks.shape[1:]:
            logits = F.interpolate(logits, size=masks.shape[1:], mode="bilinear", align_corners=False)
        plain_preds.append(logits.argmax(dim=1).cpu())
        plain_targets.append(masks)

plain_preds = torch.cat(plain_preds)
plain_targets = torch.cat(plain_targets)
plain_ious = compute_per_class_iou(plain_preds, plain_targets)
plain_miou = np.mean(list(plain_ious.values()))
print(f"  mIoU (no TTA): {plain_miou:.4f}")

# Evaluate WITH TTA
print("\nEvaluating with TTA...")
all_preds, all_targets = [], []
for imgs, masks in tqdm(val_loader, desc="With TTA"):
    for i in range(imgs.shape[0]):
        pred = predict_with_tta(model, imgs[i:i+1])
        all_preds.append(pred.cpu())
        all_targets.append(masks[i:i+1])

all_preds = torch.cat(all_preds)
all_targets = torch.cat(all_targets)
tta_ious = compute_per_class_iou(all_preds, all_targets)
tta_miou = np.mean(list(tta_ious.values()))
print(f"  mIoU (with TTA): {tta_miou:.4f}")
print(f"  TTA boost: +{(tta_miou - plain_miou)*100:.2f}%")

print(f"\n{'Class':>15}  {'No TTA':>8}  {'With TTA':>8}")
print("-" * 40)
for name in CLASS_NAMES:
    p = plain_ious[name]
    t = tta_ious[name]
    print(f"{name:>15}  {p:.4f}    {t:.4f}")
print(f"\n{'MEAN':>15}  {plain_miou:.4f}    {tta_miou:.4f}")


# =====================================================
# CELL 13: TRAINING CURVES
# =====================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.plot(history["train_loss"], label="Train", linewidth=2)
ax1.plot(history["val_loss"], label="Val", linewidth=2)
ax1.axvline(x=5, color='gray', linestyle='--', alpha=0.5, label='Unfreeze')
ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(history["train_miou"], label="Train", linewidth=2)
ax2.plot(history["val_miou"], label="Val", linewidth=2)
ax2.axvline(x=5, color='gray', linestyle='--', alpha=0.5, label='Unfreeze')
ax2.set_title("Mean IoU"); ax2.set_xlabel("Epoch"); ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/training_curves.png", dpi=150)
plt.show()


# =====================================================
# CELL 14: PREDICTION SAMPLES
# =====================================================

def colorize(pred):
    h, w = pred.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for c, rgb in enumerate(CLASS_COLORS):
        color[pred == c] = rgb
    return color

mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

print("Generating predictions with TTA...")
for i in range(min(15, len(val_data))):
    img_t, mask_t = val_data[i]
    img_np = img_t.permute(1,2,0).numpy()
    img_np = ((img_np * std + mean) * 255).clip(0, 255).astype(np.uint8)

    pred = predict_with_tta(model, img_t.unsqueeze(0))
    pred = pred.squeeze(0).cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    axes[0].imshow(img_np);                    axes[0].set_title("Input", fontsize=14);             axes[0].axis("off")
    axes[1].imshow(colorize(mask_t.numpy()));  axes[1].set_title("Ground Truth", fontsize=14);      axes[1].axis("off")
    axes[2].imshow(colorize(pred));            axes[2].set_title("Prediction (TTA)", fontsize=14);  axes[2].axis("off")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT}/predictions/sample_{i+1:02d}.png", dpi=150)
    plt.show()

results = {
    "best_epoch": int(ckpt["epoch"]),
    "miou_no_tta": float(plain_miou),
    "miou_with_tta": float(tta_miou),
    "per_class_iou_tta": {k: float(v) for k, v in tta_ious.items()},
}
with open(f"{OUTPUT}/results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*65}")
print(f"  DONE!")
print(f"  mIoU without TTA: {plain_miou:.4f}")
print(f"  mIoU with TTA:    {tta_miou:.4f}")
print(f"  Output: {OUTPUT}")
print(f"{'='*65}")

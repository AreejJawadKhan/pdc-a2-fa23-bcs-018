"""Food-101 fine-tuning on Kaggle (T4 x2) for FA23-BCS-018.

First run (no model.pt in the checkpoint dataset): ImageNet-pretrained ResNet-50, all of train.txt, EPOCHS_FIRST epochs.
Later runs: load model.pt, 5 epochs on the newest batch_*.csv rows + 30,000 random train.txt images.
Writes /kaggle/working/model.pt and /kaggle/working/metrics.json.
Set env BENCH=1 to only time one epoch on 1 GPU and on 2 GPUs (writes bench.json).
"""
import os, sys, json, glob, time, random
from pathlib import Path

import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms as T
from PIL import Image

STUDENT_ID = "FA23-BCS-018"
SEED = 2088780942          # from config/fa23-bcs-018.json
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20
EPOCHS_FIRST = int(os.environ.get("EPOCHS_FIRST", 16))
EPOCHS_RETRAIN = 5
EXTRA_TRAIN_IMAGES = 30000
IN = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
OUT.mkdir(parents=True, exist_ok=True)


# ---- split(): verbatim copy of split.py so the kernel rebuilds the same split ----
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):        # all 1000 images per class
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)  # stratified, deterministic
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved
# ----------------------------------------------------------------------------------


def find_food_dir():
    hits = glob.glob(str(IN / "**" / "meta" / "classes.txt"), recursive=True)
    if not hits:
        sys.exit("Food-101 (meta/classes.txt) not found under " + str(IN))
    return Path(hits[0]).parent.parent


FOOD = find_food_dir()
IMG_DIR = FOOD / "images"
train_ids, test_ids, _reserved = split(SEED, FOOD, TRAIN_FRAC, TEST_FRAC)  # reserved 10% is never touched
CLASSES = sorted({i.split("/")[0] for i in train_ids})
C2I = {c: i for i, c in enumerate(CLASSES)}
assert len(CLASSES) == 101, len(CLASSES)

NGPU = torch.cuda.device_count()
print(f"GPU count: {NGPU}", flush=True)
for g in range(NGPU):
    print(" ", torch.cuda.get_device_name(g), flush=True)
dev = torch.device("cuda" if NGPU else "cpu")

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_train = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), norm])
tf_test = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])


class DS(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf          # items: [(image_id, class_name)]
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        iid, cls = self.items[i]
        im = Image.open(IMG_DIR / f"{iid}.jpg")
        im.draft("RGB", (320, 320))              # fast JPEG downscale on decode
        return self.tf(im.convert("RGB")), C2I[cls]


def loader(items, tf, shuffle, bs):
    return DataLoader(DS(items, tf), batch_size=bs, shuffle=shuffle, num_workers=4,
                      pin_memory=True, drop_last=shuffle, persistent_workers=False)


def make_model(pretrained):
    m = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m


def run_epoch(model, dl, opt, sched, scaler, crit):
    model.train()
    for x, y in dl:
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=NGPU > 0):
            loss = crit(model(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    return float(loss)


@torch.no_grad()
def evaluate(model, items):
    model.eval(); ok = 0
    for x, y in loader(items, tf_test, False, 256):
        with torch.autocast("cuda", enabled=NGPU > 0):
            ok += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    return ok / len(items)


def train(model, items, epochs, lr, n_gpu):
    net = nn.DataParallel(model, device_ids=list(range(n_gpu))) if n_gpu > 1 else model
    net.to(dev)
    bs = 64 * max(1, n_gpu)
    dl = loader(items, tf_train, True, bs)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=NGPU > 0)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    for ep in range(epochs):
        t = time.time(); loss = run_epoch(net, dl, opt, sched, scaler, crit)
        print(f"epoch {ep + 1}/{epochs} loss={loss:.3f} time={(time.time() - t) / 60:.2f} min", flush=True)
    return net.module if isinstance(net, nn.DataParallel) else net


def labelled(ids):
    return [(i, i.split("/")[0]) for i in ids]


def newest(pattern):
    hits = sorted(glob.glob(str(IN / "**" / pattern), recursive=True))
    return Path(hits[-1]) if hits else None


t0 = time.time()
train_items = labelled(train_ids); test_items = labelled(test_ids)

if os.environ.get("BENCH") == "1":
    res = {}
    for n in sorted({1, max(1, NGPU)}):
        m = make_model(True)
        t = time.time(); train(m, train_items, 1, 0.02, n); res[f"{n}_gpu_epoch_min"] = (time.time() - t) / 60
        print(res, flush=True)
    if len(res) == 2:
        k = list(res.values()); res["speedup"] = k[0] / k[1]
    (OUT / "bench.json").write_text(json.dumps(res, indent=2)); print(res); sys.exit(0)

ckpt = newest("model.pt")
prev = {}
if ckpt is None:
    print("FIRST RUN: ImageNet-pretrained ResNet-50 on all of train.txt", flush=True)
    model = train(make_model(True), train_items, EPOCHS_FIRST, 0.03, NGPU)
    batch_name, gpus = "none", NGPU
else:
    print("RETRAIN from", ckpt, flush=True)
    model = make_model(False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
    pm = ckpt.parent / "metrics.json"
    if pm.exists():
        prev = json.loads(pm.read_text())
    batch_csv = newest("batch_*.csv")
    if batch_csv is None:
        sys.exit("no batch_*.csv found in input datasets")
    import csv
    rows = [(r["image_id"].strip(), r["label"].strip()) for r in csv.DictReader(open(batch_csv))]
    rows = [r for r in rows if r[1] in C2I]
    batch_name = batch_csv.stem
    extra = random.Random(int(time.time())).sample(train_items, EXTRA_TRAIN_IMAGES)
    print(f"batch {batch_name}: {len(rows)} rows + {len(extra)} random train images", flush=True)
    model = train(model, rows + extra, EPOCHS_RETRAIN, 0.005, NGPU)
    gpus = prev.get("gpus", NGPU)

acc = evaluate(model.to(dev), test_items)
minutes = (time.time() - t0) / 60
print(f"top-1 accuracy on test.txt: {acc:.4f}  ({minutes:.1f} min)", flush=True)

torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "classes": CLASSES}, OUT / "model.pt")
metrics = {
    "accuracy": round(acc, 4),
    "model_version": "build-0",                   # Jenkins overwrites with build-$BUILD_NUMBER
    "trained_on_batch": batch_name,               # Jenkins keeps this
    "gpus": gpus,                                 # first full run's values are carried over on retrain
    "train_minutes": prev.get("train_minutes", round(minutes, 1)),
    "student_id": STUDENT_ID,
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics), flush=True)

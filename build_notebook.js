const fs = require('fs');
const cells=[];
const md=s=>cells.push({cell_type:'markdown',metadata:{},source:s.trim().split('\n').map(x=>x+'\n')});
const code=s=>cells.push({cell_type:'code',execution_count:null,metadata:{},outputs:[],source:s.trim().split('\n').map(x=>x+'\n')});
md(`# รู้จำตัวอักษรและตัวเลขไทยด้วย CNN
## Transfer Learning • Data Augmentation • Accuracy / Speed

Notebook สำหรับ Google Colab GPU หรือ Jupyter ที่ติดตั้ง PyTorch รองรับ CUDA รันจากบนลงล่าง แล้วนำผลจริงไปใส่รายงาน **ไม่มีการรับรองคะแนนหรือแต่งผล Accuracy ก่อนฝึก**

**ข้อมูลที่ตรวจพบใน workspace:** 30,002 ไฟล์ JPG, 31 โฟลเดอร์คลาส (ยังไม่ครบ 72 ตามโจทย์), คลาส 163 และ 177 มีเพียงคลาสละหนึ่งภาพ ข้อมูลอาจมีไฟล์เสีย/ซ้ำ ซึ่งจะตรวจอีกครั้งก่อนแบ่งชุด โมเดลเรียนรู้เฉพาะคลาสที่พบจริง หากได้ข้อมูลครบ ให้เปลี่ยน DATA_DIR แล้วรันใหม่ทั้งหมด ไม่สร้าง 41 คลาสที่ไม่มีตัวอย่างขึ้นมาเอง

**แนวคิด:** EfficientNetV2-S pretrained ImageNet → ฝึกหัวจำแนก → fine-tune ทั้งโมเดลด้วย learning rate ต่ำ ใช้ progressive resizing, AMP, early stopping และเลือก checkpoint ด้วย Validation เท่านั้น มี MobileNetV3-Large เป็นโหมดเร็วและตัวเลือก TTA ที่ตัดสินจาก Validation

**การแบ่งชุด:** ค่าเริ่มต้นกัน Test ~5% แล้วแบ่งที่เหลือ Train:Validation ~80:20 (คิดเป็น ~76:19:5 ของทั้งหมด) สัดส่วนอาจคลาดเคลื่อนจากการปัดเศษ/คลาสเล็ก หากมี Test ภายนอกจากอาจารย์ ตั้ง TEST_FRACTION=0 เพื่อใช้ข้อมูลนี้ 80:20 และใช้ส่วนทำนายท้ายเล่มกับ Test ภายนอก ไม่ใช้ Test เลือกโมเดล

### วิธีเริ่ม
1. Colab: เลือก Runtime → Change runtime type → GPU แล้วคัดลอกโฟลเดอร์ข้อมูลเข้า /content/round2 (เก็บบน local disk จะอ่านเร็วกว่า Drive)
2. รันเซลล์ติดตั้ง กำหนด DATA_DIR และ PROFILE แล้ว Run all
3. เก็บโฟลเดอร์ outputs ซึ่งมี checkpoint, split manifest, ตาราง/กราฟ และผลประเมิน
4. ถ้า GPU หน่วยความจำไม่พอ ลด BATCH_SIZE เป็น 16 หรือ 8; โหมดเร็วไม่ได้หมายความว่าแม่นยำเท่าโหมด balanced
`);
code(String.raw`%pip install -q "torch>=2.3,<3" "torchvision>=0.18,<1" "numpy>=1.26,<3" "pandas>=2,<3" "scikit-learn>=1.4,<2" "matplotlib>=3.8,<4" "pillow>=10,<13" "tqdm>=4.66,<5"`);
code(String.raw`import os, json, random, time, hashlib, copy, platform
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms as T
from torchvision.transforms import functional as TF
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from IPython.display import display

DATA_DIR = Path('round2')  # Colab: Path('/content/round2')
OUT = Path('outputs/thai_cnn'); OUT.mkdir(parents=True, exist_ok=True)
PROFILE = 'balanced'  # 'fast': MobileNetV3-Large / 'balanced': EfficientNetV2-S
TEST_FRACTION = 0.05  # ตั้ง 0 หากอาจารย์ให้ Test แยกมา
SEED = 42
EXPECTED_CLASSES = 72
STRICT_72 = False  # True = หยุดหากข้อมูลไม่ครบ
USE_AUGMENTATION = True
USE_PRETRAINED = True  # False สำหรับ ablation เท่านั้น ไม่ใช่การทดลองหลัก
USE_BALANCED_SAMPLING = False  # ทดลองเปิดด้วย Validation; อาจลด micro accuracy
BATCH_SIZE = 32 if PROFILE == 'balanced' else 64
HEAD_EPOCHS, FINE_EPOCHS, FINAL_EPOCHS = 2, 18, 5
PATIENCE = 5
WORKERS = 0 if os.name == 'nt' else min(4, os.cpu_count() or 2)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
AMP = DEVICE.type == 'cuda'
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if AMP:
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
print('Device:', DEVICE, '| torch:', torch.__version__)
if AMP: print(torch.cuda.get_device_name(0))
else: print('แนะนำ GPU ก่อนฝึกจริง: CPU จะช้ามาก')
print('ใช้ seed เดิมช่วยทำซ้ำ แต่ CUDA/augmentation ไม่รับรอง bitwise reproducibility')
assert DATA_DIR.is_dir(), f'ไม่พบข้อมูล: {DATA_DIR.resolve()}'
assert PROFILE in {'fast', 'balanced'}
assert 0 <= TEST_FRACTION < 0.5
`);
md(`## 1. ตรวจข้อมูลและป้องกันข้อมูลรั่วไหล
อ่านภาพทุกไฟล์ ตรวจไฟล์เสีย และ hash พิกเซล RGB เพื่อเอาภาพซ้ำแบบตรงกันออกก่อน split ภาพซ้ำที่มี label ขัดแย้งจะถูกแยกออกเพื่อให้ตรวจสอบ ภาพเกือบซ้ำหรือภาพจากผู้เขียนเดียวกันยังอาจอยู่ข้ามชุดได้: หากมี writer ID ที่เชื่อถือได้ ควรทดลองแบ่งตามผู้เขียนเพื่อวัดการใช้กับคนที่ไม่เคยเห็น **ไม่เดา writer ID จากชื่อไฟล์โดยไม่มีคำอธิบายข้อมูล**

ชื่อโฟลเดอร์เก็บเป็น label เดิม ไม่เดาว่าตัวเลข 161 เป็นต้นเป็น Unicode ของอักษรใด การนำเสนอชื่ออักษรควรใช้ mapping จากเจ้าของชุดข้อมูล`);
code(String.raw`extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
paths = sorted(p for p in DATA_DIR.rglob('*') if p.is_file() and p.suffix.lower() in extensions
               and '__MACOSX' not in p.parts and not p.name.startswith('._'))
assert paths, 'ไม่พบไฟล์ภาพ'
def inspect_image(p):
    try:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            w, h = im.size
            digest = hashlib.sha256(str((w, h)).encode() + im.tobytes()).hexdigest()
        return dict(path=str(p.resolve()), class_name=p.parent.name, width=w, height=h, hash=digest, error='')
    except Exception as e:
        return dict(path=str(p.resolve()), class_name=p.parent.name, error=str(e))
with ThreadPoolExecutor(max_workers=8) as pool:
    audit = pd.DataFrame(tqdm(pool.map(inspect_image, paths), total=len(paths), desc='Audit images'))
audit.to_csv(OUT/'image_audit.csv', index=False)
valid = audit[audit.error.eq('')].copy()
conflict_hashes = valid.groupby('hash').class_name.nunique().loc[lambda s: s > 1].index
conflicts = valid[valid.hash.isin(conflict_hashes)]
conflicts.to_csv(OUT/'label_conflicts.csv', index=False)
df = valid[~valid.hash.isin(conflict_hashes)].drop_duplicates('hash').copy().reset_index(drop=True)
class_names = sorted(df.class_name.unique(), key=lambda s: (0, int(s)) if s.isdigit() else (1, s))
class_to_idx = {name: i for i, name in enumerate(class_names)}
df['label'] = df.class_name.map(class_to_idx)
NUM_CLASSES = len(class_names)
assert NUM_CLASSES >= 2
print(f'ไฟล์ทั้งหมด {len(audit):,} | เสีย {len(audit)-len(valid):,} | ขัดแย้ง {len(conflicts):,} | ใช้หลังตัดซ้ำ {len(df):,}')
print(f'พบ {NUM_CLASSES} / {EXPECTED_CLASSES} คลาส')
if NUM_CLASSES != EXPECTED_CLASSES:
    print('WARNING: ผลนี้ยังไม่ใช่การประเมินครบ 72 คลาสตามโจทย์')
    if STRICT_72: raise ValueError('ต้องเพิ่มข้อมูลให้ครบ 72 คลาสก่อนฝึก')
counts = df.groupby('class_name').size().reindex(class_names).rename('count')
display(counts.to_frame())
counts.to_csv(OUT/'class_counts.csv')
print('Largest / smallest class:', round(counts.max()/counts.min(), 2))
fig, ax = plt.subplots(figsize=(16, 4))
counts.plot.bar(ax=ax, color='#0d9488'); ax.set_ylabel('Images'); ax.set_title('Class distribution after audit')
fig.tight_layout(); fig.savefig(OUT/'class_distribution.png', dpi=160); plt.show()
fig, axes = plt.subplots(int(np.ceil(NUM_CLASSES/8)), 8, figsize=(16, 2.2*int(np.ceil(NUM_CLASSES/8))))
for ax in axes.flat: ax.axis('off')
for ax, name in zip(axes.flat, class_names):
    with Image.open(df.loc[df.class_name.eq(name), 'path'].iloc[0]) as im: ax.imshow(im.convert('RGB'))
    ax.set_title(f'{name} (n={counts[name]})', fontsize=9)
fig.tight_layout(); fig.savefig(OUT/'class_examples.png', dpi=160); plt.show()
`);
md(`## 2. แบ่งข้อมูลก่อน Augmentation
ใช้ stratification ภายในแต่ละคลาสหลังตัด exact duplicates คลาสที่มีหนึ่งภาพอยู่ Train เท่านั้น; คลาสที่มีสองภาพแบ่ง Train/Validation และยังไม่มี Test คลาสที่มีอย่างน้อยสามภาพจึงจัดลงทั้งสามชุดได้ (เมื่อเปิด Test) บันทึกจำนวนจริงและคลาสที่ประเมินไม่ได้ ความแม่นยำรวมอาจสูงแม้คลาสเล็กยังแย่ จึงรายงาน Macro-F1 และ recall รายคลาสควบคู่กัน`);
code(String.raw`def split_indices(frame, test_fraction=0.05, seed=42):
    rng = np.random.default_rng(seed)
    parts = {'train': [], 'val': [], 'test': []}
    for label, group in frame.groupby('label'):
        ids = rng.permutation(group.index.to_numpy()).tolist()
        n = len(ids)
        nt = min(n-2, max(1, int(round(n*test_fraction)))) if test_fraction > 0 and n >= 3 else 0
        remaining = n - nt
        nv = min(remaining-1, max(1, int(round(remaining*0.2)))) if remaining >= 2 else 0
        parts['test'] += ids[:nt]
        parts['val'] += ids[nt:nt+nv]
        parts['train'] += ids[nt+nv:]
    return parts
parts = split_indices(df, TEST_FRACTION, SEED)
for name, ids in parts.items(): df.loc[ids, 'split'] = name
train_df = df[df.split.eq('train')].reset_index(drop=True)
val_df = df[df.split.eq('val')].reset_index(drop=True)
test_df = df[df.split.eq('test')].reset_index(drop=True)
assert len(val_df) > 0, 'ข้อมูลน้อยเกินไปสำหรับ Validation'
assert len(train_df) + len(val_df) + len(test_df) == len(df)
assert df.groupby('hash').split.nunique().max() == 1
assert train_df.label.nunique() == NUM_CLASSES
df.to_csv(OUT/'split_manifest.csv', index=False)
split_table = pd.crosstab(df.class_name, df.split).reindex(index=class_names, columns=['train','val','test'], fill_value=0)
display(split_table)
split_table.to_csv(OUT/'split_counts.csv')
print(df.split.value_counts(normalize=True).round(4))
for subset in ['val', 'test']:
    print(f'คลาสที่ไม่มี {subset}:', split_table.index[split_table[subset].eq(0)].tolist())
`);
md(`## 3. สังเคราะห์ข้อมูลเฉพาะ Train
รักษาอัตราส่วนภาพด้วย padding สี่เหลี่ยมโดยใช้สีขอบภาพ แล้ว resize ไม่ตัดส่วนหัว/หางอักษร ใช้หมุน ±8°, เลื่อนเล็กน้อย, scale 0.90–1.10, shear ±4° และปรับความสว่าง/contrast อย่างอ่อน **ไม่ใช้ horizontal/vertical flip** เพราะอาจเปลี่ยนความหมายของอักษร Validation/Test ใช้ preprocessing เดียวกันโดยไม่มีการสุ่ม

Weighted sampling เป็นตัวเลือกใช้ค่าน้ำหนักรากที่สองของ inverse frequency และจำกัดไม่เกิน 4 เท่าของคลาสใหญ่ที่สุด ไม่ใช้ inverse frequency เต็มกำลังซึ่งอาจทำให้ภาพ singleton ถูกจำมากเกินไป ค่าเริ่มต้นปิดเพื่อรักษาการกระจายจริงของข้อมูลสำหรับ Accuracy; เปิดทดลองแล้วเลือกจาก Validation เท่านั้น`);
code(String.raw`MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
class SquarePad:
    def __call__(self, im):
        a = np.asarray(im)
        edge = np.concatenate([a[0], a[-1], a[:,0], a[:,-1]], axis=0)
        fill = tuple(np.median(edge, axis=0).astype('uint8').tolist())
        w, h = im.size; size = max(w, h)
        return ImageOps.expand(im, ((size-w)//2, (size-h)//2, (size-w+1)//2, (size-h+1)//2), fill=fill)

class GentleAffine:
    def __call__(self, im):
        a = np.asarray(im)
        fill = tuple(np.median(np.concatenate([a[0],a[-1],a[:,0],a[:,-1]]), axis=0).astype('uint8').tolist())
        params = T.RandomAffine.get_params((-8,8), (0.04,0.04), (0.90,1.10), (-4,4), list(im.size))
        return TF.affine(im, *params, interpolation=T.InterpolationMode.BILINEAR, fill=fill)

def make_transform(size, augment=False):
    steps = [SquarePad(), T.Resize((size,size), interpolation=T.InterpolationMode.BILINEAR)]
    if augment: steps += [GentleAffine(), T.ColorJitter(brightness=0.12, contrast=0.15)]
    return T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])

class ThaiDataset(Dataset):
    def __init__(self, frame, transform):
        self.paths = frame.path.tolist(); self.labels = frame.label.to_numpy(); self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            x = self.transform(ImageOps.exif_transpose(im).convert('RGB'))
        return x, int(self.labels[i])

def worker_seed(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed); random.seed(seed)

def loader(frame, size, training=False):
    ds = ThaiDataset(frame, make_transform(size, training and USE_AUGMENTATION))
    sampler = None
    if training and USE_BALANCED_SAMPLING:
        n = np.bincount(frame.label, minlength=NUM_CLASSES)
        weight = np.sqrt(n.max()/np.maximum(n,1)).clip(1,4)
        sampler = WeightedRandomSampler(torch.as_tensor(weight[frame.label.to_numpy()], dtype=torch.double), len(frame), replacement=True)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=training and sampler is None,
                      sampler=sampler, num_workers=WORKERS, pin_memory=AMP,
                      persistent_workers=WORKERS > 0, worker_init_fn=worker_seed,
                      generator=torch.Generator().manual_seed(SEED))

with Image.open(train_df.path.iloc[0]) as im: example = ImageOps.exif_transpose(im).convert('RGB')
fig, axes = plt.subplots(1, 7, figsize=(14, 3))
axes[0].imshow(example); axes[0].set_title('Original')
for ax in axes[1:]:
    x = make_transform(160, True)(example)
    ax.imshow((x.permute(1,2,0).numpy()*np.array(STD)+np.array(MEAN)).clip(0,1)); ax.set_title('Augmented')
for ax in axes: ax.axis('off')
fig.tight_layout(); fig.savefig(OUT/'augmentation.png', dpi=160); plt.show()
`);
md(`## 4. CNN และ Transfer Learning
**EfficientNetV2-S:** ช่วงต้นใช้ Fused-MBConv ซึ่งรวม spatial convolution กับการขยายช่องสัญญาณ ช่วงลึกใช้ MBConv (expand → depthwise convolution → channel attention/SE → project) พร้อม residual เมื่อขนาดเข้ากันได้ สุดท้าย global average pooling → dropout → linear classifier ตามจำนวนคลาสจริง

**MobileNetV3-Large:** ทางเลือกเร็ว ใช้ depthwise separable convolution, inverted residual, SE บางบล็อก และ hard-swish เหมาะเมื่อมีเวลาหรือ GPU จำกัด ต้องวัดความเร็วจริงบนเครื่องที่ใช้งาน

เริ่มจาก weights ImageNet ที่เรียนรู้ขอบ เส้น และรูปทรงทั่วไป แทนหัว 1,000 คลาสด้วยหัวของข้อมูลไทย ฝึกหัวโดย freeze backbone และ BatchNorm จากนั้น fine-tune backbone ด้วย LR ต่ำกว่าหัว 10 เท่า วิธีนี้ลดการทำลายความรู้เดิมและเรียนรู้ลักษณะเฉพาะของอักษรไทย

Progressive resizing: 160px ตอนเริ่ม → 224px ตอนจบสำหรับ balanced (fast: 128→160) เป็นการปรับความละเอียดเพื่อความเร็วสำหรับงานนี้ **ต่างจาก resolution มาตรฐานของ pretrained weights** ใช้ ImageNet normalization เหมือนเดิม ต้องพิสูจน์ประโยชน์ด้วย Validation`);
code(String.raw`if PROFILE == 'balanced':
    weights = models.EfficientNet_V2_S_Weights.DEFAULT if USE_PRETRAINED else None
    model = models.efficientnet_v2_s(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, NUM_CLASSES)
    LOW_SIZE, HIGH_SIZE = 160, 224
else:
    weights = models.MobileNet_V3_Large_Weights.DEFAULT if USE_PRETRAINED else None
    model = models.mobilenet_v3_large(weights=weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, NUM_CLASSES)
    LOW_SIZE, HIGH_SIZE = 128, 160
model = model.to(DEVICE, memory_format=torch.channels_last)
print('Parameters:', f'{sum(p.numel() for p in model.parameters()):,}')
config = dict(profile=PROFILE, seed=SEED, batch_size=BATCH_SIZE, low_size=LOW_SIZE, high_size=HIGH_SIZE,
              test_fraction=TEST_FRACTION, augmentation=USE_AUGMENTATION, pretrained=USE_PRETRAINED,
              balanced_sampling=USE_BALANCED_SAMPLING, num_classes=NUM_CLASSES, class_names=class_names,
              torch_version=str(torch.__version__), device=str(DEVICE))
(OUT/'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
(OUT/'class_to_idx.json').write_text(json.dumps(class_to_idx, ensure_ascii=False, indent=2), encoding='utf-8')
`);
md(`## 5. ฝึกและเลือก checkpoint ด้วย Validation
ใช้ AdamW + cosine learning rate, label smoothing 0.05, gradient clipping และ mixed precision เมื่อมี CUDA แต่ละ epoch แสดง training accuracy ที่วัดบนภาพ augmentation (และ sampling ถ้าเปิด), validation accuracy, macro-F1 และเวลา หลังฝึกจะวัด **clean Train accuracy** แยกอีกครั้งเพื่อใช้นำเสนอเทียบกับ Validation ได้ตรงกว่า

หยุดเมื่อ Validation ไม่ดีขึ้นตาม patience และโหลด checkpoint ที่ดีที่สุดกลับมา **ทุก stage** ก่อนเปลี่ยน resolution เลือกด้วย Accuracy และใช้ Macro-F1 เป็นตัวตัดสินเมื่อ Accuracy เท่ากัน เปรียบเทียบ checkpoint ข้ามความละเอียดที่ resolution เดียวกันอีกครั้ง เก็บ Test ไว้จนตัดสินใจทั้งหมดแล้ว`);
code(String.raw`criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
scaler = torch.amp.GradScaler('cuda', enabled=AMP)
history, candidates = [], []

def run_epoch(dl, optimizer=None, head_only=False):
    training = optimizer is not None
    model.train(training)
    if training and head_only: model.features.eval()
    total_loss, correct, total = 0.0, 0, 0
    ys, preds = [], []
    with torch.set_grad_enabled(training):
        for x, y in tqdm(dl, leave=False):
            x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
            y = y.to(DEVICE, non_blocking=True)
            if training: optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
                logits = model(x); loss = criterion(logits, y)
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer); scaler.update()
            p = logits.detach().argmax(1)
            total_loss += loss.item()*len(y); correct += (p == y).sum().item(); total += len(y)
            ys.extend(y.cpu().tolist()); preds.extend(p.cpu().tolist())
    return dict(loss=total_loss/total, accuracy=correct/total,
                macro_f1=f1_score(ys, preds, labels=list(range(NUM_CLASSES)), average='macro', zero_division=0))

def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    return checkpoint

def fit_stage(name, epochs, size, lr, head_only=False):
    for p in model.features.parameters(): p.requires_grad = not head_only
    groups = [{'params': model.classifier.parameters(), 'lr': lr}]
    if not head_only: groups.append({'params': model.features.parameters(), 'lr': lr*0.1})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    train_dl, val_dl = loader(train_df,size,True), loader(val_df,size)
    best_key, stale = (-1.0,-1.0), 0
    path = OUT/f'best_{name}.pt'
    for epoch in range(epochs):
        start = time.perf_counter()
        tr = run_epoch(train_dl, optimizer, head_only); va = run_epoch(val_dl)
        scheduler.step()
        row = dict(stage=name, epoch=epoch+1, size=size, seconds=time.perf_counter()-start,
                   **{f'train_{k}':v for k,v in tr.items()}, **{f'val_{k}':v for k,v in va.items()})
        history.append(row); pd.DataFrame(history).to_csv(OUT/'history.csv',index=False)
        print(f"{name} {epoch+1:02d}/{epochs} | train {tr['accuracy']:.4f} | val {va['accuracy']:.4f} | F1 {va['macro_f1']:.4f} | {row['seconds']:.1f}s")
        key = (va['accuracy'], va['macro_f1'])
        if key > best_key:
            best_key, stale = key, 0
            torch.save(dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                            config=config, class_names=class_names, size=size, validation=va), path)
        else: stale += 1
        if stale >= PATIENCE:
            print('Early stopping'); break
    load_checkpoint(path)
    candidates.append(path)
    del train_dl, val_dl

training_start = time.perf_counter()
fit_stage('head', HEAD_EPOCHS, LOW_SIZE, 1e-3, head_only=True)
fit_stage('finetune', FINE_EPOCHS, LOW_SIZE, 5e-4)
fit_stage('highres', FINAL_EPOCHS, HIGH_SIZE, 1e-4)
training_seconds = time.perf_counter()-training_start
print(f'Training: {training_seconds/60:.1f} minutes')
`);
md(`## 6. เลือกความละเอียดและ TTA บน Validation
ทดสอบ checkpoint แต่ละ stage ที่ทั้งความละเอียดต่ำ/สูง แล้วเลือก Accuracy สูงสุด หากเท่ากันใช้ Macro-F1 และความละเอียดต่ำตามลำดับ TTA เฉลี่ยความน่าจะเป็นภาพต้นฉบับกับภาพหมุน ±3° (ไม่มี flip) เปิดใช้เฉพาะเมื่อ Validation Accuracy เพิ่มขึ้นจริงอย่างน้อย 0.1 จุดเปอร์เซ็นต์ มีต้นทุน inference ประมาณสาม forward passes จึงรายงาน throughput จริงด้วย การลองหลาย configuration บน Validation มากเกินไปอาจ overfit Validation; ให้ใช้ Test ครั้งเดียวเมื่อจบการทดลอง

Macro-F1 แบบ all classes ให้คะแนนศูนย์กับคลาสที่ไม่มีในชุดประเมินเพื่อแสดงข้อจำกัดครบถ้วน และรายงาน Macro-F1 เฉพาะคลาสที่มีตัวอย่างแยกกัน`);
code(String.raw`@torch.inference_mode()
def predict_loader(dl, tta=False):
    model.eval(); ys, probabilities = [], []
    if AMP: torch.cuda.synchronize()
    start = time.perf_counter()
    for x, y in tqdm(dl, leave=False):
        x = x.to(DEVICE, non_blocking=True, memory_format=torch.channels_last)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
            prob = model(x).float().softmax(1)
            if tta:
                # Replicate-border padding prevents artificial black corners after rotation.
                pad = max(4, int(x.shape[-1]*0.06))
                padded = torch.nn.functional.pad(x,(pad,pad,pad,pad),mode='replicate')
                for angle in [-3,3]:
                    rotated = TF.rotate(padded, angle, interpolation=T.InterpolationMode.BILINEAR)
                    rotated = TF.center_crop(rotated, list(x.shape[-2:])).contiguous(memory_format=torch.channels_last)
                    prob += model(rotated).float().softmax(1)
                prob /= 3
        probabilities.append(prob.cpu().numpy()); ys.extend(y.tolist())
    if AMP: torch.cuda.synchronize()
    return np.asarray(ys), np.concatenate(probabilities), time.perf_counter()-start

def score(y, prob):
    pred = prob.argmax(1)
    return dict(accuracy=float(accuracy_score(y,pred)),
                macro_f1_all=float(f1_score(y,pred,labels=list(range(NUM_CLASSES)),average='macro',zero_division=0)),
                macro_f1_supported=float(f1_score(y,pred,labels=np.unique(y),average='macro',zero_division=0)))

selections = []
for path in candidates:
    load_checkpoint(path)
    for size in sorted({LOW_SIZE, HIGH_SIZE}):
        yv, pv, elapsed = predict_loader(loader(val_df,size))
        selections.append(dict(checkpoint=str(path),size=size,seconds=elapsed,**score(yv,pv)))
selection_table = pd.DataFrame(selections).sort_values(['accuracy','macro_f1_all','size'],ascending=[False,False,True])
display(selection_table); selection_table.to_csv(OUT/'validation_selection.csv',index=False)
choice = selection_table.iloc[0]
load_checkpoint(choice.checkpoint); BEST_SIZE = int(choice['size'])
yv, plain_prob, plain_time = predict_loader(loader(val_df,BEST_SIZE))
_, tta_prob, tta_time = predict_loader(loader(val_df,BEST_SIZE),tta=True)
plain_score, tta_score = score(yv,plain_prob), score(yv,tta_prob)
USE_TTA = tta_score['accuracy'] >= plain_score['accuracy'] + 0.001
print('Plain:', plain_score, '| TTA:', tta_score, '| enable TTA:', USE_TTA)
torch.save(dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                config=config, class_names=class_names, size=BEST_SIZE, use_tta=bool(USE_TTA)), OUT/'best_model.pt')
`);
md(`## 7. รายงานผลจริงและภาพสำหรับนำเสนอ
Clean Train และ Validation ด้านล่างใช้โมเดลสุดท้ายกับ preprocessing คงที่ รายงานทั้งภาพผิด, confusion matrix และ recall รายคลาส หาก Test ภายในไม่มีคลาสหายาก ผลรวมไม่สามารถยืนยันประสิทธิภาพของคลาสเหล่านั้นได้ ต้องเพิ่มข้อมูลจริง การ augmentation ภาพเดียวหลายครั้งไม่ใช่ตัวอย่างอิสระสำหรับ Test

เซลล์ Test นี้ควรรันหลังตรึงตัวเลือกทั้งหมดแล้วเท่านั้น หากปรับโมเดลหลังเห็น Test ต้องเปิดเผยว่า Test ถูกใช้ในการพัฒนาแล้ว ผลจึงไม่ใช่ held-out estimate ที่เป็นกลางอีกต่อไป`);
code(String.raw`h = pd.DataFrame(history)
fig, axes = plt.subplots(1,2,figsize=(12,4))
for name in ['train','val']:
    axes[0].plot(np.arange(1,len(h)+1),h[f'{name}_accuracy'],label=name)
    axes[1].plot(np.arange(1,len(h)+1),h[f'{name}_loss'],label=name)
for ax in axes: ax.legend(); ax.set_xlabel('Epoch'); ax.grid(alpha=0.2)
axes[0].set_ylabel('Accuracy'); axes[1].set_ylabel('Smoothed CE loss')
fig.tight_layout(); fig.savefig(OUT/'training_curves.png',dpi=180); plt.show()

results, predictions = {}, {}
for name, frame in [('train',train_df),('val',val_df),('test',test_df)]:
    if frame.empty: continue
    y, prob, elapsed = predict_loader(loader(frame,BEST_SIZE),tta=USE_TTA)
    results[name] = dict(**score(y,prob), images=len(y), seconds=elapsed, images_per_second=len(y)/elapsed,
                         supported_classes=int(len(np.unique(y))))
    pred = prob.argmax(1); predictions[name] = (y, prob)
    report = classification_report(y,pred,labels=list(range(NUM_CLASSES)),target_names=class_names,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(OUT/f'{name}_classification_report.csv')
    output = frame[['path','class_name']].copy()
    output['predicted_class'] = [class_names[i] for i in pred]; output['confidence'] = prob.max(1)
    output.to_csv(OUT/f'{name}_predictions.csv',index=False)
display(pd.DataFrame(results).T)
pd.DataFrame(results).T.to_csv(OUT/'metrics.csv')
(OUT/'metrics.json').write_text(json.dumps(dict(results=results,training_seconds=training_seconds,
    best_size=BEST_SIZE,use_tta=bool(USE_TTA),observed_classes=NUM_CLASSES,expected_classes=EXPECTED_CLASSES),indent=2),encoding='utf-8')

view = 'test' if 'test' in predictions else 'val'
y, prob = predictions[view]; pred = prob.argmax(1)
fig, ax = plt.subplots(figsize=(max(12,NUM_CLASSES*0.23),max(10,NUM_CLASSES*0.21)))
ConfusionMatrixDisplay(confusion_matrix(y,pred,labels=list(range(NUM_CLASSES))),display_labels=class_names).plot(
    ax=ax,include_values=False,cmap='Blues',xticks_rotation=90,colorbar=False)
ax.set_title(f'{view}: confusion matrix'); fig.tight_layout(); fig.savefig(OUT/'confusion_matrix.png',dpi=180); plt.show()
frame = test_df if view == 'test' else val_df
wrong = np.flatnonzero(y != pred)
wrong = wrong[np.argsort(-prob[wrong].max(1))][:16]
if len(wrong):
    fig, axes = plt.subplots(int(np.ceil(len(wrong)/4)),4,figsize=(12,3*int(np.ceil(len(wrong)/4))))
    for ax in np.asarray(axes).flat: ax.axis('off')
    for ax,i in zip(np.asarray(axes).flat,wrong):
        with Image.open(frame.path.iloc[i]) as im: ax.imshow(im.convert('RGB'))
        ax.set_title(f'True {class_names[y[i]]} / Pred {class_names[pred[i]]}\np={prob[i].max():.2f}')
    fig.tight_layout(); fig.savefig(OUT/'confident_errors.png',dpi=160); plt.show()
else: print('ไม่มีภาพทำนายผิดในชุดที่แสดง')
print('Saved artifacts:', OUT.resolve())
`);
md(`## 8. โหลดโมเดลและทำนายภาพใหม่
รันเซลล์ imports/config และนิยาม preprocessing, loader, predict_loader ก่อนส่วนนี้ได้โดยไม่ต้องฝึกใหม่ confidence เป็น softmax ไม่ใช่ความน่าจะเป็นที่สอบเทียบแล้ว โมเดลจำแนกได้เฉพาะคลาสที่ฝึก หากข้อมูลยังมี 31 คลาส จะทำนาย 72 คลาสไม่ได้

ตั้ง EXTERNAL_TEST_DIR เป็นโฟลเดอร์ภาพทดสอบภายนอกเพื่อส่งออก CSV (ไม่ใช้ label ภายนอกเลือกโมเดล) ต้องใช้ class mapping ของอาจารย์เพิ่ม หากรูปแบบการส่งกำหนดชื่ออักษรจริงแทนชื่อโฟลเดอร์`);
code(String.raw`def restore_model(checkpoint_path):
    global model, NUM_CLASSES, class_names, BEST_SIZE, USE_TTA
    ck = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    class_names = ck['class_names']; NUM_CLASSES = len(class_names)
    if ck['config']['profile'] == 'balanced': model = models.efficientnet_v2_s(weights=None)
    else: model = models.mobilenet_v3_large(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features,NUM_CLASSES)
    model.load_state_dict(ck['state_dict'])
    model = model.to(DEVICE,memory_format=torch.channels_last).eval()
    BEST_SIZE, USE_TTA = ck['size'], ck['use_tta']

restore_model(OUT/'best_model.pt')
def predict_image(path, topk=5):
    frame = pd.DataFrame({'path':[str(path)],'label':[0]})
    _, prob, _ = predict_loader(loader(frame,BEST_SIZE),tta=USE_TTA)
    ids = np.argsort(-prob[0])[:min(topk,NUM_CLASSES)]
    return pd.DataFrame({'class':[class_names[i] for i in ids],'confidence':prob[0,ids]})

display(predict_image(val_df.path.iloc[0]))  # เปลี่ยนเป็น path ภาพใหม่
EXTERNAL_TEST_DIR = None  # เช่น Path('/content/external_test')
if EXTERNAL_TEST_DIR is not None:
    root = Path(EXTERNAL_TEST_DIR)
    files = sorted(p for p in root.rglob('*') if p.suffix.lower() in extensions and not p.name.startswith('._'))
    assert files, 'ไม่พบภาพ Test ภายนอก'
    ext = pd.DataFrame({'path':[str(p) for p in files],'label':0})
    _, probs, _ = predict_loader(loader(ext,BEST_SIZE),tta=USE_TTA)
    pd.DataFrame({'filename':[str(p.relative_to(root)) for p in files],
                  'predicted_class':[class_names[i] for i in probs.argmax(1)],
                  'confidence':probs.max(1)}).to_csv(OUT/'external_predictions.csv',index=False)
`);
md(`## 9. โครงนำเสนอและการทดลองเพิ่มเติม

| สไลด์ | เนื้อหา / หลักฐาน |
|---|---|
| 1 | ปัญหา เป้าหมาย 72 คลาส และจำนวนคลาสจริงที่ได้รับ |
| 2 | จำนวนภาพหลังตรวจ, class_distribution.png, class_examples.png |
| 3 | ความท้าทาย: imbalance, singleton, ตัวอักษรคล้ายกัน, ความหนาเส้น, ภาพซ้ำ และการแบ่งตามผู้เขียน |
| 4 | CNN: Fused-MBConv → MBConv/SE → global pooling → classifier |
| 5 | Transfer Learning และ freeze → fine-tune พร้อม LR สองระดับ |
| 6 | augmentation.png และเหตุผลที่ไม่กลับด้านอักษร |
| 7 | แนวคิดเพิ่ม: progressive resizing, AMP, optional balanced sampling, validation-selected TTA |
| 8 | split_counts.csv, ขั้นตอนฝึก, learning curves, เวลาและเครื่องที่ใช้ |
| 9 | Clean Train / Validation / Test Accuracy, Macro-F1, confusion matrix, confident_errors.png |
| 10 | ข้อจำกัด คลาสที่ยังประเมินไม่ได้ และข้อเสนอเพิ่มข้อมูลจริง |

### Ablation ที่ควรทำถ้ามีเวลา
ทำสำเนา Notebook และใช้ OUT แยกแต่ละ run รักษา seed/split เดิม เปรียบเทียบ **Validation** และเวลา ไม่เปิด Test ทุกครั้ง; ระหว่างพัฒนาให้ข้ามส่วน Test ในเซลล์ประเมิน

| ทดลอง | สิ่งที่ต้องการพิสูจน์ |
|---|---|
| Pretrained + augmentation (หลัก) | ค่ามาตรฐานเปรียบเทียบ |
| ปิด augmentation | ผลของการเพิ่มความหลากหลายข้อมูล |
| เปิด balanced sampling | ช่วยคลาสเล็กหรือทำให้ micro accuracy ลด |
| PROFILE='fast' | ความแม่นยำเทียบ throughput / เวลา |
| ปิด pretrained | ผลของ Transfer Learning; ต้องให้เวลาฝึกจากศูนย์เพียงพอ และไม่ใช้ช่วง freeze head |

สำหรับ scratch baseline ให้แทนการเรียกสาม stage ด้วย fit_stage('scratch', 40, LOW_SIZE, 1e-3) และ fit_stage('scratch_highres', 5, HIGH_SIZE, 1e-4) หลังสร้างโมเดล weights=None ใหม่ ถือเป็นการทดลองเพิ่มเติมที่ยังไม่ได้รัน ไม่อ้างว่าเทคนิคใดช่วยจนมีผลเปรียบเทียบจริง

### แหล่งอ้างอิง
- [EfficientNetV2 paper](https://arxiv.org/abs/2104.00298)
- [Torchvision EfficientNetV2-S / pretrained weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_v2_s.html)
- [MobileNetV3-Large](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html)
- [PyTorch Automatic Mixed Precision examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)

**ความซื่อสัตย์ในการรายงาน:** Notebook นี้เป็น pipeline ที่เตรียมไว้ ยังไม่มีค่าความแม่นยำจากการฝึกจริง ระบุ hardware, เวอร์ชัน, สัดส่วนจริง, จำนวนคลาสที่มี support และแยกผล Validation จาก Test เสมอ ไม่อ้างความแม่นยำ 100% หรือประสิทธิภาพดีที่สุดโดยยังไม่มีการทดลอง
`);
cells.forEach((cell, i) => { cell.id = `thai-cnn-${String(i+1).padStart(3,'0')}`; });
fs.writeFileSync('Project_1_Thai_Character_&_Number_Recognition.ipynb',JSON.stringify({cells,metadata:{kernelspec:{display_name:'Python 3',language:'python',name:'python3'},language_info:{name:'python',version:'3.12'},colab:{provenance:[],gpuType:'T4'},accelerator:'GPU'},nbformat:4,nbformat_minor:5},null,2));
console.log(`Wrote ${cells.length} cells`);

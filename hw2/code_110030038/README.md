# CVPDL 2025 - Competition 2: UAV Object Detection

YOLOv8-based object detection for UAV highway surveillance images.

## 環境安裝

### 1. 建立 Python 環境
```bash
conda create -n cvpdl-comp2 python=3.10 -y
conda activate cvpdl-comp2
```

### 2. 安裝套件
```bash
pip install -r requirements.txt
```

### 3. 驗證安裝
```bash
python -c "import torch; print(torch.cuda.is_available())"
python -c "from ultralytics import YOLO; print('YOLO OK')"
```

---

## 資料準備

將資料集放置於 `./dataset/` 目錄下：
```
./dataset/
├── train/
│   ├── img000001.png
│   ├── img000001.txt
│   └── ...
└── test/
    ├── img000001.png
    └── ...
```

標註格式為 `<class>,<x>,<y>,<w>,<h>`（絕對座標）。

---

## 訓練流程

### Stage 1: 80/20 Split 訓練（RFS + 1920）
```python
from ultralytics import YOLO
from pathlib import Path
import yaml

# 1. 建立 YOLO 資料集格式（含 RFS rebalancing）
# 執行 data preprocessing 與 RFS rebalancing
# 詳見 training notebook 的 Cell 4-5

# 2. 訓練
model = YOLO('yolov8s.yaml')  # from scratch

results = model.train(
    data='yolo_dataset_rebalanced/data.yaml',
    epochs=140,
    imgsz=1920,
    batch=2,
    nbs=16,
    device=0,
    workers=4,
    patience=20,
    pretrained=False,
    optimizer='SGD',
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    amp=True,
    cache=False,
    close_mosaic=15,
    project='runs/rebalance',
    name='rfs_s1920',
    seed=42
)
```

**預期結果：**
- Early stopping at epoch ~77
- Val mAP@50:95 ≈ 0.269

### Stage 2: 100% Data Fine-tune
```python
# 載入 Stage 1 best weight
model = YOLO('runs/rebalance/rfs_s1920/weights/best.pt')

# 使用全部資料（train + val）fine-tune
results = model.train(
    data='yolo_dataset_rebalanced/data_all.yaml',  # train+val merged
    epochs=20,
    imgsz=1920,
    batch=2,
    nbs=16,
    device=0,
    patience=0,  # 不使用 early stopping
    lr0=0.01,
    mosaic=0.0,  # 關閉強增強
    project='runs/rebalance',
    name='rfs_s1920_ft20',
    pretrained=False
)
```

**預期結果：**
- Kaggle Public Score ≈ 0.276

---

## 推論與提交

### 單模型推論（最佳）
```python
from ultralytics import YOLO
import pandas as pd
from pathlib import Path

model = YOLO('runs/rebalance/rfs_s1920_ft20/weights/last.pt')

# 推論參數
CONF = 0.001
IOU = 0.65
IMGSZ = 1920

# 產生預測
test_images = sorted(Path('./dataset/test').glob('*.png'))
rows = []

for img_path in test_images:
    pred = model.predict(
        img_path,
        conf=CONF,
        iou=IOU,
        imgsz=IMGSZ,
        agnostic_nms=True,
        max_det=1500,
        verbose=False
    )[0]
    
    tokens = []
    for box in pred.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        score = float(box.conf[0])
        cls = int(box.cls[0])
        tokens.extend([
            f"{score:.6f}",
            f"{x1:.2f}", f"{y1:.2f}",
            f"{x2-x1:.2f}", f"{y2-y1:.2f}",
            str(cls)
        ])
    
    img_id = int(img_path.stem.replace('img', ''))
    rows.append({'Image_ID': img_id, 'PredictionString': ' '.join(tokens)})

df = pd.DataFrame(rows).sort_values('Image_ID')
df.to_csv('submission.csv', index=False)
print(f"✅ Saved submission.csv with {len(df)} images")
```

---

## VRAM 優化設定

在訓練前加入以下程式碼，確保 VRAM 使用不超過 12GB：
```python
import os
import torch

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64"
torch.cuda.empty_cache()
torch.cuda.set_per_process_memory_fraction(0.82, 0)
```

---

## 重現最佳結果

### 快速重現（使用提供的權重）

如果有提供預訓練權重：
```python
from ultralytics import YOLO

model = YOLO('best_model.pt')

# 直接推論
model.predict(
    source='./dataset/test',
    conf=0.001,
    iou=0.65,
    imgsz=1920,
    agnostic_nms=True,
    save_txt=False,
    save_conf=True
)
```

### 完整重現（從頭訓練）

1. 執行 Stage 1 訓練
2. 執行 Stage 2 fine-tune
3. 使用最佳推論參數產生提交檔案

---

## 實驗結果

| 模型 | 配置 | Val mAP@50:95 | Test Score |
|------|------|---------------|------------|
| Baseline | YOLOv8s, 640 | 0.183 | - |
| RFS | YOLOv8s, 640 | 0.206 | - |
| RFS + High-res | YOLOv8s, 1920 | 0.269 | 0.266 |
| **RFS + FT20** | **YOLOv8s, 1920** | **-** | **0.276** |
| YOLOv8n-P2 | 1536, batch=1 | 0.250 | 0.236 |
| Ensemble (3w+TTA) | WBF | - | 0.271 |

---

## 目錄結構
```
.
├── dataset/
│   ├── train/
│   └── test/
├── yolo_dataset/              # Stage 1 格式
├── yolo_dataset_rebalanced/   # RFS rebalanced
├── runs/
│   └── rebalance/
│       ├── rfs_s1920/         # Stage 1 權重
│       └── rfs_s1920_ft20/    # Stage 2 權重
├── README.md
├── requirements.txt
└── submission.csv
```

---

## 注意事項

1. **VRAM 限制**：確保每張 GPU VRAM ≤ 12GB
2. **訓練時間**：Stage 1 約需 3-4 小時（H100）
3. **隨機種子**：使用 SEED=42 確保可重現性
4. **推論參數**：conf=0.001、iou=0.65 為最佳組合

---

## 參考文獻

- Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics
- SOD-YOLO (P2 head): https://arxiv.org/abs/2507.12727
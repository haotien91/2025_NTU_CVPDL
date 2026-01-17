README.md
# CVPDL 2025 HW1 - Pig Detection

YOLOv8-Small 從頭訓練的豬隻偵測系統，使用 Test-Time Augmentation 和 Multi-Epoch Ensemble 達到 mAP50-95 = 0.32033。

## 環境需求

- Python 3.10+
- CUDA 11.8+ (建議)
- GPU 記憶體: 16GB+ (推薦 24GB+)

## 安裝步驟

### 1. 建立虛擬環境

```bash
conda create -n pig-detection python=3.10
conda activate pig-detection
```

### 2. 安裝套件

```bash
pip install -r requirements.txt
```

### 資料準備

將資料集放置於以下結構：

```bash
./dataset/
├── train/
│   ├── img/          # 訓練圖片
│   └── gt.txt        # 標註檔
└── test/
    └── img/          # 測試圖片
```

### 使用方式

#### 完整流程 (訓練 + 推理)

直接執行 Jupyter Notebook：

```bash
jupyter notebook YOLO-v8-small.ipynb
```

按照 Cell 順序執行：

```bash
1	Cell 1-2: 環境設定與資料準備
2	Cell 3: 訓練 YOLOv8-Small (160 epochs)
3	Cell 4: 單模型推理測試
4	Cell 5: Ensemble 推理 (最終提交)
```

#### 僅執行推理

如果已有訓練好的模型，可以直接執行推理：

```python
# 單模型推理
from ultralytics import YOLO

model = YOLO('runs/detect/yolov8s_scratch_160ep/weights/epoch120.pt')
results = model.predict(
    source='dataset/test/img',
    conf=0.001,
    iou=0.4,
    imgsz=1280,
    save_txt=True,
    save_conf=True
)
```

Ensemble 推理 (推薦)

```bash
# 在 notebook 中執行 Cell 5
# 或直接執行：
python -c "from YOLO_v8_small import ensemble_final; ensemble_final('submission', conf=0.001)"
```

#### 訓練配置

預設參數

- 模型: YOLOv8-Small (from scratch)
- Epochs: 160
- Image size: 1280px
- Batch size: 16
- Optimizer: AdamW
- Learning rate: 0.01 (auto schedule)
- AMP: Enabled
- Cache: RAM

關鍵設定說明

- Batch size = 16: 小數據集 (1266 張) 需要小 batch 以增加梯度更新頻率
- Image size = 1280: 從原始 640×360 放大以保留細節
- No validation split: 100% 資料用於訓練，依賴 Kaggle 測試集評估
- save_period = 10: 每 10 epochs 儲存 checkpoint

#### 推理配置

TTA (Test-Time Augmentation)

```python
# 水平翻轉 + NMS 融合
inference_tta(
    weight_path='runs/detect/yolov8s_scratch_160ep/weights/epoch120.pt',
    output_name='submission_tta',
    conf=0.001,
    iou=0.4,
    imgsz=1280
)
```

Ensemble

```python
# 使用 epoch 80/110/120 + WBF
ensemble_final(
    output_name='final_ensemble_wbf',
    conf=0.001,
    iou_fusion=0.5
)
```

#### 輸出格式

推理結果儲存於 yolo_results/ 目錄，格式為：

```
Image_ID,PredictionString
1,0.95 100 200 50 60 0 0.92 150 220 48 58 0
2,0.88 80 180 45 55 0
```

每個預測框格式：confidence x y width height class_id
# 電腦視覺與深度學習實作 CVPDL 2025

## 📋 課程內容

本專案包含「電腦視覺與深度學習實作」課程的所有作業與期末專案，涵蓋目標偵測、影像識別等深度學習核心技術。

## 📁 專案架構

```
CVPDL/
├── hw1/                    # 作業一：豬隻偵測
│   ├── code_110030038/     # 程式碼
│   └── report_110030038.pdf
├── hw2/                    # 作業二：UAV 物件偵測
│   ├── code_110030038/     # 程式碼
│   └── report_110030038.pdf
├── hw3/                    # 作業三：影像生成
│   ├── code_110030038/     # 程式碼
│   ├── generated_images/   # 生成結果
│   └── report_110030038.pdf
└── final_project/          # 期末專案
    └── report.pdf
```

## 🎯 作業說明

### HW1 - Pig Detection（豬隻偵測）

使用 **YOLOv8-Small** 從頭訓練的物件偵測系統，目標是在監控畫面中偵測豬隻。

| 項目 | 說明 |
|------|------|
| 模型 | YOLOv8-Small (from scratch) |
| 技術 | TTA + Multi-Epoch Ensemble |
| 成績 | mAP50-95 = **0.32033** |

---

### HW2 - UAV Object Detection（無人機物件偵測）

針對 UAV 高空拍攝的高速公路監控影像進行多類別物件偵測。

| 項目 | 說明 |
|------|------|
| 模型 | YOLOv8-Small |
| 技術 | RFS (Re-balanced Focal Sampling) + High-resolution (1920px) |
| 成績 | Test Score = **0.276** |

#### 訓練策略
1. **Stage 1**: 80/20 Split + RFS rebalancing
2. **Stage 2**: 100% Data Fine-tune (20 epochs)

---

### HW3 - Image Generation（影像生成）

使用生成式模型進行影像合成任務。

- 詳細內容請參閱 `hw3/code_110030038/code.ipynb`

---

### Final Project（期末專案）

- 詳細內容請參閱 `final_project/report.pdf`

## 🛠️ 環境需求

- Python 3.10+
- CUDA 11.8+ (建議)
- GPU VRAM: 16GB+ (推薦 24GB+)

### 主要套件

```bash
# 通用安裝
pip install torch torchvision
pip install ultralytics  # YOLOv8
pip install pandas numpy opencv-python
```

各作業詳細環境請參考對應目錄中的 `requirements.txt`。

## 📖 使用方式

每個作業目錄中都包含獨立的 README.md，說明：
- 資料準備方式
- 訓練流程
- 推理與提交方法

```bash
# 範例：HW1
cd hw1/code_110030038
pip install -r requirements.txt
# 依照 README.md 執行訓練或推理
```

## 📊 成績總覽

| 作業 | 任務 | 模型 | 成績 |
|------|------|------|------|
| HW1 | Pig Detection | YOLOv8s | mAP50-95: 0.320 |
| HW2 | UAV Detection | YOLOv8s | Score: 0.276 |
| HW3 | Image Generation | - | 詳見報告 |

## 🔗 參考資源

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [PyTorch](https://pytorch.org/)
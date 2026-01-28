# 🫀 Heart Failure Prediction with Genetic Algorithm

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org/)
[![DEAP](https://img.shields.io/badge/DEAP-1.4+-green.svg)](https://deap.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Dự đoán nguy cơ suy tim và tối ưu hóa đặc trưng bằng Giải thuật di truyền (Genetic Algorithm)

**Author:** Nguyen Thanh Cong | **Date:** January 28, 2026

---

## 📊 Tổng Quan

Dự án này sử dụng **Genetic Algorithm (GA)** để chọn lọc đặc trưng tối ưu cho bài toán dự đoán suy tim, so sánh hiệu suất của 5 mô hình Machine Learning khi sử dụng **toàn bộ features** và **GA-selected features**.

### 🎯 Kết Quả Chính

| Metric | Full Features (11) | GA Features (6) | Hiệu Quả |
|--------|-------------------|-----------------|----------|
| **Best Model** | Random Forest | MLP | - |
| **F1-Score** | 0.9082 | 0.8812 | 97% hiệu suất |
| **Features** | 11 | 6 | Giảm 45.5% |

✨ **GA đạt 97% hiệu suất với chỉ 55% số features!**

---

## 🚀 Quick Start

### Cài Đặt

```bash
# Clone repository
git clone <repository-url>
cd BTL

# Tạo virtual environment
python -m venv venv
.\venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Cài dependencies
pip install -r requirements.txt
```

### Chạy Pipeline

```bash
# Chạy toàn bộ pipeline (preprocessing → GA → training → evaluation)
python main.py
```

**Thời gian:** ~10-15 phút | **Output:** `results/` (models, metrics, figures)

---

## 📁 Cấu Trúc Project

```
BTL/
├── config.py                 # Cấu hình hyperparameters
├── main.py                   # Pipeline tự động
├── requirements.txt          # Dependencies
│
├── data/
│   ├── raw/heart.csv         # Dataset gốc (918 samples)
│   └── processed/            # Dữ liệu đã xử lý
│
├── src/                      # Source code modules
│   ├── data_preprocessing.py
│   ├── genetic_algorithm.py
│   ├── models.py
│   ├── evaluation.py
│   └── visualization.py
│
├── results/                  # Kết quả output
│   ├── models/               # 10 trained models (.pkl)
│   ├── metrics/              # CSV evaluation results
│   └── figures/              # PNG visualizations
│
├── notebooks/                # Jupyter notebooks cho Colab
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_genetic_algorithm.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_evaluation_visualization.ipynb
│
└── documentation/            # Tài liệu chi tiết
```

---

## 🧬 Genetic Algorithm

- **Framework:** DEAP 1.4+
- **Population:** 50 individuals
- **Generations:** 30 (early stopping sau 10 gens)
- **Fitness:** F1-score (Random Forest + 5-fold CV)
- **Operators:** Tournament selection, Uniform crossover, Bit-flip mutation

**Features đã chọn:** `Sex`, `ChestPainType`, `Cholesterol`, `FastingBS`, `MaxHR`, `ST_Slope`

---

## 🤖 Models & Hyperparameter Tuning

| Model | GridSearchCV | Best Params (Full) | F1-Score |
|-------|--------------|-------------------|----------|
| **Naive Bayes** | ❌ | Default | 0.9029 |
| **SVM** | ✅ | C=0.1, gamma=0.1 | 0.8940 |
| **MLP** | ✅ | (64,32), lr=0.01 | 0.8704 |
| **Random Forest** | ✅ | n=300, depth=20 | **0.9082** |
| **XGBoost** | ✅ | n=100, lr=0.05 | 0.8976 |

---

## 📊 Kết Quả Chi Tiết

Xem đầy đủ tại:
- **Metrics:** `results/metrics/comparison.csv`
- **Visualizations:** `results/figures/`
  - `ga_convergence.png` - Quá trình tiến hóa GA
  - `feature_selection.png` - Features được chọn
  - `roc_curves.png` - ROC curves của 5 models
  - `metrics_comparison.png` - So sánh Full vs GA

---

## 💻 Chạy Trên Google Colab

### 📓 4 Notebooks (Chạy Theo Thứ Tự)

1. **01_data_preprocessing.ipynb** (~2-3 phút)
2. **02_genetic_algorithm.ipynb** (~5-10 phút)
3. **03_model_training.ipynb** (~20-30 phút)
4. **04_evaluation_visualization.ipynb** (~3-5 phút)

📖 **Hướng dẫn chi tiết:** [`COLAB_GUIDE.md`](COLAB_GUIDE.md)

---

## 🛠️ Tech Stack

- **Python:** 3.10+
- **ML:** scikit-learn 1.3+, XGBoost 2.0+
- **GA:** DEAP 1.4+
- **Viz:** matplotlib 3.7+, seaborn 0.12+
- **Data:** pandas 2.0+, numpy 1.24+

---

## 📚 Documentation

- **Quick Start:** [`documentation/QUICKSTART.md`](documentation/QUICKSTART.md)
- **Project Summary:** [`documentation/PROJECT_SUMMARY.md`](documentation/PROJECT_SUMMARY.md)
- **Colab Guide:** [`COLAB_GUIDE.md`](COLAB_GUIDE.md)

---

## 📄 License

MIT License - See [LICENSE](LICENSE) for details

---

**Last Updated:** 2026-01-28

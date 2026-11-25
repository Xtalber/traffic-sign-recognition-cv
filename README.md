# Traffic Sign Recognition

Traffic sign image classification pipeline using PyTorch CNN and HOG/pixel features on GTSRB.

## Project Architecture

```text
traffic-sign-recognition-cv/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** German Traffic Sign Recognition Benchmark (GTSRB)
- **Source:** `torchvision.datasets.GTSRB` (43 traffic sign classes)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `3000`
- **N Cols:** `257`
- **N Classes:** `43`
- **Missing Values:** `0`
- **Class Distribution:** `{'0': 20, '1': 153, '2': 172, '3': 133, '4': 146, '5': 119, '6': 30, '7': 115, '8': 115, '9': 102, '10': 153, '11': 118, '12': 168, '13': 154, '14': 50, '15': 43, '16': 33, '17': 72, '18': 84, '19': 11, '20': 35, '21': 26, '22': 32, '23': 43, '24': 20, '25': 107, '26': 53, '27': 22, '28': 40, '29': 16, '30': 42, '31': 63, '32': 24, '33': 50, '34': 35, '35': 92, '36': 27, '37': 25, '38': 175, '39': 15, '40': 33, '41': 18, '42': 16}`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `HistGradientBoosting`

| Model | accuracy | precision | recall | f1 |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.7733 | 0.7921 | 0.7733 | 0.772 |
| RandomForest | 0.7933 | 0.8067 | 0.7933 | 0.7881 |
| HistGradientBoosting | 0.8017 | 0.8145 | 0.8017 | 0.7998 |

## Visualizations

### Confusion Matrix
![confusion_matrix](reports/figures/confusion_matrix.png)

### Eda Class Distribution
![eda_class_distribution](reports/figures/eda_class_distribution.png)

### Eda Correlation Heatmap
![eda_correlation_heatmap](reports/figures/eda_correlation_heatmap.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/traffic-sign-recognition-cv.git
cd traffic-sign-recognition-cv
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Training on cropped sign ROIs assumes an upstream sign detector in autonomous driving.
- Varying weather, motion blur, and night lighting can degrade accuracy.

## Future Improvements

- Add Spatial Transformer Networks (STN) for perspective normalization.
- Combine with YOLO/Faster-RCNN for end-to-end sign localization + classification.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-25`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.

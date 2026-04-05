# Traffic Situation Classification

Multi-class traffic classification using ensemble methods and neural networks — implemented in both **scikit-learn** and **PySpark**.

## Problem Statement

Given vehicle counts (cars, bikes, buses, trucks) at a traffic junction, predict the **Traffic Situation** (e.g., low, normal, high, heavy). The dataset is class-imbalanced, so each model is evaluated under three sampling strategies: **normal**, **over-sampled (SMOTE)**, and **under-sampled**.

## Models

| Module | Algorithm | Framework |
|---|---|---|
| `sklearn_models.py` | Bagging, AdaBoost, Random Forest | scikit-learn |
| `sklearn_neural_net.py` | MLP Classifier | scikit-learn |
| `pyspark_random_forest.py` | Random Forest | PySpark MLlib |
| `pyspark_neural_net.py` | Multilayer Perceptron | PySpark MLlib |

## Project Structure

```
traffic-classification/
├── data/
│   └── Traffic.csv          # Dataset (not tracked by git — add manually)
├── data_preparation.py      # Loading, cleaning, train/val splits, resampling
├── sklearn_models.py        # Bagging, AdaBoost, Random Forest (sklearn)
├── sklearn_neural_net.py    # MLP neural network (sklearn)
├── pyspark_random_forest.py # Random Forest (PySpark)
├── pyspark_neural_net.py    # Multilayer Perceptron (PySpark)
├── pyspark_utils.py         # Shared PySpark metrics & resampling helpers
├── main.py                  # Unified entry point
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

**Traffic.csv** — sourced from [Kaggle: Traffic Prediction Dataset](https://www.kaggle.com/datasets/hasibullahaman/traffic-prediction-dataset)

| Column | Description |
|---|---|
| CarCount | Number of cars |
| BikeCount | Number of bikes |
| BusCount | Number of buses |
| TruckCount | Number of trucks |
| Traffic Situation | Target label (low / normal / high / heavy) |

> `Time`, `Date`, `Day of the week`, and `Total` columns are dropped during preprocessing.

Place `Traffic.csv` inside a `data/` folder before running.

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/traffic-classification.git
cd traffic-classification

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset
mkdir data
cp /path/to/Traffic.csv data/
```

## Running

```bash
# Run all experiments (sklearn + PySpark)
python main.py

# Run only sklearn models
python main.py --sklearn-only

# Run only PySpark models
python main.py --pyspark-only

# Run individual modules directly
python pyspark_random_forest.py
python pyspark_neural_net.py
```

## Results Summary

Each model prints a full `classification_report` (precision, recall, F1, accuracy) for every sampling strategy. The Random Forest module also saves a **feature importance bar chart** (`feature_importances.png`).

## Key Findings

- **Random Forest** (sklearn) achieved the best overall accuracy under normal sampling.
- **Over-sampling (SMOTE)** improved recall on minority traffic classes across all models.
- **PySpark** models scale to larger datasets and mirror sklearn results closely.
- `CarCount` and `TruckCount` were consistently the most important features.

## Requirements

- Python 3.8+
- Java 8 or 11 (required for PySpark)
- See `requirements.txt` for Python packages

## Author

Anwesa Satpathy

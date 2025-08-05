# Neuro-Symbolic Knowledge Tracing Project

A modular deep learning project integrating symbolic reasoning into various knowledge tracing models

---

## 📁 Project Structure

```
/config/                    # All configuration file used are defined here
main.py                     # Entry point
models.py                   # KT model definitions
train.py                    # Training and evaluation routines
data_preprocessing.py       # Data loading, symbolic score computation
metrics_utils.py            # Metric plots, SHAP visualization
compare_metrics.py          # Comparison of different models
```

---

## 🚀 How to Run

1. Install dependencies:
```bash
pip install torch sklearn pandas matplotlib shap networkx
```

2. Place `Download Datasets and place them in the dataset folder` inside the project root.

3. Launch training and evaluation:
```bash
python main.py
```

- This will automatically:
  - Load and preprocess the dataset
  - Build the inferred prerequisite graph
  - Train SymbolicDKT and SymbolicBKT models
  - Evaluate and save metrics to `/Results/`
  - Plot training loss, SHAP feature importance visualizations etc.

---

## 🔥 Features
- Neuro-symbolic reasoning via symbolic mastery scores
- Inferred curriculum graphs from temporal student performance
- LSTM-based KT models
- Fully GPU/CPU adaptive
- Results organized and reproducible

---
## 🧠 Acknowledgements
- ASSISTments dataset
- Techniques inspired by DKT, BKT models in educational data mining

---

Made with ❤️ for advancing trustworthy AI in education.


# Optimized Text Classification Framework Using Deep Ensemble Language Approach for Hindi Language

This project implements a multi-class Hindi text classification system using a Deep Ensemble approach combining CNN, BiLSTM, and IndicBERT (Transformer) models.

## Project Structure

```
hindi_text_classifier/
│
├── data/
│   ├── raw/
│   ├── processed/
│
├── models/
│   ├── cnn.py            # CNN Model Implementation
│   ├── lstm.py           # BiLSTM Model Implementation
│   ├── transformer.py    # IndicBERT Transformer Model
│   ├── ensemble.py       # Ensemble Logic (Weighted & Stacking)
│
├── training/
│   ├── train.py          # Main Training Script (Sequential Training + Stacking)
│   ├── evaluate.py       # Evaluation Script
│
├── utils/
│   ├── preprocessing.py  # Text Cleaning & Tokenization
│   ├── dataset.py        # Dataset & Synthetic Data Generation
│   ├── metrics.py        # Metrics Calculation & Visualization
│
├── api/
│   ├── app.py            # FastAPI Application
│
├── config.py             # Configuration & Hyperparameters
├── requirements.txt      # Python Dependencies
└── README.md             # Project Documentation
```

## Features

- **Multi-Class Classification**: Classifies Hindi text into 5 domains: Political, Agricultural, Population, Economics, Technology.
- **Deep Ensemble**: Combines predictions from CNN, BiLSTM, and IndicBERT using Stacking (Logistic Regression Meta-Classifier) or Weighted Averaging.
- **Synthetic Data Generation**: Automatically generates a structured synthetic dataset if real data is not provided.
- **Production-Ready API**: FastAPI based REST API for real-time inference.
- **GPU Support**: Optimized for GPU acceleration if available.

## Setup Instructions

1. **Clone the repository** (if applicable) or navigate to the project directory.

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Data Preparation**:
   The system automatically generates synthetic data if `data/processed/train.csv` is missing. No manual action needed.

## Training

To train all models (CNN, LSTM, Transformer) and the ensemble meta-classifier, run:

```bash
python training/train.py
```

This will:
- Generate synthetic data (if needed).
- Preprocess data and train tokenizers.
- Train CNN, BiLSTM, and Transformer models sequentially.
- Save best model checkpoints in `models/`.
- Train the Ensemble Stacking model on validation predictions.
- Save the meta-classifier.

## Evaluation

To evaluate the trained models on the test set and generate metrics/plots:

```bash
python training/evaluate.py
```

Outputs:
- `metrics.json`: Detailed metrics (Accuracy, Precision, Recall, F1) for all models.
- `confusion_matrix.png`: Confusion matrix for the best performing ensemble model.
- `classification_report.txt`: Text report of classification metrics.

## API Deployment

To start the inference API:

```bash
uvicorn api.app:app --reload
```

The API will be available at `http://localhost:8000`.

### API Usage

**Endpoint:** `POST /predict`

**Request Body:**
```json
{
  "text": "भारत की अर्थव्यवस्था में वृद्धि हो रही है"
}
```

**Response:**
```json
{
  "predicted_label": "Economics",
  "confidence": 0.93,
  "model_breakdown": {
      "cnn": {"Political": 0.1, ...},
      "lstm": {...},
      "transformer": {...}
  }
}
```

## Configuration

You can adjust hyperparameters, paths, and ensemble weights in `config.py`.

## Requirements

- Python 3.10+
- PyTorch with CUDA support (recommended for faster training)

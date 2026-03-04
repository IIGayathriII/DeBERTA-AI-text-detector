# Quick Start Guide - AI-Generated Text Detector

## Overview

This guide walks you through fine-tuning a DeBERTa model for AI text detection using the **DAIGT v3 dataset** from Kaggle.

## Step-by-Step Instructions

### 0. Setup Kaggle API (First Time Only)

The project uses the **DAIGT v3 dataset** from Kaggle, which contains real human and AI-generated text samples.

**Setup Kaggle Credentials:**
```bash
# 1. Go to: https://www.kaggle.com/settings/account
# 2. Click "Create New Token" (downloads kaggle.json)
# 3. Move file to your home directory:
#    Windows: C:\Users\<username>\.kaggle\kaggle.json
#    Linux/Mac: ~/.kaggle/kaggle.json
# 4. (Linux/Mac only): chmod 600 ~/.kaggle/kaggle.json
```

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- PyTorch (deep learning framework)
- Hugging Face Transformers
- Kaggle API (for dataset download)
- scikit-learn (for metrics)
- CUDA support (if you have an NVIDIA GPU)

### 2. Prepare Your Data

```bash
python prepare_data.py
```

**What it does:**
- **Downloads** DAIGT v3 dataset from Kaggle (~10K+ labeled samples)
- **Processes** human vs AI-generated text
- **Cleans** and filters texts for quality
- **Splits** into train/val/test sets (80/10/10)
- **Saves** to `data/` folder

**About DAIGT v3 Dataset:**
- Real human essays from multiple sources
- Real AI-generated text from GPT, Claude, etc.
- High-quality labels from domain experts
- Kaggle: https://www.kaggle.com/datasets/symyksr/detecting-ai-generated-text-v3-train-dataset

**Output files:**
- `data/train.csv` - Training data
- `data/val.csv` - Validation data
- `data/test.csv` - Test data
- `data/label_mapping.json` - Label definitions

**Time:** ~2-5 minutes (with internet connection)

### 3. Train the Model (Transfer Learning)

```bash
python train.py
```

**What it does:**
- **Loads** pre-trained DeBERTa v3 Base (139M parameters)
- **Fine-tunes** on DAIGT v3 data using transfer learning (NOT from scratch)
- **Evaluates** on validation set every 100 steps
- **Early stops** if validation metric doesn't improve
- **Saves** best model to `models/deberta_ai_detector/`

**Expected output:**
```
Loading model: microsoft/deberta-v3-base
Loading datasets...
Tokenizing datasets...
Starting training...
[Training progress bar]

Evaluating on test set...
Test Results:
  test_accuracy: 0.93
  test_f1: 0.91
  test_precision: 0.94
  test_recall: 0.89
```

**Time:** 
- GPU (RTX 3060): ~30-45 minutes
- GPU (A100): ~10-15 minutes
- CPU: 2-4 hours

**Output files:**
- `models/deberta_ai_detector/config.json` - Model config
- `models/deberta_ai_detector/pytorch_model.bin` - Model weights (~500MB)
- `models/deberta_ai_detector/tokenizer.json` - Tokenizer
- `models/deberta_ai_detector/test_results.json` - Performance metrics

### 4. Use the Model for Predictions

#### Option A: Simple Prediction

```python
from inference import AITextDetector

detector = AITextDetector()

# Single prediction
result = detector.predict("Your text here...")
print(result)
# Output:
# {
#   'prediction': 'human',
#   'is_ai_generated': False,
#   'confidence': 0.95,
#   'probabilities': {'human': 0.95, 'ai_generated': 0.05}
# }
```

#### Option B: Batch Processing (Much Faster)

```python
from batch_process import BatchAnalyzer

analyzer = BatchAnalyzer()

# Process multiple texts at once (much faster than single predictions)
texts = ["Text 1...", "Text 2...", "Text 3..."]
results = analyzer.analyze_texts(texts)

# Or process CSV file
results_df = analyzer.analyze_csv(
    "your_data.csv",
    text_column="text",
    output_csv="results.csv"
)
```

#### Option C: Detailed Analysis

```python
from inference import AITextDetector

detector = AITextDetector()

analysis = detector.analyze_text("Your text here...")
print(f"Text length: {analysis['text_length']} characters")
print(f"Word count: {analysis['word_count']} words")
print(f"Prediction: {analysis['prediction']}")
print(f"Confidence: {analysis['confidence']*100:.1f}%")
```

### 5. Evaluate Model Performance

```bash
python evaluate.py
```

**Generates:**
- Confusion matrix visualization
- ROC curve
- Detailed classification metrics
- Per-confidence-level analysis
- All saved to `results/` folder

## Understanding the Output

### Prediction Result
```python
{
    'prediction': 'ai_generated',           # Label: 'human' or 'ai_generated'
    'is_ai_generated': True,                # Boolean flag
    'confidence': 0.92,                     # 0.0-1.0 confidence score
    'probabilities': {                      # Detailed probabilities
        'human': 0.08,
        'ai_generated': 0.92
    }
}
```

### Interpretation
- **Confidence > 0.9**: Very high certainty
- **Confidence 0.7-0.9**: High certainty
- **Confidence 0.5-0.7**: Moderate certainty
- **Confidence < 0.5**: Low certainty (edge case)

## Expected Performance

With DAIGT v3 dataset and transfer learning:
- **Accuracy**: 90-96%
- **Precision**: 92-97%
- **Recall**: 88-94%
- **F1 Score**: 90-95%

## Common Use Cases

### 1. Check a Single Piece of Text

```python
from inference import AITextDetector

detector = AITextDetector()
result = detector.predict("Is this AI or human?")
print(f"Prediction: {result['prediction']} ({result['confidence']*100:.0f}%)")
```

### 2. Analyze Multiple Texts from a File

```python
from batch_process import BatchAnalyzer

analyzer = BatchAnalyzer()
results = analyzer.analyze_csv("texts.csv", text_column="content")
results.to_csv("predictions.csv", index=False)

# Summary
print(f"AI texts detected: {results['is_ai_generated'].sum()}")
print(f"Human texts: {(~results['is_ai_generated']).sum()}")
```

### 3. Run the API Server

```bash
python api.py
```

Then make predictions via HTTP:
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text here"}'
```

## Troubleshooting

### Kaggle Credentials Error
```bash
# Step 1: Download API token from https://www.kaggle.com/settings/account
# Step 2: Save to ~/.kaggle/kaggle.json
# Step 3: Set permissions (Linux/Mac): chmod 600 ~/.kaggle/kaggle.json
# Step 4: Install kaggle: pip install kaggle
# Step 5: Run again: python prepare_data.py
```

### GPU Memory Error
```python
# In config.py or train.py:
TrainingConfig.train_batch_size = 8  # was 16
TrainingConfig.gradient_accumulation_steps = 2
```

### Model not found
```bash
# Ensure training completed successfully:
python train.py
```

### Slow inference
```python
# Use batch_process.py instead for multiple texts
# It's much faster than single predictions
from batch_process import BatchAnalyzer
analyzer = BatchAnalyzer(batch_size=32)
results = analyzer.analyze_texts(texts)
```

## Performance Tips

### For Better Accuracy
1. Use the full DAIGT v3 dataset (not just a sample)
2. Train for more epochs (5-10)
3. Use a larger model (DeBERTa-Large)
4. Increase max_seq_length to 768

### For Faster Inference
1. Use batch processing instead of single predictions
2. Use GPU
3. Use the base model (not large)
4. Reduce batch size if OOM

### For Production Deployment
1. Use ONNX export for smaller model
2. Quantize model for faster inference
3. Deploy as REST API using Flask/FastAPI
4. Use model compression techniques

## File Structure

```
nextword/
├── prepare_data.py      # Step 1: Download and prepare Kaggle data
├── train.py             # Step 2: Fine-tune DeBERTa model
├── inference.py         # Step 3: Make predictions
├── evaluate.py          # Step 4: Evaluate performance
├── batch_process.py     # Batch inference
├── api.py              # REST API server
├── config.py           # Configuration
├── requirements.txt    # Dependencies
│
├── data/               # (created by prepare_data.py)
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   └── label_mapping.json
│
├── models/             # (created by train.py)
│   └── deberta_ai_detector/
│       ├── config.json
│       ├── pytorch_model.bin
│       └── tokenizer.json
│
└── results/            # (created by train.py)
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── evaluation_metrics.txt
```

## Next Steps

1. **Setup Kaggle** (5 minutes)
2. **Prepare data** (5 minutes): `python prepare_data.py`
3. **Train model** (30-60 minutes): `python train.py`
4. **Make predictions** (instant): `python examples.py`
5. **Deploy API** (optional): `python api.py`

## Support

- **Full docs**: See [README.md](README.md)
- **Issues**: Check [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
- **Examples**: Run [examples.py](examples.py)
- **Configuration**: Edit [config.py](config.py)

Good luck with your AI text detection model! 🚀

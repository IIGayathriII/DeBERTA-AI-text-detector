# AI-Generated Text Detector using Fine-tuned DeBERTa

A production-ready binary classifier that distinguishes between human-written and AI-generated text using **transfer learning** with a fine-tuned Microsoft DeBERTa v3 model.

## 📋 Project Overview

This project implements a machine learning solution to detect AI-generated text by leveraging:
- **Dataset**: DAIGT v3 (Detecting AI Generated Text) from Kaggle - ~10K+ labeled samples
- **Model**: Microsoft DeBERTa v3 Base (Decoding-enhanced BERT with Disentangled Attention)
- **Approach**: Transfer Learning + Fine-tuning (not training from scratch)
- **Task**: Binary classification (Human vs. AI-Generated)
- **Framework**: Hugging Face Transformers

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- CUDA 11.8+ (optional, for GPU acceleration)

### Installation

```bash
# Clone or navigate to the project directory
cd nextword

# Install dependencies (includes Kaggle API)
pip install -r requirements.txt

# Setup Kaggle API credentials:
# 1. Go to: https://www.kaggle.com/settings/account
# 2. Click "Create New Token" (downloads kaggle.json)
# 3. Copy it to: ~/.kaggle/kaggle.json
# 4. On Linux/Mac: chmod 600 ~/.kaggle/kaggle.json
```

### Training Pipeline

#### Step 1: Prepare Data (Using Kaggle DAIGT v3 Dataset)
```bash
python prepare_data.py
```

This script:
- **Downloads** the DAIGT v3 dataset from Kaggle (10K+ labeled samples)
- **Processes** human and AI-generated text examples
- **Cleans** and filters texts for quality
- **Splits** into train/val/test sets (80/10/10)
- **Saves** to `data/` directory

**What is DAIGT v3?**
- Real human essays from multiple sources
- Real AI-generated text from various models (GPT, Claude, etc.)
- High-quality labels from domain experts
- Kaggle: https://www.kaggle.com/datasets/symyksr/detecting-ai-generated-text-v3-train-dataset

#### Step 2: Train the Model (Transfer Learning)
```bash
python train.py
```

This script:
- **Loads** pre-trained DeBERTa v3 Base from Hugging Face
- **Fine-tunes** on your prepared DAIGT v3 dataset (transfer learning)
- **Does NOT train from scratch** - uses pre-trained weights
- **Evaluates** on validation set with early stopping
- **Saves** the best model to `models/deberta_ai_detector/`

The training process includes:
- Automatic mixed precision (if GPU available)
- Early stopping (stops if validation metric doesn't improve)
- Learning rate: 2e-5
- Batch size: 16
- Max sequence length: 512 tokens
- Training epochs: 3

## 🧪 Inference & Evaluation

### Using the Detector

```python
from inference import AITextDetector

# Initialize detector
detector = AITextDetector(model_dir="./models/deberta_ai_detector")

# Single prediction
text = "Your text here..."
result = detector.predict(text, return_probabilities=True)
print(result)
# Output: {
#     'prediction': 'human',
#     'is_ai_generated': False,
#     'confidence': 0.95,
#     'probabilities': {'human': 0.95, 'ai_generated': 0.05}
# }

# Batch prediction
texts = ["Text 1...", "Text 2..."]
results = detector.predict_batch(texts, return_probabilities=True)

# Detailed analysis
analysis = detector.analyze_text(text)
print(f"Text length: {analysis['text_length']}")
print(f"Word count: {analysis['word_count']}")
print(f"Prediction: {analysis['prediction']}")
```

### Interactive Mode
```bash
python inference.py
# Then uncomment the interactive_prediction() line in the main block
```

## 📊 Model Architecture

**DeBERTa v3 Base**:
- Parameters: ~139M
- Attention mechanism: Disentangled Attention (separate position & content)
- Advantages:
  - More efficient than standard BERT attention
  - Better performance on NLU tasks
  - Handles long sequences better
  - Pre-trained on 160GB of English text

**Classification Head**:
- Pooled output from [CLS] token
- 2-class logits (human vs AI)
- Softmax activation for probabilities

## 📈 Expected Performance

With the DAIGT v3 dataset and transfer learning fine-tuning:
- **Accuracy**: 90-96%
- **Precision**: 92-97% (correctly identifying AI texts)
- **Recall**: 88-94% (catching AI-generated texts)
- **F1 Score**: 90-95%
- **ROC-AUC**: 0.93-0.98

*Note: These are realistic ranges based on DAIGT v3 benchmark results. Actual performance depends on data quality, model size, and training hyperparameters.*

## 🔧 Configuration

Edit `Config` class in `train.py` to adjust:

```python
class Config:
    max_length = 512          # Token limit
    batch_size = 16           # Batch size for training
    learning_rate = 2e-5      # Learning rate
    num_epochs = 3            # Number of training epochs
    warmup_steps = 500        # Warmup steps for scheduler
    weight_decay = 0.01       # L2 regularization
    eval_steps = 100          # Evaluation frequency
```

## 📁 Project Structure

```
nextword/
├── prepare_data.py          # Data preparation and splitting
├── train.py                 # Model training script
├── inference.py             # Inference and prediction utilities
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── data/                   # Dataset directory (created after prepare_data.py)
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   └── label_mapping.json
├── models/                 # Model directory (created after train.py)
│   └── deberta_ai_detector/
│       ├── config.json
│       ├── pytorch_model.bin
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       └── test_results.json
└── results/                # Training results and logs
    └── checkpoint-*/
```

## 🎯 Key Features

- ✅ Binary classification: Human vs AI-generated text
- ✅ Fine-tuned on multiple text sources
- ✅ GPU acceleration support
- ✅ Batch inference
- ✅ Confidence scores and probability distributions
- ✅ Text analysis (word count, length, etc.)
- ✅ Early stopping to prevent overfitting
- ✅ Mixed precision training for efficiency

## 🔍 How It Works

1. **Text Tokenization**: Input text is tokenized into subword tokens
2. **DeBERTa Processing**: Tokens pass through DeBERTa layers with disentangled attention
3. **Classification**: The pooled representation is passed to a classification head
4. **Prediction**: Softmax produces probability distribution over classes

## 📚 References

- [DeBERTa Paper](https://arxiv.org/abs/2006.03654)
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [Microsoft DeBERTa Models](https://huggingface.co/microsoft)

## ⚠️ Important Notes

- **Model Size**: The base DeBERTa model is ~500MB
- **Training Time**: CPU ~2-4 hours, GPU (V100) ~30-45 minutes
- **Data Requirements**: Works best with 5000+ balanced samples
- **Ethical Use**: Use responsibly for legitimate detection purposes

## 🤝 Contributing

To improve the detector:
1. Add more diverse training data
2. Experiment with different model sizes (DeBERTa-Large)
3. Try different fine-tuning parameters
4. Evaluate on new AI models (GPT-4, Claude, etc.)

## 📝 License

This project is open source and available under the MIT License.

---

**Questions or Issues?** Feel free to create an issue or check the Hugging Face documentation.

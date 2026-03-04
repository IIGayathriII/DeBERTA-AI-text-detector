"""
Fine-tuning script for DeBERTa model on AI-generated text detection task.
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

# Configuration
MODEL_NAME = "microsoft/deberta-v3-base"
OUTPUT_DIR = "./results"
MODEL_DIR = "./models/deberta_ai_detector"
DATA_DIR = "./data"

class Config:
    """Training configuration."""
    max_length = 512
    batch_size = 16
    learning_rate = 2e-5
    num_epochs = 3
    warmup_steps = 500
    weight_decay = 0.01
    eval_steps = 100
    save_steps = 100

def load_csv_data(filepath):
    """Load data from CSV file."""
    df = pd.read_csv(filepath)
    dataset = Dataset.from_pandas(df)
    return dataset

def tokenize_function(examples, tokenizer):
    """Tokenize input texts."""
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=Config.max_length,
        return_tensors="pt"
    )

def compute_metrics(eval_preds):
    """Compute evaluation metrics."""
    predictions, labels = eval_preds
    predictions = np.argmax(predictions, axis=1)
    
    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels, predictions),
    }

def setup_model_and_tokenizer():
    """Initialize model and tokenizer."""
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,  # Binary classification: human vs AI
    )
    return model, tokenizer

def prepare_datasets(tokenizer):
    """Load and prepare training datasets."""
    print("Loading datasets...")
    
    train_dataset = load_csv_data(os.path.join(DATA_DIR, "train.csv"))
    val_dataset = load_csv_data(os.path.join(DATA_DIR, "val.csv"))
    test_dataset = load_csv_data(os.path.join(DATA_DIR, "test.csv"))
    
    # Tokenize datasets
    print("Tokenizing datasets...")
    
    def tokenize_fn(examples):
        return tokenize_function(examples, tokenizer)
    
    train_tokenized = train_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=train_dataset.column_names,
    )
    
    val_tokenized = val_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=val_dataset.column_names,
    )
    
    test_tokenized = test_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=test_dataset.column_names,
    )
    
    # Rename label column
    train_tokenized = train_tokenized.rename_column("label", "labels")
    val_tokenized = val_tokenized.rename_column("label", "labels")
    test_tokenized = test_tokenized.rename_column("label", "labels")
    
    return train_tokenized, val_tokenized, test_tokenized

def train_model(model, train_dataset, val_dataset, test_dataset):
    """Train the model."""
    
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        evaluation_strategy="steps",
        eval_steps=Config.eval_steps,
        save_steps=Config.save_steps,
        save_total_limit=2,
        learning_rate=Config.learning_rate,
        per_device_train_batch_size=Config.batch_size,
        per_device_eval_batch_size=Config.batch_size,
        num_train_epochs=Config.num_epochs,
        weight_decay=Config.weight_decay,
        warmup_steps=Config.warmup_steps,
        logging_dir="./logs",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        push_to_hub=False,
        seed=42,
        fp16=torch.cuda.is_available(),  # Use mixed precision if GPU is available
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=2,
                early_stopping_threshold=0.0,
            )
        ]
    )
    
    print("Starting training...")
    trainer.train()
    
    print("Evaluating on test set...")
    test_results = trainer.evaluate(test_dataset, metric_key_prefix="test")
    
    print("\nTest Results:")
    for key, value in test_results.items():
        print(f"  {key}: {value:.4f}")
    
    return trainer, test_results

def save_model(model, tokenizer, model_dir):
    """Save fine-tuned model and tokenizer."""
    os.makedirs(model_dir, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"Model saved to {model_dir}")

def main():
    # Create necessary directories
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Check if data exists
    if not os.path.exists(os.path.join(DATA_DIR, "train.csv")):
        print("Error: Data not found. Please run prepare_data.py first.")
        return
    
    # Setup model and tokenizer
    model, tokenizer = setup_model_and_tokenizer()
    
    # Prepare datasets
    train_dataset, val_dataset, test_dataset = prepare_datasets(tokenizer)
    
    # Train model
    trainer, test_results = train_model(model, train_dataset, val_dataset, test_dataset)
    
    # Save model
    save_model(trainer.model, tokenizer, MODEL_DIR)
    
    # Save test results
    with open(os.path.join(MODEL_DIR, "test_results.json"), "w") as f:
        json.dump(test_results, f, indent=2)
    
    print("\nTraining complete! Model saved and ready for inference.")

if __name__ == "__main__":
    main()

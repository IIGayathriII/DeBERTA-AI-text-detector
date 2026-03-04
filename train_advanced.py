"""
Advanced Training Script with Extended Features
Supports custom datasets, hyperparameter tuning, and advanced options.
"""

import os
import json
import logging
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from argparse import ArgumentParser

from datasets import Dataset, load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from config import TrainingConfig, MODEL_NAME, MODEL_DIR, DATA_DIR
from utils import (
    setup_logging,
    save_metrics,
    seed_everything,
    count_parameters,
    print_training_summary,
)

logger = logging.getLogger(__name__)

def parse_arguments():
    """Parse command line arguments."""
    parser = ArgumentParser(description="Fine-tune DeBERTa for AI text detection")
    
    parser.add_argument(
        "--model-name",
        type=str,
        default=MODEL_NAME,
        help="Model name or path"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(MODEL_DIR),
        help="Output directory for model"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DATA_DIR),
        help="Data directory"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=TrainingConfig.train_batch_size,
        help="Training batch size"
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=TrainingConfig.eval_batch_size,
        help="Evaluation batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=TrainingConfig.learning_rate,
        help="Learning rate"
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=TrainingConfig.num_epochs,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=TrainingConfig.max_seq_length,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=TrainingConfig.warmup_steps,
        help="Number of warmup steps"
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=TrainingConfig.weight_decay,
        help="Weight decay"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=TrainingConfig.seed,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable mixed precision training"
    )
    parser.add_argument(
        "--custom-data",
        type=str,
        default=None,
        help="Path to custom training data (CSV with 'text' and 'label' columns)"
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    
    return parser.parse_args()

def load_csv_dataset(filepath):
    """Load CSV dataset."""
    df = pd.read_csv(filepath)
    return Dataset.from_pandas(df)

def tokenize_function(examples, tokenizer, max_length):
    """Tokenize input texts."""
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=max_length,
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
    }

def main():
    """Main training pipeline."""
    
    # Parse arguments
    args = parse_arguments()
    
    # Setup logging
    log_dir = Path(args.output_dir) / "logs"
    setup_logging(log_dir)
    
    # Set random seed
    seed_everything(args.seed)
    
    logger.info("="*70)
    logger.info("STARTING AI TEXT DETECTION MODEL TRAINING")
    logger.info("="*70)
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load model and tokenizer
    logger.info(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
    )
    
    # Print model info
    total_params, trainable_params = count_parameters(model)
    logger.info(f"Model loaded successfully")
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # Load datasets
    logger.info("Loading datasets...")
    
    if args.custom_data:
        logger.info(f"Using custom data: {args.custom_data}")
        train_dataset = load_csv_dataset(args.custom_data)
    else:
        train_dataset = load_csv_dataset(os.path.join(args.data_dir, "train.csv"))
    
    val_dataset = load_csv_dataset(os.path.join(args.data_dir, "val.csv"))
    test_dataset = load_csv_dataset(os.path.join(args.data_dir, "test.csv"))
    
    # Tokenize datasets
    logger.info("Tokenizing datasets...")
    
    def tokenize_fn(examples):
        return tokenize_function(examples, tokenizer, args.max_length)
    
    train_tokenized = train_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=train_dataset.column_names,
    )
    train_tokenized = train_tokenized.rename_column("label", "labels")
    
    val_tokenized = val_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=val_dataset.column_names,
    )
    val_tokenized = val_tokenized.rename_column("label", "labels")
    
    test_tokenized = test_dataset.map(
        tokenize_fn,
        batched=True,
        remove_columns=test_dataset.column_names,
    )
    test_tokenized = test_tokenized.rename_column("label", "labels")
    
    logger.info(f"Train samples: {len(train_tokenized)}")
    logger.info(f"Val samples: {len(val_tokenized)}")
    logger.info(f"Test samples: {len(test_tokenized)}")
    
    # Print training summary
    print_training_summary(args, len(train_tokenized), len(val_tokenized), len(test_tokenized))
    
    # Setup training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy="steps",
        eval_steps=TrainingConfig.eval_steps,
        save_steps=TrainingConfig.save_steps,
        save_total_limit=TrainingConfig.save_total_limit,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.num_epochs,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        logging_dir=str(log_dir),
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=args.seed,
        fp16=not args.no_fp16 and torch.cuda.is_available(),
        report_to=["tensorboard"],
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tokenized,
        eval_dataset=val_tokenized,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=2,
                early_stopping_threshold=0.0,
            )
        ]
    )
    
    # Train model
    logger.info("Starting training...")
    
    resume_checkpoint = None
    if args.resume_from_checkpoint:
        resume_checkpoint = args.resume_from_checkpoint
        logger.info(f"Resuming from checkpoint: {resume_checkpoint}")
    
    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    
    logger.info(f"Training loss: {train_result.training_loss:.4f}")
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    test_results = trainer.evaluate(test_tokenized, metric_key_prefix="test")
    
    logger.info("\n" + "="*70)
    logger.info("TEST SET RESULTS")
    logger.info("="*70)
    
    for key, value in test_results.items():
        logger.info(f"{key}: {value:.4f}")
    
    # Save model
    logger.info(f"Saving model to {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    # Save test results
    test_results_path = os.path.join(args.output_dir, "test_results.json")
    save_metrics(test_results, test_results_path)
    
    # Save training arguments
    args_dict = vars(args)
    with open(os.path.join(args.output_dir, "training_args.json"), "w") as f:
        json.dump(args_dict, f, indent=2)
    
    logger.info("\n" + "="*70)
    logger.info("TRAINING COMPLETED SUCCESSFULLY!")
    logger.info("="*70)
    logger.info(f"Model saved to: {args.output_dir}")
    logger.info(f"Test results saved to: {test_results_path}")

if __name__ == "__main__":
    main()

"""
Utility functions for training and inference.
"""

import os
import json
import logging
import numpy as np
import torch
from pathlib import Path
from datetime import datetime

def setup_logging(log_dir, log_name="training.log"):
    """Setup logging configuration."""
    log_path = Path(log_dir) / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

def save_metrics(metrics, save_path):
    """Save metrics to JSON file."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to Python types for JSON serialization
    metrics_serializable = {}
    for key, value in metrics.items():
        if isinstance(value, (np.integer, np.floating)):
            metrics_serializable[key] = float(value)
        else:
            metrics_serializable[key] = value
    
    with open(save_path, "w") as f:
        json.dump(metrics_serializable, f, indent=2)

def load_metrics(load_path):
    """Load metrics from JSON file."""
    with open(load_path, "r") as f:
        return json.load(f)

def get_device(use_cuda=True):
    """Get device for training."""
    if use_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    
    return device

def seed_everything(seed=42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def format_metrics(metrics):
    """Format metrics for printing."""
    formatted = {}
    for key, value in metrics.items():
        if isinstance(value, float):
            formatted[key] = f"{value:.4f}"
        else:
            formatted[key] = str(value)
    return formatted

def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def save_checkpoint(model, tokenizer, optimizer, epoch, save_path):
    """Save training checkpoint."""
    Path(save_path).mkdir(parents=True, exist_ok=True)
    
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    
    checkpoint = {
        "epoch": epoch,
        "optimizer_state_dict": optimizer.state_dict(),
    }
    
    torch.save(checkpoint, os.path.join(save_path, "checkpoint.pt"))

def load_checkpoint(checkpoint_path):
    """Load training checkpoint."""
    return torch.load(os.path.join(checkpoint_path, "checkpoint.pt"))

def get_class_weights(train_labels):
    """Calculate class weights for imbalanced dataset."""
    from sklearn.utils.class_weight import compute_class_weight
    
    classes = np.unique(train_labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_labels
    )
    
    return torch.FloatTensor(weights)

def print_training_summary(config, num_train_samples, num_eval_samples, num_test_samples):
    """Print training configuration summary."""
    print("\n" + "="*60)
    print("TRAINING CONFIGURATION SUMMARY")
    print("="*60)
    print(f"Model: {config.MODEL_NAME}")
    print(f"Task: Binary classification (Human vs AI-generated)")
    print(f"\nDataset Statistics:")
    print(f"  Train samples: {num_train_samples}")
    print(f"  Eval samples: {num_eval_samples}")
    print(f"  Test samples: {num_test_samples}")
    print(f"\nTraining Hyperparameters:")
    print(f"  Learning rate: {config.TrainingConfig.learning_rate}")
    print(f"  Batch size: {config.TrainingConfig.train_batch_size}")
    print(f"  Epochs: {config.TrainingConfig.num_epochs}")
    print(f"  Max length: {config.TrainingConfig.max_seq_length}")
    print(f"  Warmup steps: {config.TrainingConfig.warmup_steps}")
    print(f"  Weight decay: {config.TrainingConfig.weight_decay}")
    print("="*60 + "\n")

class MetricsTracker:
    """Track training metrics over time."""
    
    def __init__(self):
        self.history = {
            "train_loss": [],
            "eval_loss": [],
            "eval_accuracy": [],
            "eval_f1": [],
            "eval_precision": [],
            "eval_recall": [],
        }
    
    def update(self, metric_name, value):
        """Update metric value."""
        if metric_name in self.history:
            self.history[metric_name].append(value)
    
    def get_best(self, metric_name):
        """Get best value for a metric."""
        if metric_name in self.history and self.history[metric_name]:
            return max(self.history[metric_name]) if "loss" not in metric_name else min(self.history[metric_name])
        return None
    
    def save(self, save_path):
        """Save metrics to JSON."""
        save_metrics(self.history, save_path)
    
    def load(self, load_path):
        """Load metrics from JSON."""
        self.history = load_metrics(load_path)

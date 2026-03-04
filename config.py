"""
Configuration file for AI text detection model.
"""

import os
from pathlib import Path

# Directories
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models" / "deberta_ai_detector"
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories
for dir_path in [DATA_DIR, MODEL_DIR, RESULTS_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Model Configuration
MODEL_NAME = "microsoft/deberta-v3-base"
NUM_LABELS = 2  # Binary: human vs AI

class TrainingConfig:
    """Training hyperparameters."""
    max_seq_length = 512
    train_batch_size = 16
    eval_batch_size = 32
    learning_rate = 2e-5
    num_epochs = 3
    warmup_steps = 500
    weight_decay = 0.01
    gradient_accumulation_steps = 1
    max_grad_norm = 1.0
    
    # Evaluation
    eval_steps = 100
    eval_strategy = "steps"
    save_steps = 100
    save_total_limit = 2
    load_best_model_at_end = True
    metric_for_best_model = "f1"
    
    # Early stopping
    early_stopping_patience = 2
    early_stopping_threshold = 0.0
    
    # Miscellaneous
    seed = 42
    use_fp16 = True  # Mixed precision training
    use_cuda = True
    num_workers = 4
    
class DataConfig:
    """Data configuration."""
    train_size = 0.8
    val_size = 0.1
    test_size = 0.1
    
    # Data augmentation
    use_augmentation = False
    augmentation_prob = 0.3
    
    # Class weights (if using weighted loss)
    use_class_weights = False
    
class ModelConfig:
    """Model configuration."""
    # DeBERTa specific
    hidden_dropout_prob = 0.1
    attention_dropout_prob = 0.1
    
    # Classification head
    classifier_dropout = 0.1
    
    # Optimization
    use_pooling = True
    use_layer_norm = True

class Label:
    """Label mappings."""
    ID2LABEL = {0: "human", 1: "ai_generated"}
    LABEL2ID = {"human": 0, "ai_generated": 1}

# Device configuration
USE_GPU = True
CUDA_DEVICE = 0

# Logging
LOGGING_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

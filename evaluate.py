"""
Evaluation script for detailed model analysis and metrics.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def evaluate_model(model, test_dataset, tokenizer, device):
    """
    Evaluate model on test set and compute detailed metrics.
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    for sample in test_dataset:
        input_ids = torch.tensor(sample["input_ids"]).unsqueeze(0).to(device)
        attention_mask = torch.tensor(sample["attention_mask"]).unsqueeze(0).to(device)
        labels = sample["labels"]
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(logits, dim=1).item()
        
        all_preds.append(pred)
        all_labels.append(labels)
        all_probs.append(probs[0, 1].item())  # Probability of AI class
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, zero_division=0),
        "recall": recall_score(all_labels, all_preds, zero_division=0),
        "f1": f1_score(all_labels, all_preds, zero_division=0),
        "roc_auc": roc_auc_score(all_labels, all_probs),
    }
    
    return metrics, all_preds, all_labels, all_probs

def print_classification_report(y_true, y_pred, target_names=["human", "ai_generated"]):
    """Print detailed classification report."""
    print("\nClassification Report:")
    print("="*60)
    print(classification_report(y_true, y_pred, target_names=target_names))

def print_confusion_matrix(y_true, y_pred):
    """Print and return confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    print("\nConfusion Matrix:")
    print("="*60)
    print("                 Predicted")
    print("                Human    AI")
    print(f"Actual Human     {cm[0,0]:5d}   {cm[0,1]:5d}")
    print(f"Actual AI        {cm[1,0]:5d}   {cm[1,1]:5d}")
    print()
    
    # Calculate rates
    tn, fp, fn, tp = cm.ravel()
    
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    print(f"True Negative Rate (Specificity): {specificity:.4f}")
    print(f"True Positive Rate (Sensitivity): {sensitivity:.4f}")
    print(f"False Positive Rate: {fp / (tn + fp) if (tn + fp) > 0 else 0:.4f}")
    print(f"False Negative Rate: {fn / (tp + fn) if (tp + fn) > 0 else 0:.4f}")
    
    return cm

def save_metrics_report(metrics, output_path):
    """Save detailed metrics report."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        f.write("Model Evaluation Metrics\n")
        f.write("="*50 + "\n\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value:.4f}\n")

def plot_confusion_matrix(y_true, y_pred, output_path="./results/confusion_matrix.png"):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Human", "AI"],
        yticklabels=["Human", "AI"],
        cbar=True
    )
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.title("Confusion Matrix - AI Text Detector")
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Confusion matrix saved to {output_path}")
    plt.close()

def plot_roc_curve(y_true, y_probs, output_path="./results/roc_curve.png"):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Classifier")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - AI Text Detector")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"ROC curve saved to {output_path}")
    plt.close()

def analyze_predictions(y_true, y_pred, y_probs, output_dir="./results"):
    """Comprehensive analysis of predictions."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Create results dataframe
    results_df = pd.DataFrame({
        "true_label": y_true,
        "predicted_label": y_pred,
        "ai_probability": y_probs,
        "human_probability": 1 - y_probs,
        "correct": y_true == y_pred,
    })
    
    # Save predictions
    results_df.to_csv(f"{output_dir}/predictions.csv", index=False)
    
    # Analyze by confidence
    results_df["confidence"] = results_df[["ai_probability", "human_probability"]].max(axis=1)
    results_df["confidence_bin"] = pd.cut(results_df["confidence"], bins=5)
    
    print("\nAccuracy by Confidence Level:")
    print("="*60)
    for bin_val in sorted(results_df["confidence_bin"].unique()):
        mask = results_df["confidence_bin"] == bin_val
        acc = results_df[mask]["correct"].mean()
        count = mask.sum()
        print(f"{bin_val}: Accuracy = {acc:.4f} (n={count})")
    
    # Analyze by label
    print("\nPer-class Analysis:")
    print("="*60)
    for label, label_name in enumerate(["Human", "AI"]):
        mask = y_true == label
        acc = (y_true[mask] == y_pred[mask]).mean()
        count = mask.sum()
        print(f"{label_name}: Accuracy = {acc:.4f} (n={count})")
    
    return results_df

def generate_evaluation_report(model_dir, test_csv_path, output_dir="./results"):
    """Generate comprehensive evaluation report."""
    
    print("Loading model and data...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    
    # Load test data
    test_df = pd.read_csv(test_csv_path)
    
    print("Generating predictions...")
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    for idx, row in test_df.iterrows():
        if idx % 100 == 0:
            print(f"Processing sample {idx}/{len(test_df)}")
        
        inputs = tokenizer(
            row["text"],
            padding="max_length",
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1)
            pred = torch.argmax(outputs.logits, dim=1).item()
        
        all_preds.append(pred)
        all_labels.append(row["label"])
        all_probs.append(probs[0, 1].item())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    metrics = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds),
        "recall": recall_score(all_labels, all_preds),
        "f1": f1_score(all_labels, all_preds),
        "roc_auc": roc_auc_score(all_labels, all_probs),
    }
    
    print("\n" + "="*60)
    print("FINAL EVALUATION RESULTS")
    print("="*60)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    
    print_confusion_matrix(all_labels, all_preds)
    print_classification_report(all_labels, all_preds)
    
    print("\nGenerating visualizations...")
    plot_confusion_matrix(all_labels, all_preds, f"{output_dir}/confusion_matrix.png")
    plot_roc_curve(all_labels, all_probs, f"{output_dir}/roc_curve.png")
    
    print("\nAnalyzing predictions by confidence...")
    analyze_predictions(all_labels, all_preds, all_probs, output_dir)
    
    save_metrics_report(metrics, f"{output_dir}/evaluation_metrics.txt")
    
    print(f"\nEvaluation complete! Results saved to {output_dir}/")

if __name__ == "__main__":
    # Example usage
    model_dir = "./models/deberta_ai_detector"
    test_csv = "./data/test.csv"
    output_dir = "./results"
    
    if Path(model_dir).exists() and Path(test_csv).exists():
        generate_evaluation_report(model_dir, test_csv, output_dir)
    else:
        print("Please ensure model and test data are available first.")

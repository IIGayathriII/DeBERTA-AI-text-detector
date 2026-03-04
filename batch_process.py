"""
Batch processing script for analyzing large collections of texts.
"""

import os
import json
import torch
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class BatchAnalyzer:
    """Analyze texts in batches for efficiency."""
    
    def __init__(self, model_dir="./models/deberta_ai_detector", batch_size=32):
        """
        Initialize batch analyzer.
        
        Args:
            model_dir: Path to fine-tuned model
            batch_size: Number of texts to process at once
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        
        self.batch_size = batch_size
        self.label_mapping = {0: "human", 1: "ai_generated"}
    
    def analyze_csv(self, input_csv, text_column="text", output_csv=None):
        """
        Analyze texts from a CSV file.
        
        Args:
            input_csv: Path to input CSV file
            text_column: Name of column containing texts
            output_csv: Path to save results (optional)
            
        Returns:
            DataFrame with predictions and probabilities
        """
        df = pd.read_csv(input_csv)
        
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in CSV")
        
        predictions = []
        probabilities = []
        
        print(f"Analyzing {len(df)} texts...")
        
        for i in tqdm(range(0, len(df), self.batch_size)):
            batch_texts = df[text_column].iloc[i:i+self.batch_size].tolist()
            batch_results = self._process_batch(batch_texts)
            predictions.extend(batch_results["predictions"])
            probabilities.extend(batch_results["probabilities"])
        
        # Create results dataframe
        results_df = df.copy()
        results_df["prediction"] = predictions
        results_df["ai_probability"] = [p[1] for p in probabilities]
        results_df["human_probability"] = [p[0] for p in probabilities]
        results_df["is_ai_generated"] = results_df["ai_probability"] > 0.5
        results_df["confidence"] = results_df[["ai_probability", "human_probability"]].max(axis=1)
        
        if output_csv:
            results_df.to_csv(output_csv, index=False)
            print(f"Results saved to {output_csv}")
        
        return results_df
    
    def analyze_texts(self, texts):
        """
        Analyze a list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for i in tqdm(range(0, len(texts), self.batch_size)):
            batch_texts = texts[i:i+self.batch_size]
            batch_results = self._process_batch(batch_texts)
            
            for j, pred in enumerate(batch_results["predictions"]):
                probs = batch_results["probabilities"][j]
                results.append({
                    "text": batch_texts[j],
                    "prediction": pred,
                    "ai_probability": probs[1],
                    "human_probability": probs[0],
                    "is_ai_generated": probs[1] > 0.5,
                    "confidence": max(probs),
                })
        
        return results
    
    def _process_batch(self, texts):
        """Process a single batch of texts."""
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            predictions = torch.argmax(logits, dim=1).tolist()
        
        probabilities = probs.cpu().numpy().tolist()
        
        return {
            "predictions": [self.label_mapping[p] for p in predictions],
            "probabilities": probabilities,
        }
    
    def generate_report(self, results_df):
        """Generate summary report from results."""
        print("\n" + "="*60)
        print("BATCH ANALYSIS SUMMARY")
        print("="*60)
        
        ai_count = (results_df["is_ai_generated"] == True).sum()
        human_count = (results_df["is_ai_generated"] == False).sum()
        
        print(f"Total texts analyzed: {len(results_df)}")
        print(f"Detected as AI-generated: {ai_count} ({ai_count/len(results_df)*100:.1f}%)")
        print(f"Detected as Human: {human_count} ({human_count/len(results_df)*100:.1f}%)")
        
        print(f"\nAverage confidence: {results_df['confidence'].mean():.4f}")
        print(f"Min confidence: {results_df['confidence'].min():.4f}")
        print(f"Max confidence: {results_df['confidence'].max():.4f}")
        
        # Distribution by confidence
        print("\nConfidence distribution:")
        for threshold in [0.6, 0.7, 0.8, 0.9, 0.95]:
            count = (results_df["confidence"] >= threshold).sum()
            print(f"  >= {threshold}: {count} ({count/len(results_df)*100:.1f}%)")
        
        # High confidence predictions
        high_conf_ai = ((results_df["is_ai_generated"] == True) & 
                        (results_df["confidence"] > 0.9)).sum()
        high_conf_human = ((results_df["is_ai_generated"] == False) & 
                          (results_df["confidence"] > 0.9)).sum()
        
        print(f"\nHigh confidence (>0.9):")
        print(f"  AI-generated: {high_conf_ai}")
        print(f"  Human: {high_conf_human}")
        
        return {
            "total": len(results_df),
            "ai_detected": ai_count,
            "human_detected": human_count,
            "avg_confidence": results_df["confidence"].mean(),
            "high_confidence_count": high_conf_ai + high_conf_human,
        }

def main():
    """Example usage of batch analyzer."""
    
    analyzer = BatchAnalyzer(batch_size=32)
    
    # Example 1: Analyze texts from a list
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "In the forthcoming temporal construct, paradigmatic shifts shall precipitate unprecedented algorithmic optimization.",
        "I went to the park today and it was really nice.",
        "The multifaceted ramifications of contemporary technological paradigms necessitate comprehensive recalibration.",
    ]
    
    print("Analyzing sample texts...")
    results = analyzer.analyze_texts(sample_texts)
    
    for result in results:
        print(f"\nText: {result['text'][:50]}...")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Probabilities - Human: {result['human_probability']:.4f}, AI: {result['ai_probability']:.4f}")
    
    # Example 2: Analyze CSV file (if it exists)
    # Uncomment to use:
    # results_df = analyzer.analyze_csv("./data/test.csv", text_column="text", output_csv="batch_results.csv")
    # analyzer.generate_report(results_df)

if __name__ == "__main__":
    main()

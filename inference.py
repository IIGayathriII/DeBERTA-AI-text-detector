"""
Inference script for the fine-tuned DeBERTa AI text detector.
Provides utilities for making predictions and analyzing results.
"""

import torch
import json
import os
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class AITextDetector:
    """Detector for AI-generated text using fine-tuned DeBERTa."""
    
    def __init__(self, model_dir="./models/deberta_ai_detector"):
        """
        Initialize the detector with a fine-tuned model.
        
        Args:
            model_dir: Path to the directory containing the model and tokenizer
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        
        # Load label mapping
        label_mapping_path = os.path.join("./data", "label_mapping.json")
        if os.path.exists(label_mapping_path):
            with open(label_mapping_path, "r") as f:
                self.label_mapping = json.load(f)
        else:
            self.label_mapping = {0: "human", 1: "ai_generated"}
    
    def predict(self, text, return_probabilities=False):
        """
        Predict whether text is AI-generated or human-written.
        
        Args:
            text: Input text to classify
            return_probabilities: If True, return confidence scores
            
        Returns:
            Dictionary with prediction, label, and optionally probabilities
        """
        # Tokenize input
        inputs = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(logits, dim=1).item()
        
        result = {
            "prediction": self.label_mapping[prediction],
            "is_ai_generated": prediction == 1,
            "confidence": probabilities[0, prediction].item(),
        }
        
        if return_probabilities:
            result["probabilities"] = {
                self.label_mapping[0]: probabilities[0, 0].item(),
                self.label_mapping[1]: probabilities[0, 1].item(),
            }
        
        return result
    
    def predict_batch(self, texts, return_probabilities=False):
        """
        Predict for multiple texts at once.
        
        Args:
            texts: List of texts to classify
            return_probabilities: If True, return confidence scores
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for text in texts:
            results.append(self.predict(text, return_probabilities))
        return results
    
    def analyze_text(self, text):
        """
        Detailed analysis of a text including statistics and prediction.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with detailed analysis
        """
        prediction = self.predict(text, return_probabilities=True)
        
        # Text statistics
        words = text.split()
        
        analysis = {
            "text_length": len(text),
            "word_count": len(words),
            "avg_word_length": sum(len(w) for w in words) / len(words) if words else 0,
            "sentence_count": text.count(".") + text.count("!") + text.count("?"),
            "prediction": prediction["prediction"],
            "is_ai_generated": prediction["is_ai_generated"],
            "confidence": prediction["confidence"],
            "probabilities": prediction["probabilities"],
        }
        
        return analysis

def interactive_prediction():
    """Interactive mode for making predictions."""
    detector = AITextDetector()
    
    print("\n" + "="*60)
    print("AI-Generated Text Detector")
    print("="*60)
    print("Enter text to analyze (type 'quit' to exit):\n")
    
    while True:
        text = input(">> ").strip()
        
        if text.lower() == "quit":
            print("Exiting...")
            break
        
        if not text:
            print("Please enter some text.\n")
            continue
        
        result = detector.analyze_text(text)
        
        print(f"\nAnalysis Results:")
        print(f"  Text Length: {result['text_length']} characters")
        print(f"  Word Count: {result['word_count']} words")
        print(f"  Avg Word Length: {result['avg_word_length']:.2f}")
        print(f"  Sentence Count: {result['sentence_count']}")
        print(f"\nPrediction: {result['prediction'].upper()}")
        print(f"Confidence: {result['confidence']*100:.2f}%")
        print(f"  Human: {result['probabilities']['human']*100:.2f}%")
        print(f"  AI-Generated: {result['probabilities']['ai_generated']*100:.2f}%")
        print("-" * 60 + "\n")

if __name__ == "__main__":
    # Simple example
    print("AI-Generated Text Detector - Example Usage")
    print("="*50)
    
    try:
        detector = AITextDetector()
        
        # Example texts
        examples = [
            "I went to the store yesterday and bought some groceries. The weather was nice.",
            "The multifaceted paradigmatic shifts in contemporary technological ecosystems precipitate emergent complexities.",
        ]
        
        for text in examples:
            print(f"\nText: {text[:100]}...")
            result = detector.predict(text, return_probabilities=True)
            print(f"Prediction: {result['prediction']}")
            print(f"Confidence: {result['confidence']*100:.2f}%")
            print(f"Probabilities: {result['probabilities']}")
        
        # Uncomment to run interactive mode
        # interactive_prediction()
        
    except FileNotFoundError:
        print("Error: Model not found. Please train the model first using train.py")

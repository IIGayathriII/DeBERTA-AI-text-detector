"""
Examples and use cases for the AI text detector.
"""

from inference import AITextDetector
from batch_process import BatchAnalyzer
import json

def example_1_single_prediction():
    """Example 1: Single text prediction."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Single Text Prediction")
    print("="*60)
    
    detector = AITextDetector()
    
    texts = [
        "I went to the store and bought some groceries.",
        "The multifaceted paradigmatic implications of contemporary technological advancement necessitate comprehensive recalibration.",
        "She likes to read books in the park on weekends.",
        "Quantum computing methodologies precipitate unprecedented computational paradigm shifts.",
    ]
    
    for text in texts:
        result = detector.predict(text, return_probabilities=True)
        print(f"\nText: {text[:60]}...")
        print(f"Prediction: {result['prediction'].upper()}")
        print(f"Confidence: {result['confidence']*100:.1f}%")
        print(f"  Human: {result['probabilities']['human']*100:.1f}%")
        print(f"  AI: {result['probabilities']['ai_generated']*100:.1f}%")

def example_2_detailed_analysis():
    """Example 2: Detailed text analysis."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Detailed Text Analysis")
    print("="*60)
    
    detector = AITextDetector()
    
    text = """
    The rapid advancement of artificial intelligence has revolutionized various industrial sectors.
    Machine learning models now perform complex tasks with remarkable accuracy. However, concerns about
    bias and ethical implications continue to shape policy discussions worldwide. Organizations must
    prioritize responsible AI development while maintaining competitive advantage.
    """
    
    analysis = detector.analyze_text(text)
    
    print(f"\nText Analysis:")
    print(f"  Length: {analysis['text_length']} characters")
    print(f"  Words: {analysis['word_count']}")
    print(f"  Avg Word Length: {analysis['avg_word_length']:.2f}")
    print(f"  Sentences: {analysis['sentence_count']}")
    print(f"\nPrediction:")
    print(f"  Class: {analysis['prediction'].upper()}")
    print(f"  Confidence: {analysis['confidence']*100:.1f}%")
    print(f"  Probabilities:")
    print(f"    Human: {analysis['probabilities']['human']*100:.1f}%")
    print(f"    AI: {analysis['probabilities']['ai_generated']*100:.1f}%")

def example_3_batch_processing():
    """Example 3: Batch processing."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Batch Processing")
    print("="*60)
    
    analyzer = BatchAnalyzer(batch_size=4)
    
    texts = [
        "The weather is nice today.",
        "Precipitating meteorological conditions necessitate environmental recalibration.",
        "I like pizza with extra cheese.",
        "The parameterization of culinary preferences demonstrates consumer preference heterogeneity.",
        "Walking in nature is relaxing.",
        "Peripatetic engagement with natural environments facilitates psychological restoration.",
    ]
    
    results = analyzer.analyze_texts(texts)
    
    print(f"\nProcessed {len(results)} texts:\n")
    for i, result in enumerate(results, 1):
        print(f"{i}. Text: {result['text'][:40]}...")
        print(f"   Prediction: {result['prediction']}")
        print(f"   Confidence: {result['confidence']*100:.1f}%")
        print()

def example_4_threshold_analysis():
    """Example 4: Analyzing predictions with different confidence thresholds."""
    print("\n" + "="*60)
    print("EXAMPLE 4: Confidence Threshold Analysis")
    print("="*60)
    
    detector = AITextDetector()
    
    texts = [
        "Hello world.",
        "The implementation of sophisticated algorithms demonstrates computational advancement.",
        "I had a great day today.",
        "Paradigmatic shifts in technological infrastructure necessitate strategic organizational adaptation.",
    ]
    
    predictions = []
    for text in texts:
        result = detector.predict(text, return_probabilities=True)
        predictions.append({
            "text": text[:40],
            "prediction": result['prediction'],
            "confidence": result['confidence'],
            "ai_prob": result['probabilities']['ai_generated']
        })
    
    print("\nPredictions by confidence threshold:\n")
    
    for threshold in [0.5, 0.7, 0.9]:
        print(f"Predictions with >{threshold*100:.0f}% confidence:")
        high_conf = [p for p in predictions if p['confidence'] > threshold]
        
        if high_conf:
            for pred in high_conf:
                print(f"  ✓ {pred['text']}: {pred['prediction']} ({pred['confidence']*100:.1f}%)")
        else:
            print("  (none)")
        print()

def example_5_comparison():
    """Example 5: Compare human vs AI writing styles."""
    print("\n" + "="*60)
    print("EXAMPLE 5: Human vs AI Writing Style Comparison")
    print("="*60)
    
    detector = AITextDetector()
    
    human_samples = [
        "I really enjoy playing basketball on weekends with my friends. We usually go to the park and play until it gets dark.",
        "Yesterday I had the worst day. My car broke down on the highway and I had to call a tow truck.",
    ]
    
    ai_samples = [
        "The implementation of advanced computational methodologies facilitates enhanced operational efficiency.",
        "Contemporary technological paradigms necessitate comprehensive recalibration of organizational infrastructure strategies.",
    ]
    
    print("\nHuman-written texts:")
    human_results = detector.predict_batch(human_samples, return_probabilities=True)
    avg_human_confidence = 0
    
    for i, result in enumerate(human_results, 1):
        print(f"  {i}. {result['prediction'].upper()} ({result['confidence']*100:.1f}% confidence)")
        if result['prediction'] == 'human':
            avg_human_confidence += result['confidence']
    
    print(f"\n  Average confidence for 'human': {avg_human_confidence/len(human_results)*100:.1f}%")
    
    print("\nAI-generated texts:")
    ai_results = detector.predict_batch(ai_samples, return_probabilities=True)
    avg_ai_confidence = 0
    
    for i, result in enumerate(ai_results, 1):
        print(f"  {i}. {result['prediction'].upper()} ({result['confidence']*100:.1f}% confidence)")
        if result['prediction'] == 'ai_generated':
            avg_ai_confidence += result['confidence']
    
    print(f"\n  Average confidence for 'ai_generated': {avg_ai_confidence/len(ai_results)*100:.1f}%")

def example_6_edge_cases():
    """Example 6: Edge cases and special scenarios."""
    print("\n" + "="*60)
    print("EXAMPLE 6: Edge Cases")
    print("="*60)
    
    detector = AITextDetector()
    
    edge_cases = [
        ("Short text", "Hi"),
        ("Mostly punctuation", "!!!???..."),
        ("All caps", "THIS IS ALL CAPITAL LETTERS"),
        ("Mixed formal/informal", "Yo, the paradigmatic implications are massive, bro."),
        ("Technical jargon", "LSTM architectures with attention mechanisms enable bidirectional processing."),
    ]
    
    for label, text in edge_cases:
        try:
            result = detector.predict(text, return_probabilities=True)
            print(f"\n{label}:")
            print(f"  Text: '{text}'")
            print(f"  Prediction: {result['prediction']}")
            print(f"  Confidence: {result['confidence']*100:.1f}%")
        except Exception as e:
            print(f"\n{label}: ERROR - {e}")

def example_7_save_results():
    """Example 7: Save predictions to file."""
    print("\n" + "="*60)
    print("EXAMPLE 7: Save Results to File")
    print("="*60)
    
    detector = AITextDetector()
    
    texts = [
        "This is a test text.",
        "The fundamental principle of computational linguistics involves algorithmic natural language processing.",
    ]
    
    results = detector.predict_batch(texts, return_probabilities=True)
    
    # Save as JSON
    output_file = "predictions.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Saved predictions to {output_file}")
    print("\nContent preview:")
    print(json.dumps(results[:1], indent=2))

def run_all_examples():
    """Run all examples."""
    print("\n" + "="*70)
    print("AI-GENERATED TEXT DETECTOR - EXAMPLES")
    print("="*70)
    
    examples = [
        ("Single Prediction", example_1_single_prediction),
        ("Detailed Analysis", example_2_detailed_analysis),
        ("Batch Processing", example_3_batch_processing),
        ("Confidence Thresholds", example_4_threshold_analysis),
        ("Human vs AI Comparison", example_5_comparison),
        ("Edge Cases", example_6_edge_cases),
        ("Save Results", example_7_save_results),
    ]
    
    for name, func in examples:
        try:
            func()
        except Exception as e:
            print(f"\nError in {name}: {e}")
            print("Make sure the model has been trained first: python train.py")
        
        input("\nPress Enter to continue...")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "1":
            example_1_single_prediction()
        elif sys.argv[1] == "2":
            example_2_detailed_analysis()
        elif sys.argv[1] == "3":
            example_3_batch_processing()
        elif sys.argv[1] == "4":
            example_4_threshold_analysis()
        elif sys.argv[1] == "5":
            example_5_comparison()
        elif sys.argv[1] == "6":
            example_6_edge_cases()
        elif sys.argv[1] == "7":
            example_7_save_results()
        else:
            print("Usage: python examples.py [1-7]")
    else:
        # Run single example without pause for testing
        print("Running Example 1: Single Prediction\n")
        example_1_single_prediction()
        
        # Uncomment below to run all examples interactively
        # run_all_examples()

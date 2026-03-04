"""
Getting Started Script - Automated setup guide for AI Text Detector
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

class Setup:
    """Automated setup handler."""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.os_type = platform.system()
        
    def print_header(self, title):
        """Print formatted section header."""
        print("\n" + "="*70)
        print(f"  {title}")
        print("="*70 + "\n")
    
    def print_step(self, number, title):
        """Print step header."""
        print(f"\n[Step {number}] {title}")
        print("-" * 50)
    
    def run_command(self, command, description):
        """Run shell command."""
        print(f"▶ {description}...")
        try:
            result = subprocess.run(command, shell=True, capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✓ {description} - Done!")
                return True
            else:
                print(f"✗ {description} - Failed!")
                print(f"Error: {result.stderr}")
                return False
        except Exception as e:
            print(f"✗ {description} - Error: {e}")
            return False
    
    def check_python_version(self):
        """Check if Python version is compatible."""
        self.print_step(1, "Checking Python Version")
        
        version = sys.version_info
        print(f"Python version: {version.major}.{version.minor}.{version.micro}")
        
        if version.major < 3 or (version.major == 3 and version.minor < 8):
            print("✗ Python 3.8+ is required!")
            return False
        
        print("✓ Python version is compatible")
        return True
    
    def setup_kaggle_api(self):
        """Check and setup Kaggle API credentials."""
        self.print_step(1, "Checking Kaggle API Setup")
        
        kaggle_config = Path.home() / ".kaggle" / "kaggle.json"
        
        if kaggle_config.exists():
            print("✓ Kaggle credentials found")
            return True
        
        print("⚠️  Kaggle credentials not found!")
        print("\nTo use the DAIGT v3 dataset from Kaggle:")
        print("  1. Go to: https://www.kaggle.com/settings/account")
        print("  2. Click 'Create New Token' (downloads kaggle.json)")
        print("  3. Move to: ~/.kaggle/kaggle.json")
        print("     Windows: C:\\Users\\<username>\\.kaggle\\kaggle.json")
        print("     Linux/Mac: ~/.kaggle/kaggle.json")
        print("  4. (Linux/Mac): chmod 600 ~/.kaggle/kaggle.json")
        
        response = input("\nHave you set up Kaggle credentials? (yes/skip): ").strip().lower()
        
        if response == "skip":
            print("\n⚠️  Skipping Kaggle setup. You can set it up later.")
            return True
        
        if kaggle_config.exists():
            print("✓ Kaggle credentials confirmed!")
            return True
        else:
            print("✗ Kaggle credentials still not found. Please complete the setup above.")
            return False
    
    def check_gpu(self):
        """Check if CUDA/GPU is available."""
        self.print_step(2, "Checking GPU Availability")
        
        try:
            import torch
            has_gpu = torch.cuda.is_available()
            
            if has_gpu:
                print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
                print(f"  CUDA Version: {torch.version.cuda}")
                return True
            else:
                print("ℹ No GPU detected. Will use CPU (slower training)")
                print("  GPU acceleration is optional but recommended")
                return False
        except Exception as e:
            print(f"✗ Error checking GPU: {e}")
            return False
    
    def install_dependencies(self):
        """Install Python dependencies."""
        self.print_step(3, "Installing Dependencies")
        
        # Install from requirements.txt
        cmd = f"{sys.executable} -m pip install -r requirements.txt --upgrade"
        return self.run_command(cmd, "Installing packages from requirements.txt")
    
    def prepare_data(self):
        """Run data preparation."""
        self.print_step(4, "Preparing Data")
        
        if (self.project_root / "data" / "train.csv").exists():
            print("✓ Data already prepared")
            return True
        
        print("This will download and prepare datasets (~5 minutes)...")
        response = input("Continue? (yes/no): ").strip().lower()
        
        if response != "yes":
            print("ℹ Skipping data preparation")
            return True
        
        cmd = f"{sys.executable} prepare_data.py"
        return self.run_command(cmd, "Preparing datasets")
    
    def train_model(self):
        """Run model training."""
        self.print_step(5, "Training Model")
        
        if (self.project_root / "models" / "deberta_ai_detector" / "pytorch_model.bin").exists():
            print("✓ Model already trained")
            return True
        
        print("This will train the model (30-45 min on GPU, 2-4 hours on CPU)...")
        response = input("Continue? (yes/no): ").strip().lower()
        
        if response != "yes":
            print("ℹ Skipping model training")
            return True
        
        cmd = f"{sys.executable} train.py"
        return self.run_command(cmd, "Training DeBERTa model")
    
    def test_inference(self):
        """Test inference with a simple example."""
        self.print_step(6, "Testing Inference")
        
        try:
            from inference import AITextDetector
            
            print("Loading model...")
            detector = AITextDetector()
            
            print("Testing prediction...")
            test_text = "This is a test sentence."
            result = detector.predict(test_text)
            
            print(f"✓ Inference working!")
            print(f"  Input: '{test_text}'")
            print(f"  Prediction: {result['prediction']}")
            print(f"  Confidence: {result['confidence']*100:.1f}%")
            
            return True
        except Exception as e:
            print(f"✗ Inference test failed: {e}")
            return False
    
    def create_directories(self):
        """Create necessary directories."""
        self.print_step(0, "Setting Up Directories")
        
        dirs = [
            self.project_root / "data",
            self.project_root / "models",
            self.project_root / "results",
            self.project_root / "logs",
        ]
        
        for dir_path in dirs:
            dir_path.mkdir(exist_ok=True)
            print(f"✓ {dir_path.name}/ directory ready")
        
        return True
    
    def print_next_steps(self):
        """Print next steps after setup."""
        self.print_header("SETUP COMPLETE!")
        
        print("""
📚 Next Steps:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1️⃣  Make Predictions
   python inference.py
   
   Or use in Python:
   └─ from inference import AITextDetector
      detector = AITextDetector()
      result = detector.predict("Your text here")
      print(result)

2️⃣  Run Examples
   python examples.py
   
   Shows various use cases and analysis examples

3️⃣  Batch Processing
   from batch_process import BatchAnalyzer
   analyzer = BatchAnalyzer()
   results = analyzer.analyze_csv("your_file.csv")

4️⃣  Start API Server
   python api.py
   
   Then visit: http://localhost:5000

5️⃣  Evaluate Performance
   python evaluate.py
   
   Generates metrics, confusion matrix, and ROC curve

6️⃣  Read Documentation
   - README.md           - Full documentation
   - QUICKSTART.md       - Quick start guide
   - config.py           - Configuration options

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📂 Project Structure:
   nextword/
   ├── prepare_data.py      - Data preparation
   ├── train.py             - Model training
   ├── inference.py         - Make predictions
   ├── evaluate.py          - Performance evaluation
   ├── batch_process.py     - Batch inference
   ├── api.py              - REST API server
   ├── examples.py         - Usage examples
   ├── config.py           - Configuration
   ├── utils.py            - Helper functions
   ├── data/               - Datasets
   ├── models/             - Trained models
   └── results/            - Training results

🔗 Resources:
   • Hugging Face: https://huggingface.co/
   • DeBERTa Models: https://huggingface.co/microsoft
   • PyTorch: https://pytorch.org/
   • Transformers: https://huggingface.co/transformers/

✨ Happy detecting! Let us know if you have any questions.
        """)
    
    def run_interactive_setup(self):
        """Run interactive setup."""
        self.print_header("AI-GENERATED TEXT DETECTOR - SETUP WIZARD")
        
        print("""
This setup will guide you through:
  1. Checking Python and GPU availability
  2. Installing dependencies
  3. Preparing training data
  4. Fine-tuning the DeBERTa model
  5. Testing inference capabilities

Takes ~2-4 hours depending on your hardware.
(You can skip individual steps)
        """)
        
        response = input("Ready to begin? (yes/no): ").strip().lower()
        if response != "yes":
            print("Setup cancelled.")
            return False
        
        # Run setup steps
        steps = [
            ("Create Directories", self.create_directories),
            ("Check Python Version", self.check_python_version),
            ("Setup Kaggle API", self.setup_kaggle_api),
            ("Check GPU Availability", self.check_gpu),
            ("Install Dependencies", self.install_dependencies),
            ("Prepare Data", self.prepare_data),
            ("Train Model", self.train_model),
            ("Test Inference", self.test_inference),
        ]
        
        failed_steps = []
        
        for step_name, step_func in steps:
            try:
                if not step_func():
                    failed_steps.append(step_name)
            except KeyboardInterrupt:
                print("\n⚠ Setup interrupted by user")
                return False
            except Exception as e:
                print(f"\n✗ Unexpected error in {step_name}: {e}")
                failed_steps.append(step_name)
        
        # Print summary
        if failed_steps:
            print(f"\n⚠ {len(failed_steps)} step(s) failed:")
            for step in failed_steps:
                print(f"  • {step}")
        else:
            print("\n✓ All setup steps completed successfully!")
        
        self.print_next_steps()
        return len(failed_steps) == 0

def main():
    """Main entry point."""
    print("""
╔════════════════════════════════════════════════════════════════╗
║                                                                ║
║    🤖 AI-Generated Text Detector - Setup & Getting Started    ║
║                                                                ║
║    Fine-tuned DeBERTa model for AI text detection             ║
║                                                                ║
╚════════════════════════════════════════════════════════════════╝
    """)
    
    setup = Setup()
    
    if len(sys.argv) > 1 and sys.argv[1] == "--skip-steps":
        # Skip to next steps directly
        setup.print_next_steps()
    else:
        # Run interactive setup
        setup.run_interactive_setup()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠ Setup cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n✗ Unexpected error: {e}")
        sys.exit(1)

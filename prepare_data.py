"""
Data preparation script for AI-generated text detection.
Uses the DAIGT v3 dataset from Kaggle.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd

def setup_kaggle_credentials():
    """Setup Kaggle API credentials if not already configured."""
    kaggle_config = Path.home() / ".kaggle" / "kaggle.json"
    
    if not kaggle_config.exists():
        print("\n" + "="*70)
        print("KAGGLE SETUP REQUIRED")
        print("="*70)
        print("\nTo download the DAIGT v3 dataset, you need Kaggle API credentials:")
        print("\n1. Go to: https://www.kaggle.com/settings/account")
        print("2. Click 'Create New Token' (downloads kaggle.json)")
        print("3. Move the file to: ~/.kaggle/kaggle.json")
        print("4. Run: chmod 600 ~/.kaggle/kaggle.json  (on Linux/Mac)")
        print("\nOr paste your kaggle.json content below:")
        return False
    
    return True

def download_kaggle_dataset():
    """Download DAIGT v3 dataset from Kaggle."""
    print("\n📥 Downloading DAIGT v3 dataset from Kaggle...")
    print("   Dataset: 'detecting-ai-generated-text-v3-train-dataset'")
    
    # Create temporary directory for download
    kaggle_dir = Path("./kaggle_temp")
    kaggle_dir.mkdir(exist_ok=True)
    
    try:
        # Download dataset using Kaggle CLI
        result = subprocess.run(
            [
                sys.executable, "-m", "kaggle", "datasets", "download",
                "-d", "symyksr/detecting-ai-generated-text-v3-train-dataset",
                "-p", str(kaggle_dir),
                "--unzip"
            ],
            capture_output=True,
            text=True,
            timeout=300
        )
        
        if result.returncode != 0:
            print(f"Error downloading dataset: {result.stderr}")
            return None
        
        print("✓ Dataset downloaded successfully!")
        return kaggle_dir
        
    except subprocess.TimeoutExpired:
        print("Error: Download timed out (>5 minutes)")
        return None
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None

def load_daigt_dataset(dataset_dir):
    """
    Load and process the DAIGT v3 dataset.
    
    Expected format:
    - train_essays.csv with columns: text, generated (0=human, 1=AI)
    """
    print("\n📖 Loading DAIGT v3 dataset...")
    
    data_files = list(Path(dataset_dir).glob("**/*.csv"))
    
    if not data_files:
        print(f"Error: No CSV files found in {dataset_dir}")
        return None
    
    print(f"Found {len(data_files)} CSV file(s):")
    for f in data_files:
        print(f"  - {f.name}")
    
    # Try to find and load the training data
    dfs = []
    
    for csv_file in data_files:
        try:
            df = pd.read_csv(csv_file)
            print(f"\n✓ Loaded {csv_file.name}: {len(df)} samples")
            print(f"  Columns: {list(df.columns)}")
            
            # Standardize column names
            if 'text' not in df.columns:
                # Try to find text column (could be 'essay', 'content', etc.)
                text_cols = [col for col in df.columns if 'text' in col.lower() or 'essay' in col.lower() or 'content' in col.lower()]
                if text_cols:
                    df = df.rename(columns={text_cols[0]: 'text'})
                    print(f"  Renamed '{text_cols[0]}' to 'text'")
            
            if 'label' not in df.columns:
                # Try to find label column
                label_cols = [col for col in df.columns if 'generated' in col.lower() or 'label' in col.lower()]
                if label_cols:
                    df = df.rename(columns={label_cols[0]: 'label'})
                    print(f"  Renamed '{label_cols[0]}' to 'label'")
            
            # Keep only text and label columns
            if 'text' in df.columns and 'label' in df.columns:
                df = df[['text', 'label']].dropna()
                dfs.append(df)
                print(f"  After cleaning: {len(df)} valid samples")
                print(f"  Label distribution: {df['label'].value_counts().to_dict()}")
            
        except Exception as e:
            print(f"Error loading {csv_file.name}: {e}")
            continue
    
    if not dfs:
        print("Error: No valid datasets could be loaded")
        return None
    
    # Combine all dataframes
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\n✓ Combined dataset: {len(combined_df)} total samples")
    print(f"Label distribution: {combined_df['label'].value_counts().to_dict()}")
    
    return combined_df

def clean_and_filter_dataset(df, max_length=512):
    """
    Clean and filter the dataset.
    
    - Remove empty/very short texts
    - Limit text length
    - Remove duplicates
    """
    print("\n🧹 Cleaning dataset...")
    
    initial_count = len(df)
    
    # Remove empty texts
    df = df[df['text'].str.len() > 0].copy()
    print(f"  Removed empty texts: {initial_count - len(df)}")
    
    # Remove texts that are too short
    initial_count = len(df)
    df = df[df['text'].str.len() > 20].copy()
    print(f"  Removed texts <20 chars: {initial_count - len(df)}")
    
    # Remove duplicates
    initial_count = len(df)
    df = df.drop_duplicates(subset=['text'], keep='first')
    print(f"  Removed duplicate texts: {initial_count - len(df)}")
    
    # Limit text length
    df['text'] = df['text'].str[:max_length]
    
    print(f"\n✓ Cleaned dataset: {len(df)} samples")
    print(f"Label distribution: {df['label'].value_counts().to_dict()}")
    
    return df

def create_ai_human_dataset():
    """
    Load and prepare the DAIGT v3 dataset from Kaggle.
    """
    print("="*70)
    print("PREPARING DAIGT V3 DATASET")
    print("="*70)
    
    # Check Kaggle credentials
    if not setup_kaggle_credentials():
        print("\n⚠️  Kaggle credentials not found!")
        print("Please set up Kaggle API: https://github.com/Kaggle/kaggle-api#api-credentials")
        print("\nAlternatively, download manually:")
        print("  1. Visit: https://www.kaggle.com/datasets/symyksr/detecting-ai-generated-text-v3-train-dataset")
        print("  2. Download the dataset")
        print("  3. Extract to: ./kaggle_temp/")
        return None
    
    # Try to download dataset
    dataset_dir = download_kaggle_dataset()
    
    if dataset_dir is None:
        print("\n⚠️  Could not download from Kaggle")
        print("Please download manually and extract to ./kaggle_temp/")
        
        if not Path("./kaggle_temp").exists():
            return None
        
        dataset_dir = Path("./kaggle_temp")
    
    # Load dataset
    df = load_daigt_dataset(dataset_dir)
    
    if df is None:
        return None
    
    # Clean and filter
    df = clean_and_filter_dataset(df, max_length=512)
    
    return df

def prepare_dataset_splits(df, test_size=0.1, val_size=0.1):
    """
    Split dataset into train, validation, and test sets.
    Maintains class balance across splits.
    """
    print("\n📊 Creating train/val/test splits...")
    
    # First split: separate test set
    train_val, test = train_test_split(
        df, 
        test_size=test_size, 
        random_state=42,
        stratify=df["label"]
    )
    
    # Second split: separate validation from training
    val_size_adjusted = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_size_adjusted,
        random_state=42,
        stratify=train_val["label"]
    )
    
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

def save_splits(train_df, val_df, test_df, output_dir="data"):
    """Save dataset splits to disk."""
    os.makedirs(output_dir, exist_ok=True)
    
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    
    # Save label mapping
    label_mapping = {0: "human", 1: "ai_generated"}
    with open(os.path.join(output_dir, "label_mapping.json"), "w") as f:
        json.dump(label_mapping, f)
    
    print(f"\n💾 Dataset saved to '{output_dir}/'")
    print(f"  Train samples: {len(train_df):,}")
    print(f"  Val samples: {len(val_df):,}")
    print(f"  Test samples: {len(test_df):,}")
    print(f"  Total: {len(train_df) + len(val_df) + len(test_df):,}")
    print(f"\n  Train label distribution:")
    for label, count in train_df['label'].value_counts().items():
        label_name = "Human" if label == 0 else "AI-Generated"
        percentage = (count / len(train_df)) * 100
        print(f"    {label_name}: {count:,} ({percentage:.1f}%)")

def cleanup_kaggle_download(kaggle_dir="./kaggle_temp"):
    """Optionally cleanup the temporary Kaggle download directory."""
    import shutil
    
    if Path(kaggle_dir).exists():
        try:
            shutil.rmtree(kaggle_dir)
            print(f"\n🗑️  Cleaned up temporary directory: {kaggle_dir}")
        except Exception as e:
            print(f"\n⚠️  Could not cleanup {kaggle_dir}: {e}")

if __name__ == "__main__":
    print("\n" + "="*70)
    print("DAIGT V3 DATASET PREPARATION")
    print("="*70)
    
    # Load and prepare dataset
    df = create_ai_human_dataset()
    
    if df is None or len(df) == 0:
        print("\n❌ Failed to load dataset. Please ensure:")
        print("  1. Kaggle API is set up (https://github.com/Kaggle/kaggle-api)")
        print("  2. Or manually download from:")
        print("     https://www.kaggle.com/datasets/symyksr/detecting-ai-generated-text-v3-train-dataset")
        print("  3. Extract to: ./kaggle_temp/")
        sys.exit(1)
    
    print(f"\n📈 Total samples: {len(df):,}")
    print(f"Label distribution:")
    for label, count in df['label'].value_counts().items():
        label_name = "Human" if label == 0 else "AI-Generated"
        percentage = (count / len(df)) * 100
        print(f"  {label_name}: {count:,} ({percentage:.1f}%)")
    
    # Create splits
    train_df, val_df, test_df = prepare_dataset_splits(df)
    
    # Save splits
    save_splits(train_df, val_df, test_df)
    
    # Cleanup
    cleanup_kaggle_download()
    
    print("\n✅ Data preparation complete!")
    print("\nNext steps:")
    print("  1. Run: python train.py")
    print("  2. The model will use transfer learning from pre-trained DeBERTa")
    print("  3. Fine-tuning will take 30-45 min on GPU, 2-4 hours on CPU")

# Troubleshooting & FAQ

## 🔧 Common Issues

### Issue 1: "ModuleNotFoundError: No module named 'transformers'"

**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

### Issue 2: "CUDA out of memory"

**Symptoms**: RuntimeError during training
**Solutions**:
1. Reduce batch size:
   ```python
   # In config.py
   TrainingConfig.train_batch_size = 8  # was 16
   ```

2. Enable gradient accumulation:
   ```python
   TrainingConfig.gradient_accumulation_steps = 2
   ```

3. Use 8-bit quantization (requires `bitsandbytes`):
   ```bash
   pip install bitsandbytes
   ```

4. Reduce max sequence length:
   ```python
   TrainingConfig.max_seq_length = 256  # was 512
   ```

### Issue 3: "Model not found" when running inference

**Solution**: Train the model first
```bash
python prepare_data.py
python train.py
```

### Issue 4: Data files not found

**Solution**: Prepare data before training
```bash
python prepare_data.py
```

### Issue 5: API port already in use

**Solution**: Use a different port
```bash
python api.py --port 5001
```

### Issue 6: Slow inference

**Symptoms**: Predictions take a long time
**Solutions**:
1. Use batch processing instead of single predictions
   ```python
   detector.predict_batch(texts)  # Much faster
   ```

2. Use GPU by ensuring CUDA is installed:
   ```python
   import torch
   print(torch.cuda.is_available())  # Should be True
   ```

3. Reduce model size (use smaller model):
   ```python
   # In config.py
   MODEL_NAME = "microsoft/deberta-v3-small"
   ```

### Issue 7: Low accuracy on your data

**Causes & Solutions**:
1. **Not enough training data**: Need at least 1000+ samples per class
   - Solution: Collect more labeled data

2. **Domain mismatch**: Model trained on different text type
   - Solution: Fine-tune with your domain data

3. **Hyperparameters not optimized**: Default settings may not be ideal
   - Solution: Try different learning rates and epochs

4. **Imbalanced data**: Too many of one class
   - Solution: Use balanced datasets or class weights

### Issue 8: "Bad magic number" or corrupted model

**Solution**: Re-download or retrain the model
```bash
# Clear model cache
rm -rf ~/.cache/huggingface/transformers
python train.py  # Will redownload and train
```

### Issue 9: Training loss not decreasing

**Symptoms**: Loss stays constant or increases
**Solutions**:
1. Reduce learning rate:
   ```bash
   python train.py --learning-rate 1e-5
   ```

2. Check data quality - look at actual text samples

3. Increase warmup steps:
   ```python
   TrainingConfig.warmup_steps = 1000
   ```

4. Try different optimizer settings in `train_advanced.py`

### Issue 10: API returns 500 error

**Check logs**: Look for errors in console output
**Solutions**:
1. Ensure model is trained: `python train.py`
2. Check Flask is installed: `pip install flask`
3. Verify request format matches API documentation
4. Check model directory permissions

---

## ❓ FAQ

### Q: What's the minimum hardware needed?

**A**: 
- **CPU**: Intel i5/AMD Ryzen 5 or better
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 10GB for model + data
- **GPU**: Optional but highly recommended (NVIDIA with CUDA 11.8+)

### Q: How long does training take?

**A**:
- **GPU (RTX 3060)**: ~30-45 minutes
- **GPU (A100)**: ~10-15 minutes
- **CPU**: 2-4 hours
- Depends on batch size, sequence length, and data size

### Q: Can I use my own training data?

**A**: Yes! Two ways:

1. **Replace data files**:
   ```bash
   # Create CSV with 'text' and 'label' columns
   # label: 0 for human, 1 for AI
   python train.py
   ```

2. **Use custom data flag**:
   ```bash
   python train_advanced.py --custom-data your_data.csv
   ```

### Q: What if I don't have a GPU?

**A**: Training will work on CPU but be slower:
1. Enable mixed precision: Already default if CUDA not available
2. Reduce batch size: Smaller batches use less memory
3. Train for fewer epochs: 2-3 instead of 5
4. Consider cloud GPUs (Google Colab, AWS, Azure)

### Q: Can I use a larger model?

**A**: Yes! Try DeBERTa-Large:
```python
# In config.py
MODEL_NAME = "microsoft/deberta-v3-large"
```
Better accuracy but slower and uses more memory.

### Q: How do I update the model with new data?

**A**: Fine-tune the existing model:
```bash
# Prepare new data
# (ensure it's in the data/ folder format)

python train_advanced.py \
  --resume-from-checkpoint ./models/deberta_ai_detector \
  --learning-rate 5e-6 \
  --num-epochs 2
```

### Q: Can I export the model for mobile/edge?

**A**: Yes, convert to ONNX format:
```python
from transformers import AutoModelForSequenceClassification
import torch
import onnx

model = AutoModelForSequenceClassification.from_pretrained(
    "./models/deberta_ai_detector"
)

# Export to ONNX
torch.onnx.export(
    model,
    torch.randn(1, 512),  # Dummy input
    "model.onnx",
    opset_version=14,
)
```

Then use ONNX Runtime on edge devices.

### Q: What's the difference between binary and multi-class detection?

**A**: 
- **Binary** (current): Human vs AI (2 classes)
- **Multi-class**: Could distinguish between different AI models (GPT, Claude, etc.)

To implement multi-class:
1. Change `num_labels=2` to `num_labels=N` in training script
2. Prepare data with multiple AI source labels
3. Retrain the model

### Q: How do I interpret confidence scores?

**A**:
- **0.9-1.0**: Very confident in prediction
- **0.7-0.9**: Confident
- **0.6-0.7**: Moderately confident
- **0.5-0.6**: Borderline (unreliable)
- **< 0.5**: Unreliable

Use only predictions with > 0.7 confidence in production.

### Q: Can I deploy this commercially?

**A**: Yes! Model and code are yours. Considerations:
1. Follow Hugging Face license terms (Apache 2.0 for DeBERTa)
2. Optimize for production (quantization, caching)
3. Add monitoring and logging
4. Implement rate limiting for API
5. Consider compliance requirements (GDPR, etc.)

### Q: What if the model makes mistakes?

**Strategies**:
1. **Collect error cases** and retrain
2. **Adjust confidence threshold**: Higher = fewer false positives
3. **Use ensemble methods**: Combine with other detectors
4. **Human review**: For critical decisions
5. **Continuous monitoring**: Track performance over time

### Q: How do I handle new AI models not in training data?

**A**: 
1. Collect samples from new models
2. Fine-tune existing model with new data
3. Use lower confidence threshold
4. Consider that detection quality may vary across models

### Q: Can the model detect edited AI text?

**A**: Depends on edits:
- Minor edits (grammar fixes): Usually still detected
- Major rewrites: May not be detected
- Best practice: Use with other methods for detection

### Q: What about multiple languages?

**A**: Current model trained on English only.
For other languages:
1. Use multilingual DeBERTa model
2. Collect training data in target language
3. Retrain the model

### Q: How do I monitor model performance in production?

**A**: Best practices:
1. Log all predictions and confidence scores
2. Periodically sample and manually verify
3. Track true/false positive rates
4. Monitor for distribution shift
5. Use tools like Weights & Biases or TensorBoard

### Q: Can I combine multiple detection methods?

**A**: Yes! Ensemble approach:
```python
# Combine with other detectors
score1 = deberta_detector.predict(text)
score2 = other_detector.predict(text)
score3 = statistical_method.predict(text)

# Average scores
final_score = (score1 + score2 + score3) / 3
```

### Q: What's the maximum text length the model can handle?

**A**: 
- **Default**: 512 tokens (~2000 characters)
- **Configurable**: Change `max_seq_length` in config
- **Limitation**: Longer sequences = slower inference

### Q: How often should I retrain the model?

**A**: Depends on use case:
- **Static data**: Train once, use indefinitely
- **Production**: Retrain monthly/quarterly with new data
- **Rapid changes**: Retrain weekly if AI models changing fast
- **Indicator**: Check accuracy drop, retrain if >5% decrease

---

## 📊 Performance Tuning Guide

### To Improve Accuracy
1. Increase training data (more > larger)
2. Use larger model (v3-large vs v3-base)
3. Increase max_seq_length to 768
4. Longer training (5-10 epochs)
5. Lower learning rate (1e-5)

### To Speed Up Inference
1. Use batch processing
2. Enable GPU
3. Use smaller model (base vs large)
4. Reduce max_seq_length to 256
5. Convert to ONNX

### To Reduce Memory Usage
1. Smaller batch size (4-8)
2. Gradient accumulation
3. Smaller model
4. Quantization (8-bit, 4-bit)
5. Flash attention (if available)

---

## 🚨 Emergency Troubleshooting

If everything is broken:

1. **Wipe and reinstall** (nuclear option):
   ```bash
   rm -rf venv/
   python -m venv venv
   source venv/bin/activate  # on Windows: venv\Scripts\activate
   pip install -r requirements.txt --force-reinstall
   ```

2. **Clear model cache**:
   ```bash
   rm -rf ~/.cache/huggingface
   ```

3. **Reinstall PyTorch** (with correct CUDA version):
   ```bash
   pip uninstall torch -y
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

4. **Check disk space**:
   ```bash
   df -h  # Linux/Mac
   # or check Windows disk space manually
   ```

5. **Restart everything**:
   ```bash
   # Kill any running processes
   # Restart IDE/terminal
   # Reboot if necessary
   ```

---

## 📞 Getting Help

1. **Check logs**: Look at `logs/training.log`
2. **Search this guide**: Ctrl+F for your issue
3. **Check GitHub issues**: common problems usually reported
4. **Hugging Face forums**: Model-specific questions
5. **PyTorch docs**: Framework-level issues
6. **Stack Overflow**: General ML questions

---

**Last updated**: 2024
**Project Version**: 1.0
**Compatible with**: Python 3.8+, PyTorch 2.0+, Transformers 4.30+

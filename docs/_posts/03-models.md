
## Dataset and Models

### Dataset: LexGLUE UNFAIR-ToS

- Original multi-label categories mapped into five single-label categories.
- Significant class imbalance, with Neutral representing most training examples.

### Classification Models

1. **TF-IDF + Logistic Regression**
   - Traditional machine learning baseline.

2. **Fine-tuned RoBERTa**
   - Supervised transformer-based classification.

3. **Zero-shot DeBERTa**
   - NLI-based classification without task-specific fine-tuning.

### Evaluation

Accuracy and macro-F1.

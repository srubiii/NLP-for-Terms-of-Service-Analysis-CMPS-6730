
## Results and Comparisons

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 94.40% | 0.7127 |
| Fine-tuned RoBERTa | **96.33%** | **0.7592** |
| Zero-shot DeBERTa | 7.97% | 0.1352 |

### Key Findings

- RoBERTa achieved the highest accuracy and macro-F1.
- Logistic Regression provided a strong baseline.
- Zero-shot DeBERTa struggled to distinguish the dataset's categories.
- Macro-F1 is important because of significant class imbalance.

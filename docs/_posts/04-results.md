
### Results

<div style="display: flex; gap: 24px; align-items: center;">
  <div style="flex: 1;">

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 94.40% | 0.7127 |
| Fine-tuned RoBERTa | **96.33%** | **0.7592** |
| Zero-shot DeBERTa | 7.97% | 0.1352 |

  </div>

  <div style="flex: 1.3;">
    <img src="images/per_class_f1.png"
         alt="Per-Class F1 Comparison"
         style="width: 100%; border-radius: 6px;">
  </div>
</div>

<div style="font-size: 0.75em; margin-top: 15px;">

- **RoBERTa:** Achieved the highest accuracy and macro-F1
- **Logistic Regression:** Provided a strong baseline
- **Zero-shot DeBERTa:** Struggled to distinguish the categories
- **Per-Category F1 chart:** Shows how well each model identifies individual categories

</div>
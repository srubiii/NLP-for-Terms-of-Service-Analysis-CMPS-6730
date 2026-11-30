
### Dataset: LexGLUE UNFAIR-ToS
- LexGLUE UNFAIR-ToS dataset contains annotated ToS from online platforms

- Transformed LexGLUE's multi-label categories into five single-label categories

- Class imbalance with Neutral representing the most clauses in the dataset

### Classification Models
1. **TF-IDF + Logistic Regression** - Unigram/Bigram baseline with balanced class weights

2. **Fine-tuned RoBERTa** - Supervised transformer with max sequence length of 128 and 2 epochs

3. **Zero-shot DeBERTa** - Predicts categories without task-specific fine-tuning

#### Evaluation 
- Accuracy (overall performance) and Macro-F1 (category performance)

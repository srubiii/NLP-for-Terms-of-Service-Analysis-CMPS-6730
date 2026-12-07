# NLP for Terms of Service Analysis

## Project Overview

Terms of Service (ToS) agreements are often long documents with complex legal language that may be difficult for users to understand and read all of it. In the agreements, sentences called clauses may limit consumer rights, allow for companies to terminate accounts, or have changes to ToS agreements without consumer knowledge. 

This projects uses Natural Language Processing (NLP) to identify automatically potential concerning clauses in ToS agreements. This project compares traditional machine learning, fine-tuned transformer models, and zero-shot classification by exploring how effective each NLP approach can identify clauses that may affect consumer rights.

## Project Presentation

Explore the project presentation below for an overview of the problem, dataset, models, and results:

**[View Project Slides](https://srubiii.github.io/NLP-for-Terms-of-Service-Analysis-CMPS-6730/)**

## Project Goals

The goal of this project is to develop and evaluate an NLP-based system that classifies Terms of Service clauses into five categories:

- **ARBITRATION:** 
- **LIABILITY:** 
- **TERMINATION:** 
- **MODIFICATION:** 
- **NEUTRAL:** 

The models used are designed to help consumers identify important legal language more easily and figure out what each clause means more easily.

## Methods

### Dataset

The dataset this project use is from the LexGLUE benchmark named UNFAIR-ToS dataset. This dataset contains Terms of Service clauses that have been label into categories for NLP classification.  

### Models

The three approaches implemented and compared:

1. **TF-IDF + Logistic Regression:** Represents clauses using unigrams and bigrams and has a balanced class weight.
2. **Fine-tuned RoBERTa:** A transformer model trained on the ToS dataset to learn patterns in the contractual language.
3. **Zero-shot DeBERTa:** A zero-shot classification approach that predicts categories without training.

### Evaluation

The models were evaluated using accuracy and macro-average F1-score. Accuracy compared how the models did for the whole dataset while Macro-F1 compared the accuracy of the five categories individually. Macro-F1 is needed because of any class imbalances within the dataset. 

## Results and Findings

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 94.40% | 0.7127 |
| Fine-tuned RoBERTa | **96.33%** | **0.7592** |
| Zero-shot DeBERTa | 7.97% | 0.1352 |

Fine-tuned RoBERTa achieved the best performance. Logistic Regression was very comparable to the RoBERTa showing that even a more basic model can predict accurately. The zero-shot DeBERTa model struggles to accurately predict the categoies accurately. This is most liekly to do class imbalance and the model did not train on any data. 

## Conclusion

The results suggest that a trained transformer model can improve the classification of potentially concerning Terms of Service clauses. However challenges still remain including overlapping categories, class imbalance, and the broadness of the Neutral category.

Future improvements could include multi-label classification, addition categories and clauses in each category in the training data, and collecting more Terms of Service agreements from a wider range of companies.


## Web Application

An interactive Website is also available for any to enter Terms of Service sentences and select a model from the methods section to receive what that sentence's predicted category is and the confidence of the model in that prediction. 

![Terms of Service Analyzer Demo](docs/images/demo.png)




# Spam SMS Classifier using Naive Bayes

## Project Overview
This machine learning project classifies SMS messages as Spam or Ham (Normal) using Natural Language Processing (NLP), TF-IDF Vectorization and the Multinomial Naive Bayes algorithm.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab

## Dataset
- **Dataset:** SMS Spam Collection
- **Source:** [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- **Original Records:** 5,572
- **Duplicate Records Removed:** 403
- **Final Records:** 5,169

### Class Distribution

| SMS Type | Count |
|----------|------:|
| Ham (Normal) | 4,516 |
| Spam | 653 |
| Total | 5,169 |

## Project Workflow
1. Dataset Loading
2. Missing Value Detection
3. Duplicate Removal
4. Exploratory Data Analysis (EDA)
5. Text Preprocessing
   - Lowercase Conversion
   - Punctuation Removal
   - Extra Space Removal
6. Label Encoding
7. Train-Test Split (80:20)
8. TF-IDF Vectorization
9. Multinomial Naive Bayes Model Training
10. Model Evaluation
11. Custom SMS Prediction

## Label Encoding
- 0 = Ham (Normal)
- 1 = Spam

## Model Performance

| Metric | Result |
|--------|--------|
| Accuracy | 95.16% |
| Spam Precision | 100% |
| Spam Recall | 61.83% |
| Spam F1-score | 0.76 |

## Confusion Matrix

| Actual / Predicted | Ham | Spam |
|--------------------|----:|-----:|
| Ham | 903 | 0 |
| Spam | 50 | 81 |

## Custom Prediction Example

```python
predict_sms("Congratulations! You won a free prize. Claim now!")
```

**Output:**
```text
Prediction: Spam
```

```python
predict_sms("Hey, are you coming to college tomorrow?")
```

**Output:**
```text
Prediction: Ham (Normal)
```

## How to Run
1. Open the project notebook in Google Colab.
2. Download and upload the `spam.csv` dataset.
3. Run all notebook cells in sequence.
4. Use the `predict_sms()` function to classify new messages.

## Key Learnings
- Text preprocessing using Regular Expressions.
- Converting text into numerical features using TF-IDF.
- Implementing Multinomial Naive Bayes.
- Understanding class imbalance.
- Evaluating models using precision, recall, F1-score and confusion matrix.

## Limitations
Although the model achieved 95.16% accuracy, it missed 50 out of 131 spam messages in the test set.

## Future Improvements
- Experiment with different classification algorithms.
- Tune model hyperparameters.
- Explore word n-grams.
- Improve spam recall while monitoring precision.

## 👨‍💻 Author
**Meet Patel**

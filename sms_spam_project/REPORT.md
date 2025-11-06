# SMS Spam Detection Using Random Forest

## Abstract
Unwanted SMS spam poses security and usability risks. This project builds a machine-learning pipeline to classify SMS messages as *spam* or *ham* using TF‑IDF features and a Random Forest classifier. It mirrors the structure and clarity of the shared sample report (sections like Abstract, Functional Requirements, Code, Results & Screenshots, Conclusion, etc.). The approach emphasizes reproducibility, clean modular code, and artifact persistence for easy deployment. 

## Functional Requirements
1) **Data Input Module**
- Accepts either `sms_spam.csv` with columns `label, message` or the UCI file `SMSSpamCollection` (tab‑separated `label\tmessage`).
- Validates presence of required columns; prints dataset shape and class distribution.

2) **Preprocessing Module**
- Normalizes labels to binary (`ham`→0, `spam`→1).
- Keeps raw text; no lemmatization required for a compact baseline.

3) **Dataset Splitting**
- Stratified 80/20 train–test split with `random_state=42`.

4) **Vectorization**
- TF‑IDF with word and bigram features, `min_df=2`, `max_df=0.98`.

5) **Modeling Module**
- `RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample')`.
- Easily swappable with Logistic Regression or Linear SVM by changing a few lines.

6) **Evaluation Module**
- Confusion matrix, classification report (precision/recall/F1), ROC‑AUC, Average Precision (PR‑AUC).
- Saves ROC & PR curves as a single figure; also saves a confusion matrix image.

7) **Visualization Module**
- Non‑interactive, file‑based plots saved under `figures/` to support headless runs.

8) **Model Persistence**
- Saves `artifacts/spam_model.joblib` containing the trained model and TF‑IDF vectorizer.

9) **Inference & Integration Readiness**
- Loads the persisted artifact; exposes `predict` and `predict_proba` for threshold tuning.

10) **Reporting & Logging**
- Clear stage‑wise prints for progress visibility and reproducibility.

11) **Configuration & Reproducibility**
- All randomness fixed via `RANDOM_STATE=42`.

12) **Environment & Dependencies**
- Python 3.x with: `pandas numpy scikit-learn matplotlib joblib streamlit`.

## Code
See `sms_spam_rf.py` for the full training + evaluation pipeline and `streamlit_app.py` for a minimal front-end.

## Result and Screenshots
After training on the UCI SMS Spam dataset, typical baselines achieve high precision and recall for the spam class. Run:

```bash
cd sms_spam_project
python sms_spam_rf.py
```
This will generate:
- `figures/roc_pr_curves.png` – ROC & PR curves
- `figures/confusion_matrix.png` – confusion matrix
- `artifacts/spam_model.joblib` – persisted model + vectorizer

*(Insert the generated plots and a short metrics summary here once you train, e.g., precision/recall/F1 for spam, ROC‑AUC, PR‑AUC.)*

## Project Conclusion and Future Scope
- The TF‑IDF + Random Forest baseline provides a strong, fast, and interpretable starting point for SMS spam detection.
- **Future scope:** try Linear SVM/LogReg with calibrated probabilities, add text cleaning (URLs, emojis), character n‑grams, or switch to deep models (BiLSTM, small BERT) if resources allow. Deploy via the included Streamlit app or expose a REST API.

## How to Run the UI
```bash
cd sms_spam_project
streamlit run streamlit_app.py
```
Paste an SMS to get a prediction and spam probability. Adjust threshold in code to prioritize recall.

## References
- UCI SMS Spam Collection Dataset
- scikit-learn Documentation
- Joblib Documentation
- (Add any academic references you cite)

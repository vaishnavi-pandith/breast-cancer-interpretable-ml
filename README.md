# Breast cancer classifier that explains itself

A Streamlit app that predicts whether a breast tumour is benign or malignant, and shows which measurements pushed each prediction.

**[Open the app](https://breast-cancer-interpretable-ml.streamlit.app)** (it sleeps when nobody uses it, so press the wake button and give it a minute)

## Results

Wisconsin Diagnostic dataset: 569 samples, 30 features, 114 samples held out for testing.

| Model | ROC-AUC on the test set |
|---|---|
| Logistic Regression | 0.995 |
| Random Forest | 0.993 |

The app uses the Random Forest, because SHAP can explain tree models quickly and exactly.

## What drives the predictions

![SHAP summary plot](plots/shap_summary.png)

Each dot is one test sample. Class 1 is benign, so dots on the left push towards malignant. The strongest features are worst perimeter, worst area, worst concave points, worst radius and mean concave points. High values (pink) push towards malignant, which is what you would expect for larger, more irregular tumours.

One sample that the model calls malignant. Each bar pulls the chance of benign down, from the average of 0.625 to almost 0:

![SHAP waterfall for one sample](plots/shap_waterfall_sample.png)

## Run it on your computer

```bash
git clone https://github.com/vaishnavi-pandith/breast-cancer-interpretable-ml.git
cd breast-cancer-interpretable-ml
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py`: the Streamlit app
- `breast_cancer_interpretable_ml.ipynb`: the full analysis
- `plots/`: the two SHAP charts above
- `requirements.txt` and `runtime.txt`: package versions and Python 3.11

## Limits

- It uses one small, clean dataset, so the scores would likely drop on real hospital data.
- With only 114 test samples, the gap between the two models is too small to matter.
- This is a student project, not a medical device.

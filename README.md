# Predictive Modeling Using Machine Learning

## Objective
Build supervised machine learning models to predict outcomes from given data and evaluate their performance.

## Dataset
The project uses the Breast Cancer Wisconsin dataset available through `scikit-learn`. It contains diagnostic measurements computed from breast mass images and a binary target indicating malignant or benign diagnosis.

## Models Used
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

## Workflow
- Load the dataset
- Inspect and prepare the data
- Split data into training and testing sets
- Standardize features where appropriate
- Train multiple supervised learning models
- Compare model performance
- Generate confusion matrices
- Plot ROC curves and calculate ROC-AUC
- Select the best-performing model

## How to Run
Install dependencies:

```bash
pip install -r requirements.txt
```

Then run:

```bash
jupyter notebook predictive_modeling.ipynb
```

## Expected Outcome
The project demonstrates practical experience with supervised learning, model training, evaluation, confusion matrices, and ROC curves.

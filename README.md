# End-to-End Machine Learning Pipeline: Breast Cancer Prediction

## Project Overview

This project demonstrates an end-to-end machine learning pipeline for binary classification using the Breast Cancer dataset from `sklearn.datasets`. The pipeline encompasses data loading, preprocessing, model training, evaluation, and saving the trained model for future deployment. The primary goal is to predict whether a tumor is malignant or benign based on various features.

## Dataset

The Breast Cancer dataset is used, which contains 569 samples and 30 numerical features describing characteristics of the cell nuclei present in the images. The target variable indicates whether the tumor is malignant (0) or benign (1).

## Pipeline Components

The machine learning pipeline is constructed using `scikit-learn` and consists of the following steps:

1.  **Data Loading**: The Breast Cancer dataset is loaded, and features (`X`) and the target variable (`y`) are separated.
2.  **Preprocessing**: A `ColumnTransformer` is used with `StandardScaler` to standardize all numerical features. Given that all features in this dataset are numerical, `StandardScaler` is applied to all columns.
3.  **Model Selection**: A `LogisticRegression` classifier is chosen for the classification task.
4.  **Pipeline Creation**: A `Pipeline` combines the `StandardScaler` preprocessor and the `LogisticRegression` classifier.
5.  **Data Splitting**: The dataset is split into training (80%) and testing (20%) sets, with stratification to ensure class balance.
6.  **Training**: The pipeline is trained on the training data.
7.  **Prediction**: Predictions are generated on the unseen test data.
8.  **Evaluation**: The model's performance is assessed using common classification metrics.
9.  **Model Saving**: The trained pipeline is saved to a `.pkl` file for persistence.

## Evaluation Metrics

After training and prediction on the test set, the model achieved the following performance metrics:

*   **Accuracy:** 0.9825
*   **Precision:** 0.9861
*   **Recall:** 0.9861
*   **F1-score:** 0.9861

These metrics indicate a highly effective model for breast cancer prediction on this dataset.

## Saved Model

The complete trained machine learning pipeline, including preprocessing steps and the classifier, has been saved to a file named `ml_pipeline.pkl`. This file can be loaded to make predictions on new data without needing to retrain the model or manually reapply preprocessing steps.

## How to Use

To run this pipeline, execute the cells in the notebook sequentially. The notebook will:

1.  Load the dataset.
2.  Set up the preprocessing steps.
3.  Define and train the ML pipeline.
4.  Evaluate the model.
5.  Save the trained pipeline.

To use the saved model for inference:

```python
import joblib

# Load the saved pipeline
loaded_pipeline = joblib.load('ml_pipeline.pkl')

# Assuming new_data is a new set of features for prediction
# predictions = loaded_pipeline.predict(new_data)
# print(predictions)
```

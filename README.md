# Project Summary

**Name:** Nathan Samson
**Hours Spent:** ~20 hours
**Accuracy Achieved:** 90.54%

---

## About the Project

This project was completed for a Kaggle competition using a K-Nearest Neighbors (KNN) model. A hyperparameter search was performed to determine the optimal value of **k**, which was then used to train the final model.

### Data Handling

* No columns or rows with null values were dropped.
* Instead, missing values were imputed using the **median** of each column.

### Model Training

* **Cross-validation** was applied before generating predictions for the test data.
* The train-test split was tested using both **80/20** and **70/30** splits.
* The **70/30 split** was selected due to higher model accuracy.

### Feature Engineering

Several features were engineered to improve model performance, including:

* **spend_per_month** – Average spending per month.
* **usage_per_month** – Customer usage averaged per month.
* **support_per_month** – Support interaction frequency per month.
* **gender** – Hot encoded since it is categorical.
* **low_usage** – Derived from the "usage frequency" column.
* **many_support_calls** – Based on the number of support calls.
* **new_customer** and **old_user** – Identifiers for whether a customer is new or returning.

These engineered features improved the model’s ability to capture underlying patterns in customer behavior.

---


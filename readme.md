# Customer Churn Prediction Using Machine Learning

## Project Overview
This project predicts whether a telecom customer is likely to leave the company (Churn) or continue using its services (Stay). It uses Machine Learning algorithms and an interactive Streamlit web application.

## Objectives
- Analyze customer behavior and churn patterns.
- Perform data cleaning and preprocessing.
- Train and evaluate Machine Learning models.
- Predict customer churn using customer information.
- Display churn and retention probabilities.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Git and GitHub

## Machine Learning Algorithms
1. Logistic Regression
2. Random Forest Classifier

## Project Workflow
1. Dataset Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature Encoding and Preprocessing
5. Model Training
6. Model Evaluation
7. Model Saving
8. Streamlit Application Development

## Project Structure
```text
Customer-Churn-Prediction/
├── dataset/
├── models/
├── notebooks/
├── app.py
├── train.py
├── preprocessing.py
├── eda.py
├── requirements.txt
└── README.md
```

## Model Performance
The initial model evaluation produced:

| Model | Accuracy |
|---|---:|
| Logistic Regression | 80.41% |
| Random Forest | 78.64% |

Logistic Regression performed better in the initial comparison.

## How to Run the Project

1. Clone the repository:
```bash
git clone https://github.com/disha051/Customer-Churn-Prediction.git
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run app.py
```

## Application Features
- Customer information input
- Churn prediction (Yes/No)
- Churn probability
- Retention probability
- Interactive visualization

## Future Improvements
- Improve model performance.
- Add advanced machine learning algorithms.
- Deploy the application online.
- Add customer segmentation and retention recommendations.

## Project URL: 
https://customer-churn-prediction-app5.streamlit.app/


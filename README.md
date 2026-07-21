# 🏡 AI-Powered House Price Prediction

A Machine Learning web application that predicts residential house prices based on property characteristics. This project compares the performance of **Linear Regression** and **Random Forest Regression** models, using cross-validation to evaluate their performance reliably.

---

## 🌐 Live Demo

[https://your-streamlit-app-url.streamlit.app](https://house-price-prediction-app-using-machine-learning.streamlit.app/)

---

## 📌 Project Overview

The objective of this project is to estimate the selling price of a house using Machine Learning. Users can enter property details through an interactive web interface and receive price predictions from two different regression models.

The application also compares the models using standard regression evaluation metrics, and displays which model scored higher on the evaluated split — while cross-validation showed both models perform comparably overall on this dataset.

---

## 🚀 Live Features

- Predict house prices instantly
- Compare predictions from two Machine Learning models
- Display of model performance metrics side-by-side
- User-friendly Streamlit interface
- Interactive property input form
- Professional project structure ready for deployment

---

## 📊 Machine Learning Models

### 1. Linear Regression
A baseline regression model that learns a linear relationship between property features and house price.

### 2. Random Forest Regression
An ensemble learning algorithm that combines multiple decision trees to make predictions.

Both models were trained and evaluated on the same dataset. A single train/test split showed Linear Regression scoring slightly higher, but 5-fold cross-validation showed both models perform comparably (R² ≈ 0.63), with Random Forest producing more consistent results across folds. Hyperparameter tuning via GridSearchCV confirmed the Random Forest configuration used was already close to optimal for this dataset.

---

## 📁 Dataset

The dataset contains residential property information including:

- Area
- Bedrooms
- Bathrooms
- Stories
- Parking
- Main Road Access
- Guest Room
- Basement
- Hot Water Heating
- Air Conditioning
- Preferred Area
- Furnishing Status

**Target Variable**

- House Price

---

## ⚙️ Project Workflow

1. Data Loading
2. Data Exploration
3. Data Cleaning
4. Feature Engineering
5. One-Hot Encoding
6. Train-Test Split
7. Model Training
8. Model Evaluation
9. Cross-Validation
10. Hyperparameter Tuning (GridSearchCV)
11. Model Comparison
12. Model Serialization using Joblib
13. Streamlit Web Application
14. Deployment

---

## 📈 Model Evaluation Metrics

The models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

Metrics were computed both on a single train/test split and via 5-fold cross-validation, to check that results were reliable rather than dependent on one particular split of the data.

---

## 🛠️ Technologies Used

### Programming Language

- Python

### Libraries

- Pandas
- NumPy
- Scikit-Learn
- Joblib
- Streamlit

---

## 📂 Project Structure

```text
House-Price-Prediction/
│
├── app/
│   └── app.py
│
├── models/
│   ├── house_price_model.pkl
│   ├── random_forest_model.pkl
│   ├── feature_names.pkl
│   └── metrics.pkl
│
├── notebook/
│   └── House_Price_Prediction.ipynb
│
├── screenshots/
│   └── app_preview_1.png
│   └── app_preview_2.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ▶️ Installation

Clone the repository

```bash
git clone https://github.com/kirti-050/house-price-prediction.git
```

Move into the project directory

```bash
cd House-Price-Prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app/app.py
```

---

## 💻 Application Preview

![App Preview](House_Price_Prediction_Using_Machine_Learning/screenshots/app_preview_1.png)
![App Preview](House_Price_Prediction_Using_Machine_Learning/screenshots/app_preview_2.png)

The application allows users to:

- Enter property details
- Generate predictions using two ML models
- Compare model performance
- Explore project information

---

## 📚 Key Learnings

This project helped strengthen my understanding of:

- Regression Algorithms
- Feature Engineering
- One-Hot Encoding
- Model Evaluation
- Cross-Validation
- Hyperparameter Tuning
- Model Serialization
- Streamlit Deployment
- Building End-to-End Machine Learning Applications

---

## 🔮 Future Improvements

- FastAPI REST API
- Docker Containerization
- Cloud Deployment
- Advanced Ensemble Models
- Feature Importance Visualization
- Model Monitoring

---

## 👩‍💻 Author

**Kirti Srivastava**

BCA (Data Science & Artificial Intelligence)

Interested in:

- Machine Learning
- Deep Learning
- Generative AI
- Data Science

---

## ⭐ If you found this project helpful, consider giving it a star!

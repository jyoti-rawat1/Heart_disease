# ❤️ Heart Disease Prediction Web App

A complete **Machine Learning project** that predicts whether a person has **heart disease or not** based on medical parameters.  
The project covers the **entire ML lifecycle** — from data analysis to model training and live deployment using **Streamlit**.

🔗 **Live App:**  
👉 https://heartdisease-c7ezdi663kappstrfoainct.streamlit.app/

---

## 📌 Project Overview

This project aims to:
- Analyze heart disease data
- Train multiple machine learning models
- Compare their performance
- Select the best-performing model
- Deploy the model as a **web application**

The app allows users to enter medical details and get an **instant prediction**.

---

## 🧠 Machine Learning Models Used

The following models were trained and evaluated:

- Logistic Regression  
- Support Vector Classifier (SVC)  
- K-Nearest Neighbors (KNN)  
- XGBoost Classifier  

Each model was evaluated using:
- Training Accuracy
- Testing Accuracy
- Confusion Matrix
- ROC-AUC Score
- Mean Absolute Error (MAE)

The **best model (based on test accuracy)** was saved and used in the Streamlit app.

---

## 📓 Jupyter Notebook (heart2.ipynb)

The notebook **heart2.ipynb** was **created manually** and used for:

- Exploratory Data Analysis (EDA)
- Data visualization using Matplotlib & Seaborn
- Understanding feature relationships
- Initial model experimentation
- Testing different ML approaches

After analysis, the final pipeline was converted into:
- `train.py` → for training & saving models  
- `app.py` → for Streamlit deployment  

---

## 🗂️ Project Structure

heart_disease/
│
├── data/
│   └── heart.csv                # Dataset
│
├── heart2.ipynb                 # EDA & experimentation notebook
├── train.py                     # Model training & evaluation
├── app.py                       # Streamlit application
│
├── heart_disease_model.pkl      # Best trained model
├── logistic_regression.pkl
├── svc.pkl
├── knn.pkl
├── xgboost.pkl
│
├── scaler.pkl                   # Feature scaler
├── selector.pkl                 # Feature selector
│
├── requirements.txt             # Required libraries
└── README.md                    # Project documentation

---

## ⚙️ Data Preprocessing Steps

- Removed missing values
- Outlier removal using **IQR method**
- Feature selection using **Chi-Squared test**
- Feature scaling using **StandardScaler**
- Train-test split (80% train / 20% test)

---

## 🖥️ Streamlit Web App Features

- User-friendly UI
- Takes medical input from the user
- Uses trained ML model
- Shows **Heart Disease Prediction result**
- Runs completely online

---

## 🚀 Deployment

The application is deployed using **Streamlit Cloud** and connected directly to this GitHub repository.

**Steps used:**
1. Push project to GitHub
2. Login to Streamlit Cloud
3. Select repository
4. Choose `app.py` as main file
5. Add `requirements.txt`
6. Deploy 🎉

---

## 🛠️ Technologies Used

- Python  
- Pandas, NumPy  
- Matplotlib, Seaborn  
- Scikit-learn  
- XGBoost  
- Streamlit  
- Git & GitHub  

---

## 📊 Dataset

- Heart Disease Dataset  
- Source: Public ML dataset  

**Target Variable**
- `0` → No Heart Disease  
- `1` → Heart Disease  

---

## 🎯 Key Learnings

- End-to-end ML project workflow
- Model comparison and evaluation
- Feature engineering & selection
- Streamlit deployment
- GitHub project management

---

## 🙋‍♀️ Author

**Jyoti **  
Beginner Machine Learning & Data Science Enthusiast  

---

## ⭐ If you like this project

Give it a ⭐ on GitHub 😊  
It really helps and motivates!

# 🏠 HousePrice AI – House Price Prediction Using Machine Learning

An end-to-end Machine Learning project that predicts house prices using multiple regression algorithms. The project explores housing data, compares different ML models, performs hyperparameter tuning, and provides an interactive interface using Streamlit.

## 🚀 Project Overview

HousePrice AI uses the California Housing Dataset to predict median house values based on different housing and demographic features.

The main objective is to understand how different regression algorithms perform on real-world data and identify the best-performing model.

## 🛠️ Tech Stack

- **Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Web Framework:** Streamlit
- **Dataset:** California Housing Dataset

## 📊 Machine Learning Models

Seven regression models were implemented and evaluated:

1. Linear Regression
2. Multiple Linear Regression
3. Polynomial Regression
4. Support Vector Regression (SVR)
5. Decision Tree Regressor
6. Random Forest Regressor
7. Tuned Random Forest Regressor

## ⚙️ Project Workflow

1. Data Collection
2. Exploratory Data Analysis (EDA)
3. Data Preprocessing
4. Feature Engineering
5. Model Training
6. Model Evaluation and Comparison
7. Hyperparameter Tuning
8. Interactive Prediction Dashboard

## 📈 Model Performance

The Tuned Random Forest model achieved an **R² score of 0.8122 (81.22%)**.

This indicates that the model explains approximately 81.22% of the variance in the target variable on the evaluated test data.

## 📁 Project Structure

```text
Houseprice_AI/
│
├── app.py
├── README.md
├── requirements.txt
├── dataset/
├── models/
└── screenshots/
```

*Note: Update this structure to match your actual repository files and folders.*

## 💻 Installation & Setup

**1. Clone the repository**

```bash
git clone https://github.com/Anjalijha1/Houseprice_AI.git
```

**2. Navigate to the project directory**

```bash
cd Houseprice_AI
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

## 🎯 Key Learnings

- Understanding regression algorithms and their applications.
- Performing EDA and preprocessing on real-world datasets.
- Comparing multiple machine learning models.
- Improving model performance through hyperparameter tuning.
- Building interactive ML applications using Streamlit.

## 👩‍💻 Author

**Anjali Jha**

B.Tech – Computer Science Engineering (Data Science)

GitHub: [Anjalijha1](https://github.com/Anjalijha1)

---

⭐ If you find this project interesting, consider giving it a star!

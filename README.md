# 🏠 California House Price Prediction

An end-to-end Machine Learning regression project focused on predicting median house values across California districts. The project covers exploratory data analysis (EDA), correlation and distribution visualization, leak-free preprocessing pipelines, multi-model benchmarking, and feature importance analysis.

## 📌 Project Overview

Accurately estimating real estate values requires modeling non-linear relationships between location, neighborhood demographics, and property characteristics. 

This project compares linear and ensemble regression algorithms to predict median district housing prices (`MedHouseVal`) using Scikit-learn.

## 🚀 Features

- Automated dataset loading via Scikit-learn (`fetch_california_housing`)
- Exploratory Data Analysis (EDA) with correlation heatmaps and income-vs-price scatter plots
- Leak-free preprocessing using `StandardScaler` inside Scikit-learn `Pipeline` objects
- Multi-model comparison across 4 regression models:
  - **Linear Regression**
  - **Ridge Regression**
  - **Random Forest Regressor**
  - **Gradient Boosting Regressor**
- Evaluation using **MAE**, **RMSE**, and **$R^2$ Score**
- Actual vs. Predicted visualization and feature importance ranking

## 🛠️ Technologies Used

- Python 3
- NumPy & Pandas
- Matplotlib & Seaborn
- Scikit-learn
- Jupyter Notebook

## 📂 Project Structure

```text
house-price-predictor/
│
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── house_price_prediction.ipynb

```
## 📊 Dataset

This project uses the California Housing Dataset built into Scikit-learn (derived from the 1990 U.S. Census):

Samples: 20,640 California census block groups

Input Features (8): MedInc (median income), HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude

Target Variable (MedHouseVal): Median house value in units of $100,000 (capped at 5.0)


## ⚙️ Installation and Setup

1.Clone the Repository

git clone https://github.com/srighanabellamkonda/house-price-predictor.git

2.Navigate to the Project Directory

cd house-price-predictor

3.Create and Activate a Virtual Environment

python -m venv venv
Activate it on Windows:
venv\Scripts\activate

4.Install Dependencies

pip install -r requirements.txt

5.Run Jupyter Notebook

jupyter notebook
Open notebooks/house_price_prediction.ipynb and run all cells sequentially.

## 📈 Model Evaluation

Regression models are evaluated using:

- Mean Absolute Error (MAE): Average dollar magnitude of prediction errors
- Root Mean Squared Error (RMSE): Penalizes larger prediction errors
- $R^2$ Score (Coefficient of Determination): Proportion of variance in house prices explained by the model

## Model Results

All models were evaluated on a held-out 20% test split (`random_state=42`):

| Model | MAE ($100k) | RMSE ($100k) | R² Score |
| :--- | :---: | :---: | :---: |
| **Random Forest Regressor** | **0.3275** | **0.5053** | **0.8051** |
| Gradient Boosting Regressor | 0.3595 | 0.5250 | 0.7896 |
| Ridge Regression | 0.5332 | 0.7456 | 0.5758 |
| Linear Regression | 0.5332 | 0.7456 | 0.5758 |

**Key Takeaways:**
- **Median Income (`MedInc`)** has the strongest linear correlation with house value (`~0.69`), followed by geographic coordinates (`Latitude` and `Longitude`).
- Tree-based ensembles outperform Linear and Ridge Regression by over **22 percentage points in $R^2$** because they capture non-linear regional price clusters and the `$500,000` price ceiling.

## 🔮 Future Improvements

- Engineer geospatial features (e.g., distance to major coastal cities like San Francisco and Los Angeles).
- Add hyperparameter tuning (GridSearchCV / RandomizedSearchCV) and XGBoost / LightGBM regressors.
- Build an interactive Streamlit web app to predict house prices from user inputs.

Disclaimer: This project uses historical 1990 census housing data for educational and portfolio purposes and is not intended for modern real estate valuation.


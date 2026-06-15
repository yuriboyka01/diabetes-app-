# Diabetes Prediction System

This is a simple machine learning project for predicting diabetes using patient health details.

The project uses the diabetes dataset, trains a Random Forest model, and runs a small Streamlit web app where the user can enter the main values and get a prediction.

## Files

- `app.py` - Streamlit app for prediction
- `train.py` - trains and saves the machine learning model
- `diabetes_dataset.csv` - dataset used for training
- `diabetes_model.pkl` - saved trained model
- `requirements.txt` - Python packages needed for the project

## How to run

First install the required packages:

```bash
pip install -r requirements.txt
```

If you want to train the model again:

```bash
python train.py
```

To open the web app:

```bash
streamlit run app.py
```

## Model

The model is built using:

- SimpleImputer for missing values
- StandardScaler for scaling
- RandomForestClassifier for prediction

The app asks for five important values: Glucose Level, BMI, Age, Blood Pressure, and Pregnancies. Other values needed by the trained model are filled with common median values from the dataset.

The dataset has 768 records and 9 columns, including the output column.

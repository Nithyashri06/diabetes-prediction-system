# Diabetes Prediction System

An educational machine-learning project that classifies records into diabetes and no-diabetes classes using a Random Forest classifier.

## Features
- Data loading and basic missing-value handling
- Train/test split with stratification
- Scikit-learn preprocessing pipeline
- Random Forest classification
- Accuracy, classification report and confusion matrix
- Streamlit web interface for entering sample values

## Dataset
Use the **Pima Indians Diabetes Database**. Download its CSV and save it in this folder as `diabetes.csv`.

The CSV must contain these columns:
`Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome`

`Outcome` is the target column (0 = no diabetes class, 1 = diabetes class). Check the dataset's license and source terms before redistributing it.

## Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Train and evaluate
```bash
python train_model.py
```
The script prints the test-set metrics and saves `diabetes_model.pkl`.

## Run the web app
```bash
streamlit run app.py
```
Open the local URL shown in the terminal.

## Important limitation
This is a student portfolio/learning project, not a clinically validated medical device. Predictions depend on the dataset and model and must not be used for diagnosis or treatment decisions.

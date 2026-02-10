import pandas as pd
from sklearn.preprocessing import LabelEncoder # type: ignore

def load_and_preprocess(filepath):
    df = pd.read_csv(filepath)

    # Convert TotalCharges to numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    # Drop missing values
    df.dropna(inplace=True)

    # Drop customerID
    df.drop('customerID', axis=1, inplace=True)

    # Encode target variable
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # Encode categorical columns
    categorical_cols = df.select_dtypes(include='object').columns
    encoder = LabelEncoder()

    for col in categorical_cols:
        df[col] = encoder.fit_transform(df[col])

    return df

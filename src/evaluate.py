from preprocess import load_and_preprocess
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.metrics import classification_report, confusion_matrix # type: ignore
import joblib # type: ignore

# Load data
df = load_and_preprocess("data/telco_churn.csv")

X = df.drop('Churn', axis=1)
y = df['Churn']

# Split
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Load models
lr_model = joblib.load("src/logistic_model.pkl")
rf_model = joblib.load("src/random_forest_model.pkl")

# Predictions
lr_pred = lr_model.predict(X_val)
rf_pred = rf_model.predict(X_val)

print("🔹 Logistic Regression Results")
print(confusion_matrix(y_val, lr_pred))
print(classification_report(y_val, lr_pred))

print("\n🔹 Random Forest Results")
print(confusion_matrix(y_val, rf_pred))
print(classification_report(y_val, rf_pred))

from preprocess import load_and_preprocess
from sklearn.model_selection import train_test_split # type: ignore
from sklearn.linear_model import LogisticRegression # type: ignore
from sklearn.ensemble import RandomForestClassifier # type: ignore
import joblib # type: ignore

# Load data
df = load_and_preprocess("data/telco_churn.csv")

X = df.drop('Churn', axis=1)
y = df['Churn']

# Train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Baseline Model: Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

# Improved Model: Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)
rf_model.fit(X_train, y_train)

# Save models
joblib.dump(lr_model, "src/logistic_model.pkl")
joblib.dump(rf_model, "src/random_forest_model.pkl")

print("✅ Models trained and saved successfully")

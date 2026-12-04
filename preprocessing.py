
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("dataset/Churn_dataset.csv")

# Remove customerID because it is not useful for prediction
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Handle missing values
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Convert target variable into numerical values
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Convert categorical columns into numerical columns
X = pd.get_dummies(X, drop_first=True, dtype=int)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display results
print("Original Dataset Shape:", df.shape)
print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nMissing Values:", df.isnull().sum().sum())

print("\nPreprocessing Completed Successfully!")

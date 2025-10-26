from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pandas as pd

# Example dataset
data = {
    'age': [25, 32, 47, 51, 36, 29, 41],
    'income': [50000, 60000, 120000, 90000, 75000, 58000, 110000],
    'gender': [0, 1, 0, 1, 0, 1, 0],  # binary feature
    'target': [0, 1, 1, 0, 1, 0, 1]   # binary target
}

df = pd.DataFrame(data)

# Split features and target
X = df[['age', 'income', 'gender']]
y = df['target']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define ColumnTransformer with different scaling for different features
preprocessor = ColumnTransformer([
    ('age', MinMaxScaler(), ['age']),
    ('income', StandardScaler(), ['income']),
    # 'gender' stays unchanged
], remainder='passthrough')

# Create pipeline
pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('model', LogisticRegression())
])

# Train model
pipeline.fit(X_train, y_train)

# Evaluate
print("Train score:", pipeline.score(X_train, y_train))
print("Test score:", pipeline.score(X_test, y_test))
import pandas as pd

# Load dataset
data = pd.read_csv("City_Types.csv")

# Show first 5 rows
#print(data.head())

# Remove unnecessary columns
data = data.drop(['Date', 'City'], axis=1)

# Rename column (important)
data = data.rename(columns={'PM2.5': 'PM25'})

# Convert output labels to numbers
data['Type'] = data['Type'].map({'Industrial': 1, 'Residential': 0})

# Check data after cleaning
print(data.head())

# Split features and target
X = data.drop('Type', axis=1)
y = data['Type']

print("Features:\n", X.head())
print("Target:\n", y.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

lr = LogisticRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred)
print("Logistic Regression Accuracy:", lr_acc)

dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)
print("Decision Tree Accuracy:", dt_acc)

rf = RandomForestClassifier()
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
print("Random Forest Accuracy:", rf_acc)

knn = KNeighborsClassifier()
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
knn_acc = accuracy_score(y_test, knn_pred)
print("KNN Accuracy:", knn_acc)

models = {
    "Logistic Regression": lr_acc,
    "Decision Tree": dt_acc,
    "Random Forest": rf_acc,
    "KNN": knn_acc
}

best_model = max(models, key=models.get)
print("Best Model:", best_model)

import joblib

# Save Random Forest model
joblib.dump(rf, 'best_model.pkl')

print("Model saved successfully!")
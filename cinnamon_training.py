import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Load improved dataset
data = pd.read_csv("improved_cinnamon_dataset.csv")

# Features & target (label already encoded: 0=Low, 1=Medium, 2=High)
X = data.drop(['Sample_ID', 'label'], axis=1)
y = data['label']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Save
joblib.dump(model, "cinnamon_model.pkl")
print("✅ Cinnamon model saved!")

"""Train the Logistic Regression model and save it to model/heart_model.pkl
Run once:  python train_model.py
"""
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

heart_data = pd.read_csv("data/heart.csv")

X = heart_data.drop(columns="target")
Y = heart_data["target"]

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)

# Scaling + Logistic Regression (scaling helps the model converge)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, Y_train)

train_acc = accuracy_score(model.predict(X_train), Y_train)
test_acc = accuracy_score(model.predict(X_test), Y_test)
print("Accuracy on Training data :", train_acc)
print("Accuracy on Test data     :", test_acc)

joblib.dump(
    {"model": model, "train_acc": train_acc, "test_acc": test_acc,
     "features": list(X.columns)},
    "model/heart_model.pkl",
)
print("Model saved to model/heart_model.pkl")

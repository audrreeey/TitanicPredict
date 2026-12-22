from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent 
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

# 1. load data
df = pd.read_csv(ROOT / "data" / "train.csv")
print(df.shape)

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
print(df[FEATURES].isna().sum())

# Age: 177 missing, too many to drop → fill with the median
df["Age"] = df["Age"].fillna(df["Age"].median())
# Embarked: only 2 missing → drop those rows
df = df.dropna(subset=["Embarked"])

# text categories → 0/1 columns (Sex_female, Sex_male, Embarked_C, …)
X = pd.get_dummies(df[FEATURES], columns=["Sex", "Embarked"], dtype=int)
y = df["Survived"]
print("columns:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)


# 2. train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


# 3. evaluate model
y_pred = model.predict(X_test)
print("accuracy:", round(accuracy_score(y_test, y_pred), 3))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))   # rows = true, columns = predicted

# 4. save model
joblib.dump(model, MODELS / "titanic.joblib")
print("saved: models/titanic.joblib")

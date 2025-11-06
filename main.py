from pathlib import Path
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV


CURRENT = Path(os.getcwd()).resolve()
file = CURRENT / "data/SMSSpamCollection"
dataset = pd.read_csv(file, sep="\t", header=None, names=["label", "message"])

X = dataset['message']
y = dataset['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

vector = TfidfVectorizer(max_features=5000, stop_words="english")
X_train_vector = vector.fit_transform(X_train) 
X_test_vector = vector.transform(X_test) 
reg = LogisticRegression(max_iter=10000, random_state=24, class_weight="balanced")
reg.fit(X_train_vector, y_train)
y_pred = reg.predict(X_test_vector)
# modify the threshold from 0.5 to 0.3

y_proba = reg.predict_proba(X_test_vector)[:, 1]
y_pred = (y_proba >= 0.3).astype(int)
print(y_test.shape)
cm = confusion_matrix(y_test, y_pred)
# TN, FP
# FN, TP



print(cm)






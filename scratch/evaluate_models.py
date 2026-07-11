import os
import sys

# Ensure src package can be imported
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score
from src.feature_extraction import make_tokens, fit_tfidf

# Load dataset
DATA_DIR = "data"
CLEANED_DATA_PATH = os.path.join(DATA_DIR, "cleaned_malicious_phish.csv")

def evaluate_on_known_domains():
    if not os.path.exists(CLEANED_DATA_PATH):
        print("Cleaned data not found.")
        return
        
    print("[INFO] Loading cleaned data...")
    df = pd.read_csv(CLEANED_DATA_PATH)
    
    # Split
    X = df['url']
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Feature engineering
    vectorizer, X_train_tfidf, X_test_tfidf = fit_tfidf(X_train, X_test)
    
    test_urls = [
        "google.com",
        "https://www.google.com",
        "facebook.com",
        "youtube.com",
        "wikipedia.org",
        "github.com",
        "amazon.com",
        "paypal-login-update-service.com",
        "secure-bank-login.xyz",
        "hacked-by-shadow.zone"
    ]
    
    # Train different models
    models = {
        'Logistic Regression (C=1.0)': LogisticRegression(max_iter=200, random_state=42, n_jobs=-1),
        'Logistic Regression (C=0.1)': LogisticRegression(C=0.1, max_iter=200, random_state=42, n_jobs=-1),
        'Logistic Regression (C=0.01)': LogisticRegression(C=0.01, max_iter=200, random_state=42, n_jobs=-1),
        'Decision Tree (depth=20)': DecisionTreeClassifier(max_depth=20, random_state=42),
        'Random Forest (n=20, depth=20)': RandomForestClassifier(n_estimators=20, max_depth=20, random_state=42, n_jobs=-1),
        'Random Forest (n=20, depth=None)': RandomForestClassifier(n_estimators=20, max_depth=None, random_state=42, n_jobs=-1),
        'Naive Bayes': MultinomialNB()
    }
    
    class_mapping = {0: 'Benign', 1: 'Defacement', 2: 'Malware', 3: 'Phishing'}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_tfidf, y_train)
        
        # Test accuracy on test set
        y_pred = model.predict(X_test_tfidf)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        print(f"Test Set Metrics - Acc: {acc:.4f} | F1: {f1:.4f}")
        
        # Test on custom URLs
        print("Custom URL Predictions:")
        for url in test_urls:
            X_url = vectorizer.transform([url])
            pred = int(model.predict(X_url)[0])
            probs = model.predict_proba(X_url)[0]
            print(f"  - {url} => {class_mapping[pred]} (Class {pred}) [Conf: {probs[pred]*100:.2f}%]")
            
if __name__ == "__main__":
    evaluate_on_known_domains()

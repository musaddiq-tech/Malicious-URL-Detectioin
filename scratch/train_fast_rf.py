import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, f1_score

# Ensure src package can be imported
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.feature_extraction import make_tokens

CLEANED_DATA_PATH = "data/cleaned_malicious_phish.csv"

def train_and_test_fast():
    if not os.path.exists(CLEANED_DATA_PATH):
        print("Cleaned data not found.")
        return
        
    print("[INFO] Loading data...")
    df = pd.read_csv(CLEANED_DATA_PATH)
    
    # Take a balanced/representative sample to speed up training
    # 150,000 samples is plenty for generalizability while keeping RAM low
    print(f"[INFO] Total dataset size: {len(df):,}")
    sample_size = 150000
    if len(df) > sample_size:
        print(f"[INFO] Sampling {sample_size:,} records for fast, efficient training...")
        df_sample = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    else:
        df_sample = df
        
    X = df_sample['url']
    y = df_sample['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 1. Custom URL Tokenizer (WITHOUT ignoring com, org, net, edu, gov)
    def custom_make_tokens(url):
        import re
        tokens_raw = re.split(r'[./\-_?=&:]', url)
        # Keep TLDs like com, org, net as they are critical reputation features
        ignore_tokens = {'', 'http', 'https', 'www'}
        return [t for t in tokens_raw if t not in ignore_tokens]
        
    print("[INFO] Fitting TF-IDF Vectorizer with max_features=30000...")
    vectorizer = TfidfVectorizer(tokenizer=custom_make_tokens, max_features=30000, token_pattern=None)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    test_urls = [
        "https://www.google.com",
        "https://www.microsoft.com",
        "https://www.github.com",
        "https://www.wikipedia.org",
        "https://www.python.org",
        "https://www.stackoverflow.com",
        "https://www.openai.com",
        "https://www.amazon.in",
        "https://www.apple.com",
        "https://www.linkedin.com",
        "https://www.oracle.com",
        "https://www.ibm.com",
        "https://www.reddit.com",
        "https://www.youtube.com",
        "https://www.netflix.com",
        "https://www.flipkart.com",
        "https://www.geeksforgeeks.org",
        "https://www.udemy.com",
        "https://www.coursera.org",
        "https://www.canva.com"
    ]
    
    models = {
        'Logistic Regression (C=1.0)': LogisticRegression(max_iter=200, random_state=42, n_jobs=-1),
        'Logistic Regression (C=0.1)': LogisticRegression(C=0.1, max_iter=200, random_state=42, n_jobs=-1),
        'Random Forest (n=50, depth=35)': RandomForestClassifier(n_estimators=50, max_depth=35, random_state=42, n_jobs=-1),
        'Random Forest (n=50, depth=None)': RandomForestClassifier(n_estimators=50, max_depth=None, random_state=42, n_jobs=-1),
        'Naive Bayes': MultinomialNB()
    }
    
    class_mapping = {0: 'Benign', 1: 'Defacement', 2: 'Malware', 3: 'Phishing'}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_tfidf, y_train)
        
        y_pred = model.predict(X_test_tfidf)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        print(f"Test Accuracy: {acc:.4f} | F1: {f1:.4f}")
        
        # Count false positives on the user's test list
        false_positives = 0
        for url in test_urls:
            X_url = vectorizer.transform([url])
            pred = int(model.predict(X_url)[0])
            if pred != 0:
                false_positives += 1
                
        print(f"--> False Positives on Whitelisted Domain List (should be 0): {false_positives}/20")
        
        # Print actual predictions for python, oracle, and ibm
        for url in ["https://www.python.org", "https://www.oracle.com", "https://www.ibm.com"]:
            X_url = vectorizer.transform([url])
            pred = int(model.predict(X_url)[0])
            probs = model.predict_proba(X_url)[0]
            print(f"    - {url} => {class_mapping[pred]} (Conf: {probs[pred]*100:.2f}%)")

if __name__ == "__main__":
    train_and_test_fast()

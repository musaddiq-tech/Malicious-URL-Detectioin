import os
import sys
import joblib

# Ensure src package can be imported
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.feature_extraction import make_tokens
from app.app import get_base_domain, detect_brand_spoofing, WHITELIST_DOMAINS

MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

def test_user_list():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        print("[ERROR] Model files not found.")
        return
        
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    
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
    
    print("\n--- Testing User URLs through ML Model & App Logic ---")
    for url in test_urls:
        domain = get_base_domain(url)
        is_whitelisted = domain in WHITELIST_DOMAINS
        is_spoofed, spoofed_brand = detect_brand_spoofing(url)
        
        # ML prediction
        tokens = make_tokens(url)
        X_tfidf = vectorizer.transform([url])
        pred_class = int(model.predict(X_tfidf)[0])
        probs = model.predict_proba(X_tfidf)[0]
        
        # Decide final prediction using app.py routing logic
        if is_whitelisted:
            final_pred = "Safe (Whitelisted)"
            confidence = 100.0
        elif is_spoofed:
            final_pred = f"Malicious (Brand Spoofing: {spoofed_brand})"
            confidence = 99.9
        else:
            final_pred = "Safe" if pred_class == 0 else "Malicious"
            confidence = probs[pred_class] * 100
            
        print(f"URL: {url}")
        print(f"  Domain: {domain} | Whitelisted: {is_whitelisted} | Spoofed: {is_spoofed} ({spoofed_brand})")
        print(f"  Tokens: {tokens}")
        print(f"  ML Class Pred: {pred_class} | Final App Pred: {final_pred} (Conf: {confidence:.2f}%)")
        print("-" * 60)

if __name__ == "__main__":
    test_user_list()

import os
import sys
import joblib

# Ensure src package can be imported
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.feature_extraction import make_tokens

MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

def debug_user_urls():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        print("[ERROR] Model files not found.")
        return
        
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    
    print(f"Loaded Model Type: {type(model).__name__}")
    
    test_urls = [
        "http://login-paypal-security.example/login",
        "http://secure-bank-update.example/verify",
        "http://appleid-confirm.example/signin",
        "http://microsoft-account-reset.example/login",
        "http://amazon-security-check.example/update"
    ]
    
    class_mapping = {
        0: 'Benign (Safe)',
        1: 'Defacement',
        2: 'Malware',
        3: 'Phishing'
    }
    
    print("\n--- User URL Prediction Debug logs ---")
    for url in test_urls:
        tokens = make_tokens(url)
        X_tfidf = vectorizer.transform([url])
        pred_class = int(model.predict(X_tfidf)[0])
        probs = model.predict_proba(X_tfidf)[0]
        
        print(f"URL: {url}")
        print(f"  Tokens: {tokens}")
        print(f"  Predicted: {class_mapping[pred_class]} (Class {pred_class})")
        print(f"  Probabilities: Benign: {probs[0]:.4f} | Defacement: {probs[1]:.4f} | Malware: {probs[2]:.4f} | Phishing: {probs[3]:.4f}")
        print("-" * 50)

if __name__ == "__main__":
    debug_user_urls()

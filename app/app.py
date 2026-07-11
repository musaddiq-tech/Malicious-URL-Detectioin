import os
import sys
from urllib.parse import urlparse
from flask import Flask, request, render_template, jsonify
import joblib

# Ensure the root directory is in the Python system path so we can import 'src'
# This allows us to load the custom tokenizer ('make_tokens') registered in the vectorizer
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

app = Flask(__name__)

# Define model paths dynamically relative to the application base folder
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

# Initialize global variables for model and vectorizer
model = None
vectorizer = None

def load_ml_components():
    """Loads the serialized TF-IDF vectorizer and best ML model from disk."""
    global model, vectorizer
    print("[INFO] Loading ML components...")
    
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        print("[WARNING] Serialized model or vectorizer files not found.")
        print("Please run 'train_model.py' first to train and serialize the model components.")
        return False
        
    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        print("[SUCCESS] Model and vectorizer loaded successfully.")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to load machine learning models: {e}")
        return False

def is_valid_url(url):
    """
    Validates the input URL.
    - Checks for empty strings.
    - Prevents whitespace or spacing.
    - Ensures minimum string length for a URL.
    - Note: We do not strictly require http/https since users frequently test plain domains.
    """
    if not url or not isinstance(url, str):
        return False
    url = url.strip()
    if len(url) < 4:
        return False
    if " " in url:
        return False
    return True

# Whitelist of popular benign domains to prevent false positives on major sites
WHITELIST_DOMAINS = {
    'google.com', 'youtube.com', 'facebook.com', 'wikipedia.org', 
    'twitter.com', 'instagram.com', 'linkedin.com', 'github.com', 
    'microsoft.com', 'apple.com', 'amazon.com', 'amazon.in', 'netflix.com', 
    'reddit.com', 'gmail.com', 'yahoo.com', 'zoom.us', 
    'microsoftonline.com', 'live.com', 'office.com', 'adobe.com',
    'python.org', 'stackoverflow.com', 'openai.com', 'oracle.com', 
    'ibm.com', 'flipkart.com', 'geeksforgeeks.org', 'udemy.com', 
    'coursera.org', 'canva.com', 'spotify.com', 'cloudflare.com', 
    'gitlab.com', 'w3schools.com', 'github.io', 'medium.com'
}

def get_base_domain(url):
    """
    Extracts the base domain from the URL to check against the whitelist.
    E.g., 'https://www.google.com/search' -> 'google.com'
          'google.com' -> 'google.com'
    """
    if not url.startswith(('http://', 'https://')):
        url_parsed = urlparse('http://' + url)
    else:
        url_parsed = urlparse(url)
        
    netloc = url_parsed.netloc.lower()
    
    # Remove 'www.' prefix if present
    if netloc.startswith('www.'):
        netloc = netloc[4:]
        
    return netloc
# List of popular spoofed brands and their official domains
SPOOFED_BRANDS = {
    'paypal': ['paypal.com', 'paypal.me'],
    'appleid': ['apple.com', 'icloud.com'],
    'apple': ['apple.com', 'icloud.com'],
    'microsoft': ['microsoft.com', 'microsoftonline.com', 'live.com', 'office.com', 'outlook.com'],
    'amazon': ['amazon.com', 'amazon.ca', 'amazon.co.uk', 'amazon.co.jp', 'amazon.de', 'amazon.in'],
    'netflix': ['netflix.com'],
    'facebook': ['facebook.com', 'fb.com'],
    'google': ['google.com', 'gmail.com', 'youtube.com']
}

def detect_brand_spoofing(url):
    """
    Detects if a URL uses a popular brand name in the domain name but is not official.
    E.g., 'http://login-paypal-security.example/login' -> contains 'paypal' in domain,
          but is not on 'paypal.com' or 'paypal.me'.
    """
    base_domain = get_base_domain(url)
    
    for brand, official_domains in SPOOFED_BRANDS.items():
        if brand in base_domain:
            is_official = False
            for domain in official_domains:
                if base_domain == domain or base_domain.endswith('.' + domain):
                    is_official = True
                    break
            if not is_official:
                return True, brand
    return False, None

@app.route('/')
def home():
    """Renders the main frontend application dashboard."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    POST API endpoint for URL classification.
    Receives JSON: { "url": "..." } or form data.
    Returns JSON: classification result, category details, and confidence score.
    """
    # Try parsing json first, fallback to form data
    data = request.get_json() if request.is_json else request.form
    url = data.get('url', '').strip()
    
    # 1. Validate Input URL
    if not is_valid_url(url):
        return jsonify({
            'status': 'error',
            'message': 'Please enter a valid URL (no spaces, minimum 4 characters).'
        }), 400
        
    # 2. Check Domain Whitelist for Major Secure Brands
    domain = get_base_domain(url)
    if domain in WHITELIST_DOMAINS:
        return jsonify({
            'status': 'success',
            'url': url,
            'prediction': 'Safe',
            'category': 'Benign (Safe) [Verified Domain]',
            'confidence': 100.0
        })
        
    # 3. Check for Brand Spoofing (Heuristics)
    is_spoofed, spoofed_brand = detect_brand_spoofing(url)
    if is_spoofed:
        return jsonify({
            'status': 'success',
            'url': url,
            'prediction': 'Malicious',
            'category': f'Phishing (Brand Spoofing: {spoofed_brand})',
            'confidence': 99.9
        })
        
    # 4. Check if Model is Loaded
    if model is None or vectorizer is None:
        # Try loading on demand if not loaded at startup
        success = load_ml_components()
        if not success:
            return jsonify({
                'status': 'error',
                'message': 'Prediction engine is offline. Please train the model using train_model.py.'
            }), 503

    try:
        # 3. Transform the URL using the loaded TF-IDF vectorizer
        # Vectorizer expects an iterable/list of strings
        X_tfidf = vectorizer.transform([url])
        
        # 4. Predict the numerical class
        pred_class = int(model.predict(X_tfidf)[0])
        
        # 5. Extract prediction confidence score (probability)
        probabilities = model.predict_proba(X_tfidf)[0]
        confidence = float(probabilities[pred_class]) * 100
        
        # 6. Map numerical class to category names
        # Mapping aligned with train_model.py
        class_mapping = {
            0: 'Benign (Safe)',
            1: 'Defacement (Vandalized Domain)',
            2: 'Malware (Hosts Malicious Files)',
            3: 'Phishing (Identity Theft / Spoofing)'
        }
        category = class_mapping.get(pred_class, 'Unknown')
        
        # 7. Map binary classification result
        result = 'Safe' if pred_class == 0 else 'Malicious'
        
        return jsonify({
            'status': 'success',
            'url': url,
            'prediction': result,
            'category': category,
            'confidence': round(confidence, 2)
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Prediction failed during processing: {str(e)}'
        }), 500

if __name__ == '__main__':
    # Load ML models on startup
    load_ml_components()
    
    # Run the Flask local development server
    # host='0.0.0.0' allows external access on the local network (useful for presentations)
    app.run(host='0.0.0.0', port=5000, debug=True)

import re
from sklearn.feature_extraction.text import TfidfVectorizer

def make_tokens(url):
    """
    Custom tokenizer for URLs.
    Urls don't have spaces, so standard tokenizers fail.
    This splits URLs by common delimiters (dots, slashes, dashes, question marks, equals, etc.)
    and filters out common protocols, empty tokens, and generic TLDs.
    """
    # Split by common URL separators: slash, dot, dash, question mark, equals, ampersand, underscore, colon
    tokens_raw = re.split(r'[./\-_?=&:]', url)
    
    # Filter out empty tokens, standard protocol prefixes
    ignore_tokens = {'', 'http', 'https', 'www'}
    tokens = [t for t in tokens_raw if t not in ignore_tokens]
    
    return tokens

def fit_tfidf(train_urls, test_urls, max_features=50000):
    """
    Initializes, fits, and applies a TF-IDF vectorizer on URL datasets.
    
    Parameters:
    - train_urls: list or Series of training URL strings
    - test_urls: list or Series of testing URL strings
    - max_features: maximum number of features (tokens) to keep
    
    Returns:
    - vectorizer: The fitted TfidfVectorizer instance
    - X_train_tfidf: Sparse matrix of training features
    - X_test_tfidf: Sparse matrix of testing features
    """
    print(f"[INFO] Initializing TF-IDF Vectorizer with max_features={max_features}...")
    
    # Create the vectorizer with our custom tokenizer
    vectorizer = TfidfVectorizer(tokenizer=make_tokens, max_features=max_features, token_pattern=None)
    
    print("[INFO] Fitting TF-IDF on training URLs (this might take a minute)...")
    # Fit and transform the training URLs
    X_train_tfidf = vectorizer.fit_transform(train_urls)
    
    print("[INFO] Transforming test URLs...")
    # Transform (do not fit!) the test URLs
    X_test_tfidf = vectorizer.transform(test_urls)
    
    return vectorizer, X_train_tfidf, X_test_tfidf

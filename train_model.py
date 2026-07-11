import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split

# Define paths
DATA_DIR = "data"
MODELS_DIR = "models"
RAW_DATA_PATH = os.path.join(DATA_DIR, "malicious_phish.csv")
CLEANED_DATA_PATH = os.path.join(DATA_DIR, "cleaned_malicious_phish.csv")
PLOT_PATH = "class_distribution.png"
VECTORIZER_PATH = os.path.join(MODELS_DIR, "vectorizer.pkl")
MODEL_PATH = os.path.join(MODELS_DIR, "model.pkl")

def create_folders():
    """Creates the data and models folders if they don't already exist."""
    if not os.path.exists(DATA_DIR):
        print(f"[INFO] Creating directory: '{DATA_DIR}'...")
        os.makedirs(DATA_DIR)
    if not os.path.exists(MODELS_DIR):
        print(f"[INFO] Creating directory: '{MODELS_DIR}'...")
        os.makedirs(MODELS_DIR)

def load_dataset(file_path):
    """Loads the raw Kaggle dataset from the specified path."""
    print(f"[INFO] Loading dataset from '{file_path}'...")
    
    # Check if the dataset file exists
    if not os.path.exists(file_path):
        print(f"\n[ERROR] Dataset file not found at: '{file_path}'")
        print("Please download the 'Malicious URLs Dataset' from Kaggle:")
        print("URL: https://www.kaggle.com/datasets/sid321ax2/malicious-urls-dataset")
        print(f"Rename the file to 'malicious_phish.csv' and place it inside the '{DATA_DIR}/' folder.\n")
        return None
        
    # Read CSV
    df = pd.read_csv(file_path)
    return df

def preprocess_data(df):
    """Handles missing values, removes duplicates, and encodes the categorical labels."""
    print("\n" + "="*50)
    print(" STEP 1: INITIAL DATA QUALITY CHECKS ")
    print("="*50)
    
    # Display shape
    print(f"Original dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # 1. Handle missing values
    missing_values = df.isnull().sum()
    print("\nMissing values per column:")
    print(missing_values)
    
    total_missing = missing_values.sum()
    if total_missing > 0:
        print(f"[INFO] Dropping {total_missing} rows with missing values...")
        df = df.dropna().reset_index(drop=True)
    else:
        print("[INFO] No missing values found in the dataset.")

    # 2. Remove duplicate URLs
    num_duplicates = df.duplicated(subset=['url']).sum()
    print(f"\nNumber of duplicate URLs found: {num_duplicates}")
    if num_duplicates > 0:
        print("[INFO] Removing duplicate URLs (keeping the first occurrence)...")
        df = df.drop_duplicates(subset=['url'], keep='first').reset_index(drop=True)
        print(f"Dataset shape after removing duplicates: {df.shape[0]} rows")
    else:
        print("[INFO] No duplicate URLs found.")

    # 3. Label Encoding
    # The dataset has 4 classes: benign, defacement, phishing, malware.
    # We will map them explicitly to numeric classes for training.
    print("\n" + "="*50)
    print(" STEP 2: LABEL ENCODING ")
    print("="*50)
    
    print("Original unique labels and counts:")
    class_counts = df['type'].value_counts()
    print(class_counts)
    
    # Explicit mapping for readability & consistency
    label_mapping = {
        'benign': 0,
        'defacement': 1,
        'malware': 2,
        'phishing': 3
    }
    
    print("\nMapping labels to numeric values:")
    for label, code in label_mapping.items():
        print(f"  - '{label}' -> {code}")
        
    df['label'] = df['type'].map(label_mapping)
    
    # Verify mapping
    if df['label'].isnull().any():
        print("[WARNING] Found labels that didn't match the mapping. Dropping unmatched rows...")
        df = df.dropna(subset=['label']).reset_index(drop=True)
        df['label'] = df['label'].astype(int)

    return df

def display_dataset_info(df):
    """Prints general information and class distribution metrics about the dataset."""
    print("\n" + "="*50)
    print(" STEP 3: DATASET METRICS & STATISTICS ")
    print("="*50)
    
    # Dataset preview
    print("\nFirst 5 rows of preprocessed dataset:")
    print(df.head())
    
    # Value counts & percentages
    counts = df['type'].value_counts()
    percentages = df['type'].value_counts(normalize=True) * 100
    
    summary_df = pd.DataFrame({
        'Count': counts,
        'Percentage (%)': percentages.round(2)
    })
    print("\nClass Distribution Summary:")
    print(summary_df)

def plot_class_distribution(df, save_path):
    """Generates a stylish bar plot of the class distribution and saves it to disk."""
    print("\n" + "="*50)
    print(" STEP 4: PLOTTING CLASS DISTRIBUTION ")
    print("="*50)
    
    plt.figure(figsize=(10, 6))
    
    # Configure styling
    sns.set_theme(style="whitegrid")
    
    # Define a custom color palette
    colors = ['#2ec4b6', '#ff9f1c', '#e71d36', '#011627']
    
    # Create countplot
    ax = sns.countplot(
        x='type', 
        data=df, 
        order=df['type'].value_counts().index, 
        palette=colors,
        hue='type',
        legend=False
    )
    
    # Customizing the visual details
    plt.title("Class Distribution of URLs in Cleaned Dataset", fontsize=16, fontweight='bold', pad=15)
    plt.xlabel("URL Classification", fontsize=12, labelpad=10)
    plt.ylabel("Number of URLs", fontsize=12, labelpad=10)
    
    # Annotate counts on top of bars
    for p in ax.patches:
        height = p.get_height()
        ax.annotate(f'{int(height):,}',
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='center',
                    xytext=(0, 8),
                    textcoords='offset points',
                    fontsize=10,
                    fontweight='bold')
    
    plt.tight_layout()
    
    # Save the figure
    plt.savefig(save_path, dpi=300)
    print(f"[INFO] Saved class distribution plot to '{save_path}'")
    plt.close()

def save_cleaned_data(df, save_path):
    """Saves the cleaned DataFrame to a CSV file."""
    print("\n" + "="*50)
    print(" STEP 5: SAVING CLEANED DATASET ")
    print("="*50)
    
    df.to_csv(save_path, index=False)
    print(f"[INFO] Cleaned dataset successfully saved to: '{save_path}'")
    print(f"[INFO] Preprocessing completed. Cleaned dataset has {df.shape[0]} samples.")

def main():
    # Make sure target directories exist
    create_folders()
    
    # Load dataset
    df = load_dataset(RAW_DATA_PATH)
    
    if df is not None:
        # Preprocess
        df_cleaned = preprocess_data(df)
        
        # Display Stats
        display_dataset_info(df_cleaned)
        
        # Plot Distribution
        plot_class_distribution(df_cleaned, PLOT_PATH)
        
        # Save output
        save_cleaned_data(df_cleaned, CLEANED_DATA_PATH)
        
        # Step 6: Train-Test Split
        print("\n" + "="*50)
        print(" STEP 6: TRAIN-TEST SPLIT ")
        print("="*50)
        
        X = df_cleaned['url']
        y = df_cleaned['label']
        
        # Split into 80% train and 20% test sets.
        # stratify=y preserves the same class ratio in train and test sets.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Training set size: {X_train.shape[0]} samples")
        print(f"Testing set size: {X_test.shape[0]} samples")
        
        # Step 7: Feature Engineering using TF-IDF
        print("\n" + "="*50)
        print(" STEP 7: FEATURE ENGINEERING (TF-IDF) ")
        print("="*50)
        
        # Import the feature extraction logic
        from src.feature_extraction import fit_tfidf
        
        # Perform vectorization
        vectorizer, X_train_tfidf, X_test_tfidf = fit_tfidf(X_train, X_test)
        
        print("\nFeature Matrix Details:")
        print(f"  - X_train_tfidf shape: {X_train_tfidf.shape[0]} rows (samples) x {X_train_tfidf.shape[1]} columns (features)")
        print(f"  - X_test_tfidf shape:  {X_test_tfidf.shape[0]} rows (samples) x {X_test_tfidf.shape[1]} columns (features)")
        
        # Save the fitted vectorizer for web server usage
        print(f"\nSaving fitted TF-IDF vectorizer to '{VECTORIZER_PATH}'...")
        joblib.dump(vectorizer, VECTORIZER_PATH)
        print("[INFO] Vectorizer saved successfully.")
        
        # Step 8: Train & Evaluate Models
        best_name, best_model, results_dict = train_and_evaluate_models(X_train_tfidf, X_test_tfidf, y_train, y_test)
        
        # Save the best model
        print(f"\nSaving the best model ({best_name}) to '{MODEL_PATH}'...")
        joblib.dump(best_model, MODEL_PATH)
        print(f"[INFO] Best model successfully saved to '{MODEL_PATH}'.")
        
        # Step 9: Generate Comprehensive Evaluation Reports & Graphics
        generate_evaluation_reports(best_name, best_model, X_test_tfidf, y_test, results_dict, vectorizer)
        
        print("\n[SUCCESS] Entire Machine Learning Pipeline & Evaluation executed successfully!")

def train_and_evaluate_models(X_train_tfidf, X_test_tfidf, y_train, y_test):
    """
    Trains multiple ML models, evaluates them, prints a comparative report,
    and returns the best performing model.
    """
    print("\n" + "="*50)
    print(" STEP 8: MODEL TRAINING & EVALUATION ")
    print("="*50)
    
    # Import scikit-learn algorithms and metrics
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    # Initialize dictionary of models
    # n_jobs=-1 utilizes all CPU cores for parallel training (for Logistic Regression & Random Forest)
    # n_estimators=20 and max_depth=20 for Random Forest ensures fast, stable training for students
    models = {
        'Logistic Regression': LogisticRegression(max_iter=200, random_state=42, n_jobs=-1),
        'Decision Tree': DecisionTreeClassifier(max_depth=20, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=20, max_depth=20, random_state=42, n_jobs=-1),
        'Naive Bayes': MultinomialNB()
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n--> Training {name} on {X_train_tfidf.shape[0]:,} samples...")
        model.fit(X_train_tfidf, y_train)
        
        print(f"--> Evaluating {name}...")
        y_pred = model.predict(X_test_tfidf)
        
        # Calculate performance metrics using weighted averages to account for class support sizes
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        results[name] = {
            'ModelInstance': model,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        }
        print(f"Results for {name}: Accuracy = {acc:.4f} | F1-Score = {f1:.4f}")
        
    # Generate model performance comparison table
    comparison_data = []
    for name, metrics in results.items():
        comparison_data.append({
            'Model': name,
            'Accuracy': f"{metrics['Accuracy']:.4f}",
            'Precision': f"{metrics['Precision']:.4f}",
            'Recall': f"{metrics['Recall']:.4f}",
            'F1-Score': f"{metrics['F1-Score']:.4f}"
        })
        
    df_comparison = pd.DataFrame(comparison_data)
    print("\n" + "="*50)
    print(" MODEL PERFORMANCE COMPARISON TABLE ")
    print("="*50)
    print(df_comparison.to_string(index=False))
    
    # Automatically select the best model based on Weighted F1-Score
    best_model_name = max(results, key=lambda k: results[k]['F1-Score'])
    best_model_info = results[best_model_name]
    
    print("\n" + "="*50)
    print(f" BEST MODEL SELECTED: {best_model_name.upper()} ")
    print("="*50)
    print(f"Selected based on highest Weighted F1-Score: {best_model_info['F1-Score']:.4f}")
    
    return best_model_name, best_model_info['ModelInstance'], results

def generate_evaluation_reports(best_name, best_model, X_test_tfidf, y_test, results, vectorizer):
    """
    Generates confusion matrix heatmap, classification report, accuracy/F1 comparisons,
    and feature importance plot (if Random Forest is trained).
    """
    print("\n" + "="*50)
    print(" STEP 9: GENERATING EVALUATION METRICS & PLOTS ")
    print("="*50)
    
    from sklearn.metrics import confusion_matrix, classification_report
    
    classes = ['benign', 'defacement', 'malware', 'phishing']
    y_pred = best_model.predict(X_test_tfidf)
    
    # 1. Print Detailed Classification Report
    print("\n" + "="*60)
    print(f" CLASSIFICATION REPORT FOR BEST MODEL ({best_name.upper()}) ")
    print("="*60)
    print(classification_report(y_test, y_pred, target_names=classes, digits=4))
    
    # 2. Confusion Matrix Plot
    print("[INFO] Plotting Confusion Matrix...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix: Best Model ({best_name})", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.close()
    print("[INFO] Confusion Matrix plot saved as 'confusion_matrix.png'")
    
    # 3. Accuracy Graph & F1-Score Comparison Plot
    print("[INFO] Plotting Accuracy & F1-Score Comparison Graph...")
    model_names = list(results.keys())
    accuracies = [results[m]['Accuracy'] for m in model_names]
    f1_scores = [results[m]['F1-Score'] for m in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', color='#2ec4b6')
    rects2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score (Weighted)', color='#ff9f1c')
    
    ax.set_ylabel('Scores', fontsize=12)
    ax.set_title('Classifier Performance Comparison', fontsize=15, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.legend()
    ax.set_ylim(0, 1.15)
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
            
    autolabel(rects1)
    autolabel(rects2)
    
    plt.tight_layout()
    plt.savefig("accuracy_graph.png", dpi=300)
    plt.close()
    print("[INFO] Accuracy comparison graph saved as 'accuracy_graph.png'")
    
    # 4. Feature Importance (from the trained Random Forest model)
    rf_info = results.get('Random Forest', None)
    if rf_info is not None:
        print("[INFO] Extracting and Plotting Random Forest Feature Importances...")
        rf_model = rf_info['ModelInstance']
        importances = rf_model.feature_importances_
        feature_names = vectorizer.get_feature_names_out()
        
        # Get indices of the top 20 features
        indices = np.argsort(importances)[::-1][:20]
        top_importances = importances[indices]
        top_features = [feature_names[i] for i in indices]
        
        # Plot
        plt.figure(figsize=(12, 6))
        sns.barplot(x=top_importances, y=top_features, palette="viridis", hue=top_features, legend=False)
        plt.title("Top 20 Most Predictive URL Tokens (Random Forest Importance)", fontsize=15, fontweight='bold', pad=15)
        plt.xlabel("Relative Feature Importance Score", fontsize=12)
        plt.ylabel("URL Token / Substring", fontsize=12)
        plt.tight_layout()
        plt.savefig("feature_importance.png", dpi=300)
        plt.close()
        print("[INFO] Feature Importance plot saved as 'feature_importance.png'")
    else:
        print("[WARNING] Random Forest model not found in training results; skipping feature importance plot.")

if __name__ == "__main__":
    main()

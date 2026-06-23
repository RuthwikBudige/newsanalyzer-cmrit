"""
Model Training Module for News Sentiment Analyzer
Loads dataset, preprocesses text, trains TF-IDF + Multinomial Naive Bayes,
evaluates performance, and saves the trained model.
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
import joblib
from preprocess import preprocess_text


# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, 'dataset.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'sentiment_model.pkl')
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
METRICS_PATH = os.path.join(MODEL_DIR, 'metrics.json')


def load_and_prepare_data():
    """Load the dataset and combine title + description into a single text field."""
    print("=" * 60)
    print("  NEWS SENTIMENT ANALYZER - MODEL TRAINING")
    print("=" * 60)
    
    print("\n[1/6] Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    print(f"  ✓ Loaded {len(df)} records")
    print(f"  ✓ Columns: {list(df.columns)}")
    print(f"\n  Sentiment Distribution:")
    for sentiment, count in df['sentiment'].value_counts().items():
        print(f"    • {sentiment}: {count} samples")
    
    # Combine title and description
    df['text'] = df['title'].fillna('') + ' ' + df['description'].fillna('')
    
    return df


def preprocess_data(df):
    """Apply NLP preprocessing to all text data."""
    print("\n[2/6] Preprocessing text data...")
    df['processed_text'] = df['text'].apply(preprocess_text)
    print(f"  ✓ Preprocessed {len(df)} text entries")
    
    # Show a sample
    print(f"\n  Sample preprocessing:")
    print(f"    Original:  {df['text'].iloc[0][:80]}...")
    print(f"    Processed: {df['processed_text'].iloc[0][:80]}...")
    
    return df


def vectorize_text(X_train, X_test):
    """Convert text to TF-IDF numerical features."""
    print("\n[3/6] Applying TF-IDF Vectorization...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    print(f"  ✓ Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"  ✓ Train matrix shape: {X_train_tfidf.shape}")
    print(f"  ✓ Test matrix shape: {X_test_tfidf.shape}")
    
    return vectorizer, X_train_tfidf, X_test_tfidf


def train_and_evaluate(X_train_tfidf, X_test_tfidf, y_train, y_test):
    """Train the Naive Bayes model and evaluate performance."""
    print("\n[4/6] Training Multinomial Naive Bayes model...")
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train_tfidf, y_train)
    print("  ✓ Model training complete")
    
    # Predictions
    print("\n[5/6] Evaluating model performance...")
    y_pred = model.predict(X_test_tfidf)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Print results
    print(f"\n  {'─' * 40}")
    print(f"  MODEL PERFORMANCE METRICS")
    print(f"  {'─' * 40}")
    print(f"  Accuracy:   {accuracy:.4f}  ({accuracy * 100:.1f}%)")
    print(f"  Precision:  {precision:.4f}  ({precision * 100:.1f}%)")
    print(f"  Recall:     {recall:.4f}  ({recall * 100:.1f}%)")
    print(f"  F1 Score:   {f1:.4f}  ({f1 * 100:.1f}%)")
    print(f"  {'─' * 40}")
    
    print(f"\n  CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    print(f"  CONFUSION MATRIX:")
    cm = confusion_matrix(y_test, y_pred)
    labels = sorted(y_test.unique())
    print(f"  {'':>12} ", end="")
    for label in labels:
        print(f"{label:>12}", end="")
    print()
    for i, label in enumerate(labels):
        print(f"  {label:>12} ", end="")
        for j in range(len(labels)):
            print(f"{cm[i][j]:>12}", end="")
        print()
    
    metrics = {
        'accuracy': round(accuracy, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1_score': round(f1, 4),
        'total_samples': len(y_test) + len(y_train),
        'test_samples': len(y_test),
        'train_samples': len(y_train)
    }
    
    return model, metrics


def save_artifacts(model, vectorizer, metrics):
    """Save model, vectorizer, and metrics to disk."""
    print("\n[6/6] Saving model artifacts...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    joblib.dump(model, MODEL_PATH)
    print(f"  ✓ Model saved to: {MODEL_PATH}")
    
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"  ✓ Vectorizer saved to: {VECTORIZER_PATH}")
    
    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✓ Metrics saved to: {METRICS_PATH}")
    
    print(f"\n{'=' * 60}")
    print(f"  TRAINING COMPLETE! Model is ready for predictions.")
    print(f"{'=' * 60}\n")


def main():
    """Main training pipeline."""
    # Step 1: Load data
    df = load_and_prepare_data()
    
    # Step 2: Preprocess
    df = preprocess_data(df)
    
    # Step 3: Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'], df['sentiment'],
        test_size=0.2, random_state=42, stratify=df['sentiment']
    )
    
    # Step 4: Vectorize
    vectorizer, X_train_tfidf, X_test_tfidf = vectorize_text(X_train, X_test)
    
    # Step 5: Train & Evaluate
    model, metrics = train_and_evaluate(X_train_tfidf, X_test_tfidf, y_train, y_test)
    
    # Step 6: Save
    save_artifacts(model, vectorizer, metrics)
    
    return model, vectorizer, metrics


if __name__ == "__main__":
    main()

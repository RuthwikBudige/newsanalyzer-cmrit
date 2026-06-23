"""
Prediction Module for News Sentiment Analyzer
Loads the trained model and provides sentiment prediction for user input text.
"""

import os
import joblib
from preprocess import preprocess_text


# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'sentiment_model.pkl')
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')


def load_model():
    """Load the trained model and TF-IDF vectorizer from disk."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            "Model files not found. Please run 'python train_model.py' first."
        )
    
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict_sentiment(text, model=None, vectorizer=None):
    """
    Predict the sentiment of given news text.
    
    Args:
        text (str): News headline or article text
        model: Pre-loaded model (optional, loads from disk if None)
        vectorizer: Pre-loaded vectorizer (optional, loads from disk if None)
    
    Returns:
        dict: {
            'sentiment': str,        # 'Positive', 'Negative', or 'Neutral'
            'confidence': float,     # confidence score (0-1)
            'probabilities': dict    # probability for each class
        }
    """
    if model is None or vectorizer is None:
        model, vectorizer = load_model()
    
    # Preprocess the input text
    processed = preprocess_text(text)
    
    # Vectorize
    text_tfidf = vectorizer.transform([processed])
    
    # Predict
    prediction = model.predict(text_tfidf)[0]
    probabilities = model.predict_proba(text_tfidf)[0]
    classes = model.classes_
    
    # Build probability dictionary
    prob_dict = {cls: round(float(prob), 4) for cls, prob in zip(classes, probabilities)}
    confidence = max(probabilities)
    
    return {
        'sentiment': prediction,
        'confidence': round(float(confidence), 4),
        'probabilities': prob_dict
    }


def interactive_predict():
    """Run an interactive prediction loop in the terminal."""
    print("=" * 60)
    print("  NEWS SENTIMENT ANALYZER - Interactive Prediction")
    print("=" * 60)
    print("  Enter a news headline or article to analyze sentiment.")
    print("  Type 'quit' or 'exit' to stop.\n")
    
    model, vectorizer = load_model()
    print("  ✓ Model loaded successfully!\n")
    
    while True:
        text = input("📰 Enter news text: ").strip()
        
        if text.lower() in ('quit', 'exit', 'q'):
            print("\n  Goodbye! 👋")
            break
        
        if not text:
            print("  ⚠ Please enter some text.\n")
            continue
        
        result = predict_sentiment(text, model, vectorizer)
        
        # Emoji mapping
        emoji_map = {
            'Positive': '🟢',
            'Negative': '🔴',
            'Neutral': '🟡'
        }
        
        emoji = emoji_map.get(result['sentiment'], '⚪')
        
        print(f"\n  {'─' * 50}")
        print(f"  {emoji} Sentiment: {result['sentiment']}")
        print(f"  📊 Confidence: {result['confidence'] * 100:.1f}%")
        print(f"  📈 Probabilities:")
        for cls, prob in sorted(result['probabilities'].items()):
            bar = '█' * int(prob * 30) + '░' * (30 - int(prob * 30))
            print(f"     {cls:>10}: {bar} {prob * 100:.1f}%")
        print(f"  {'─' * 50}\n")


if __name__ == "__main__":
    interactive_predict()

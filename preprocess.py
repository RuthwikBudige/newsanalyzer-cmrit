"""
Text Preprocessing Module for News Sentiment Analyzer
Implements the full NLP pipeline: lowercase -> remove punctuation -> 
remove numbers -> tokenize -> remove stopwords -> lemmatize -> reconstruct
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


def download_nltk_data():
    """Download required NLTK data packages if not already present."""
    resources = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']
    for resource in resources:
        try:
            nltk.data.find(f'tokenizers/{resource}' if 'punkt' in resource 
                          else f'corpora/{resource}')
        except LookupError:
            nltk.download(resource, quiet=True)


# Download NLTK data on import
download_nltk_data()

# Initialize lemmatizer and stopwords
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def preprocess_text(text):
    """
    Apply full NLP preprocessing pipeline to input text.
    
    Pipeline Steps:
        1. Convert to lowercase
        2. Remove punctuation
        3. Remove numbers
        4. Tokenize
        5. Remove stopwords
        6. Lemmatize
        7. Reconstruct processed text
    
    Args:
        text (str): Raw input text
        
    Returns:
        str: Preprocessed text
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    
    # Step 1: Convert to lowercase
    text = text.lower()
    
    # Step 2: Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Step 3: Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Step 4: Tokenization
    tokens = word_tokenize(text)
    
    # Step 5: Remove stopwords
    tokens = [token for token in tokens if token not in stop_words]
    
    # Step 6: Lemmatization
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    
    # Step 7: Reconstruct processed text
    processed_text = ' '.join(tokens)
    
    return processed_text


if __name__ == "__main__":
    # Quick test
    sample = "The stock markets surged 15% after the economic recovery announcement!"
    print(f"Original:    {sample}")
    print(f"Processed:   {preprocess_text(sample)}")

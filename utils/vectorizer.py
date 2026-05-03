# Importing necessary libraries
import numpy as np                     # For numerical operations
import os                              # For file path management
import pickle                          # For loading saved models
import re                              # For regular expressions and text cleaning
from gensim.models import FastText     # FastText model for word embeddings

#-------------------------------------------------Loading Pre-trained Models--------------------------------------------------

# Defining the path to the model directory
MODEL_DIR = os.path.join(os.path.dirname(__file__), '../model')

# Loading the FastText model which is already trained and saved earlier.
ft_mdl = FastText.load(os.path.join(MODEL_DIR, 'fasttext_model.bin'))

# Loading the trained Logistic Regression model for classification purpose 
with open(os.path.join(MODEL_DIR, 'logistic_regression_model.pkl'), 'rb') as f:
    logesticreg_model = pickle.load(f)

# Loading the saved TF-IDF vectorizer which is used during training
with open(os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'), 'rb') as f:
    Tfidf_vectorizer = pickle.load(f)

#------------------------------ defining utility Functions ----------------------------------------

def clean_Text(text):
   
    #this function helps in Removing special characters, punctuation, and underscores from input text, also converts the text to lowercase and trims extra spaces.
    
    text = re.sub(r'[\W_]+', ' ', text)  # Replace non-word characters and underscores with space
    return text.lower().strip()          #converts text to lowercase and strips whitespace.

def predict_Review_label(text):
    # Predicts if a review is 'recommended' or not based on the input text and returns '1' for recommended and '0' for not recommended.
    
    if not text or len(text.strip()) < 3:
        return '0'  # Short/empty reviews are assumed not recommended

    # Get vector representation of the input
    vector = vectorize_Text(text, ft_mdl, Tfidf_vectorizer).reshape(1, -1)

    # Predicting the label using logistic regression model
    label = logesticreg_model.predict(vector)[0]

    return str(label)  # Converting the label to string to match app format

def vectorize_Text(text, model, vectorizer):
    
    #this function converts the raw input text into a single weighted vector using TF-IDF values for word importance and Fast text word embeddings for semantic meaning.

    text = clean_Text(text) # clean and tokenize the text.
    words = text.split()

    # Getting TF-IDF vector (as an array) for the full cleaned text
    tfidf_weights = vectorizer.transform([text]).toarray()[0]

    # to get the list of words used by the vectorizer
    feature_Names = vectorizer.get_feature_names_out()

    # creating it to store each weighted word vector
    weighted_Vectors = []

    # Iterate through each word in the input text
    for wrd in words:
        if wrd in feature_Names:  # this consider the words present in TF-IDF vocabulary only.
            try:
                idx = list(feature_Names).index(wrd)  # finding the index of the word
                weight = tfidf_weights[idx]            # Get its corresponding TF-IDF weight
                # Multiply FastText vector with TF-IDF weight
                weighted_Vectors.append(model.wv[wrd] * weight)
            except KeyError:
                # this is used to skip words that are not present in FastText vocabulary
                continue

    # If any weighted vectors exist, we average them into a single vector
    if weighted_Vectors:
        return np.mean(weighted_Vectors, axis=0)
    else:
        # it return a zero vector of appropriate size if no valid words found.
        return np.zeros(model.vector_size)



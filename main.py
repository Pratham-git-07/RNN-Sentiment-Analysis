import re
import streamlit as st
import tensorflow as tf
from tensorflow.keras.datasets import imdb

# 1. Loading the model
model = tf.keras.models.load_model('imdb_gru_model.keras')
word_index = imdb.get_word_index()

max_features = 10000
max_len = 500 

# 2. Preprocessing and prediction function
def predict_sentiment(review):
    cleaned_text = re.sub(r'[^a-zA-Z0-9\s]', '', review.lower())
    words = cleaned_text.split()

    encoded_review = [1]
    for w in words:
        idx = word_index.get(w, 2)
        if idx + 3 < max_features:
            encoded_review.append(idx + 3)
        else:
            encoded_review.append(2)

    padded_review = tf.keras.utils.pad_sequences(
        [encoded_review], maxlen=max_len, padding='pre'
    )

    logit = model.predict(padded_review, verbose=0)[0][0]
    prob = float(tf.sigmoid(logit).numpy())
    return prob

# 3. Streamlit UI
st.title('IMDB Movie Review Sentiment Analyzer')
st.write('Enter a movie review below to check if it is Positive or Negative review.')

user_review = st.text_area('Movie Review:', placeholder='Type your review here...')

if st.button('Predict Sentiment'):
    if user_review.strip() == '':
        st.warning('Please enter a movie review first.')
    else:
        score = predict_sentiment(user_review)
        if score > 0.5:
            st.success(f'Positive Review (Confidence: {score * 100:.2f}%)')
        else:
            st.error(f'Negative Review (Confidence: {(1 - score) * 100:.2f}%)')

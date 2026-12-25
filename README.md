# IMDB Movie Review Sentiment Analysis

A deep learning-based sentiment analysis application that classifies movie reviews as **Positive** or **Negative** using a Gated Recurrent Unit (GRU) based Recurrent Neural Network (RNN).

Built using TensorFlow/Keras and deployed through Streamlit, this project demonstrates the application of recurrent neural networks to Natural Language Processing (NLP).

## Overview

Sentiment analysis is an NLP task that identifies the emotional polarity of textual data.

This project implements a GRU-based RNN trained on the IMDB movie reviews dataset provided by TensorFlow. The trained model processes textual movie reviews and predicts whether their sentiment is positive or negative.

The application provides an interactive interface where users can submit their own movie reviews and receive sentiment predictions.

## Live Demo

<https://rnn-sentiment-analysis-cw5xuwflgmuwwomn3emgqs.streamlit.app/>

Try the deployed application by entering a movie review and receiving an instant sentiment prediction.

## Features

- GRU-based deep learning architecture.
- Binary sentiment classification (Positive / Negative).
- Text preprocessing, tokenization and sequence padding.
- Real-time sentiment predictions.
- Interactive Streamlit web interface.
- Saved model deployment using TensorFlow/Keras.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Deep learning and model development |
| NumPy | Numerical computations |
| Streamlit | Web application and deployment |
| IMDB Dataset | Sentiment analysis dataset |

## Model Architecture

The model follows a sequential architecture consisting of the following layers:

1. **Input Layer:** Accepts preprocessed and padded review sequences.
2. **Embedding Layer:** Converts integer-encoded words into dense vector representations.
3. **GRU Layer:** Captures sequential dependencies and contextual information within movie reviews.
4. **Dropout Layer:** Helps reduce overfitting during training.
5. **Dense Layer:** Performs the final binary sentiment classification.

### Training Configuration

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Gradient Clipping | clipnorm |
| Loss Function | Binary Crossentropy |
| Batch Size | 128 |
| Epochs | 5 |
| Task | Binary Classification |

### Training Results

The following results were obtained during the final training epoch:

| Metric | Training | Validation |
|---|---:|---:|
| Accuracy | 92.81% | 82.30% |
| Loss | 0.1863 | 0.4192 |

The difference between training and validation performance indicates some overfitting, suggesting opportunities for further model optimization.

*Note: These are final-epoch training and validation metrics, not independently measured test-set performance.*

## Project Structure

```text
IMDB-RNN-Sentiment-Analysis/
│
├── main.py
├── imdb_gru_model.keras
├── IMDB_RNN_model.ipynb
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Installation & Setup

### 1. Clone the repository

```bash
git clone <https://github.com/Pratham-git-07/RNN-Sentiment-Analysis>
cd IMDB-RNN-Sentiment-Analysis
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run main.py
```

The application will launch in your browser.

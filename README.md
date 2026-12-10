# email-spam-detector
A machine learning project built with TensorFlow and Keras that classifies emails as spam or ham (legitimate) using an LSTM neural network.

# Detecting Spam Emails Using TensorFlow in Python

A deep learning project that classifies emails as **Spam** or **Ham** (Not Spam) using an LSTM neural network built with TensorFlow and Keras.

## Project Workflow

1. **Import Libraries:** Load `pandas`, `numpy`, `tensorflow`, `matplotlib`, `seaborn`, `wordcloud`, and `nltk` for data processing, modeling, and visualization.
2. **Load & Inspect Dataset:** Load labeled email data (`Spam` vs. `Ham`) and examine its structure and class distribution.
3. **Balance the Dataset:** Downsample the majority class (`Ham`) to match the minority class (`Spam`) and prevent model bias.
4. **Clean the Text:** Preprocess emails using NLTK by removing punctuation and stopwords, followed by stemming/lemmatization.
5. **Visualize Word Frequencies:** Generate word clouds to inspect the most common terms in Spam and Ham messages.
6. **Tokenization & Padding:** Convert cleaned text into integer sequences using Keras `Tokenizer` and pad them to a uniform length (`max_len`).
7. **Define the Model:** Build a `Sequential` model featuring `Embedding`, `LSTM`, and `Dense` layers with a `sigmoid` output for binary classification.
8. **Train the Model:** Train using `EarlyStopping` and `ReduceLROnPlateau` callbacks to prevent overfitting and fine-tune the learning rate.

## Tech Stack
* **Language:** Python
* **Deep Learning:** TensorFlow / Keras
* **NLP & Data Processing:** NLTK, Pandas, NumPy, Scikit-learn
* **Visualization:** Matplotlib, Seaborn, WordCloud
* **Environment:** Jupyter Notebook

## How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install required packages:**
   ```bash
   pip install pandas numpy tensorflow matplotlib seaborn wordcloud nltk scikit-learn jupyter
   ```

3. **Run the notebook:**
   Open `email_spam_detector.ipynb` in Jupyter Notebook or JupyterLab and run all cells sequentially.

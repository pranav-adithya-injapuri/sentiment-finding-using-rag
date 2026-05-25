# Sentiment Analysis Using Gemini Text Embeddings & XGBoost

A robust, end-to-end pipeline that generates high-dimensional text embeddings using the **Google Gemini API** (`models/gemini-embedding-001`) and trains a multi-class **XGBoost Classifier** to perform sentiment classification (Positive, Negative, and Neutral) on social media tweets.

---

## 🚀 Key Features

- **Secure API Key Handling**: Built-in fallback system supporting environment variables, Google Colab secrets, and interactive secure password prompts via `getpass`.
- **Text Embedding Pipeline**: Interfaces with the Google Generative AI SDK to convert raw text into 768-dimensional dense vectors.
- **Exploratory Data Analysis (EDA)**: Includes dataset class distribution visualizations, tweet character length distributions, and sentiment-specific word clouds.
- **Advanced Machine Learning**: Uses XGBoost optimized for multi-class classification (`multi:softprob`).
- **Comprehensive Evaluation**: Outputs precision, recall, F1-scores, and renders confusion matrices using `ConfusionMatrixDisplay`.
- **Real-World Inference**: Contains a pre-built test routine to predict sentiments on custom, unseen text prompts.

---

## 📁 Repository Structure

```tree
sentiment_finding_using_text_embeddings/
├── Text_Embeddings_Project_Code.ipynb  # Main Jupyter notebook containing the pipeline
├── requirements.txt                    # Python library dependencies
└── .gitignore                          # Standard git ignore configuration
```

---

## 🛠️ Getting Started

### 1. Prerequisites
- **Python 3.10+** installed.
- A **Gemini API Key** from [Google AI Studio](https://aistudio.google.com/).

### 2. Set Up the Environment
Clone the repository, navigate into the directory, and set up a virtual environment:

```bash
# Create a virtual environment
python -m venv .venv

# Activate it (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate it (macOS/Linux)
source .venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries using the provided `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 4. Provide Your Gemini API Key
To run the notebook securely, set your Gemini API key as an environment variable before launching your notebook server:

**On Windows (PowerShell):**
```powershell
$env:GEMINI_API_KEY="your_api_key_here"
```

**On macOS/Linux:**
```bash
export GEMINI_API_KEY="your_api_key_here"
```

*Note: If the environment variable is not found, the notebook will automatically prompt you to enter the key securely using `getpass` or fetch it from Google Colab's Secrets Manager.*

### 5. Add Dataset
Place your training dataset (`Text_Embeddings_Project_TRAINING_DATA.csv`) in the root of the project directory. The file will be ignored by Git (per `.gitignore`) to prevent uploading large data files to version control.

---

## 📈 Model Performance & Summary

The XGBoost model demonstrates high predictive accuracy across three sentiment classes:
- **Negative (0)**: Successfully captures indicators such as "bullying," "terrible," or "app crashes."
- **Positive (1)**: Successfully maps positive vocabulary like "thrilled" or "fantastic."
- **Neutral (2)**: Handles factual or objective statements correctly.

Refer to the final section of `Text_Embeddings_Project_Code.ipynb` to view the full classification reports and confusion matrices generated during training.

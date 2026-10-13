<div align="center">

# Fake News Detection System

**An explainable, evidence-aware approach to identifying potentially misleading news articles.**

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/ML-Scikit--learn-F7931E?logo=scikitlearn&logoColor=white" alt="Scikit-learn" />
  <img src="https://img.shields.io/badge/NLP-DistilBERT-7952B3" alt="DistilBERT" />
  <img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Status-Academic%20Project-0A7B83" alt="Project status" />
</p>

*Final-year B.E. Computer Science and Engineering project*

</div>

---

## Overview

The **Fake News Detection System** is an academic NLP and machine-learning project that analyses the text of a news article and estimates whether it is likely to be fake or real. It combines a traditional **TF-IDF + Logistic Regression** classifier with a fine-tuned **DistilBERT** model, then uses an ensemble strategy to combine their predictions. The application also explores evidence-aware verification using web search results and trusted-domain signals.

The goal is to support critical evaluation of online news—not to replace professional fact-checking. Model predictions and domain-based evidence are imperfect signals, so results should be treated as decision support rather than proof.

## Highlights

- **Two-model approach:** compares a traditional TF-IDF/Logistic Regression pipeline with a transformer-based DistilBERT classifier.
- **Adaptive ensemble:** combines model outputs using their degree of disagreement.
- **Uncertainty-aware results:** includes logic intended to flag borderline predictions for further verification.
- **Evidence-aware workflow:** optional Google Custom Search integration can retrieve links for a news claim when API credentials are configured.
- **Explainability utilities:** includes keyword and linguistic analysis modules.
- **Interactive interface:** Streamlit UI for submitting article text and viewing analysis.
- **Research notebooks:** notebooks for exploration and experiments with baseline NLP, BiLSTM, and DistilBERT approaches.
- **GPU-aware inference:** uses CUDA when available and otherwise falls back to CPU.

## How it works

```text
                 News article text
                         |
             +-----------+-----------+
             |                       |
      TF-IDF vectorizer         DistilBERT tokenizer
             |                       |
      Logistic Regression       DistilBERT classifier
             |                       |
             +-----------+-----------+
                         |
                Adaptive ensemble
                         |
          Confidence / uncertainty logic
                         |
        Optional web-evidence retrieval
                         |
              Result in Streamlit UI
```

The ensemble combines the fake-news probabilities from both models. Its weighting changes according to the difference between the models' outputs. The repository also contains decision and evidence helper modules for confidence-aware classification and supporting context.

## Technology stack

| Area | Tools |
|---|---|
| Language | Python |
| Traditional machine learning | Scikit-learn, TF-IDF, Logistic Regression |
| Transformer NLP | Hugging Face Transformers, DistilBERT, PyTorch |
| Data processing | Pandas, NumPy |
| Web interface | Streamlit |
| Model persistence | Joblib, Hugging Face model files |
| Optional evidence retrieval | Requests, Google Custom Search API |
| Experimentation | Jupyter Notebook |

## Repository structure

```text
.
├── Data/                         # Datasets used for training and evaluation
├── Models/
│   ├── distilbert_final/          # Fine-tuned DistilBERT model and tokenizer
│   ├── logistic_model.pkl        # Trained Logistic Regression model
│   └── tfidf_vectorizer.pkl      # Fitted TF-IDF vectorizer
├── Notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_naive_bayes.ipynb
│   ├── 03_bilstm.ipynb
│   ├── 04_distilbert.ipynb
│   └── Evaluation_new.py
├── SRC/
│   ├── app.py                    # Streamlit application
│   ├── config.py                 # Model and inference configuration
│   ├── train_tfidf_lr.py         # TF-IDF + Logistic Regression training
│   ├── train_distilbert_best.py  # DistilBERT training workflow
│   ├── real_world_test.py        # Real-world evaluation utility
│   ├── ensemble_real_world_test.py
│   ├── core/                     # Model loading and decision logic
│   ├── evidence/                 # Evidence and trust-score helpers
│   └── explainability/           # Keyword and linguistic utilities
├── requirements.txt
├── .env.example
├── .gitattributes
├── .gitignore
└── README.md
```

## Getting started

### 1. Requirements

- Python 3.10 or newer (Python 3.10–3.12 is a reasonable starting range; dependency compatibility can vary).
- Git.
- RAM and disk space sufficient to load the DistilBERT model and datasets.
- Optional: an NVIDIA GPU with a compatible PyTorch/CUDA setup for faster inference.
- Optional: Google Custom Search API credentials for web-result retrieval.

### 2. Clone the repository

```bash
git clone https://github.com/<YOUR-USERNAME>/<YOUR-REPOSITORY>.git
cd <YOUR-REPOSITORY>
```

Replace the placeholders with your GitHub username and repository name.

### 3. Create a virtual environment

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure optional web search

Copy `.env.example` to `.env` and add your own Google Custom Search API credentials if you want to enable the search integration:

```env
GOOGLE_API_KEY=your_google_api_key
GOOGLE_CX=your_custom_search_engine_id
```

Do not commit `.env` or publish API keys. The application can run without these credentials, but external search verification will not be available.

### 5. Launch the application

Run the command from the **repository root** so the relative model paths used by the current Streamlit app resolve correctly:

```bash
streamlit run SRC/app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

> **Model files required:** the application expects the model directory and `.pkl` files under `Models/`. If you clone a source-only copy or the model files were not included in the download, obtain the model artifacts separately and place them in the structure shown above.

## Training and experimentation

Training scripts and notebooks are included for experimentation. Before running training, inspect each script's dataset paths and configuration, and make sure the expected files are available locally.

```bash
python SRC/train_tfidf_lr.py
python SRC/train_distilbert_best.py
```

Training DistilBERT can require substantial memory, storage, and time. A GPU is recommended but not mandatory. Training commands are provided as entry points; verify paths and dependencies for your environment before running them.

## Datasets

The `Data/` directory contains the datasets supplied with this project, including fake/real news datasets and files prepared for evaluation. Check the source, terms of use, and redistribution permissions for each dataset before publishing or redistributing it. Preserve the original attribution and dataset licenses where applicable.

## Evaluation and responsible use

A responsible evaluation should include more than a single accuracy score. Recommended reporting includes:

- Precision, recall, F1-score, and a confusion matrix for each class.
- Results on a held-out test set and a separate real-world sample.
- Comparison of TF-IDF + Logistic Regression, DistilBERT, and the ensemble.
- Error analysis for satire, opinion pieces, breaking news, short headlines, and unfamiliar topics.
- Calibration and performance checks across different sources and time periods.

**Important limitations**

- The model may learn dataset-specific writing patterns and can perform differently on current or out-of-domain news.
- A high model score is not proof that a claim is true or false.
- Trusted-domain matches and search results are supporting signals, not definitive fact-checks; search availability and relevance can vary.
- Do not use this system as the sole basis for moderation, public accusations, or consequential decisions. Verify claims with multiple reliable sources.

## Security and large files

This project includes a DistilBERT weight file larger than GitHub's regular 100 MB per-file limit. **Use Git LFS for the model weights** rather than trying to push them as an ordinary Git blob. The `.gitattributes` file in this repository configures `*.safetensors` for LFS. Install Git LFS before your first commit and push:

```bash
git lfs install
git lfs track "*.safetensors"
git add .gitattributes
```

Then add and commit the project normally. If Git LFS is not available, omit the large weight file from the Git repository and document a separate, reliable way to obtain it. Do not commit secrets, virtual environments, caches, or machine-specific files.

## Future improvements

- Add a reproducible evaluation report with metrics and plots.
- Add source attribution and claim-level evidence summaries.
- Improve confidence calibration and abstain when the model is uncertain.
- Add tests for preprocessing, inference, and decision logic.
- Package model loading and paths so the application runs reliably from any working directory.
- Add a clear model card with training data provenance, intended use, and known limitations.

## Academic context

Developed as a final-year B.E. Computer Science and Engineering project to explore machine learning, natural language processing, ensemble classification, explainability, and evidence-aware analysis of online news.

## Author

**Annamalai KM**  
[GitHub](https://github.com/Annamalai-KM)

---

<div align="center">

*Built for academic learning and responsible exploration of misinformation detection.*

</div>

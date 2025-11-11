# Financial Sentiment Analysis with FinRoBERTa

This repository presents a complete end-to-end pipeline for financial sentiment analysis on news headlines, including preprocessing, model evaluation, fine-tuning, and deployment for real-time financial data.

---

## Features

- **Dataset preprocessing and cleaning**: Text normalization, lemmatization, and basic filtering.
- **Evaluation of existing sentiment models**:
  - Twitter-RoBERTa (CardiffNLP)
  - Sigma/Financial-Sentiment-Analysis
  - RashidNLP/Finance-Sentiment-Classification
- **Fine-tuning of a domain-specific transformer** (`mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis`) on a balanced financial news dataset.
- **Deployment**: Apply the trained model to live financial news and visualize sentiment trends versus stock price.
- **Visualization**: Daily sentiment ratios overlaid with stock price evolution, with random headline examples.

---

## Dataset

The model is trained on a **balanced financial news headlines dataset** (`final_sent_headline_df_Balanced.xlsx`) containing roughly 18k examples labeled as:

- Negative
- Neutral
- Positive

---

## Model Evaluation

### 1. Twitter-RoBERTa (CardiffNLP)

| Class     | Precision | Recall | F1-score |
|-----------|-----------|--------|----------|
| Negative  | 0.733     | 0.078  | 0.141    |
| Neutral   | 0.398     | 0.957  | 0.563    |
| Positive  | 0.569     | 0.291  | 0.385    |
| **Accuracy** | **0.440** |      |          |

---

### 2. Sigma/Financial-Sentiment-Analysis

| Class     | Precision | Recall | F1-score |
|-----------|-----------|--------|----------|
| Negative  | 0.598     | 0.197  | 0.297    |
| Neutral   | 0.536     | 0.847  | 0.656    |
| Positive  | 0.548     | 0.595  | 0.571    |
| **Accuracy** | **0.547** |      |          |

---

### 3. RashidNLP/Finance-Sentiment-Classification

| Class     | Precision | Recall | F1-score |
|-----------|-----------|--------|----------|
| Negative  | 0.615     | 0.272  | 0.377    |
| Neutral   | 0.312     | 0.095  | 0.145    |
| Positive  | 0.379     | 0.837  | 0.522    |
| **Accuracy** | **0.407** |      |          |

---

## Fine-Tuned Model: DistilRoBERTa Financial News

- **Architecture**: DistilRoBERTa for sequence classification
- **Training**: 3 epochs, learning rate 2e-5, batch size 16
- **Performance on test set**:

| Metric      | Value |
|------------|-------|
| Accuracy    | 0.784 |
| F1 Macro   | 0.718 |
| Training Loss | 0.3537 |
| Validation Loss | 0.3827 |

- **Observation**: The model learns steadily without severe overfitting. It outperforms all previously tested models on this dataset.

---

## Usage

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import torch.nn.functional as F

model_path = "./distilroberta-financial-sentiment-mendeley"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)

label2id = {"Negative": 0, "Neutral": 1, "Positive": 2}
id2label = {v: k for k, v in label2id.items()}

text = "Market is expected to crash next week"
inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128).to(device)

with torch.no_grad():
    outputs = model(**inputs)
    probs = F.softmax(outputs.logits, dim=1)
    pred_label_id = torch.argmax(probs, dim=1).item()
    pred_label = id2label[pred_label_id]

print(f"Text: {text}")
print(f"Predicted Sentiment: {pred_label}")
print(f"Probabilities: {probs.cpu().numpy()}")

```

---

## Real-Time Financial News Analysis

- Use Finnhub API, Alpha Vantage, or Google News RSS feeds to collect up-to-date financial news.

- Run batched inference using the fine-tuned model to predict sentiment across all headlines.

- Visualize daily sentiment ratios alongside stock price evolution.

---

## License

MIT License. No proprietary or confidential data is included.

---

## Acknowledgements

Original model: mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis

Pretrained models tested: CardiffNLP, Sigma, RashidNLP

Datasets: Balanced financial news headlines (~18k examples)
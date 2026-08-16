# Text Summarization API (T5-small)

Fine-tuned T5-small (trained on Kaggle, CNN/DailyMail) served through FastAPI.
Generates an abstractive summary for a given article/text.


## 1. Place your trained model

Copy the **entire** `summarizer-t5-small/` folder
you downloaded from Kaggle into:

```
t5-text-summarizer/model/summarizer-t5-small/
```

## 2. Run locally

```bash
cd t5-text-summarizer
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## 3. Test it (Postman)

- Method: **POST**
- URL: `http://127.0.0.1:8000/predict`
- Body -> raw -> JSON:
```json
{
  "text": "Paste a few paragraphs of a news article here..."
}
```

Optional fields (defaults shown):
```json
{
  "text": "...",
  "max_length": 100,
  "min_length": 20
}
```

Response:
```json
{
  "summary": "Generated summary text here.",
  "original_length_chars": 1532,
  "summary_length_chars": 187
}
```

Or via curl:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Paste article text here"}'
```

Or use `http://127.0.0.1:8000/docs` for a no-setup browser test.
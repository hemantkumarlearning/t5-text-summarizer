import torch
from fastapi import FastAPI
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from pydantic import BaseModel, Field

app = FastAPI(
    title="Text Summarization API",
    description="T5-small fine-tuned on CNN/DailyMail for abstractive summarization",
    version="1.0.0"
)

MODEL_DIR = "model/summarizer-t5-small"
PREFIX = "summarize: "
MAX_INPUT_LEN = 512
MAX_SUMMARY_LEN = 100
MIN_SUMMARY_LEN = 20
NUM_BEAMS = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
model.eval()


class SummarizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Article/text to summarize")
    max_length: int = Field(MAX_SUMMARY_LEN, ge=10, le=300, description="Max summary length in tokens")
    min_length: int = Field(MIN_SUMMARY_LEN, ge=5, le=100, description="Min summary length in tokens")


@app.get("/health")
def health():
    return {"status":"ok","device":str(DEVICE)}


@app.post("/predict")
def predict(request: SummarizeRequest):
    inputs = tokenizer(
        PREFIX + request.text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LEN,
    ).to(DEVICE)
 
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=request.max_length,
            min_length=request.min_length,
            num_beams=NUM_BEAMS,
        )
 
    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
 
    return {
        "summary": summary,
        "original_length_chars": len(request.text),
        "summary_length_chars": len(summary),
    }


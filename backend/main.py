
"""
Ambiguity Detection for SRS Documents — FastAPI Backend
Powered by fine-tuned RoBERTa
"""

import sys
import re
from pathlib import Path
from collections import Counter
from contextlib import asynccontextmanager

import torch
import pdfplumber

from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# -------------------------------------------------
# Resolve project root
# -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ID2LABEL
from src.utils import rule_based_ambiguity


# -------------------------------------------------
# Constants
# -------------------------------------------------

LABEL_NAMES = ID2LABEL

LABEL_DESC = {
    "Lexical ambiguity": "A word has multiple meanings.",
    "Syntactic ambiguity": "Sentence structure allows multiple interpretations.",
    "Semantic ambiguity": "Meaning is unclear even with a fixed structure.",
    "Syntax ambiguity": "Structural or grammatical issue causing misinterpretation.",
    "Pragmatic ambiguity": "Context-dependent meaning; intent is unclear.",
    "Clean": "Requirement is clear and unambiguous."
}

BAR_COLORS = {
    "Lexical ambiguity": "#eab308",
    "Syntactic ambiguity": "#f97316",
    "Semantic ambiguity": "#a855f7",
    "Syntax ambiguity": "#fb923c",
    "Pragmatic ambiguity": "#f43f5e",
    "Clean": "#22c55e"
}

# Correct model location:
# backend/models/roberta-ambiguity-final

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "roberta-ambiguity-final"
)

MAX_LENGTH = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -------------------------------------------------
# Global model state
# -------------------------------------------------

_tokenizer = None
_model = None
_model_loaded = False


# -------------------------------------------------
# Load trained RoBERTa model
# -------------------------------------------------

def _load_model():

    global _tokenizer, _model, _model_loaded

    try:

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model folder not found: {MODEL_PATH}"
            )

        print("Loading RoBERTa tokenizer...")

        _tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_PATH)
        )

        print("Loading trained RoBERTa model...")

        _model = AutoModelForSequenceClassification.from_pretrained(
            str(MODEL_PATH)
        )

        if _model.config.num_labels != len(LABEL_NAMES):
            raise ValueError(
                f"Expected {len(LABEL_NAMES)} classes, "
                f"found {_model.config.num_labels}."
            )

        configured_labels = {
            int(label_id): name
            for label_id, name in _model.config.id2label.items()
        }

        if configured_labels != LABEL_NAMES:
            raise ValueError(
                "Model label mapping does not match application label mapping."
            )

        _model.to(DEVICE)
        _model.eval()

        _model_loaded = True

        print("-----------------------------------")
        print("RoBERTa loaded successfully!")
        print("Model location:", MODEL_PATH)
        print("Device:", DEVICE)
        print("Number of classes:", _model.config.num_labels)
        print("-----------------------------------")

    except Exception as error:

        _tokenizer = None
        _model = None
        _model_loaded = False

        print("MODEL LOADING FAILED:", error)


# -------------------------------------------------
# FastAPI lifespan
# -------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    _load_model()

    yield


# -------------------------------------------------
# FastAPI application
# -------------------------------------------------

app = FastAPI(
    title="SRS Ambiguity Detector API",
    description="Classify linguistic ambiguities in Software Requirements Specifications",
    version="1.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# -------------------------------------------------
# Sentence splitting
# -------------------------------------------------

def split_sentences(text: str) -> list[str]:

    raw = re.split(
        r'(?<=[.!?])\s+|\n+',
        text.strip()
    )

    return [
        sentence.strip()
        for sentence in raw
        if len(sentence.strip()) > 8
    ]


# -------------------------------------------------
# RoBERTa prediction
# -------------------------------------------------

def predict_sentence(sentence: str) -> dict:

    if not _model_loaded:

        return {
            "model_label": "N/A",
            "model_confidence": 0.0,
            "model_probabilities": {
                name: 0.0
                for name in LABEL_NAMES.values()
            }
        }

    inputs = _tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        logits = _model(**inputs).logits[0]

    probabilities = torch.softmax(
        logits,
        dim=-1
    ).cpu().tolist()

    predicted_id = int(torch.argmax(logits).item())

    predicted_label = LABEL_NAMES[predicted_id]

    confidence = probabilities[predicted_id]

    return {
        "model_label": predicted_label,
        "model_confidence": round(confidence, 4),

        "model_probabilities": {
            LABEL_NAMES[index]: round(probability, 4)
            for index, probability in enumerate(probabilities)
        }
    }


# -------------------------------------------------
# Extract PDF text
# -------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:

    import io

    extracted_text = ""

    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:

        for page in pdf.pages:

            extracted_text += page.extract_text() or ""

            extracted_text += "\n"

    return extracted_text


# -------------------------------------------------
# Health endpoint
# -------------------------------------------------

@app.get("/api/health")
async def health():

    return {
        "status": "ok",
        "model_loaded": _model_loaded,
        "model_path": str(MODEL_PATH),
        "device": str(DEVICE)
    }


# -------------------------------------------------
# Labels endpoint
# -------------------------------------------------

@app.get("/api/labels")
async def get_labels():

    labels = []

    for index, name in LABEL_NAMES.items():

        labels.append({
            "id": index,
            "name": name,
            "description": LABEL_DESC[name],
            "color": BAR_COLORS[name]
        })

    return {
        "labels": labels
    }


# -------------------------------------------------
# Analyze uploaded SRS document
# -------------------------------------------------

@app.post("/api/analyze")
async def analyze_document(
    file: UploadFile = File(...),
    max_sentences: int = Query(
        default=50,
        ge=1,
        le=500
    )
):

    if not _model_loaded:
        raise HTTPException(
            status_code=503,
            detail="The trained RoBERTa model is unavailable. Analysis was not run."
        )

    filename = file.filename or "unknown"

    content_type = file.content_type or ""

    extension = Path(filename).suffix.lower()

    if (
        extension not in (".txt", ".pdf")
        and "pdf" not in content_type
        and "text" not in content_type
    ):

        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {extension}"
        )

    file_bytes = await file.read()

    if extension == ".pdf" or "pdf" in content_type:

        raw_text = extract_text_from_pdf(file_bytes)

    else:

        raw_text = file_bytes.decode(
            "utf-8",
            errors="ignore"
        )

    if not raw_text.strip():

        raise HTTPException(
            status_code=400,
            detail="Could not extract text from uploaded document."
        )

    sentences = split_sentences(raw_text)

    if not sentences:

        raise HTTPException(
            status_code=400,
            detail="No valid sentences found."
        )

    to_analyze = sentences[:max_sentences]

    results = []

    for sentence in to_analyze:

        # Trained RoBERTa prediction
        model_result = predict_sentence(sentence)

        # Existing rule-based analysis
        rule_cls, rule_flags = rule_based_ambiguity(sentence)

        results.append({

            "sentence": sentence,

            "model_label": model_result["model_label"],

            "model_confidence": model_result["model_confidence"],

            "model_probabilities": model_result["model_probabilities"],

            "rule_label": rule_cls,

            "rule_flags": rule_flags

        })

    counts = Counter(
        result["model_label"]
        for result in results
    )

    summary = {
        name: counts.get(name, 0)
        for name in LABEL_NAMES.values()
    }

    return {

        "filename": filename,

        "total_sentences": len(sentences),

        "analyzed_sentences": len(to_analyze),

        "model_loaded": _model_loaded,

        "summary": summary,

        "results": results

    }

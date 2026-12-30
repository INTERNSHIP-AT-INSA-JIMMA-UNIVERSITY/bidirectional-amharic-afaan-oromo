from __future__ import annotations

import os
if os.name != "nt":
    os.environ.setdefault("HF_HOME", "/tmp/hf")
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pathlib import Path
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field, field_validator

from api.model_service import TranslationError, TranslationService


HF_REPO_ID = "Hunde123INSA/bidirectional-amharic-afaan-oromo"

SERVICE: TranslationService | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global SERVICE

    print("Downloading trained model files from Hugging Face...")

    checkpoint_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="checkpoints/inference_transformer.pt",
        repo_type="model",
    )

    tokenizer_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename="tokenizer/bidirectional_sp.model",
        repo_type="model",
    )

    print("Loading bidirectional Transformer...")

    SERVICE = TranslationService(
        checkpoint_path=checkpoint_path,
        sp_model_path=tokenizer_path,
        device=os.getenv("MODEL_DEVICE", "cpu"),
    )

    print("Translation API is ready.")

    yield

    SERVICE = None


app = FastAPI(
    title="INSA Amharic-Afaan Oromo Translation API",
    description="Bidirectional Transformer translation service.",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "https://bidirectional-amharic-afaan-oromo-f.vercel.app",
        "https://amharic2afaan-oromo-nmt-frontend.vercel.app",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
    direction: Literal["am_to_om", "om_to_am"]

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Input text cannot be empty.")

        return value


class TranslateResponse(BaseModel):
    source_text: str
    translation: str
    direction: str


@app.get("/", include_in_schema=False)
def root():
    frontend_path = Path(__file__).resolve().parent / "frontend" / "index.html"
    return FileResponse(frontend_path, media_type="text/html")


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": SERVICE is not None,
    }


@app.post("/translate", response_model=TranslateResponse)
def translate_text(request: TranslateRequest):

    if SERVICE is None:
        raise HTTPException(
            status_code=503,
            detail="Translation model is not available.",
        )

    try:
        result = SERVICE.translate(
            text=request.text,
            direction=request.direction,
        )

        return TranslateResponse(
            source_text=request.text,
            translation=result,
            direction=request.direction,
        )

    except TranslationError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        print(f"Translation error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Translation failed.",
        ) from error

@app.get("/insa_logo.png", include_in_schema=False)
def logo():
    return FileResponse(Path(__file__).resolve().parent / "frontend" / "insa_logo.png")

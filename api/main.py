
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, field_validator
from sqlalchemy.orm import Session

from api.database import get_db
from api.crud import save_translation, get_translation_history
from api.model_service import TranslationError, TranslationService


# ============================================================
# 1. LOGGING
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ============================================================
# 2. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = Path(__file__).parent / "frontend"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "bidirectional"
    / "best_transformer.pt"
)

SP_MODEL_PATH = (
    PROJECT_ROOT
    / "tokenizer"
    / "bidirectional_sp.model"
)

SERVICE: TranslationService | None = None


# ============================================================
# 3. REQUEST AND RESPONSE MODELS
# ============================================================

class TranslateRequest(BaseModel):
    text: str
    direction: Literal["am_to_om", "om_to_am"]

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Text field must not be empty.")
        return value.strip()


class TranslateResponse(BaseModel):
    source_text: str
    translation: str
    direction: Literal["am_to_om", "om_to_am"]
    translation_id: int | None = None
    history_saved: bool


# ============================================================
# 4. LOAD AND CLOSE TRANSLATION SERVICE
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI) -> Any:
    global SERVICE

    try:
        SERVICE = TranslationService(
            checkpoint_path=CHECKPOINT_PATH,
            sp_model_path=SP_MODEL_PATH,
            device="auto",
        )

        logger.info("Bidirectional translation service loaded.")

    except Exception:
        logger.exception("Could not load translation service.")
        SERVICE = None

    yield

    SERVICE = None
    logger.info("Translation service stopped.")


# ============================================================
# 5. CREATE FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Bidirectional Amharic-Afaan Oromo Translation API",
    description=(
        "Translate between Amharic and Afaan Oromo "
        "using a shared Encoder-Decoder Transformer."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ============================================================
# 6. CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ============================================================
# 7. FRONTEND HOME PAGE
# ============================================================

@app.get("/", include_in_schema=False)
async def home() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"

    if not index_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="Frontend index.html not found.",
        )

    return FileResponse(index_file)


# ============================================================
# 8. SERVE INSA LOGO
# ============================================================

@app.get("/insa_logo.png", include_in_schema=False)
async def insa_logo() -> FileResponse:
    logo_file = FRONTEND_DIR / "insa_logo.png"

    if not logo_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="INSA logo file not found.",
        )

    return FileResponse(
        logo_file,
        media_type="image/png",
    )


# ============================================================
# 9. HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check() -> dict[str, bool]:
    return {
        "status": True,
        "model_loaded": SERVICE is not None,
    }


# ============================================================
# 10. BIDIRECTIONAL TRANSLATION
# ============================================================

@app.post(
    "/translate",
    response_model=TranslateResponse,
)
def translate(
    request: TranslateRequest,
    db: Session = Depends(get_db),
) -> TranslateResponse:

    if SERVICE is None:
        raise HTTPException(
            status_code=503,
            detail="Translation service is not ready. Check server logs.",
        )

    # Run the existing trained Transformer.
    try:
        translated_text = SERVICE.translate(
            text=request.text,
            direction=request.direction,
        )

    except TranslationError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected translation error.")
        raise HTTPException(
            status_code=500,
            detail="An internal translation error occurred.",
        ) from exc

    # Save the translation in PostgreSQL.
    translation_id: int | None = None
    history_saved = False

    try:
        record = save_translation(
            db=db,
            source_text=request.text,
            translated_text=translated_text,
            direction=request.direction,
            model_version_id=None,
            user_id=None,
        )

        translation_id = record.id
        history_saved = True

    except Exception:
        logger.exception(
            "Translation succeeded, but saving history failed."
        )

    return TranslateResponse(
        source_text=request.text,
        translation=translated_text,
        direction=request.direction,
        translation_id=translation_id,
        history_saved=history_saved,
    )


# ============================================================
# 11. TRANSLATION HISTORY FROM POSTGRESQL
# ============================================================

@app.get("/history")
def translation_history(
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:

    try:
        records = get_translation_history(
            db=db,
            limit=limit,
            offset=offset,
        )

        return {
            "items": [
                {
                    "id": record.id,
                    "source_text": record.source_text,
                    "translated_text": record.translated_text,
                    "direction": record.direction,
                    "created_at": (
                        record.created_at.isoformat()
                        if record.created_at else None
                    ),
                }
                for record in records
            ],
            "limit": limit,
            "offset": offset,
        }

    except Exception as exc:
        logger.exception("Could not retrieve translation history.")
        raise HTTPException(
            status_code=500,
            detail="Could not retrieve translation history.",
        ) from exc


# ============================================================
# 12. RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )

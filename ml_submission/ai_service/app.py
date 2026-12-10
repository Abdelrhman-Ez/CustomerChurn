import hmac
import os
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse

from ai.core import ml
from ai.core.schema import CAT


ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 15 * 1024 * 1024

app = FastAPI(
    title="RASD AI inference service",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


def require_service_token(
    token: Annotated[str | None, Header(alias="X-AI-Service-Token")] = None,
) -> None:
    expected = os.environ.get("AI_SERVICE_TOKEN", "")
    if not expected:
        raise HTTPException(503, "AI service authentication is not configured.")
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(401, "Unauthorized AI service request.")


def model_factors() -> list[dict]:
    names = ml.PIPE.named_steps["pre"].get_feature_names_out()
    classifier = ml.PIPE.named_steps["clf"]
    weights = (
        classifier.coef_[0]
        if hasattr(classifier, "coef")
        else classifier.feature_importances_
    )
    grouped: dict[str, float] = {}
    for name, weight in zip(names, weights):
        base = str(name).split("__", 1)[-1]
        column = next(
            (item for item in CAT if base == item or base.startswith(item + "_")),
            base,
        )
        grouped[column] = grouped.get(column, 0.0) + float(weight)
    return [
        {"name": name, "direction": "importance", "strength": round(value, 3)}
        for name, value in sorted(grouped.items(), key=lambda item: -item[1])
    ]


async def read_upload(file: UploadFile):
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 15 MB.")
    try:
        return ml.read_upload(file.filename or "", raw)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/internal/model", dependencies=[Depends(require_service_token)])
def model_info():
    return ml.METRICS


@app.get("/internal/model/factors", dependencies=[Depends(require_service_token)])
def get_model_factors():
    return model_factors()


@app.get("/internal/offers", dependencies=[Depends(require_service_token)])
def offers():
    return list(ml.OFFERS.values())


@app.get("/internal/sample", dependencies=[Depends(require_service_token)])
def sample():
    path = ROOT / "data" / "sample_upload.csv"
    if not path.is_file():
        raise HTTPException(404, "Sample file is not available.")
    return FileResponse(path, filename="sample_customers.csv", media_type="text/csv")


@app.post("/internal/validate", dependencies=[Depends(require_service_token)])
async def validate(file: UploadFile = File(...)):
    frame = await read_upload(file)
    return ml.check_file(frame)


@app.post("/internal/analyze", dependencies=[Depends(require_service_token)])
async def analyze(file: UploadFile = File(...)):
    frame = await read_upload(file)
    check = ml.check_file(frame)
    if check["missing_columns"]:
        raise HTTPException(
            422,
            {
                "message": "Required columns are missing.",
                "missing_columns": check["missing_columns"],
            },
        )

    rows = ml.analyze(frame, check)
    if not rows:
        raise HTTPException(
            422,
            {
                "message": "No valid rows to analyse.",
                "problems": check["problems"][:50],
            },
        )

    summary = ml.summarize(rows)
    summary["skipped_rows"] = check.get("blocking_rows", 0)
    return {
        "rows": rows,
        "summary": summary,
        "contacts": check["contacts"],
        "problem_count": len(check["problems"]),
        "problems": check["problems"][:200],
    }

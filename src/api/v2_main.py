import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.api.v2_inference import RESEARCH_DISCLAIMER, V2InferenceEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_BUNDLE_DIR = os.path.join(ROOT_DIR, "artifacts", "v2_inference_bundle")
_engine: Optional[V2InferenceEngine] = None


def get_engine() -> V2InferenceEngine:
    global _engine
    if _engine is None:
        bundle_dir = os.environ.get("ONCOPREDICT_V2_BUNDLE_DIR", DEFAULT_BUNDLE_DIR)
        _engine = V2InferenceEngine(bundle_dir=bundle_dir, verify_hashes=True)
    return _engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        eng = get_engine()
        logger.info(
            "V2 BINN ensemble loaded (%d models, bundle verified=%s, load_time=%.3fs)",
            len(eng.models),
            eng.verified_sha256,
            eng.load_time_sec,
        )
    except Exception as exc:
        logger.error("Failed to load V2 inference bundle on startup: %s", exc)
    yield


app = FastAPI(
    title="OncoPredict V2 Inference Engine",
    version="2.0.0",
    description="Dedicated V2 full multi-omics 3-seed Cross-Attention BINN research inference API.",
    lifespan=lifespan,
)

# Restricted CORS: configurable via ONCOPREDICT_CORS_ORIGINS (never unrestricted '*')
_raw_origins = os.environ.get("ONCOPREDICT_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
_allowed_origins = [o.strip() for o in _raw_origins.split(",") if o.strip() and o.strip() != "*"]
if not _allowed_origins:
    _allowed_origins = ["http://localhost:5173"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class V2PredictionRequest(BaseModel):
    cell_line: str = Field(..., min_length=1, description="Cell line name (e.g. A549) or SANGER_MODEL_ID (e.g. SIDM00872)")
    drug: str = Field(..., min_length=1, description="Known GDSC2 drug name (234 supported compounds)")


@app.get("/health")
def health():
    try:
        eng = get_engine()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"V2 inference bundle not ready: {exc}")

    ready = (
        len(eng.models) == 3
        and eng.verified_sha256
        and eng.cell_df is not None
        and len(eng.drug_metadata) == 234
    )
    if not ready:
        raise HTTPException(status_code=503, detail="V2 ensemble readiness check failed.")

    return {
        "status": "ok",
        "ready": True,
        "model_id": eng.config["model_id"],
        "ensemble_count": len(eng.models),
        "verified_sha256": eng.verified_sha256,
        "load_time_sec": eng.load_time_sec,
        "num_cell_lines": len(eng.cell_df),
        "num_drugs": len(eng.drug_metadata),
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@app.get("/metadata")
def metadata():
    eng = get_engine()
    cell_lines = sorted(eng.cell_df["CELL_LINE_NAME"].astype(str).unique().tolist())
    drugs = [
        {
            "name": k.strip(),
            "putative_target": v.get("putative_target") or "Unclassified",
            "pathway_name": v.get("pathway_name") or "Unclassified",
            "ic50_mean": v.get("ic50_mean"),
            "ic50_median": v.get("ic50_median"),
        }
        for k, v in sorted(eng.drug_metadata.items())
    ]
    return {
        "model_version": eng.config["model_id"],
        "cell_lines": cell_lines,
        "drugs": drugs,
        "genes": eng.gene_cols,
        "pathways": list(eng.kegg_pathways.keys()),
        "supported_modalities": ["RNA-seq (800)", "Mutation (305)", "CNV (201)", "Morgan FP (512)"],
        "supported_endpoints": ["/health", "/metadata", "/predict", "/molecule/{drug_name}"],
        "unsupported_v1_endpoints": ["/perturb", "/predict-custom", "/screen"],
        "disclaimer": RESEARCH_DISCLAIMER,
    }


@app.post("/predict")
def predict(req: V2PredictionRequest):
    eng = get_engine()
    try:
        return eng.predict(req.cell_line, req.drug)
    except KeyError as exc:
        msg = str(exc).strip("\"'")
        if "external/unknown compound" in msg.lower():
            raise HTTPException(
                status_code=422,
                detail={
                    "error": "unsupported_external_drug",
                    "message": msg,
                    "supported_scope": "Known 234-compound GDSC2 catalogue only.",
                },
            )
        raise HTTPException(status_code=404, detail={"error": "unknown_input", "message": msg})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"error": "invalid_features", "message": str(exc)})


@app.get("/molecule/{drug_name}")
def molecule_svg(drug_name: str):
    eng = get_engine()
    try:
        _, drug_meta = eng.resolve_known_drug(drug_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    smiles = drug_meta.get("smiles", "")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise HTTPException(status_code=400, detail="Invalid SMILES for molecule rendering.")
    drawer = rdMolDraw2D.MolDraw2DSVG(360, 240)
    drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return Response(content=drawer.GetDrawingText(), media_type="image/svg+xml")

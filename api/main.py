from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api import gate, predictor
from api.schemas import (
    BatchPredictionItem,
    BatchPredictionResponse,
    HealthResponse,
    PredictionResponse,
    ScanResponse,
)

ALLOWED_IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp")
model_store = {"model": None, "coin_pt_model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_store["model"] = predictor.load_model()
    model_store["coin_pt_model"] = predictor.load_coin_pt_model()
    yield


app = FastAPI(
    title="Rupiah Detector API",
    description="API klasifikasi uang rupiah (kertas & koin) dengan arsitektur MobileNetV2",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/", tags=["Info"])
def root():
    return {
        "message": "Rupiah Detector API is running",
        "model": "MobileNetV2",
        "docs": "/docs",
        "health": "/health",
        "endpoints": ["/predict", "/predict/batch", "/coin", "/coin/batch"],
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
def health():
    model_loaded = model_store["model"] is not None
    return HealthResponse(
        status="ok" if model_loaded else "model_not_loaded",
        model_loaded=model_loaded,
        coin_model_loaded=model_store["coin_pt_model"] is not None,
        model_name="MobileNetV2",
        classes=predictor.CLASSES,
        threshold=predictor.CONFIDENCE_THRESHOLD,
    )


def _get_model(key: str, error_detail: str):
    model = model_store.get(key)
    if model is None:
        raise HTTPException(status_code=503, detail=error_detail)
    return model


async def _predict_upload(file: UploadFile, predict_fn, model) -> dict:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Format file ga didukung ({file.filename}): {file.content_type}",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail=f"File kosong: {file.filename}")

    try:
        result = predict_fn(model, image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal proses gambar ({file.filename}): {e}")

    return {
        **result,
        "message": None if result["is_confident"] else "Gambar kurang jelas, coba foto ulang ya.",
    }


async def _predict_batch(files: List[UploadFile], predict_fn, model) -> BatchPredictionResponse:
    results = []
    for file in files:
        res = await _predict_upload(file, predict_fn, model)
        results.append(BatchPredictionItem(filename=file.filename, success=True, **res))
    return BatchPredictionResponse(success=True, total=len(results), results=results)


@app.post("/predict", response_model=PredictionResponse, tags=["Prediksi Uang Kertas"])
async def predict(file: UploadFile = File(...)):
    model = _get_model("model", "Model uang kertas belum siap, coba ditraining dulu.")
    return PredictionResponse(success=True, **(await _predict_upload(file, predictor.predict, model)))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediksi Uang Kertas"])
async def predict_batch(files: List[UploadFile] = File(...)):
    model = _get_model("model", "Model uang kertas belum siap, coba ditraining dulu.")
    return await _predict_batch(files, predictor.predict, model)


@app.post("/coin", response_model=PredictionResponse, tags=["Prediksi Koin"])
async def predict_coin(file: UploadFile = File(...)):
    model = _get_model("coin_pt_model", "Model koin PyTorch (best_mobilenetv2.pt) belum siap.")
    return PredictionResponse(success=True, **(await _predict_upload(file, predictor.predict_coin_pt, model)))


@app.post("/coin/batch", response_model=BatchPredictionResponse, tags=["Prediksi Koin"])
async def predict_coin_batch(files: List[UploadFile] = File(...)):
    model = _get_model("coin_pt_model", "Model koin PyTorch (best_mobilenetv2.pt) belum siap.")
    return await _predict_batch(files, predictor.predict_coin_pt, model)


def _format_scan_response(tipe: str, res: dict) -> ScanResponse:
    conf = float(res.get("confidence", 0.0))
    valid = conf >= predictor.CONFIDENCE_THRESHOLD
    nom_str = str(res.get("nominal", "0"))
    nom_int = int(nom_str) if nom_str.isdigit() else None
    if not valid:
        return ScanResponse(
            status="belum_yakin",
            tipe=tipe,
            label=None,
            nominal=None,
            confidence=round(conf, 4),
            valid=False,
            probabilitas_semua_kelas=res.get("all_probabilities", {}),
            pesan="Belum yakin, dekatkan dan arahkan ke area terang.",
        )
    return ScanResponse(
        status="ok",
        tipe=tipe,
        label=res.get("label"),
        nominal=nom_int,
        confidence=round(conf, 4),
        valid=True,
        probabilitas_semua_kelas=res.get("all_probabilities", {}),
        pesan=f"Terdeteksi {tipe} Rp {nom_int:,}".replace(",", "."),
    )


async def _read_valid_image(file: UploadFile) -> bytes:
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Format file ga didukung ({file.filename}): {file.content_type}",
        )
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail=f"File kosong: {file.filename}")
    return image_bytes


@app.post("/api/kertas", response_model=ScanResponse, tags=["Scan Terpadu"])
async def api_kertas(file: UploadFile = File(...)):
    model = _get_model("model", "Model uang kertas belum siap.")
    image_bytes = await _read_valid_image(file)
    res = predictor.predict(model, image_bytes)
    return _format_scan_response("kertas", res)


@app.post("/api/koin", response_model=ScanResponse, tags=["Scan Terpadu"])
async def api_koin(file: UploadFile = File(...)):
    model = _get_model("coin_pt_model", "Model koin belum siap.")
    image_bytes = await _read_valid_image(file)
    res = predictor.predict_coin_pt(model, image_bytes)
    return _format_scan_response("koin", res)


@app.post("/api/scan", response_model=ScanResponse, tags=["Scan Terpadu"])
async def api_scan(file: UploadFile = File(...)):
    image_bytes = await _read_valid_image(file)
    obj_type, _ = gate.classify_object_type(image_bytes)

    if obj_type == "kosong":
        return ScanResponse(
            status="belum_yakin",
            tipe="kosong",
            confidence=0.0,
            valid=False,
            probabilitas_semua_kelas={},
            pesan="Objek tidak terdeteksi, arahkan kamera ke uang.",
        )

    if obj_type == "kertas":
        model = _get_model("model", "Model uang kertas belum siap.")
        return _format_scan_response("kertas", predictor.predict(model, image_bytes))

    if obj_type == "koin":
        model = _get_model("coin_pt_model", "Model koin belum siap.")
        return _format_scan_response("koin", predictor.predict_coin_pt(model, image_bytes))

    # Gate ragu: jalankan kedua model dan terima hanya jika salah satu unggul jelas
    kertas_model = _get_model("model", "Model uang kertas belum siap.")
    koin_model = _get_model("coin_pt_model", "Model koin belum siap.")
    res_kertas = predictor.predict(kertas_model, image_bytes)
    res_koin = predictor.predict_coin_pt(koin_model, image_bytes)

    c_kertas = float(res_kertas.get("confidence", 0.0))
    c_koin = float(res_koin.get("confidence", 0.0))
    thresh = predictor.CONFIDENCE_THRESHOLD

    if c_kertas >= thresh and c_koin < thresh and (c_kertas - c_koin) >= 0.15:
        return _format_scan_response("kertas", res_kertas)
    if c_koin >= thresh and c_kertas < thresh and (c_koin - c_kertas) >= 0.15:
        return _format_scan_response("koin", res_koin)

    return ScanResponse(
        status="belum_yakin",
        tipe="ragu",
        confidence=round(max(c_kertas, c_koin), 4),
        valid=False,
        probabilitas_semua_kelas={
            "kertas_top": res_kertas.get("label"),
            "kertas_conf": round(c_kertas, 4),
            "koin_top": res_koin.get("label"),
            "koin_conf": round(c_koin, 4),
        },
        pesan="Belum yakin, dekatkan dan arahkan ke area terang.",
    )

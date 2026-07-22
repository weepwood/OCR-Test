"""Unlimited-OCR Web UI 后端。"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, send_file, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

ROOT_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = Path(__file__).resolve().parent


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"环境变量 {name} 必须是整数") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"环境变量 {name} 必须位于 {minimum} 到 {maximum} 之间")
    return value


def _env_bool(name: str, default: bool = False) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


MODEL_SOURCE = os.getenv("OCR_MODEL_DIR", str(ROOT_DIR / "model_cache"))
DEVICE = os.getenv("OCR_DEVICE", "cuda").strip().lower()
UPLOAD_DIR = Path(os.getenv("OCR_UPLOAD_DIR", str(BASE_DIR / "uploads"))).expanduser().resolve()
RESULT_DIR = Path(os.getenv("OCR_RESULT_DIR", str(BASE_DIR / "results"))).expanduser().resolve()
MAX_UPLOAD_MB = _env_int("OCR_MAX_UPLOAD_MB", 50, 1, 2048)
MAX_PDF_PAGES = _env_int("OCR_MAX_PDF_PAGES", 50, 1, 1000)
PDF_DPI = _env_int("OCR_PDF_DPI", 200, 72, 600)
RETENTION_HOURS = _env_int("OCR_RETENTION_HOURS", 24, 1, 24 * 30)
HOST = os.getenv("OCR_HOST", "127.0.0.1")
PORT = _env_int("OCR_PORT", 5000, 1, 65535)
PRELOAD_MODEL = _env_bool("OCR_PRELOAD_MODEL", False)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp", "pdf"}
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{12}$")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=os.getenv("OCR_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("ocr-webui")

_model: Any | None = None
_tokenizer: Any | None = None
_model_state = "not_loaded"
_model_error: str | None = None
_model_load_seconds: float | None = None
_model_load_lock = threading.Lock()
_inference_lock = threading.Lock()


def _model_location() -> tuple[str, bool]:
    path = Path(MODEL_SOURCE).expanduser()
    if path.exists():
        return str(path.resolve()), True
    return MODEL_SOURCE, False


def load_model() -> tuple[Any, Any]:
    """按需加载模型，避免 Web 服务启动阶段被长时间阻塞。"""
    global _model, _tokenizer, _model_state, _model_error, _model_load_seconds

    if _model is not None and _tokenizer is not None:
        return _model, _tokenizer

    with _model_load_lock:
        if _model is not None and _tokenizer is not None:
            return _model, _tokenizer

        _model_state = "loading"
        _model_error = None
        started_at = time.perf_counter()
        source, local_only = _model_location()

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            if DEVICE.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("当前环境未检测到可用 CUDA，请检查显卡驱动与 PyTorch CUDA 版本")

            dtype = torch.bfloat16 if DEVICE.startswith("cuda") else torch.float32
            common_options = {
                "trust_remote_code": True,
                "local_files_only": local_only,
            }
            tokenizer = AutoTokenizer.from_pretrained(source, **common_options)
            model = AutoModel.from_pretrained(
                source,
                use_safetensors=True,
                torch_dtype=dtype,
                **common_options,
            )
            model = model.eval().to(DEVICE)

            _model = model
            _tokenizer = tokenizer
            _model_load_seconds = round(time.perf_counter() - started_at, 2)
            _model_state = "ready"
            logger.info("模型加载完成，耗时 %.2f 秒，设备 %s", _model_load_seconds, DEVICE)
            return _model, _tokenizer
        except Exception as exc:
            _model_state = "error"
            _model_error = str(exc)
            logger.exception("模型加载失败")
            raise


def allowed_file(filename: str) -> bool:
    suffix = Path(filename).suffix.lower().lstrip(".")
    return bool(suffix) and suffix in ALLOWED_EXTENSIONS


def parse_int_param(name: str, default: int, minimum: int, maximum: int) -> int:
    raw_value = request.form.get(name, str(default))
    try:
        value = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"参数 {name} 必须是整数") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"参数 {name} 必须位于 {minimum} 到 {maximum} 之间")
    return value


def cleanup_stale_files() -> None:
    """删除超过保留时间的上传文件、任务目录和压缩包。"""
    cutoff = time.time() - RETENTION_HOURS * 3600
    for directory in (UPLOAD_DIR, RESULT_DIR):
        for item in directory.iterdir():
            try:
                if item.stat().st_mtime >= cutoff:
                    continue
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)
            except OSError:
                logger.warning("清理过期文件失败：%s", item, exc_info=True)


def error_response(message: str, status: int, code: str, request_id: str | None = None):
    payload: dict[str, Any] = {"success": False, "error": message, "code": code}
    if request_id:
        payload["request_id"] = request_id
    return jsonify(payload), status


def validate_job_id(job_id: str) -> bool:
    return bool(JOB_ID_PATTERN.fullmatch(job_id))


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.json.ensure_ascii = False


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error: RequestEntityTooLarge):
    return error_response(
        f"文件超过 {MAX_UPLOAD_MB} MB 上传限制",
        413,
        "FILE_TOO_LARGE",
    )


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def api_health():
    return jsonify({"status": "ok", "service": "ocr-webui", "model_status": _model_state})


@app.get("/api/info")
def api_info():
    dependency_error = None
    cuda_available = False
    cuda_version = None
    gpu = None

    try:
        import torch

        cuda_available = torch.cuda.is_available()
        cuda_version = torch.version.cuda
        if cuda_available:
            gpu = torch.cuda.get_device_name(0)
    except Exception as exc:
        dependency_error = str(exc)

    source, local_source = _model_location()
    return jsonify(
        {
            "service_status": "ready",
            "model_status": _model_state,
            "model_error": _model_error,
            "model_load_seconds": _model_load_seconds,
            "model": "Unlimited-OCR (3B)",
            "model_source": source,
            "model_source_exists": local_source,
            "device": DEVICE,
            "cuda_available": cuda_available,
            "cuda_version": cuda_version,
            "gpu": gpu,
            "dependency_error": dependency_error,
            "limits": {
                "max_upload_mb": MAX_UPLOAD_MB,
                "max_pdf_pages": MAX_PDF_PAGES,
                "retention_hours": RETENTION_HOURS,
            },
        }
    )


@app.post("/api/model/load")
def api_model_load():
    try:
        load_model()
        return jsonify(
            {
                "success": True,
                "model_status": _model_state,
                "model_load_seconds": _model_load_seconds,
            }
        )
    except Exception:
        return error_response(_model_error or "模型加载失败", 503, "MODEL_LOAD_FAILED")


@app.post("/api/ocr")
def api_ocr():
    request_id = uuid.uuid4().hex[:12]
    cleanup_stale_files()

    if "file" not in request.files:
        return error_response("未提供待识别文件", 400, "FILE_REQUIRED", request_id)

    uploaded_file = request.files["file"]
    if not uploaded_file.filename:
        return error_response("未选择文件", 400, "FILE_REQUIRED", request_id)
    if not allowed_file(uploaded_file.filename):
        return error_response(
            "不支持该文件格式，仅支持 PNG、JPG、JPEG、WebP、BMP 和 PDF",
            400,
            "INVALID_FILE_TYPE",
            request_id,
        )

    try:
        mode = request.form.get("mode", "gundam").strip().lower()
        if mode not in {"gundam", "base"}:
            raise ValueError("参数 mode 只能是 gundam 或 base")
        max_length = parse_int_param("max_length", 32768, 4096, 65536)
        ngram_window = parse_int_param("ngram_window", 128, 64, 4096)
        no_repeat_ngram_size = parse_int_param("no_repeat_ngram_size", 35, 0, 100)
        base_size = parse_int_param("base_size", 1024, 512, 2048)
    except ValueError as exc:
        return error_response(str(exc), 400, "INVALID_PARAMETER", request_id)

    if not _inference_lock.acquire(blocking=False):
        return error_response(
            "当前已有 OCR 任务正在运行，请稍后重试",
            429,
            "INFERENCE_BUSY",
            request_id,
        )

    suffix = Path(uploaded_file.filename).suffix.lower()
    stored_filename = f"{request_id}{suffix}"
    upload_path = UPLOAD_DIR / stored_filename
    job_dir = RESULT_DIR / request_id
    output_dir = job_dir / "output"
    started_at = time.perf_counter()

    try:
        job_dir.mkdir(parents=True, exist_ok=False)
        uploaded_file.save(upload_path)
        model, tokenizer = load_model()

        page_count = 1
        preview_images: list[str] = []
        image_size = 640 if mode == "gundam" else 1024
        crop_mode = mode == "gundam"
        effective_ngram_window = ngram_window if mode == "gundam" else 1024

        if suffix == ".pdf":
            try:
                import fitz
            except ImportError as exc:
                raise RuntimeError("缺少 PyMuPDF 依赖，无法处理 PDF") from exc

            document = fitz.open(upload_path)
            try:
                page_count = document.page_count
                if page_count < 1:
                    raise ValueError("PDF 不包含可识别页面")
                if page_count > MAX_PDF_PAGES:
                    raise ValueError(f"PDF 共 {page_count} 页，超过 {MAX_PDF_PAGES} 页限制")

                matrix = fitz.Matrix(PDF_DPI / 72, PDF_DPI / 72)
                image_files: list[str] = []
                for index in range(page_count):
                    page_path = job_dir / f"page_{index + 1:04d}.png"
                    document[index].get_pixmap(matrix=matrix, alpha=False).save(page_path)
                    image_files.append(str(page_path))
                    preview_images.append(str(page_path.relative_to(RESULT_DIR)).replace("\\", "/"))
            finally:
                document.close()

            if page_count == 1:
                result = model.infer(
                    tokenizer,
                    prompt="<image>document parsing.",
                    image_file=image_files[0],
                    output_path=str(output_dir),
                    base_size=base_size,
                    image_size=image_size,
                    crop_mode=crop_mode,
                    max_length=max_length,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    ngram_window=effective_ngram_window,
                    save_results=True,
                )
            else:
                result = model.infer_multi(
                    tokenizer,
                    prompt="<image>Multi page parsing.",
                    image_files=image_files,
                    output_path=str(output_dir),
                    image_size=1024,
                    max_length=max_length,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    ngram_window=1024,
                    save_results=True,
                )
        else:
            result = model.infer(
                tokenizer,
                prompt="<image>document parsing.",
                image_file=str(upload_path),
                output_path=str(output_dir),
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                max_length=max_length,
                no_repeat_ngram_size=no_repeat_ngram_size,
                ngram_window=effective_ngram_window,
                save_results=True,
            )

        result_text = result if isinstance(result, str) else str(result)
        result_images: list[str] = []
        result_markdown = ""
        box_image = ""

        if output_dir.exists():
            for item in sorted(output_dir.rglob("*")):
                if not item.is_file():
                    continue
                relative_path = str(item.relative_to(RESULT_DIR)).replace("\\", "/")
                if item.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    result_images.append(relative_path)
                    if not box_image and "boxes" in item.name.lower():
                        box_image = relative_path
                elif item.suffix.lower() == ".md":
                    result_markdown = item.read_text(encoding="utf-8", errors="replace")

        elapsed_seconds = round(time.perf_counter() - started_at, 2)
        return jsonify(
            {
                "success": True,
                "request_id": request_id,
                "job_id": request_id,
                "text": result_text,
                "markdown": result_markdown or result_text,
                "images": result_images,
                "preview_images": preview_images,
                "box_image": box_image,
                "original_url": f"/uploads/{stored_filename}",
                "download_url": f"/api/jobs/{request_id}/download",
                "mode": mode,
                "page_count": page_count,
                "elapsed_seconds": elapsed_seconds,
            }
        )
    except ValueError as exc:
        shutil.rmtree(job_dir, ignore_errors=True)
        upload_path.unlink(missing_ok=True)
        return error_response(str(exc), 400, "INVALID_DOCUMENT", request_id)
    except Exception as exc:
        logger.exception("OCR 任务失败，request_id=%s", request_id)
        shutil.rmtree(job_dir, ignore_errors=True)
        upload_path.unlink(missing_ok=True)
        status = 503 if _model_state == "error" and _model is None else 500
        code = "MODEL_UNAVAILABLE" if status == 503 else "OCR_FAILED"
        return error_response(str(exc), status, code, request_id)
    finally:
        _inference_lock.release()


@app.get("/api/jobs/<job_id>/download")
def download_job(job_id: str):
    if not validate_job_id(job_id):
        return error_response("任务编号格式无效", 400, "INVALID_JOB_ID")

    job_dir = RESULT_DIR / job_id
    if not job_dir.is_dir():
        return error_response("任务结果不存在或已过期", 404, "JOB_NOT_FOUND")

    archive_path = RESULT_DIR / f"{job_id}.zip"
    if not archive_path.exists() or archive_path.stat().st_mtime < job_dir.stat().st_mtime:
        shutil.make_archive(str(archive_path.with_suffix("")), "zip", root_dir=job_dir)
    return send_file(archive_path, as_attachment=True, download_name=f"ocr-{job_id}.zip")


@app.get("/results/<path:filename>")
def serve_result(filename: str):
    return send_from_directory(RESULT_DIR, filename, max_age=0)


@app.get("/uploads/<path:filename>")
def serve_upload(filename: str):
    return send_from_directory(UPLOAD_DIR, filename, max_age=0)


if __name__ == "__main__":
    logger.info("OCR Web UI 启动：http://%s:%s", HOST, PORT)
    logger.info("模型来源：%s；设备：%s", MODEL_SOURCE, DEVICE)
    if PRELOAD_MODEL:
        load_model()
    app.run(host=HOST, port=PORT, debug=False, threaded=True)

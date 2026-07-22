"""
Unlimited-OCR Web UI - Flask Backend
"""
import os, sys, time, json, uuid, shutil, base64, io
from pathlib import Path
from flask import (Flask, render_template, request, jsonify,
                   send_from_directory, url_for)
import torch
from transformers import AutoModel, AutoTokenizer

# Force offline mode to avoid HF repo-ID validation on Windows paths
os.environ['HF_HUB_OFFLINE'] = '1'

# ── Config ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
MODEL_DIR = r'D:/OCRmodel'
UPLOAD_DIR = BASE_DIR / 'uploads'
RESULT_DIR = BASE_DIR / 'results'
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ── Model ────────────────────────────────────────────────────────────────────
_model = None
_tokenizer = None

def load_model():
    global _model, _tokenizer
    if _model is not None:
        return
    print("Loading model...")
    t0 = time.time()
    _tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
    )
    _model = AutoModel.from_pretrained(
        MODEL_DIR,
        trust_remote_code=True,
        use_safetensors=True,
        dtype=torch.bfloat16,
    )
    _model = _model.eval().cuda()
    print(f"Model loaded in {time.time()-t0:.1f}s")

def get_model():
    load_model()
    return _model, _tokenizer

# ── Flask App ────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50 MB


def allowed_file(filename):
    ext = filename.rsplit('.', 1)[-1].lower()
    return ext in {'png', 'jpg', 'jpeg', 'webp', 'bmp', 'pdf'}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/info', methods=['GET'])
def api_info():
    if not torch.cuda.is_available():
        return jsonify({'error': 'CUDA not available!'}), 500
    return jsonify({
        'gpu': torch.cuda.get_device_name(0),
        'cuda_version': torch.version.cuda,
        'model': 'Unlimited-OCR (3B)',
        'status': 'ready',
    })


@app.route('/api/ocr', methods=['POST'])
def api_ocr():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    # Save uploaded file
    ext = file.filename.rsplit('.', 1)[-1].lower()
    uid = uuid.uuid4().hex[:12]
    filename = f"{uid}.{ext}"
    filepath = UPLOAD_DIR / filename
    file.save(str(filepath))

    # Parse parameters
    mode = request.form.get('mode', 'gundam')
    max_length = int(request.form.get('max_length', 32768))
    ngram_window = int(request.form.get('ngram_window', 128))
    no_repeat_ngram_size = int(request.form.get('no_repeat_ngram_size', 35))
    base_size = int(request.form.get('base_size', 1024))

    # Create output directory for this job
    job_dir = RESULT_DIR / uid
    os.makedirs(job_dir, exist_ok=True)

    try:
        model, tokenizer = get_model()

        if ext == 'pdf':
            import fitz
            doc = fitz.open(str(filepath))
            mat = fitz.Matrix(300 / 72, 300 / 72)
            image_files = []
            for i in range(len(doc)):
                out_path = job_dir / f'page_{i + 1:04d}.png'
                doc[i].get_pixmap(matrix=mat).save(str(out_path))
                image_files.append(str(out_path))
            doc.close()

            if mode == 'gundam':
                image_size = 640
                crop_mode = True
            else:
                image_size = 1024
                crop_mode = False

            if len(image_files) == 1:
                result = model.infer(
                    tokenizer,
                    prompt='<image>document parsing.',
                    image_file=image_files[0],
                    output_path=str(job_dir / 'output'),
                    base_size=base_size, image_size=image_size, crop_mode=crop_mode,
                    max_length=max_length,
                    no_repeat_ngram_size=no_repeat_ngram_size, ngram_window=ngram_window,
                    save_results=True,
                )
                result_text = result if isinstance(result, str) else str(result)
            else:
                result = model.infer_multi(
                    tokenizer,
                    prompt='<image>Multi page parsing.',
                    image_files=image_files,
                    output_path=str(job_dir / 'output'),
                    image_size=1024,
                    max_length=max_length,
                    no_repeat_ngram_size=no_repeat_ngram_size, ngram_window=1024,
                    save_results=True,
                )
                result_text = result if isinstance(result, str) else str(result)
        else:
            image_size = 640 if mode == 'gundam' else 1024
            crop_mode = (mode == 'gundam')
            ngram_window = ngram_window if mode == 'gundam' else 1024

            result = model.infer(
                tokenizer,
                prompt='<image>document parsing.',
                image_file=str(filepath),
                output_path=str(job_dir / 'output'),
                base_size=base_size, image_size=image_size, crop_mode=crop_mode,
                max_length=max_length,
                no_repeat_ngram_size=no_repeat_ngram_size, ngram_window=ngram_window,
                save_results=True,
            )
            result_text = result if isinstance(result, str) else str(result)

        # Collect output files
        output_dir = job_dir / 'output'
        result_images = []
        result_md = ''
        if output_dir.exists():
            for f in sorted(output_dir.iterdir()):
                rel = f.relative_to(RESULT_DIR)
                if f.suffix in ('.jpg', '.jpeg', '.png', '.webp'):
                    result_images.append(str(rel).replace('\\', '/'))
                elif f.name == 'result.md':
                    result_md = f.read_text(encoding='utf-8')
                elif f.suffix == '.md':
                    result_md = f.read_text(encoding='utf-8')

        # Copy result_with_boxes to job dir for serving
        if output_dir.exists():
            for f in output_dir.iterdir():
                if 'boxes' in f.name.lower():
                    dest = job_dir / f.name
                    shutil.copy2(str(f), str(dest))

        # Collect box image for display
        box_image = ''
        if output_dir.exists():
            for f in sorted(output_dir.iterdir()):
                if 'boxes' in f.name.lower():
                    box_image = str(f.relative_to(RESULT_DIR)).replace('\\', '/')
                    break

        return jsonify({
            'success': True,
            'text': result_text,
            'markdown': result_md or result_text,
            'images': result_images,
            'box_image': box_image,
            'job_id': uid,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/results/<path:filename>')
def serve_result(filename):
    return send_from_directory(str(RESULT_DIR), filename)


@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    return send_from_directory(str(UPLOAD_DIR), filename)


# ── Entry ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    load_model()
    print(f"\n  🌐 Open: http://127.0.0.1:5000")
    print(f"  📁 Uploads: {UPLOAD_DIR}")
    print(f"  📁 Results: {RESULT_DIR}\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)

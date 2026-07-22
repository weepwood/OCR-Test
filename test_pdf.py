"""
Unlimited-OCR 完整测试 - 文档OCR
"""
import os, time, torch
from transformers import AutoModel, AutoTokenizer

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model_cache')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output2')
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading model...")
start = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModel.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    use_safetensors=True,
    dtype=torch.bfloat16,
)
model = model.eval().cuda()
print(f"Model loaded in {time.time()-start:.1f}s")

# 测试1：使用项目的PDF
pdf_path = os.path.join(os.path.dirname(__file__), 'Unlimited-OCR', 'Unlimited-OCR.pdf')
if os.path.exists(pdf_path):
    print(f"\n{'='*60}")
    print(f"Test: PDF Parsing (base mode)")
    print(f"PDF: {pdf_path}")
    print(f"{'='*60}")

    import fitz
    doc = fitz.open(pdf_path)
    tmp_dir = os.path.join(OUTPUT_DIR, 'pdf_pages')
    os.makedirs(tmp_dir, exist_ok=True)

    # 只转换前2页
    mat = fitz.Matrix(300/72, 300/72)
    image_files = []
    for i in range(min(2, len(doc))):
        out_path = os.path.join(tmp_dir, f'page_{i+1:04d}.png')
        doc[i].get_pixmap(matrix=mat).save(out_path)
        image_files.append(out_path)
        print(f"  Converted page {i+1}/{min(2, len(doc))}")
    doc.close()

    start = time.time()
    result = model.infer_multi(
        tokenizer,
        prompt='<image>Multi page parsing.',
        image_files=image_files,
        output_path=OUTPUT_DIR,
        image_size=1024,
        max_length=32768,
        no_repeat_ngram_size=35, ngram_window=1024,
        save_results=True,
    )
    print(f"PDF parsing done in {time.time()-start:.1f}s")

print(f"\nAll results saved to: {OUTPUT_DIR}")
print("Done!")

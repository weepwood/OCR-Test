"""
Unlimited-OCR 测试脚本
使用 Hugging Face Transformers 直接推理
"""
import os
import time
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model_cache')

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"\nLoading model from: {MODEL_PATH}")
    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
    )
    model = AutoModel.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    )
    model = model.eval().cuda()

    load_time = time.time() - start
    print(f"Model loaded in {load_time:.1f}s")

    # 使用项目自带的示意图作为测试图片
    test_image = os.path.join(os.path.dirname(__file__), 'Unlimited-OCR', 'assets', 'Unlimited-OCR.png')
    if not os.path.exists(test_image):
        # 备用：下载测试图片
        print("\nDownloading test image...")
        import urllib.request
        url = "https://raw.githubusercontent.com/baidu/Unlimited-OCR/main/assets/Unlimited-OCR.png"
        urllib.request.urlretrieve(url, test_image)
    print(f"Test image: {test_image}")

    # 单图推理（gundam 模式）
    print("\n" + "="*60)
    print("Testing single image inference (gundam mode)...")
    print("="*60)

    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(output_dir, exist_ok=True)

    try:
        result = model.infer(
            tokenizer,
            prompt='<image>document parsing.',
            image_file=test_image,
            output_path=output_dir,
            base_size=1024, image_size=640, crop_mode=True,
            max_length=32768,
            no_repeat_ngram_size=35, ngram_window=128,
            save_results=True,
        )
        print(f"\nOCR result saved to: {output_dir}")
        print("Done!")
    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()

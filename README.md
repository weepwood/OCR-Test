# OCR-Test · Unlimited-OCR 部署

基于百度 [Unlimited-OCR](https://github.com/baidu/Unlimited-OCR) 的文档解析部署项目，提供命令行和 Web UI 两种使用方式。

## 环境要求

| 组件 | 版本 |
|------|------|
| Python | 3.12 |
| CUDA | 12.8+ |
| GPU | 8GB+ VRAM |
| PyTorch | 2.10.0+cu128 |

## 项目结构

```
├── web_ui/                  # Web 可视化界面
│   ├── app.py              # Flask 后端
│   └── templates/
│       └── index.html      # 前端界面
├── Unlimited-OCR/           # 原项目代码
├── run_ocr.py               # 命令行单图 OCR
├── test_pdf.py              # 命令行 PDF OCR
├── start_webui.bat          # Web UI 启动脚本
└── README.md
```

## 快速开始

### 1. 安装环境

项目使用嵌入式 Python 3.12，位于 `python312/`（已配好环境，不在 git 中）。

如需重新安装依赖：
```bash
python312/Scripts/pip install torch==2.10.0+cu128 torchvision==0.25.0+cu128 --index-url https://download.pytorch.org/whl/cu128
python312/Scripts/pip install transformers==4.57.1 matplotlib==3.10.8 einops==0.8.2 addict==2.4.0 easydict==1.13 pymupdf==1.27.2.2 psutil==7.2.2 flask
```

### 2. 下载模型

```bash
python312/Scripts/huggingface-cli download baidu/Unlimited-OCR --local-dir model_cache
```

> 模型约 6.3GB，也可从 [Hugging Face](https://huggingface.co/baidu/Unlimited-OCR) 下载。

### 3. Web 界面

```bash
cd web_ui && python app.py
# 打开 http://127.0.0.1:5000
```

### 4. 命令行使用

```bash
# 单图 OCR
python run_ocr.py

# PDF OCR
python test_pdf.py
```

## 配置说明

### 识别模式

| 模式 | 图片尺寸 | 裁剪 | 适用场景 |
|------|---------|------|---------|
| **Gundam** | 640px | ✅ 是 | 图文混排、单图 |
| **Base** | 1024px | ❌ 否 | 纯文档、多页 PDF |

### 推理参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_length` | 32768 | 最大输出 Token 数 |
| `ngram_window` | 128/1024 | N-Gram 窗口（Gundam/Base） |
| `no_repeat_ngram_size` | 35 | 去重 N-Gram 尺寸 |

## 模型信息

- **参数**: 3B
- **精度**: BF16
- **显存**: ~6-7GB
- **框架**: Transformers 4.57.1
- **协议**: MIT License

## 引用

```
@misc{yin2026unlimitedocrworks,
  title={Unlimited OCR Works}, 
  author={Youyang Yin and ...},
  year={2026},
  eprint={2606.23050},
  archivePrefix={arXiv},
}
```

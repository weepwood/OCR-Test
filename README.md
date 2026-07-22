# OCR-Test · Unlimited-OCR 文档解析工作台

基于百度 [Unlimited-OCR](https://github.com/baidu/Unlimited-OCR) 的本地部署项目，提供可视化 Web UI、单图识别和多页 PDF 解析能力。项目默认面向 Windows + NVIDIA GPU 环境，同时将模型目录、服务端口和任务限制改为可配置项。

## 已实现能力

- PNG、JPG、JPEG、WebP、BMP 与 PDF 上传识别
- Gundam / Base 两种推理模式
- 模型按需加载与状态诊断
- 单任务推理锁，降低并发导致的显存溢出风险
- 上传大小、PDF 页数和推理参数校验
- 原图、PDF 页面、检测框与 OCR 文本展示
- Markdown 文本保存与完整任务结果 ZIP 下载
- 上传文件和结果自动过期清理
- Windows 相对路径启动脚本
- GitHub Actions 语法检查和单元测试

## 环境要求

| 组件 | 建议版本 |
|---|---|
| Python | 3.12 |
| NVIDIA 驱动 / CUDA | 与安装的 PyTorch CUDA 版本匹配 |
| GPU 显存 | 建议 8 GB 及以上 |
| PyTorch | 按本机 CUDA 环境单独安装 |
| Transformers | 4.57.1 |

> CPU 模式可通过 `OCR_DEVICE=cpu` 启用，但 3B 模型推理速度和内存占用通常不适合日常使用。

## 项目结构

```text
├── .github/workflows/ci.yml   # 自动化质量检查
├── Unlimited-OCR/             # 上游项目代码与资料
├── tests/                     # Web 后端单元测试
├── web_ui/
│   ├── app.py                 # Flask API、模型加载与任务管理
│   └── templates/index.html   # Web 工作台
├── .env.example               # 配置示例
├── requirements.txt           # Web UI 运行依赖（不含 PyTorch）
├── requirements-dev.txt       # 测试依赖
├── run_ocr.py                 # 单图命令行示例
├── test_pdf.py                # PDF 命令行示例
└── start_webui.bat            # Windows 一键启动
```

## 快速开始

### 1. 创建环境

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 2. 安装 PyTorch

根据本机 CUDA 版本，从 PyTorch 官方安装页面选择对应命令。例如项目原始测试环境使用 CUDA 12.8：

```powershell
python -m pip install torch==2.10.0+cu128 torchvision==0.25.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

### 3. 安装其余依赖

```powershell
python -m pip install -r requirements.txt
```

### 4. 准备模型

将模型下载到项目根目录的 `model_cache`：

```powershell
huggingface-cli download baidu/Unlimited-OCR --local-dir model_cache
```

也可以将模型放在其他目录，并设置环境变量：

```powershell
$env:OCR_MODEL_DIR = "D:\OCRmodel"
```

### 5. 启动 Web UI

双击 `start_webui.bat`，或执行：

```powershell
python web_ui/app.py
```

默认访问地址：`http://127.0.0.1:5000`

服务默认不会在启动阶段加载模型。首次点击“加载模型”或执行 OCR 时才会加载；需要启动时预加载可设置：

```powershell
$env:OCR_PRELOAD_MODEL = "true"
```

## 配置项

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `OCR_MODEL_DIR` | `./model_cache` | 本地模型目录或 Hugging Face 模型 ID |
| `OCR_DEVICE` | `cuda` | 推理设备，例如 `cuda`、`cuda:0`、`cpu` |
| `OCR_HOST` | `127.0.0.1` | 监听地址；内网访问可改为 `0.0.0.0` |
| `OCR_PORT` | `5000` | 服务端口 |
| `OCR_MAX_UPLOAD_MB` | `50` | 单文件上传上限 |
| `OCR_MAX_PDF_PAGES` | `50` | 单个 PDF 最大页数 |
| `OCR_PDF_DPI` | `200` | PDF 转图片分辨率 |
| `OCR_RETENTION_HOURS` | `24` | 上传文件与结果保留时间 |
| `OCR_PRELOAD_MODEL` | `false` | 是否在服务启动阶段加载模型 |
| `OCR_LOG_LEVEL` | `INFO` | 日志级别 |

Windows CMD 示例：

```bat
set OCR_MODEL_DIR=D:\OCRmodel
set OCR_HOST=0.0.0.0
set OCR_PORT=5000
start_webui.bat
```

## API

### 服务健康检查

```http
GET /api/health
```

### 运行环境与模型状态

```http
GET /api/info
```

### 手动加载模型

```http
POST /api/model/load
```

### 执行 OCR

```http
POST /api/ocr
Content-Type: multipart/form-data
```

表单字段：

| 字段 | 默认值 | 范围 |
|---|---:|---|
| `file` | 必填 | PNG/JPG/JPEG/WebP/BMP/PDF |
| `mode` | `gundam` | `gundam` / `base` |
| `max_length` | `32768` | 4096–65536 |
| `ngram_window` | `128` | 64–4096 |
| `no_repeat_ngram_size` | `35` | 0–100 |
| `base_size` | `1024` | 512–2048 |

### 下载任务结果

```http
GET /api/jobs/{job_id}/download
```

任务结果按照 `OCR_RETENTION_HOURS` 自动过期，下载包中包含模型输出、PDF 页面图片和检测结果。

## 开发与测试

```powershell
python -m pip install -r requirements-dev.txt
python -m ruff check web_ui tests --select E9,F63,F7,F82
python -m pytest -q
```

测试不会下载或加载 OCR 模型，主要覆盖服务健康检查、文件类型、参数边界、并发保护和任务编号校验。

## 识别模式

| 模式 | 图片尺寸 | 裁剪 | 适用场景 |
|---|---:|---|---|
| Gundam | 640 px | 是 | 图文混排、版面元素较多的单图 |
| Base | 1024 px | 否 | 纯文档、长文本与多页 PDF |

## 注意事项

- 模型启用了 `trust_remote_code=True`，只应使用可信模型来源。
- 当前服务面向本地或可信内网使用，没有内置账号体系；暴露到公网前应增加反向代理、认证、HTTPS 和访问限制。
- 多页 PDF 会先转为图片，再调用多页推理；页数和 DPI 越高，显存、内存和处理时间越大。
- 当前策略是同一时间仅运行一个 OCR 任务，其他请求返回 `429 INFERENCE_BUSY`，后续可扩展为持久化任务队列。

## 模型引用

```bibtex
@misc{yin2026unlimitedocrworks,
  title={Unlimited OCR Works},
  author={Youyang Yin and others},
  year={2026},
  eprint={2606.23050},
  archivePrefix={arXiv}
}
```

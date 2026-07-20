# 自适应 PDF 解析：免费复现实验

这是文章《别再让整份 PDF 都跑重模型：我用 52 页复现“自适应解析”，发现真正难的是信任》的公开实验包。

- 文章状态：微信公众号待发布
- 最后验证：2026-07-20
- 运行方式：本地、离线推理、零付费 API
- 完整实验硬件：Windows 11、Python 3.12.9、RTX 4060 Laptop 8GB

## 实验验证什么

先用 PyMuPDF 提取廉价页面信号，再按页路由：

- 普通文字：PyMuPDF CPU
- 图片型扫描页：RapidOCR CPU
- 表格和复杂布局：Docling Layout Heron + TableFormer V2 CUDA
- 图示：Docling SmolVLM CUDA，并用 RapidOCR 补充标签

公开测试集由两份官方下载 PDF 和一份本项目生成的五页受控 PDF 组成，共 52 页。

## 已验证结果

| 指标 | 结果 |
| --- | ---: |
| 执行成功页 | 52/52 |
| PyMuPDF / layout / OCR / vision 路由 | 32 / 9 / 1 / 10 |
| 表格定位召回 | 8/8 |
| 受控 12×4 表格网格精确匹配 | true |
| 受控扫描页 OCR 文本相似度 | 1.0 |
| 受控图示标签召回：RapidOCR / SmolVLM | 1.0 / 0.75 |
| 第二次完整离线复跑墙钟时间 | 120.532 秒 |
| layout / vision GPU 峰值显存 | 994.951 / 1126.081 MB |

这些数字证明路由和混合执行可行，不代表任意 PDF 的通用准确率。真实无边框数学表格和跨行彩色表格仍出现过合并或错位。

## 最快的 CPU 冒烟测试

不下载 Docling 模型，不需要 GPU：

```powershell
powershell -ExecutionPolicy Bypass -File .\ci_smoke.ps1
```

它会安装轻量依赖、生成受控 PDF，并运行确定性测试。
本包发布前的全新 Windows CPU 环境实测结果为 `13 passed in 6.42s`；
完整安装与测试耗时 126 秒，记录见 `evidence/clean_cpu_smoke_test.md`。

## 完整实验

完整环境和模型约需要 9GB 磁盘；首次下载需要网络，并需先安装
[`uv`](https://docs.astral.sh/uv/getting-started/installation/)。

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_full_environment.ps1

.\.venv-docling\Scripts\python.exe scripts\download_public_data.py
.\.venv-docling\Scripts\python.exe scripts\generate_control_data.py
.\.venv-docling\Scripts\python.exe scripts\run_experiment.py
.\.venv-docling\Scripts\python.exe scripts\run_full_pipeline.py
```

正式推理会设置 Hugging Face 离线模式，并从本实验目录读取已下载模型。

## 关键证据

- `evidence/metrics.json`：最终指标和 GPU 峰值
- `evidence/page_results.csv`：52 页路由与执行摘要
- `evidence/summary.md`：人类可读结果
- `evidence/visual_audit.md`：代表页面的实渲与输出对照
- `evidence/clean_cpu_smoke_test.md`：全新 CPU 环境的发布前测试记录
- `evidence/selected_previews/`：六张审计预览
- `PACK_MANIFEST.json`：公开包文件哈希
- `PACK_AUDIT.json`：绝对路径和常见密钥扫描结果

## 数据和许可证

- 《Attention Is All You Need》从 arXiv 官方地址下载。
- NIST CSF 2.0 从 NIST 官方地址下载。
- PDF 下载地址和预期 SHA-256 见 `data/raw/provenance.json`。
- Docling、RapidOCR、PyTorch 和模型遵守各自许可证。
- 本仓库原创代码使用根目录 MIT 许可证。

公共 PDF、模型权重、虚拟环境和原始运行日志不包含在 Git 中。

## 结论边界

- 本实验没有执行“所有页面统一跑最重模型”的对照，不能给出严格成本节省率。
- 表格定位成功不等于复杂表格结构完全正确。
- SmolVLM 256M 适合生成候选描述，不适合独立承担事实抽取。
- OCR 受控页为英文，不应外推到中文小字号、印章、繁简混排和复杂财务表。

# 自适应 PDF 全链路免费实验

生成时间：2026-07-19T13:06:48.095949+00:00

## 执行结果

- 总页数：52
- 成功页：52
- 失败页：0
- 总墙钟时间：120.532193 秒
- Docling 表格定位召回：8/8
- 受控 12×4 网格精确匹配：True
- RapidOCR 受控扫描文本相似度：1.0
- 受控图示标签召回：RapidOCR=1.0；SmolVLM=0.75
- 布局阶段 GPU 峰值：994.951 MB
- 视觉阶段 GPU 峰值：1126.081 MB

## 路由执行栈

- baseline：PyMuPDF CPU。
- layout：Docling Layout Heron + TableFormer V2，CUDA。
- ocr：RapidOCR PP-OCRv6 small，ONNX Runtime CPU。
- vision：Docling SmolVLM 256M，CUDA；RapidOCR 补充图中文字。

## 解释边界

- 所有模型和虚拟环境均冻结在文章目录；推理阶段强制离线，付费 API 调用为 0。
- SmolVLM 是轻量模型，图示描述可能漏节点或误读箭头；因此不能替代人工复核。
- 表格定位成功不等于复杂表格结构完全正确；公开复杂表格结构未计准确率。
- 表格和 OCR 指标来自定向受控页及人工标注页，不能外推到任意 PDF。
- Tesseract 未安装；本轮以 RapidOCR 为主，不为了增加组件数量而重复 OCR。

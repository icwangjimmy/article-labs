# 全链路 PDF 实渲与输出审计

审计日期：2026-07-19
审计范围：从 20 个升级页预览中抽查 6 页，并对照逐页 Markdown/JSON。

## 抽查记录

| 页面 | 路由 | 实渲观察 | 输出核对 | 结论 |
| --- | --- | --- | --- | --- |
| synthetic-mixed-layout p2 | layout | 12×4 有边框表格，标题和全部单元格清晰 | Docling 输出 12×4，48 个单元格逐项精确匹配 | 通过 |
| synthetic-mixed-layout p3 | vision | SOURCE 分叉到 CHEAP/HEAVY，再汇入 ANSWER | RapidOCR 找回 4/4 标签；SmolVLM 漏掉 ANSWER 且关系描述错误 | 组合输出可用，VLM 单独不通过 |
| synthetic-mixed-layout p5 | ocr | 纯图片页，共标题 1 行和正文 14 行 | RapidOCR 找回 15/15 行，归一化文本相似度 1.0 | 通过 |
| attention-is-all-you-need p6 | layout | 无竖线、4 个数据行的复杂数学表格 | 表格被定位，但 4 个数据行被合并成 1 行 | 定位通过，结构不通过 |
| nist-csf-2.0 p15 | vision | 风险沟通层级图，含 Executives、Managers、Practitioners 等节点 | VLM 抓到大意但重复/错配节点；RapidOCR 提供较完整标签 | 仅适合作为候选描述，需人工复核 |
| nist-csf-2.0 p20 | layout | 彩色 3 列表格，存在跨行单元格 | Docling 输出 22×3，但中部若干分类与标识符发生跨行错配 | 定位通过，结构部分可用 |

## 审计结论

- 页面路由和真实后端执行已经打通，预览没有空白页、裁切或错误页码。
- “表格定位召回 8/8”只表示 Docling 找到了表格区域，不表示复杂表格单元格结构 100% 正确。
- 受控有边框表格和图片型扫描页结果很好；真实无网格数学表格、跨行彩色表格仍需要结构校验。
- SmolVLM 256M 的价值是提供廉价候选描述，不适合独立承担事实抽取。视觉路线应保留 RapidOCR 标签，并把箭头关系交给人工或更强模型复核。

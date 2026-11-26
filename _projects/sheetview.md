---
content_id: sheetview-edge
language: zh
original_language: zh
reader_paths:
  - projects-creation
representative_paths:
  - projects-creation
title: Sheetview · 离线表格查看器
title_zh: Sheetview · 离线表格查看器
title_en: Sheetview · Offline Spreadsheet Viewer
summary_zh: 面向 Microsoft Edge 的个人离线表格查看器，可预览和转换 XLS、XLSX、CSV，按选中列生成图表与 PDF 报告。
summary_en: A personal offline spreadsheet viewer for Microsoft Edge, with XLS, XLSX, and CSV preview and conversion, selected-column charts, and PDF reports.
collection: projects
category: software
permalink: /projects/sheetview/
date: 2026-11-25
excerpt: 面向 Windows 和 macOS 上 Microsoft Edge 的离线表格查看器。安装后可断网打开 XLS、XLSX、CSV，选择数据列生成分析图表并导出 PDF。
tags: [离线工具, 表格, 数据可视化]
toc: false
author_profile: false
comments: false
share: false
sitemap: false
---

[查看源码与发布包](https://github.com/XavierOwen/sheetview-edge) · [下载最新安装包](https://github.com/XavierOwen/sheetview-edge/releases/latest)

Sheetview 是一个面向 Microsoft Edge 的个人表格查看器。将扩展安装到 Windows 或 macOS 上的 Edge 后，解析、转换和绘图所需资源都随扩展提供，可在断网环境中使用。需要先在联网设备上取得源码或发布包，再将扩展文件带到目标设备安装。

它可以打开 XLS、XLSX 和 CSV，浏览工作表、搜索数据并相互转换。选中一至三列后，可生成描述统计和适配字段类型的图表，也可将表格或报告打印为 PDF。格式转换以单元格数据为主；CSV 一次导出一张工作表且不保留电子表格样式，导出 XLS 时受该格式的行列上限约束。

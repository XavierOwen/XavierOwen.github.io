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
summary_zh: 提供网页体验和 Edge 离线扩展的表格查看器，可预览、转换 XLS、XLSX、CSV，并按选中列生成图表与 PDF 报告。文件在浏览器本地处理。
summary_en: A spreadsheet viewer with a web app and an offline Edge extension for XLS, XLSX, and CSV preview, conversion, charts, and PDF reports. Files are processed locally in the browser.
collection: projects
category: software
permalink: /projects/sheetview/
date: 2026-11-25
excerpt: 浏览器本地查看和转换 XLS、XLSX、CSV，支持图表、PDF 和大 CSV 拆分。提供在线体验与 Edge 离线安装包。
tags: [离线工具, 表格, 数据可视化]
toc: false
author_profile: false
comments: false
share: false
sitemap: false
---

[在线体验](https://xavierowen.github.io/sheetview-edge/) · [下载离线版](https://github.com/XavierOwen/sheetview-edge/releases/latest) · [查看源码](https://github.com/XavierOwen/sheetview-edge)

网页打开时需要联网加载程序。选中的表格由浏览器在本机处理，文件不会上传。拆分大 CSV 时推荐使用桌面版 Edge 或 Chrome，并选择一个可写的输出文件夹。离线扩展适用于 Windows 和 macOS 上的 Edge，提前安装后可在全程断网的环境中使用。

它可以打开 XLS、XLSX 和 CSV，浏览工作表、搜索数据并相互转换。选中一至三列后，可生成描述统计和适配字段类型的图表，也可将表格或报告打印为 PDF。格式转换以单元格数据为主；CSV 一次导出一张工作表且不保留电子表格样式，导出 XLS 时受该格式的行列上限约束。

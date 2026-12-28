---
content_id: fcitx5-pinyin-macos
language: zh
original_language: zh
reader_paths:
  - projects-creation
representative_paths:
  - projects-creation
title: 小企鹅拼音 · macOS 本地改进
title_zh: 小企鹅拼音 · macOS 本地改进
title_en: Fcitx5 Pinyin for macOS
summary_zh: 基于 Fcitx5 中文插件改进中英标点与引号、自动记词、简拼排序和键盘笔画筛选，附源码、构建脚本与隔离回归测试。
summary_en: A macOS Fcitx5 Pinyin modification for punctuation and quote direction, phrase learning, abbreviated Pinyin ranking, and keyboard stroke filtering, with source and isolated regression tests.
collection: projects
category: software
permalink: /projects/fcitx5-pinyin-macos/
date: 2026-12-27
excerpt: 为 macOS 小企鹅拼音改进中英标点与引号、词语学习、简拼排序和全键盘选字。
tags: [输入法, macOS, 开源软件]
toc: true
author_profile: false
comments: false
share: false
---

[查看源码与构建说明](https://github.com/XavierOwen/fcitx5-pinyin-macos) · [上游 Fcitx5 中文插件](https://github.com/fcitx/fcitx5-chinese-addons)

## 为什么改这个输入法

输入不常见的姓名时，逐字选过一遍，下次输入简拼仍可能要重新翻找。另一个问题出现在候选窗中。输入拼音后，选词、切换单字和笔画筛选需要在几种操作之间切换。我以 Fcitx5 macOS 0.4.2 为目标，修改当前账户使用的拼音插件，保留官方主程序。

## 中英标点与引号

在中文标点模式下，每按一次键输入一个引号。假设光标右边已有句号。输入 `什么叫“`，切到英文输入 `overcomer`，再切回拼音按双引号键，就会在句号前闭合引号，得到 `什么叫“overcomer”。`。也可以在拼音设置中将新引用的样式改为 `「」` 和 `『』`。

小企鹅的中英文切换可以用左 `Shift`，标点由 `Ctrl+.` 单独切换，例如 `，` 和 `,`。在「全角字符」组件中绑定 `Shift+空格` 后，也可以切换字符宽度，例如 `１` 和 `1`。在拼音模式下按 `Ctrl+'` 或 `Ctrl+Shift+'`，可以临时输入半角 `'` 或 `"`，保留当前设置。

混排时，中文句中的英文单词后可接中文逗号，如 `我在用 GitHub，`。英文词句中的 `hello,` 和 `don't` 仍使用半角标点。

## 自动记词与简拼

- 连续输入完整拼音并选词上屏后，插件记录词语及读音。对于两至八个汉字的词，主动选中的整词可以进入用户词典。
- 简拼和混拼沿用 LibIME 的拼音切分与匹配。插件在候选数量截断前查找已学词，按最近使用顺序将至多两个匹配词排到靠前位置，同时保留手动置顶短语的优先级。
- 三字词用全拼分次上屏时，插件结合当前输入上下文识别连续片段。在同一次运行中重复组成该词两轮，且至少有一次主动选字，才将整词记入词典。
- 输入读音后按 `Control+7`，可以从候选中选择要忘记的词。词库自带的词仍可能继续出现。

用户词典由 LibIME 保存。额外的本地索引记录词语、完整读音和使用顺序，每个拼音首字母最多保留 1024 条。词典与索引的变更延迟约两秒合并写入，学习文件使用仅当前用户可读写的权限。应用标记为密码或敏感字段时，插件跳过学习。

## 用键盘选词和筛选笔画

| 操作 | 按键 |
| --- | --- |
| 在单行候选中移动高亮 | `←`、`→` |
| 打开读音、单字和笔画筛选栏 | `↑` |
| 移动筛选焦点并确认 | `←`、`→`，然后按 `Return` |
| 从单行候选进入笔画栏 | `↑ ← Return`，或按反引号 |
| 在笔画栏添一笔 | 移动焦点后按 `Return`，或直接输入 `h s p n z` |
| 删除最后一笔 | `Backspace` |
| 回到候选并保留笔画筛选 | `Esc` 或 `↑` |

`h s p n z` 分别代表横、竖、撇、捺、折。进入笔画栏时焦点落在横，确认后可以继续添笔。例如输入 `mu`，按反引号，再输入 `hs`，筛选会保留「木」并排除「目」。用空格或数字键选字上屏。

## 实现方式

按下引号键时，`pinyin.cpp` 检查光标左侧当前行的文字，有尚未闭合的引号就输出对应的右引号。应用没有提供周围文字时，插件根据当前输入框内记住的开合状态判断。移动光标后，这个状态可能与实际位置不符。

候选生成由 LibIME 完成。插件读取候选的完整读音，与用户词典和学习索引核对后调整顺序。这样简拼与混拼可以复用引擎已有的匹配能力。

`pinyincandidate.cpp` 让键盘和鼠标共用同一组筛选动作。紧凑候选窗通过辅助文字显示焦点，笔画模式把输入的笔画交给原有筛选逻辑。左右选词则通过 Fcitx 的拼音配置绑定到上一项和下一项。

## 构建与验证

仓库包含插件补丁、构建脚本、安装与回退脚本，以及基于 Fcitx 输入上下文的回归测试。构建针对 Apple Silicon 和 Fcitx5 macOS 0.4.2，需先安装对应的官方中文插件。其他版本需要核对接口并重新构建。

隔离测试使用临时词库与独立配置，禁止测试进程联网，并限制其访问个人目录。公开测试通过 40 项标点检查、36 项按键检查和 33 项记词检查。标点测试覆盖中英切换后的引号方向、混排和缺少周围文字等情况。按键测试覆盖候选移动、笔画连续输入、退格和筛选后的上屏。记词测试覆盖重启、同音词、简拼、混拼、敏感字段和忘词，并加入一万条合成历史检查排序。测试验证引擎收到按键后的行为。VS Code 里的实际输入、各应用中的按键传递和 macOS 候选窗绘制仍需实测。

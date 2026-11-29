"""界面主题 —— 颜色 / 圆角 / 字体 / 定制 CSS。

⚠️ 为什么单独一个文件：
   主题和 CSS 是【纯装饰】，但它们散落在各处会很难调 ——
   集中在这里，想换风格只改这一个文件。

【Gradio 6 的两个坑】
  ① theme / css 不再是 Blocks() 的参数，要传给 demo.launch()
  ② 组件的 class 名带 Svelte 作用域哈希（.message-row.svelte-xxxx），
     所以 CSS 里只能用【不带哈希的那一半】（.message-row）来选
"""
from __future__ import annotations

import gradio as gr

# ── 配色 ────────────────────────────────────────────────
# 靛蓝做主色（沉、稳、不刺眼），石板灰做中性色。
# 理由：这是个"长时间盯着看"的工作型界面，不是消费级产品 ——
#       低饱和 + 一点点暖灰比纯白纯黑舒服。
PRIMARY = gr.themes.colors.indigo
SECONDARY = gr.themes.colors.sky
NEUTRAL = gr.themes.colors.slate

FONT_STACK = [
    "Inter",
    "ui-sans-serif",
    "system-ui",
    "Segoe UI",
    "Microsoft YaHei",  # Windows 中文
    "PingFang SC",  # macOS 中文
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "sans-serif",
]
"""字体栈。⚠️ 前面放英文界面字体，末尾兜底中文 ——
中文一定要有专门的字体，否则 Windows 会用宋体/雅黑默认渲染，很难看。"""


def build_theme() -> gr.Theme:
    """主题：靛蓝主色 + 大圆角 + 舒服的间距。"""
    return gr.themes.Default(
        primary_hue=PRIMARY,
        secondary_hue=SECONDARY,
        neutral_hue=NEUTRAL,
        radius_size=gr.themes.sizes.radius_lg,
        spacing_size=gr.themes.sizes.spacing_md,
        font=FONT_STACK,
        font_mono=["JetBrains Mono", "Cascadia Code", "Consolas", "monospace"],
    )


CSS = """
/* ══════════════════════════════════════════════════════
   DocMind 界面定制
   ══════════════════════════════════════════════════════ */

/* ── 整体：浅色渐变底 + 居中收窄 ── */
.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
    background:
        radial-gradient(1200px 500px at 50% -200px, rgba(99,102,241,.10), transparent 70%),
        linear-gradient(180deg, #f8fafc 0%, #f1f5f9 100%) !important;
    font-family: __FONT_STACK__ !important;
}

/* ── 页头 ── */
#docmind-header {
    padding: 22px 26px 18px;
    border-radius: 18px;
    background: linear-gradient(135deg, #4f46e5 0%, #6366f1 45%, #0ea5e9 100%);
    color: #fff;
    box-shadow: 0 10px 30px -12px rgba(79, 70, 229, .55);
    margin-bottom: 16px;
}
#docmind-header h1 {
    color: #fff !important;
    font-size: 22px !important;
    font-weight: 700 !important;
    letter-spacing: .3px;
    margin: 0 0 6px 0 !important;
}
#docmind-header p {
    color: rgba(255,255,255,.86) !important;
    font-size: 13px !important;
    margin: 0 !important;
}

/* ── 对话区：卡片化 ── */
#docmind-chat {
    border-radius: 18px !important;
    border: 1px solid #e2e8f0 !important;
    box-shadow: 0 8px 28px -18px rgba(15,23,42,.35) !important;
    background: #ffffff !important;
    overflow: hidden !important;
}

/* 消息气泡 */
#docmind-chat .message-wrap {
    border-radius: 16px !important;
    box-shadow: 0 2px 10px -6px rgba(15,23,42,.30) !important;
    transition: box-shadow .18s ease, transform .18s ease;
}
#docmind-chat .message-content {
    line-height: 1.75 !important;
    font-size: 14.5px !important;
}
/* 用户自己的那条：淡蓝底 + 右侧对齐 */
#docmind-chat .message-row.user .message-wrap {
    background: #eef2ff !important;
    border: 1px solid #e0e7ff !important;
}
/* 助手那条：白底 + 细边 */
#docmind-chat .message-row:not(.user) .message-wrap {
    background: #ffffff !important;
    border: 1px solid #eef2f7 !important;
}
/* 决策痕迹那种折叠块（metadata）压扁一点，别抢戏 */
#docmind-chat .message-row:has(.message-buttons) .message-wrap {
    box-shadow: none !important;
    border-style: dashed !important;
}

/* ── 勾选区（微信式多选）── */
#docmind-picker {
    border-radius: 16px !important;
    border: 1px solid #e2e8f0 !important;
    background: #ffffff !important;
    box-shadow: 0 4px 18px -14px rgba(15,23,42,.35) !important;
    padding: 4px 10px !important;
    max-height: 190px;
    overflow-y: auto;
}
#docmind-picker label {
    border-radius: 10px !important;
    padding: 6px 8px !important;
    transition: background .15s ease;
}
#docmind-picker label:hover {
    background: #f1f5f9 !important;
}

/* ── 输入框 ── */
#docmind-chat textarea,
#docmind-chat input[type="text"],
textarea, input[type="text"] {
    border-radius: 14px !important;
    border: 1px solid #dbe3ee !important;
    background: #ffffff !important;
    box-shadow: none !important;
    transition: border-color .15s ease, box-shadow .15s ease;
}
textarea:focus, input[type="text"]:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,.16) !important;
    outline: none !important;
}

/* ── 按钮 ── */
button {
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: transform .12s ease, box-shadow .15s ease, filter .15s ease;
}
button:hover {
    transform: translateY(-1px);
    filter: brightness(1.03);
}
button:active {
    transform: translateY(0);
}
button.primary {
    background: linear-gradient(135deg, #4f46e5, #6366f1) !important;
    border: none !important;
    color: #fff !important;
    box-shadow: 0 6px 18px -8px rgba(79,70,229,.75) !important;
}
button.primary:hover {
    box-shadow: 0 10px 24px -10px rgba(79,70,229,.85) !important;
}
button.stop {
    background: linear-gradient(135deg, #e11d48, #f43f5e) !important;
    border: none !important;
    color: #fff !important;
}

/* ── 标签文字：小一点、淡一点，别抢内容 ── */
.label > span, .block > label > span, span[data-testid="block-label"] {
    font-size: 12px !important;
    color: #64748b !important;
    letter-spacing: .4px;
}

/* ── 状态提示 ──
   ⚠️ 故意【不】给空状态加边框/背景 ——
      空的时候要"看不见"，不然页面上多一个空盒子。 */
#docmind-status {
    border-left: 3px solid #6366f1 !important;
    padding: 2px 0 2px 12px !important;
    background: transparent !important;
    border-radius: 0 !important;
    margin-top: 10px !important;
}

/* ── 上传区：压扁一点，别抢戏 ──
   ⚠️ Gradio 的上传区是【竖排】（图标 + 文字），而且
      .wrap 有 height:100% + min-height:60px + margin:auto ——
      硬改横排会让内容溢出到框外面。
      所以老老实实保持竖排，只做四件事：
        ① 给足高度（gr.File(height=70)）
        ② .wrap 高度改成 auto，别撑破
        ③ 去掉"- 或 -"连接词（少一行）
        ④ 图标缩小 */
#docmind-upload {
    border-radius: 14px !important;
    background: #ffffff !important;
    padding: 0 !important;
    overflow: visible !important;
    border: none !important;
}
#docmind-upload .upload-container {
    border-radius: 14px !important;
    border: 1px dashed #cbd5e1 !important;
    background: #ffffff !important;
    min-height: 0 !important;
    padding: 0 !important;
}
#docmind-upload .wrap {
    flex-direction: column !important;
    min-height: 0 !important;
    height: auto !important;
    margin: 0 !important;
    padding: 8px 8px !important;
    gap: 2px !important;
    font-size: 11.5px !important;
    line-height: 1.45 !important;
    color: #64748b !important;
    text-align: center !important;
    word-break: keep-all !important;   /* 中文别从词中间断行 */
}
#docmind-upload .icon-wrap svg {
    width: 18px !important;
    height: 18px !important;
}
/* "拖放到此处 - 或 - 点击上传" 里的连接词，去掉少一行 */
#docmind-upload .or { display: none !important; }

/* ── 去掉 Gradio 的页脚推广位 ── */
footer, .footer, #footer { display: none !important; }

/* ── 全局排版 ── */
h1, h2, h3 { letter-spacing: .2px; }
.prose, .md p, .md li { line-height: 1.8; }
code {
    background: #eef2f7 !important;
    border-radius: 6px !important;
    padding: 1px 5px !important;
    font-size: 12.5px !important;
}
.prose table, .md table { border-radius: 10px; overflow: hidden; }
"""
"""定制 CSS。

⚠️ 【选器的坑】Gradio 6 的组件 class 带 Svelte 作用域哈希
   （.message-row.svelte-xxxx），所以只能用不带哈希的那一半来选。
   哈希变了样式就失效 —— 所以这里只用【稳定的类名】。
"""


def css() -> str:
    """把字体栈填进 CSS。"""
    stack = ", ".join(f"'{f}'" for f in FONT_STACK)
    return CSS.replace("__FONT_STACK__", stack)

"""Shared rich text rendering and scroll handling."""

from html import escape

from PySide6.QtWidgets import QTextBrowser

from tt_explorer.ui.style import MUTED, SUB, TEXT


def browser():
    view = QTextBrowser()
    view.setOpenLinks(False)
    view.document().setDocumentMargin(15)
    view.document().setDefaultStyleSheet(f"""
        body {{ color: {TEXT}; font-size:13px; }}
        h4 {{ color:{MUTED}; font-size:11px; margin:15px 0 5px; letter-spacing:1px; }}
        td {{ padding:3px 0; }}
        a {{ color:{TEXT}; text-decoration:underline; }}
        p {{ margin:5px 0; }}
        code {{ color:{SUB}; font-size:12px; }}
    """)
    return view


def update_in_place(view, html):
    """Keep the current section in view when expanding or collapsing a list."""
    bar = view.verticalScrollBar()
    offset = bar.value()
    view.setHtml(html)
    bar.setValue(offset)


def table(rows):
    return (
        '<table width="100%" cellspacing="0">'
        + "".join(
            f'<tr><td style="color:{SUB}">{escape(k)}</td><td align="right">{escape(str(v))}</td></tr>'
            for k, v in rows
        )
        + "</table>"
    )

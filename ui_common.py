"""笔记助手与 NLP 研习室的共享控件。"""
import tkinter as tk
from tkinter import ttk

BG = "#f1f5f4"
PAPER = "#ffffff"
INK = "#163037"
MUTED = "#50656b"
LINE = "#d3dfdd"
ACCENT = "#08685b"
TINT = "#dceee8"
ALERT = "#8f411b"
FONT = "Microsoft YaHei UI"

def panel(parent, color=BG, **kw):
    return tk.Frame(parent, bg=color, **kw)


def label(parent, text, size=10, color=INK, bold=False, **kw):
    return tk.Label(parent, text=text, bg=parent["bg"], fg=color,
                    font=(FONT, size, "bold" if bold else "normal"), **kw)


def button(parent, text, action, primary=False):
    return tk.Button(parent, text=text, command=action, bg=ACCENT if primary else PAPER,
                     fg=PAPER if primary else INK, activebackground=TINT,
                     activeforeground=INK, disabledforeground="#809992",
                     highlightthickness=0, relief="flat", borderwidth=0,
                     padx=14, pady=7, cursor="hand2", font=(FONT, 10, "bold"))


def reader(parent):
    box = panel(parent, PAPER)
    box.pack(fill="both", expand=True, padx=6, pady=7)
    area = tk.Text(box, wrap="char", undo=False, bg=PAPER, fg=INK, insertbackground=INK,
                   bd=0, padx=10, pady=6, spacing1=2, spacing3=4, width=1, height=1,
                   font=(FONT, 11), highlightthickness=0, selectbackground="#b6dfd4")
    scroll = ttk.Scrollbar(box, orient="vertical", command=area.yview)
    area.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    area.pack(fill="both", expand=True)
    for tag, col, size, bold in [("title", ACCENT, 11, True), ("small", MUTED, 10, False),
                                  ("answer", INK, 12, False), ("warn", ALERT, 11, True)]:
        area.tag_configure(tag, foreground=col, font=(FONT,size,"bold" if bold else "normal"))
    area.configure(state="disabled")
    return area


def write(box, *rows, append=False):
    box.configure(state="normal")
    if not append:
        box.delete("1.0", "end")
    for text, tag in rows:
        box.insert("end", text, tag)
    box.configure(state="disabled")
    if not append:
        box.yview_moveto(0)

"""Resizable, keyboard-accessible area for controls on smaller displays."""
import tkinter as tk
from tkinter import ttk


def fit_window(window, width, height):
    width = min(width, window.winfo_screenwidth() - 32)
    height = min(height, window.winfo_screenheight() - 90)
    window.geometry(f'{width}x{height}')
    window.minsize(min(width, 600), min(height, 400))


def scroll_panel(parent):
    container = ttk.Frame(parent)
    container.pack(fill='both', expand=True)
    container.rowconfigure(0, weight=1)
    container.columnconfigure(0, weight=1)
    view = tk.Canvas(container, highlightthickness=0, bg='#101823')
    view.grid(row=0, column=0, sticky='nsew')
    for axis, orientation in [('x', 'horizontal'), ('y', 'vertical')]:
        bar = ttk.Scrollbar(container, orient=orientation, command=getattr(view, axis + 'view'))
        bar.grid(row=int(axis == 'x'), column=int(axis == 'y'), sticky='nsew')
        view.configure(**{axis + 'scrollcommand': bar.set})
    content = ttk.Frame(view)
    content.columnconfigure(0, weight=1)
    content.rowconfigure(0, weight=1)
    panel = ttk.Frame(content, padding=10)
    panel.grid(sticky='nsew')
    view.create_window(0, 0, window=content, anchor='nw')

    def resize(event):
        content.columnconfigure(0, minsize=event.width)
        content.rowconfigure(0, minsize=event.height)

    def reveal(event):
        child = event.widget
        if not str(child).startswith(str(panel) + '.'):
            return
        for axis, dim in [('x', 'width'), ('y', 'height')]:
            pos = getattr(child, 'winfo_root' + axis)() - getattr(view, 'winfo_root' + axis)()
            size = getattr(child, 'winfo_' + dim)()
            limit = getattr(view, 'winfo_' + dim)()
            delta = min(pos, 0) if pos < 0 else max(0, pos + size - limit)
            if delta:
                offset = getattr(view, 'canvas' + axis)(0)
                getattr(view, axis + 'view_moveto')((offset + delta) / getattr(panel, 'winfo_' + dim)())

    content.bind('<Configure>', lambda event: view.configure(scrollregion=view.bbox('all')))
    view.bind('<Configure>', resize)
    parent.winfo_toplevel().bind('<FocusIn>', reveal, add='+')
    return panel

"""Edit individual pixels in a 128 × 128 grayscale image."""

import argparse
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk


IMAGE_SIZE = 128
ZOOM_LEVELS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
MARGIN = 20
IMAGE_TYPES = [
    ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.gif *.webp"),
    ("All files", "*.*"),
]


def load_grayscale(path):
    """Read the image at its original size, flattening transparency onto white."""
    with Image.open(path) as source:
        if source.size != (IMAGE_SIZE, IMAGE_SIZE):
            width, height = source.size
            raise ValueError(f"Choose a 128 × 128 image. This file is {width} × {height}.")
        rgba = source.convert("RGBA")
        white = Image.new("RGBA", source.size, "white")
        return Image.alpha_composite(white, rgba).convert("L")


class PixelEditor:
    def __init__(self, root):
        self.root = root
        root.title("128 × 128 Pixel Editor")
        root.geometry("980x760")
        root.minsize(660, 470)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.image = None
        self.path = None
        self.changed = False
        self.selected = set()
        self.zoom_index = ZOOM_LEVELS.index(4)
        self.origin = (0, 0)
        self.photo = None
        self.last_value = ""
        self.value = tk.StringVar()
        self.selection_text = tk.StringVar(value="No pixels selected")
        self.zoom_text = tk.StringVar()
        self.status = tk.StringVar(value="Open an image to start editing.")
        self._build_interface()
        self._show_selection()

    @property
    def zoom(self):
        return ZOOM_LEVELS[self.zoom_index]

    def _build_interface(self):
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        toolbar = ttk.Frame(self.root, padding=(14, 12))
        toolbar.grid(row=0, column=0, sticky="ew")
        ttk.Button(toolbar, text="Open image…", command=self.open_dialog).pack(side="left")
        self.save_button = ttk.Button(toolbar, text="Save As PNG…", command=self.save_as)
        self.save_button.pack(side="left", padx=(8, 20))
        ttk.Separator(toolbar, orient="vertical").pack(side="left", fill="y", padx=(0, 16))
        self.zoom_out = ttk.Button(toolbar, text="−", width=4, command=lambda: self.change_zoom(-1))
        self.zoom_out.pack(side="left")
        ttk.Label(toolbar, textvariable=self.zoom_text, width=6, anchor="center").pack(side="left")
        self.zoom_in = ttk.Button(toolbar, text="+", width=4, command=lambda: self.change_zoom(1))
        self.zoom_in.pack(side="left")

        body = ttk.Frame(self.root, padding=(14, 0))
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        viewport = ttk.Frame(body)
        viewport.grid(row=0, column=0, sticky="nsew")
        viewport.columnconfigure(0, weight=1)
        viewport.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(viewport, background="#202730", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(viewport, orient="vertical", command=self.canvas.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(viewport, orient="horizontal", command=self.canvas.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        self.raster = self.canvas.create_image(0, 0, anchor="nw")
        self.empty_message = self.canvas.create_text(
            0, 0, text="Open a 128 × 128 image", fill="#e2e8f0", font=("TkDefaultFont", 13)
        )
        self.canvas.bind("<Configure>", self._layout_image)
        self.canvas.bind("<Button-1>", self._click)
        self.canvas.bind("<Shift-Button-1>", self._shift_click)
        self.canvas.bind("<MouseWheel>", self._wheel_zoom)
        self.canvas.bind("<Button-4>", lambda event: self._wheel_zoom(event, 1))
        self.canvas.bind("<Button-5>", lambda event: self._wheel_zoom(event, -1))
        self.canvas.bind("<ButtonPress-2>", lambda event: self.canvas.scan_mark(event.x, event.y))
        self.canvas.bind("<B2-Motion>", lambda event: self.canvas.scan_dragto(event.x, event.y, gain=1))

        panel = ttk.Frame(body, padding=(16, 12, 0, 0), width=190)
        panel.grid(row=0, column=1, sticky="new")
        ttk.Label(panel, textvariable=self.selection_text).grid(row=0, column=0, sticky="w", pady=(0, 14))
        ttk.Label(panel, text="Gray value (0–256)").grid(row=1, column=0, sticky="w")
        self.entry = ttk.Entry(panel, width=17, textvariable=self.value)
        self.entry.grid(row=2, column=0, sticky="ew", pady=(5, 8))
        self.entry.bind("<Return>", self._apply_key)
        self.entry.bind("<KP_Enter>", self._apply_key)
        self.apply_button = ttk.Button(panel, text="Apply", command=self.apply_value)
        self.apply_button.grid(row=3, column=0, sticky="ew")
        ttk.Label(panel, text="Click to select a pixel.\nShift-click to add or remove.\nEnter applies the value.\n256 saves as 255 (white).",
                  justify="left").grid(row=4, column=0, sticky="w", pady=(18, 0))
        ttk.Label(self.root, textvariable=self.status, padding=(14, 7)).grid(row=2, column=0, sticky="ew")
        self.root.bind("<Control-o>", lambda _event: self.open_dialog())
        self.root.bind("<Control-s>", lambda _event: self.save_as())
        self._update_controls()

    def _update_controls(self):
        loaded = self.image is not None
        self.save_button.configure(state="normal" if loaded else "disabled")
        self.zoom_out.configure(state="normal" if loaded and self.zoom_index > 0 else "disabled")
        self.zoom_in.configure(state="normal" if loaded and self.zoom_index < len(ZOOM_LEVELS) - 1 else "disabled")
        self.zoom_text.set(f"{self.zoom}×")

    def _layout_image(self, _event=None):
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        self.canvas.coords(self.empty_message, width / 2, height / 2)
        if self.image is None:
            self.canvas.configure(scrollregion=(0, 0, width, height))
            return
        size = IMAGE_SIZE * self.zoom
        region_width = max(width, size + 2 * MARGIN)
        region_height = max(height, size + 2 * MARGIN)
        self.origin = ((region_width - size) // 2, (region_height - size) // 2)
        self.canvas.configure(scrollregion=(0, 0, region_width, region_height))
        self.canvas.coords(self.raster, *self.origin)
        self._draw_overlays()

    def _draw_overlays(self):
        self.canvas.delete("overlay")
        left, top = self.origin
        size = IMAGE_SIZE * self.zoom
        if self.zoom >= 8:
            for index in range(IMAGE_SIZE + 1):
                offset = index * self.zoom
                self.canvas.create_line(left + offset, top, left + offset, top + size,
                                        fill="#66717c", stipple="gray25", tags="overlay")
                self.canvas.create_line(left, top + offset, left + size, top + offset,
                                        fill="#66717c", stipple="gray25", tags="overlay")
        for x, y in self.selected:
            start_x = left + x * self.zoom
            start_y = top + y * self.zoom
            if self.zoom <= 2:
                self.canvas.create_rectangle(start_x, start_y, start_x + self.zoom, start_y + self.zoom,
                                             fill="#39f1ed", width=0, tags="overlay")
            else:
                self.canvas.create_rectangle(start_x, start_y, start_x + self.zoom - 1, start_y + self.zoom - 1,
                                             outline="#39f1ed", tags="overlay")

    def _draw_image(self):
        size = IMAGE_SIZE * self.zoom
        enlarged = self.image.resize((size, size), Image.Resampling.NEAREST)
        self.photo = ImageTk.PhotoImage(enlarged, master=self.canvas)
        self.canvas.itemconfigure(self.raster, image=self.photo)
        self.canvas.itemconfigure(self.empty_message, state="hidden")
        self._layout_image()

    def change_zoom(self, direction, x=None, y=None):
        if self.image is None:
            return
        index = min(max(self.zoom_index + direction, 0), len(ZOOM_LEVELS) - 1)
        if index == self.zoom_index:
            return
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        x = width / 2 if x is None else x
        y = height / 2 if y is None else y
        old_x, old_y = self.origin
        target_x = (self.canvas.canvasx(x) - old_x) / self.zoom
        target_y = (self.canvas.canvasy(y) - old_y) / self.zoom
        self.zoom_index = index
        self._draw_image()
        self._update_controls()
        left, top = self.origin
        size = IMAGE_SIZE * self.zoom
        self.canvas.xview_moveto((left + target_x * self.zoom - x) / max(width, size + 2 * MARGIN))
        self.canvas.yview_moveto((top + target_y * self.zoom - y) / max(height, size + 2 * MARGIN))

    def _wheel_zoom(self, event, direction=None):
        if direction is None:
            direction = 1 if event.delta > 0 else -1
        self.change_zoom(direction, event.x, event.y)
        return "break"

    def _show_selection(self):
        count = len(self.selected)
        if count == 1:
            x, y = next(iter(self.selected))
            self.selection_text.set(f"Pixel x={x}, y={y}")
            self.last_value = str(self.image.getpixel((x, y)))
        else:
            self.selection_text.set(f"{count} pixels selected" if count else "No pixels selected")
            self.last_value = ""
        self.value.set(self.last_value)
        for widget in (self.entry, self.apply_button):
            widget.configure(state="normal" if count else "disabled")

    def _shift_click(self, event):
        return self._click(event, multiple=True)

    def _click(self, event, multiple=False):
        if self.image is None:
            return "break"
        left, top = self.origin
        x = int((self.canvas.canvasx(event.x) - left) // self.zoom)
        y = int((self.canvas.canvasy(event.y) - top) // self.zoom)
        if not (0 <= x < IMAGE_SIZE and 0 <= y < IMAGE_SIZE) or not self._apply_pending():
            return "break"
        pixel = (x, y)
        if multiple:
            self.selected.symmetric_difference_update({pixel})
        else:
            self.selected = {pixel}
        self._show_selection()
        self._draw_overlays()
        if self.selected:
            self.entry.focus_set()
            self.entry.selection_range(0, "end")
        return "break"

    def _apply_key(self, _event):
        self.apply_value()
        return "break"

    def _apply_pending(self):
        return self.value.get() == self.last_value or self.apply_value()

    def apply_value(self):
        if not self.selected:
            return False
        try:
            requested = int(self.value.get())
        except ValueError:
            requested = -1
        if not 0 <= requested <= 256:
            self.status.set("Enter a whole number from 0 to 256.")
            self.entry.focus_set()
            self.entry.selection_range(0, "end")
            return False
        value = min(requested, 255)
        pixels = self.image.load()
        count = 0
        for point in self.selected:
            if pixels[point] != value:
                pixels[point] = value
                count += 1
        if count:
            self.changed = True
            self._draw_image()
        self.status.set(f"Updated {count} of {len(self.selected)} selected pixels to {value}.")
        self._show_selection()
        self.entry.selection_range(0, "end")
        return True

    def open_dialog(self):
        filename = filedialog.askopenfilename(parent=self.root, title="Open a 128 × 128 image",
                                             initialdir=self.path.parent if self.path else None,
                                             filetypes=IMAGE_TYPES)
        if filename:
            self.open_image(Path(filename))

    def open_image(self, path):
        try:
            image = load_grayscale(path)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not open image", str(error), parent=self.root)
            return
        if not self._confirm_discard():
            return
        self.image = image
        self.path = path
        self.changed = False
        self.selected.clear()
        self.zoom_index = ZOOM_LEVELS.index(4)
        self._draw_image()
        self.canvas.xview_moveto(0.0)
        self.canvas.yview_moveto(0.0)
        self._show_selection()
        self._update_controls()
        self.status.set(f"Opened {path.name}  ·  128 × 128 grayscale")

    def save_as(self):
        if self.image is None or not self._apply_pending():
            return False
        filename = filedialog.asksaveasfilename(
            parent=self.root, title="Save image as PNG", initialdir=self.path.parent,
            initialfile=f"{self.path.stem}.png", defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
        )
        if not filename:
            return False
        destination = Path(filename)
        if destination.suffix.lower() != ".png":
            messagebox.showerror("Choose a PNG filename", "Use a filename ending in .png.", parent=self.root)
            return False
        try:
            self.image.save(destination, format="PNG")
        except OSError as error:
            messagebox.showerror("Could not save image", str(error), parent=self.root)
            return False
        self.path = destination
        self.changed = False
        self.status.set(f"Saved {destination.name}  ·  128 × 128 grayscale PNG")
        return True

    def _confirm_discard(self):
        if not self.changed and self.value.get() == self.last_value:
            return True
        choice = messagebox.askyesnocancel("Unsaved changes", "Save your changes before continuing?",
                                            parent=self.root)
        if choice is None:
            return False
        return self.save_as() if choice else True

    def close(self):
        if self._confirm_discard():
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", help="optional image to open on launch")
    args = parser.parse_args()
    root = tk.Tk()
    editor = PixelEditor(root)
    if args.image:
        editor.open_image(args.image)
    root.mainloop()


if __name__ == "__main__":
    main()

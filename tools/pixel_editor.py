"""Rotate, crop, quantize, and edit individual pixels in a 128 × 128 grayscale image."""

import argparse
import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageOps, ImageTk


IMAGE_SIZE = 128
ZOOM_LEVELS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
CROP_ZOOM_LEVELS = (.25, .5, .75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
MARGIN = 20
IMAGE_TYPES = [
    ("PNG and JPEG images", "*.png *.jpg *.jpeg *.jpe *.jfif"),
    ("Image files", "*.png *.jpg *.jpeg *.jpe *.jfif *.bmp *.tif *.tiff *.gif *.webp"),
    ("All files", "*.*"),
]


def read_image(path):
    """Read native pixels and check whether the file can go directly to editing."""
    with path.open("rb") as handle:
        header = handle.read(26)
        with Image.open(handle) as source:
            # Pillow expands 2- and 4-bit grayscale pixels to L on read.
            # PNG's header records the original bit depth and color type.
            gray8 = source.mode == "L" and "transparency" not in source.info
            if source.format == "PNG":
                gray8 = gray8 and header[24:26] == b"\x08\x00"
            image = ImageOps.exif_transpose(source) if source.format == "JPEG" else source.copy()
            return image, gray8 and image.size == (IMAGE_SIZE, IMAGE_SIZE)


def display_pixels(source):
    """Prepare color or grayscale pixels for display against white."""
    if source.mode.startswith("I;16") or source.mode == "I":
        # PNG grayscale samples can span 0–65535. Scale before converting to L.
        gray = source.convert("I").point(lambda value: value * (1 / 257) + .5).convert("L")
        if "transparency" in source.info:
            # Match the transparent sample before rounding it to 8-bit.
            transparent = source.info["transparency"]
            alpha = Image.new("L", source.size)
            alpha.putdata([0 if value == transparent else 255 for value in source.getdata()])
            return Image.composite(gray, Image.new("L", source.size, 255), alpha)
        return gray
    if source.mode in ("L", "RGB") and "transparency" not in source.info:
        return source
    white = Image.new("RGBA", source.size, "white")
    return Image.alpha_composite(white, source.convert("RGBA")).convert("RGB")


def rotated_image(source, clockwise):
    """Return an upright raster with room for every pixel of the rotated image."""
    if clockwise == 0:
        return source
    quarter_turn = {90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180,
                    270: Image.Transpose.ROTATE_90}.get(clockwise)
    if quarter_turn is not None:
        return source.transpose(quarter_turn)
    visible = display_pixels(source)
    fill = 255 if visible.mode == "L" else "white"
    return visible.rotate(-clockwise, Image.Resampling.BICUBIC, expand=True, fillcolor=fill)


def centered_square(size):
    width, height = size
    side = min(size)
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, left + side, top + side


def dragged_square(size, anchor, pointer):
    directions = [1 if finish > start or (finish == start and start < limit) else -1
                  for limit, start, finish in zip(size, anchor, pointer)]
    available = [limit - start if direction > 0 else start
                 for limit, start, direction in zip(size, anchor, directions)]
    side = min(*available, max(abs(finish - start) for start, finish in zip(anchor, pointer)))
    if side == 0:
        return None
    x, y = anchor
    other_x, other_y = x + directions[0] * side, y + directions[1] * side
    return min(x, other_x), min(y, other_y), max(x, other_x), max(y, other_y)


def quantization_palette(width, phase):
    """Map each source value to its bin's midpoint using the experiment's convention."""
    if not 1 <= width <= 256:
        raise ValueError("Bin width must be a whole number from 1 to 256.")
    if not 0 <= phase < width:
        raise ValueError(f"Phase must be from 0 to {width - 1}.")
    if 256 % width and phase not in (0, width - 1):
        raise ValueError(f"For bin width {width}, choose phase 0 or {width - 1}.")
    # Match display_bins in make_animal_face_stimuli. The editor has its own
    # allowed phases for widths that don't divide 256.
    palette = []
    for value in range(256):
        lower = phase + ((value - phase) // width) * width
        upper = lower + width - 1
        palette.append((max(0, lower) + min(255, upper) + 1) // 2)
    return palette


class PixelEditor:
    def __init__(self, root):
        self.root = root
        root.title("128 × 128 Pixel Editor")
        root.geometry("980x760")
        root.minsize(660, 470)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.image = None
        self.path = None
        self.saved_pixels = None
        self.pre_quantized = None
        self.edited_after_quantizing = False
        self.selected = set()
        self.zoom_index = ZOOM_LEVELS.index(4)
        self.crop_fit = 1
        self.crop_source = None
        self.crop_returns_to_editor = False
        self.crop_angle = 0
        self.crop_box = None
        self.crop_anchor = None
        self.crop_move_box = None
        self.crop_preview_pending = False
        self.crop_preview_key = None
        self.bin_settings = (128, 0)
        self.origin = (0, 0)
        self.photo = None
        self.last_value = ""
        self.value = tk.StringVar()
        self.selection_text = tk.StringVar(value="No pixels selected")
        self.crop_text = tk.StringVar()
        self.angle_text = tk.StringVar(value="0")
        self.zoom_text = tk.StringVar()
        self.status = tk.StringVar(value="Open an image to start editing.")
        self._build_interface()
        self._show_selection()

    @property
    def changed(self):
        if self.crop_box is not None:
            if not self.crop_returns_to_editor:
                return False
            return self.crop_source.tobytes() != self.saved_pixels
        return self.image is not None and self.image.tobytes() != self.saved_pixels

    @property
    def zoom(self):
        if self.crop_box is not None:
            return self.crop_fit * CROP_ZOOM_LEVELS[self.zoom_index]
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
        self.canvas.configure(
            xscrollcommand=lambda first, last: self._scrollbar_changed(horizontal, first, last),
            yscrollcommand=lambda first, last: self._scrollbar_changed(vertical, first, last),
        )
        self.raster = self.canvas.create_image(0, 0, anchor="nw")
        self.empty_message = self.canvas.create_text(
            0, 0, text="Open an image", fill="#e2e8f0", font=("TkDefaultFont", 13)
        )
        self.canvas.bind("<Configure>", self._layout_image)
        self.canvas.bind("<Button-1>", self._click)
        self.canvas.bind("<Shift-Button-1>", self._shift_click)
        self.canvas.bind("<B1-Motion>", self._crop_drag)
        self.canvas.bind("<ButtonRelease-1>", self._crop_release)
        self.canvas.bind("<MouseWheel>", self._wheel_zoom)
        self.canvas.bind("<Button-4>", lambda event: self._wheel_zoom(event, 1))
        self.canvas.bind("<Button-5>", lambda event: self._wheel_zoom(event, -1))
        self.canvas.bind("<ButtonPress-2>", lambda event: self.canvas.scan_mark(event.x, event.y))
        self.canvas.bind("<B2-Motion>", lambda event: self.canvas.scan_dragto(event.x, event.y, gain=1))

        inspector = ttk.Frame(body, padding=(16, 12, 0, 0))
        inspector.grid(row=0, column=1, sticky="new")
        self.edit_panel = panel = ttk.Frame(inspector)
        panel.grid(row=0, column=0, sticky="new")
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
        self.quantize_button = ttk.Button(panel, text="Quantize…", command=self.open_quantize)
        self.quantize_button.grid(row=5, column=0, sticky="ew", pady=(20, 0))
        self.undo_button = ttk.Button(panel, text="Undo Quantization (Ctrl+Z)", command=self.undo_quantization)
        self.undo_button.grid(row=6, column=0, sticky="ew", pady=(6, 0))
        self.crop_button = ttk.Button(panel, text="Crop / Rotate…", command=self.open_crop)
        self.crop_button.grid(row=7, column=0, sticky="ew", pady=(6, 0))

        self.crop_panel = panel = ttk.Frame(inspector)
        panel.grid(row=0, column=0, sticky="new")
        rotate = ttk.Frame(panel)
        rotate.grid(row=0, column=0, sticky="ew", pady=(0, 16))
        ttk.Button(rotate, text="Left 90°", command=lambda: self.rotate_crop(self.crop_angle - 90)).grid(
            row=0, column=0, sticky="ew", padx=(0, 5)
        )
        ttk.Button(rotate, text="Right 90°", command=lambda: self.rotate_crop(self.crop_angle + 90)).grid(
            row=0, column=1, sticky="ew"
        )
        ttk.Label(rotate, text="Angle (° clockwise)").grid(row=1, columnspan=2, sticky="w", pady=(8, 4))
        angle = ttk.Entry(rotate, textvariable=self.angle_text, width=9)
        angle.grid(row=2, column=0, sticky="ew", padx=(0, 5))
        angle.bind("<Return>", self._rotate_angle_key)
        ttk.Button(rotate, text="Rotate", command=self._apply_crop_angle).grid(row=2, column=1, sticky="ew")

        ttk.Label(panel, text="Square crop").grid(row=1, column=0, sticky="w", pady=(0, 8))
        ttk.Label(panel, textvariable=self.crop_text, justify="left").grid(row=2, column=0, sticky="w")
        ttk.Button(panel, text="Crop and Compress", command=self.crop_and_compress).grid(
            row=3, column=0, sticky="ew", pady=(12, 6)
        )
        ttk.Button(panel, text="Reset square", command=self._reset_crop).grid(row=4, column=0, sticky="ew")
        self.cancel_crop_button = ttk.Button(panel, text="Cancel", command=self.cancel_crop)
        self.cancel_crop_button.grid(row=5, column=0, sticky="ew", pady=(6, 0))
        ttk.Label(panel, text="Drag to draw a square.\nShift-drag inside to move it.\nScroll to zoom.",
                  justify="left").grid(row=6, column=0, sticky="w", pady=(16, 0))
        ttk.Label(self.root, textvariable=self.status, padding=(14, 7)).grid(row=2, column=0, sticky="ew")
        self.root.bind("<Control-o>", lambda _event: self.open_dialog())
        self.root.bind("<Control-s>", lambda _event: self.save_as())
        self.root.bind("<Control-z>", self._undo_quantization_key)
        self._update_controls()

    def _update_controls(self):
        loaded = self.image is not None
        cropping = self.crop_box is not None
        editing = loaded and not cropping
        levels = CROP_ZOOM_LEVELS if cropping else ZOOM_LEVELS
        self.save_button.configure(state="normal" if editing else "disabled")
        self.quantize_button.configure(state="normal" if editing else "disabled")
        self.crop_button.configure(state="normal" if editing else "disabled")
        self.undo_button.configure(state="normal" if editing and self.pre_quantized is not None else "disabled")
        self.zoom_out.configure(state="normal" if loaded and self.zoom_index > 0 else "disabled")
        self.zoom_in.configure(state="normal" if loaded and self.zoom_index < len(levels) - 1 else "disabled")
        self.zoom_text.set(f"{self.zoom:.1%}" if cropping else f"{self.zoom}×")
        if cropping:
            self.edit_panel.grid_remove()
            self.crop_panel.grid()
            if self.crop_returns_to_editor:
                self.cancel_crop_button.grid()
            else:
                self.cancel_crop_button.grid_remove()
        else:
            self.crop_panel.grid_remove()
            self.edit_panel.grid()

    def _display_size(self):
        return tuple(max(1, round(size * self.zoom)) for size in self.image.size)

    def _region_size(self, width, height):
        display_width, display_height = self._display_size()
        return max(width, display_width + 2 * MARGIN), max(height, display_height + 2 * MARGIN)

    def _scrollbar_changed(self, scrollbar, first, last):
        scrollbar.set(first, last)
        self._schedule_crop_preview()

    def _layout_image(self, _event=None):
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        self.canvas.coords(self.empty_message, width / 2, height / 2)
        if self.image is None:
            self.canvas.configure(scrollregion=(0, 0, width, height))
            return
        display_width, display_height = self._display_size()
        region_width, region_height = self._region_size(width, height)
        self.origin = ((region_width - display_width) // 2, (region_height - display_height) // 2)
        self.canvas.configure(scrollregion=(0, 0, region_width, region_height))
        if self.crop_box is None:
            self.canvas.coords(self.raster, *self.origin)
        self._schedule_crop_preview()
        self._draw_overlays()

    def _schedule_crop_preview(self):
        if self.crop_box is not None and not self.crop_preview_pending:
            self.crop_preview_pending = True
            self.canvas.after_idle(self._draw_crop_preview)

    def _draw_crop_preview(self):
        """Scale only the visible part of the source, even at high zoom."""
        self.crop_preview_pending = False
        if self.crop_box is None:
            return
        left, top = self.origin
        width, height = self._display_size()
        view_left = int(self.canvas.canvasx(0))
        view_top = int(self.canvas.canvasy(0))
        x0, y0 = max(left, view_left), max(top, view_top)
        x1 = min(left + width, view_left + self.canvas.winfo_width())
        y1 = min(top + height, view_top + self.canvas.winfo_height())
        if x1 <= x0 or y1 <= y0:
            return
        key = (left, top, width, height, x0, y0, x1, y1)
        if key == self.crop_preview_key:
            return
        scale_x, scale_y = self.image.width / width, self.image.height / height
        box = ((x0 - left) * scale_x, (y0 - top) * scale_y,
               min(self.image.width, (x1 - left) * scale_x),
               min(self.image.height, (y1 - top) * scale_y))
        tile = self.image.resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST, box=box)
        self.photo = ImageTk.PhotoImage(display_pixels(tile), master=self.canvas)
        self.canvas.itemconfigure(self.raster, image=self.photo)
        self.canvas.coords(self.raster, x0, y0)
        self.crop_preview_key = key

    def _draw_overlays(self):
        self.canvas.delete("overlay")
        left, top = self.origin
        if self.crop_box is not None:
            x0, y0, x1, y1 = self.crop_box
            width, height = self._display_size()
            scale_x, scale_y = width / self.image.width, height / self.image.height
            corners = (left + x0 * scale_x, top + y0 * scale_y, left + x1 * scale_x, top + y1 * scale_y)
            self.canvas.create_rectangle(*corners, outline="#101820", width=4, tags="overlay")
            self.canvas.create_rectangle(*corners, outline="#39f1ed", width=2, tags="overlay")
            self.crop_text.set(f"{x1 - x0} × {y1 - y0} source pixels\nTop left: x={x0}, y={y0}")
            return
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
        self.canvas.itemconfigure(self.empty_message, state="hidden")
        if self.crop_box is None:
            enlarged = self.image.resize(self._display_size(), Image.Resampling.NEAREST)
            self.photo = ImageTk.PhotoImage(enlarged, master=self.canvas)
            self.canvas.itemconfigure(self.raster, image=self.photo)
        self._layout_image()

    def change_zoom(self, direction, x=None, y=None):
        if self.image is None:
            return
        levels = CROP_ZOOM_LEVELS if self.crop_box is not None else ZOOM_LEVELS
        index = min(max(self.zoom_index + direction, 0), len(levels) - 1)
        if index == self.zoom_index:
            return
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        x = width / 2 if x is None else x
        y = height / 2 if y is None else y
        old_x, old_y = self.origin
        old_width, old_height = self._display_size()
        target_x = (self.canvas.canvasx(x) - old_x) / old_width
        target_y = (self.canvas.canvasy(y) - old_y) / old_height
        self.zoom_index = index
        self._draw_image()
        self._update_controls()
        left, top = self.origin
        display_width, display_height = self._display_size()
        region_width, region_height = self._region_size(width, height)
        self.canvas.xview_moveto((left + target_x * display_width - x) / region_width)
        self.canvas.yview_moveto((top + target_y * display_height - y) / region_height)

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
        if self.crop_box is not None:
            x, y = self._crop_position(event)
            left, top, right, bottom = self.crop_box
            if multiple and not (left <= x < right and top <= y < bottom):
                return "break"
            self.crop_anchor = (x, y)
            self.crop_move_box = self.crop_box if multiple else None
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

    def _crop_position(self, event):
        left, top = self.origin
        width, height = self._display_size()
        x = round((self.canvas.canvasx(event.x) - left) * self.image.width / width)
        y = round((self.canvas.canvasy(event.y) - top) * self.image.height / height)
        return max(0, min(x, self.image.width)), max(0, min(y, self.image.height))

    def _crop_drag(self, event):
        if self.crop_anchor is None:
            return
        x, y = self._crop_position(event)
        if self.crop_move_box is None:
            box = dragged_square(self.image.size, self.crop_anchor, (x, y))
            if box is not None:
                self.crop_box = box
        else:
            left, top, right, bottom = self.crop_move_box
            dx = max(-left, min(x - self.crop_anchor[0], self.image.width - right))
            dy = max(-top, min(y - self.crop_anchor[1], self.image.height - bottom))
            self.crop_box = (left + dx, top + dy, right + dx, bottom + dy)
        self._draw_overlays()

    def _crop_release(self, event):
        if self.crop_anchor is not None:
            self._crop_drag(event)
            self.crop_anchor = None
            self.crop_move_box = None

    def _reset_crop(self):
        if self.crop_box is not None:
            self.crop_box = centered_square(self.image.size)
            self._draw_overlays()

    def open_crop(self):
        if self.image is None or self.crop_box is not None or not self._apply_pending():
            return
        self._begin_crop(returns_to_editor=True)
        self.status.set("Rotate the image and draw a square, then choose Crop and Compress.")

    def _begin_crop(self, *, returns_to_editor):
        self.crop_source = self.image
        self.crop_returns_to_editor = returns_to_editor
        self.crop_angle = 0
        self.angle_text.set("0")
        self._fit_crop_view()

    def _fit_crop_view(self):
        self.crop_box = centered_square(self.image.size)
        self.crop_anchor = None
        self.crop_move_box = None
        self.crop_preview_key = None
        self.zoom_index = CROP_ZOOM_LEVELS.index(1)
        self.crop_fit = min(1, max(1, self.canvas.winfo_width() - 2 * MARGIN) / self.image.width,
                            max(1, self.canvas.winfo_height() - 2 * MARGIN) / self.image.height)
        self._reset_view()

    def _rotate_angle_key(self, _event):
        self._apply_crop_angle()
        return "break"

    def _apply_crop_angle(self):
        try:
            angle = float(self.angle_text.get())
        except ValueError:
            angle = math.nan
        if not math.isfinite(angle):
            self.status.set("Enter an angle in degrees, such as 15 or -15.")
            return
        self.rotate_crop(angle)

    def rotate_crop(self, angle):
        if self.crop_box is None:
            return
        angle %= 360
        shown = angle if angle <= 180 else angle - 360
        self.angle_text.set(f"{shown:.8g}")
        if angle == self.crop_angle:
            return
        self.image = rotated_image(self.crop_source, angle)
        self.crop_angle = angle
        self._fit_crop_view()
        self.status.set(f"Rotation {shown:.8g}° clockwise. Draw a square to crop.")

    def cancel_crop(self):
        if not self.crop_returns_to_editor:
            return
        self.image = self.crop_source
        self._leave_crop()
        self.status.set("Returned to pixel editing.")

    def _leave_crop(self):
        self.crop_source = None
        self.crop_returns_to_editor = False
        self.crop_box = None
        self.crop_anchor = None
        self.crop_move_box = None
        self.zoom_index = ZOOM_LEVELS.index(4)
        self._reset_view()

    def crop_and_compress(self):
        if self.crop_box is None:
            return
        patch = display_pixels(self.image.crop(self.crop_box)).convert("L")
        self.image = patch.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
        if self.pre_quantized is not None and self.image.tobytes() != self.crop_source.tobytes():
            self.edited_after_quantizing = True
        self._leave_crop()
        self.status.set("Cropped to 128 × 128 grayscale. Select pixels to edit or choose Quantize.")

    def open_quantize(self):
        if self.image is None or self.crop_box is not None or not self._apply_pending():
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Quantize grayscale")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        panel = ttk.Frame(dialog, padding=16)
        panel.grid()
        width, phase = (tk.StringVar(master=dialog, value=str(value)) for value in self.bin_settings)
        phase_hint = tk.StringVar(master=dialog)
        error = tk.StringVar(master=dialog)
        ttk.Label(panel, text="Bin width (1–256)").grid(row=0, column=0, sticky="w", padx=(0, 12))
        width_field = ttk.Spinbox(panel, from_=1, to=256, width=10, textvariable=width)
        width_field.grid(row=0, column=1, sticky="e")
        ttk.Label(panel, text="Phase").grid(row=1, column=0, sticky="w")
        phase_field = ttk.Spinbox(panel, width=10, textvariable=phase)
        phase_field.grid(row=1, column=1, sticky="e", pady=(8, 0))
        ttk.Label(panel, textvariable=phase_hint).grid(row=2, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Label(panel, text="At phase 32, the first bin contains values 0–31.",
                  wraplength=280).grid(row=3, columnspan=2, sticky="w", pady=(5, 0))
        ttk.Label(panel, textvariable=error, foreground="#a02530", wraplength=280).grid(
            row=4, columnspan=2, sticky="w", pady=(8, 0)
        )

        def update_phases(*_):
            try:
                bin_width = int(width.get())
            except ValueError:
                bin_width = 0
            if not 1 <= bin_width <= 256:
                phase_hint.set("Set a bin width from 1 to 256.")
                phase_field.configure(state="disabled")
            elif 256 % bin_width:
                choices = (0, bin_width - 1)
                phase_hint.set(f"Allowed phases are 0 and {bin_width - 1}.")
                phase_field.configure(values=choices, state="readonly")
                if phase.get() not in tuple(map(str, choices)):
                    phase.set("0")
            else:
                phase_hint.set(f"Allowed phases are 0–{bin_width - 1}.")
                phase_field.configure(values=(), from_=0, to=bin_width - 1, state="normal")
                try:
                    current_phase = int(phase.get())
                except ValueError:
                    current_phase = -1
                if not 0 <= current_phase < bin_width:
                    phase.set("0")

        def apply(_event=None):
            try:
                settings = (int(width.get()), int(phase.get()))
            except ValueError:
                error.set("Enter whole numbers for bin width and phase.")
                return
            try:
                self.quantize(*settings)
            except ValueError as exc:
                error.set(str(exc))
                return
            dialog.destroy()

        ttk.Button(panel, text="Cancel", command=dialog.destroy).grid(row=5, column=0, sticky="e", pady=(8, 0))
        ttk.Button(panel, text="Quantize", command=apply).grid(row=5, column=1, sticky="e", pady=(8, 0))
        width.trace_add("write", update_phases)
        update_phases()
        dialog.bind("<Return>", apply)
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.grab_set()
        width_field.focus_set()
        width_field.selection_range(0, "end")

    def quantize(self, width, phase):
        palette = quantization_palette(width, phase)
        result = self.image.point(palette)
        self.bin_settings = (width, phase)
        if result.tobytes() != self.image.tobytes():
            if self.pre_quantized is None:
                self.pre_quantized = self.image.copy()
            self.image = result
            self._draw_image()
            self._update_controls()
        self._show_selection()
        levels = len(result.getcolors())
        self.status.set(f"Quantized to {levels} gray levels  ·  Width {width}  ·  Phase {phase}")

    def _undo_quantization_key(self, _event):
        if self.crop_box is None and self.pre_quantized is not None:
            self.undo_quantization()
            return "break"

    def undo_quantization(self):
        if self.crop_box is not None or self.pre_quantized is None:
            return
        if self.edited_after_quantizing or self.value.get() != self.last_value:
            if not messagebox.askyesno("Restore pre-quantized image?",
                                       "This will also discard edits made after quantizing.",
                                       parent=self.root):
                return
        self.image = self.pre_quantized
        self.pre_quantized = None
        self.edited_after_quantizing = False
        self._draw_image()
        self._show_selection()
        self._update_controls()
        self.status.set("Restored the grayscale image from before quantization.")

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
            if self.pre_quantized is not None:
                self.edited_after_quantizing = True
            self._draw_image()
        self.status.set(f"Updated {count} of {len(self.selected)} selected pixels to {value}.")
        self._show_selection()
        self.entry.selection_range(0, "end")
        return True

    def open_dialog(self):
        filename = filedialog.askopenfilename(parent=self.root, title="Open an image",
                                             initialdir=self.path.parent if self.path else None,
                                             filetypes=IMAGE_TYPES)
        if filename:
            self.open_image(Path(filename))

    def open_image(self, path):
        try:
            image, ready = read_image(path)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            messagebox.showerror("Could not open image", str(error), parent=self.root)
            return
        if not self._confirm_discard():
            return
        self.root.update_idletasks()
        self.image = image
        self.path = path
        self.saved_pixels = image.tobytes() if ready else None
        self.pre_quantized = None
        self.edited_after_quantizing = False
        if ready:
            self._leave_crop()
            self.status.set(f"Opened {path.name}  ·  128 × 128 grayscale")
        else:
            self._begin_crop(returns_to_editor=False)
            self.status.set(f"Opened {path.name}  ·  {image.width} × {image.height}  ·  Choose a square to crop")

    def _reset_view(self):
        self.selected.clear()
        self._show_selection()
        self._update_controls()
        self._draw_image()
        self.canvas.xview_moveto(0.0)
        self.canvas.yview_moveto(0.0)

    def save_as(self):
        if self.image is None or self.crop_box is not None or not self._apply_pending():
            return False
        return self._save_image(self.image)

    def _save_image(self, image):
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
            image.save(destination, format="PNG")
        except OSError as error:
            messagebox.showerror("Could not save image", str(error), parent=self.root)
            return False
        self.path = destination
        self.saved_pixels = image.tobytes()
        self.status.set(f"Saved {destination.name}  ·  128 × 128 grayscale PNG")
        return True

    def _confirm_discard(self):
        if not self.changed and self.value.get() == self.last_value:
            return True
        choice = messagebox.askyesnocancel("Unsaved changes", "Save your changes before continuing?",
                                            parent=self.root)
        if choice is None:
            return False
        if not choice:
            return True
        if self.crop_returns_to_editor:
            return self._save_image(self.crop_source)
        return self.save_as()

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

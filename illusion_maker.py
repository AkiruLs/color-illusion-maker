import ctypes
import io
import os
import sys
import tkinter as tk
from tkinter import filedialog, ttk, messagebox, colorchooser
import numpy as np
from PIL import Image, ImageDraw, ImageTk, ImageGrab

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except ImportError:
    HAS_DND = False


PRESETS = [
    "Мягкий фильтр (Screen)",
    "Вертикальные полосы",
    "Горизонтальные полосы",
    "Шум / Точки (Дизеринг)",
    "Чистый фильтр (Multiply)",
]


def apply_illusion(
    img: Image.Image,
    target_rgb: tuple[int, int, int],
    preset: str,
    strength: float,
) -> tuple[Image.Image, str]:
    """Применяет выбранный пресет цветовой иллюзии к изображению.

    Размер полос и зерна шума масштабируется относительно разрешения картинки,
    чтобы эффект выглядел одинаково на любых размерах изображений.
    """
    rgba = img.convert("RGBA")
    rgba_arr = np.array(rgba, dtype=np.float32)
    arr = rgba_arr[:, :, :3]
    alpha_ch = rgba_arr[:, :, 3]
    has_alpha = bool(np.any(alpha_ch < 255.0))
    h, w, _ = arr.shape
    base_dim = max(w, h)

    target = np.array(target_rgb, dtype=np.float32)
    # Комплементарный (противоположный) цвет, растянутый до полной насыщенности,
    # чтобы даже при выборе бледного оттенка пипеткой иллюзия работала сильно
    comp = 255.0 - target
    if comp.max() > comp.min():
        comp = (comp - comp.min()) / (comp.max() - comp.min()) * 255.0
    comp_norm = comp / 255.0

    if preset == "Мягкий фильтр (Screen)":
        alpha = np.clip(strength, 0.0, 1.0)
        dark = arr * comp_norm
        screen = 255.0 - (255.0 - arr) * (255.0 - comp) / 255.0
        result = dark * (1.0 - alpha) + screen * alpha
        info = f"Мягкий фильтр: от тёмного (Multiply) к светлому (Screen), целевой цвет RGB{target_rgb} подавлен."

    elif preset in ("Вертикальные полосы", "Горизонтальные полосы", "Шум / Точки (Дизеринг)"):
        # Светлый слой: осветлённое изображение с комплементарным цветом (без примеси запрещённого цвета)
        light = 255.0 - (255.0 - arr) * (255.0 - comp) / 255.0

        # Тёмный слой: умножение на комплементарный цвет (убирает выбранный цвет)
        dark = arr * comp_norm

        # Масштабируем размер полос/зерна относительно размера картинки
        # При strength=0.1..0.95 размер от ~0.15% до ~2.5% от большей стороны
        scale_px = max(1, int(round(base_dim * (0.0015 + strength * 0.02))))

        if preset == "Вертикальные полосы":
            mask = ((np.arange(w) // scale_px) % 2) == 0
            result = dark.copy()
            result[:, mask, :] = light[:, mask, :]
            info = f"Вертикальные полосы (шаг {scale_px} px для {w}x{h})."

        elif preset == "Горизонтальные полосы":
            mask = ((np.arange(h) // scale_px) % 2) == 0
            result = dark.copy()
            result[mask, :, :] = light[mask, :, :]
            info = f"Горизонтальные полосы (шаг {scale_px} px для {w}x{h})."

        else:
            # Мелкий шум от 1 px и выше, плавно регулируется ползунком
            grain = max(1, int(round((1.0 + strength * 6.0) * max(1.0, base_dim / 1000.0))))
            gh = max(1, (h + grain - 1) // grain)
            gw = max(1, (w + grain - 1) // grain)
            rng = np.random.default_rng(42)
            small_mask = rng.random((gh, gw)) < 0.5
            mask = np.repeat(np.repeat(small_mask, grain, axis=0), grain, axis=1)[:h, :w]
            result = dark.copy()
            result[mask, :] = light[mask, :]
            info = f"Шум (зерно {grain} px для {w}x{h})."

    else:  # Чистый фильтр (Multiply)
        result = arr * comp_norm
        info = f"Чистый фильтр (Multiply): целевой цвет RGB{target_rgb} полностью убран."

    rgb_u8 = np.clip(result, 0, 255).astype(np.uint8)
    if has_alpha:
        out_arr = np.dstack([rgb_u8, alpha_ch.astype(np.uint8)])
        out_img = Image.fromarray(out_arr, mode="RGBA")
    else:
        out_img = Image.fromarray(rgb_u8, mode="RGB")
    return out_img, info


def render_color_callouts(
    img: Image.Image,
    points: list[tuple[float, float]],
    sides: list[str] | None = None,
    line_scale: float = 1.0,
    bar_scale: float = 1.0,
) -> tuple[Image.Image, list[tuple[int, int, int, int, tuple[float, float]]]]:
    """Добавляет белые поля с прямоугольниками и полосками к выбранным точкам.

    Возвращает (новое_изображение, список_прямоугольников_для_клика: (x0, y0, x1, y1, point)).
    """
    if not points:
        return img, []
    from PIL import ImageDraw

    if not sides:
        sides = ["bottom"]

    w, h = img.size
    bar_h = max(24, int(round(h * 0.14 * bar_scale)))
    bar_w = max(24, int(round(w * 0.14 * bar_scale)))

    # Распределяем каждую точку на ближайшую разрешённую сторону
    buckets: dict[str, list[tuple[float, float]]] = {s: [] for s in sides}
    for pt in points:
        nx, ny = pt
        dists = {
            "top": ny,
            "bottom": 1.0 - ny,
            "left": nx,
            "right": 1.0 - nx,
        }
        best_side = min(sides, key=lambda s: dists[s])
        buckets[best_side].append(pt)

    m_top = bar_h if buckets.get("top") else 0
    m_bot = bar_h if buckets.get("bottom") else 0
    m_left = bar_w if buckets.get("left") else 0
    m_right = bar_w if buckets.get("right") else 0

    new_w = w + m_left + m_right
    new_h = h + m_top + m_bot
    if img.mode == "RGBA":
        canvas_img = Image.new("RGBA", (new_w, new_h), (255, 255, 255, 255))
        canvas_img.paste(img, (m_left, m_top))
    else:
        canvas_img = Image.new("RGB", (new_w, new_h), (255, 255, 255))
        canvas_img.paste(img, (m_left, m_top))
    draw = ImageDraw.Draw(canvas_img)

    hit_boxes: list[tuple[int, int, int, int, tuple[float, float]]] = []

    def draw_h_side(side_name: str, pts: list[tuple[float, float]]):
        if not pts:
            return
        n = len(pts)
        slot_w = w / n
        pad = max(2, min(int(round(bar_h * 0.14)), int(slot_w * 0.15)))
        lw = max(2, min(int(round(w * 0.014 * line_scale)), max(2, int(slot_w * 0.25))))
        sorted_pts = sorted(pts, key=lambda p: p[0])

        for i, pt in enumerate(sorted_pts):
            nx, ny = pt
            px = m_left + max(0, min(w - 1, int(round(nx * (w - 1)))))
            py = m_top + max(0, min(h - 1, int(round(ny * (h - 1)))))
            color = img.getpixel((px - m_left, py - m_top))

            rx0 = m_left + int(round(i * slot_w + pad))
            rx1 = m_left + int(round((i + 1) * slot_w - pad))
            if side_name == "bottom":
                ry0 = m_top + h + pad
                ry1 = m_top + h + bar_h - pad
                edge_y = m_top + h
                step_y = edge_y + max(2, int(pad * (0.3 + 0.5 * ((i % 3) / 2.0))))
                target_y = ry0
            else:
                ry0 = pad
                ry1 = bar_h - pad
                edge_y = m_top
                step_y = edge_y - max(2, int(pad * (0.3 + 0.5 * ((i % 3) / 2.0))))
                target_y = ry1

            if rx1 > rx0 and ry1 > ry0:
                draw.rectangle([rx0, ry0, rx1, ry1], fill=color)
                hit_boxes.append((rx0, ry0, rx1, ry1, pt))

            lx0, lx1 = max(0, px - lw // 2), min(new_w - 1, px + lw // 2)
            if rx0 <= px <= rx1:
                y_a, y_b = min(py, target_y), max(py, target_y)
                draw.rectangle([lx0, y_a, lx1, y_b], fill=color)
            else:
                rcx = (rx0 + rx1) // 2
                y_a, y_b = min(py, step_y), max(py, step_y)
                draw.rectangle([lx0, y_a, lx1, y_b], fill=color)
                hx0, hx1 = max(0, min(px, rcx) - lw // 2), min(new_w - 1, max(px, rcx) + lw // 2)
                draw.rectangle([hx0, step_y - lw // 2, hx1, step_y + lw // 2], fill=color)
                cx0, cx1 = max(0, rcx - lw // 2), min(new_w - 1, rcx + lw // 2)
                y_c, y_d = min(step_y, target_y), max(step_y, target_y)
                draw.rectangle([cx0, y_c, cx1, y_d], fill=color)

    def draw_v_side(side_name: str, pts: list[tuple[float, float]]):
        if not pts:
            return
        n = len(pts)
        slot_h = h / n
        pad = max(2, min(int(round(bar_w * 0.14)), int(slot_h * 0.15)))
        lw = max(2, min(int(round(h * 0.014 * line_scale)), max(2, int(slot_h * 0.25))))
        sorted_pts = sorted(pts, key=lambda p: p[1])

        for i, pt in enumerate(sorted_pts):
            nx, ny = pt
            px = m_left + max(0, min(w - 1, int(round(nx * (w - 1)))))
            py = m_top + max(0, min(h - 1, int(round(ny * (h - 1)))))
            color = img.getpixel((px - m_left, py - m_top))

            ry0 = m_top + int(round(i * slot_h + pad))
            ry1 = m_top + int(round((i + 1) * slot_h - pad))
            if side_name == "right":
                rx0 = m_left + w + pad
                rx1 = m_left + w + bar_w - pad
                edge_x = m_left + w
                step_x = edge_x + max(2, int(pad * (0.3 + 0.5 * ((i % 3) / 2.0))))
                target_x = rx0
            else:
                rx0 = pad
                rx1 = bar_w - pad
                edge_x = m_left
                step_x = edge_x - max(2, int(pad * (0.3 + 0.5 * ((i % 3) / 2.0))))
                target_x = rx1

            if rx1 > rx0 and ry1 > ry0:
                draw.rectangle([rx0, ry0, rx1, ry1], fill=color)
                hit_boxes.append((rx0, ry0, rx1, ry1, pt))

            ly0, ly1 = max(0, py - lw // 2), min(new_h - 1, py + lw // 2)
            if ry0 <= py <= ry1:
                x_a, x_b = min(px, target_x), max(px, target_x)
                draw.rectangle([x_a, ly0, x_b, ly1], fill=color)
            else:
                rcy = (ry0 + ry1) // 2
                x_a, x_b = min(px, step_x), max(px, step_x)
                draw.rectangle([x_a, ly0, x_b, ly1], fill=color)
                hy0, hy1 = max(0, min(py, rcy) - lw // 2), min(new_h - 1, max(py, rcy) + lw // 2)
                draw.rectangle([step_x - lw // 2, hy0, step_x + lw // 2, hy1], fill=color)
                cy0, cy1 = max(0, rcy - lw // 2), min(new_h - 1, rcy + lw // 2)
                x_c, x_d = min(step_x, target_x), max(step_x, target_x)
                draw.rectangle([x_c, cy0, x_d, cy1], fill=color)

    draw_h_side("top", buckets.get("top", []))
    draw_h_side("bottom", buckets.get("bottom", []))
    draw_v_side("left", buckets.get("left", []))
    draw_v_side("right", buckets.get("right", []))

    return canvas_img, hit_boxes


class IllusionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Генератор цветовых иллюзий")
        self.root.geometry("1280x820")
        self.root.minsize(1100, 640)
        self.root.option_add("*Font", ("Segoe UI", 10))

        self.orig_image: Image.Image | None = None
        self.preview_src: Image.Image | None = None
        self.result_preview: Image.Image | None = None
        self.preview_tk: ImageTk.PhotoImage | None = None
        self.target_rgb: tuple[int, int, int] = (255, 0, 0)  # По умолчанию красный
        self.zoom_factor: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self._drag_start: tuple[int, int] | None = None
        self.eyedropper_active: bool = False
        self.callout_mode: bool = False
        self.callout_points: list[tuple[float, float]] = []
        self.callout_hitboxes: list[tuple[int, int, int, int, tuple[float, float]]] = []
        self.auto_count_var = tk.IntVar(value=3)
        self.line_size_var = tk.IntVar(value=3)
        self.bar_size_var = tk.IntVar(value=3)
        self.side_vars = {
            "top": tk.BooleanVar(value=False),
            "bottom": tk.BooleanVar(value=True),
            "left": tk.BooleanVar(value=False),
            "right": tk.BooleanVar(value=False),
        }
        self.filter_enabled_var = tk.BooleanVar(value=True)
        self.crisp_pixels_var = tk.BooleanVar(value=False)

        self._set_window_icon()
        self.icons = self._make_icons()
        self._build_ui()
        self.root.bind("<Control-v>", self.paste_from_clipboard)
        self.root.bind("<Control-c>", self.copy_to_clipboard)
        self.root.bind("<Control-o>", lambda e: self.open_image())
        if HAS_DND:
            self.root.drop_target_register(DND_FILES)
            self.root.dnd_bind("<<Drop>>", self._on_drop)

    def _set_window_icon(self):
        base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
        ico_path = os.path.join(base, "app_icon.ico")
        if os.path.exists(ico_path):
            try:
                self.root.iconbitmap(ico_path)
            except Exception:
                pass

    def _make_icons(self) -> dict[str, ImageTk.PhotoImage]:
        """Создаёт чёткие минималистичные иконки 16x16 для кнопок."""
        icons = {}
        fg = (50, 55, 65, 255)

        def new_ic():
            im = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
            return im, ImageDraw.Draw(im)

        # Открыть (папка)
        im, d = new_ic()
        d.polygon([(1, 3), (6, 3), (8, 5), (14, 5), (14, 13), (1, 13)], outline=fg, fill=(235, 195, 90, 255))
        icons["open"] = ImageTk.PhotoImage(im)

        # Сохранить (стрелка вниз в лоток)
        im, d = new_ic()
        d.line([(8, 2), (8, 10)], fill=(40, 115, 200, 255), width=2)
        d.polygon([(4, 7), (12, 7), (8, 11)], fill=(40, 115, 200, 255))
        d.line([(2, 13), (14, 13)], fill=fg, width=2)
        icons["save"] = ImageTk.PhotoImage(im)

        # Копировать (два листа)
        im, d = new_ic()
        d.rectangle([2, 2, 10, 11], outline=fg, fill=(240, 240, 240, 255))
        d.rectangle([5, 5, 13, 14], outline=fg, fill=(255, 255, 255, 255))
        icons["copy"] = ImageTk.PhotoImage(im)

        # Пипетка (аккуратная диагональная)
        im, d = new_ic()
        d.line([(2, 14), (5, 11)], fill=fg, width=1)
        d.line([(5, 11), (10, 6)], fill=(70, 140, 210, 255), width=3)
        d.ellipse([9, 2, 14, 7], fill=fg)
        icons["eyedropper"] = ImageTk.PhotoImage(im)

        # + Точка
        im, d = new_ic()
        d.line([(8, 3), (8, 13)], fill=fg, width=2)
        d.line([(3, 8), (13, 8)], fill=fg, width=2)
        icons["add"] = ImageTk.PhotoImage(im)

        # Авто (3 полоски)
        im, d = new_ic()
        d.rectangle([2, 3, 5, 13], fill=(0, 180, 200, 255))
        d.rectangle([7, 3, 10, 13], fill=(220, 70, 70, 255))
        d.rectangle([12, 3, 14, 13], fill=(70, 130, 220, 255))
        icons["auto"] = ImageTk.PhotoImage(im)

        # Сброс (крестик)
        im, d = new_ic()
        d.line([(4, 4), (12, 12)], fill=(190, 50, 50, 255), width=2)
        d.line([(12, 4), (4, 12)], fill=(190, 50, 50, 255), width=2)
        icons["clear"] = ImageTk.PhotoImage(im)

        return icons

    def _build_ui(self):
        style = ttk.Style(self.root)
        if "vista" in style.theme_names():
            style.theme_use("vista")

        # Верхняя панель управления (2 ряда, чтобы кнопки не обрезались при сужении окна)
        toolbar1 = ttk.Frame(self.root, padding=(12, 8, 12, 2))
        toolbar1.pack(fill=tk.X)

        # Группа: Файл
        file_group = ttk.LabelFrame(toolbar1, text="Файл", padding=(8, 4))
        file_group.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(file_group, text=" Открыть...", image=self.icons["open"], compound=tk.LEFT, command=self.open_image).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(file_group, text=" Вставить", image=self.icons["copy"], compound=tk.LEFT, command=self.paste_from_clipboard).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(file_group, text=" Сохранить...", image=self.icons["save"], compound=tk.LEFT, command=self.save_image).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(file_group, text=" Копировать", image=self.icons["copy"], compound=tk.LEFT, command=self.copy_to_clipboard).pack(side=tk.LEFT)

        # Группа: Цвет иллюзии
        color_group = ttk.LabelFrame(toolbar1, text="Цвет иллюзии", padding=(8, 4))
        color_group.pack(side=tk.LEFT, padx=(0, 10))
        self.color_btn = tk.Button(
            color_group,
            text="Палитра...",
            bg="#ff0000",
            fg="#ffffff",
            relief=tk.GROOVE,
            bd=1,
            command=self.pick_color,
            padx=10,
            pady=2,
        )
        self.color_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.eyedropper_btn = tk.Button(
            color_group,
            text=" Пипетка",
            image=self.icons["eyedropper"],
            compound=tk.LEFT,
            relief=tk.GROOVE,
            bd=1,
            command=self.toggle_eyedropper,
            padx=8,
            pady=2,
        )
        self.eyedropper_btn.pack(side=tk.LEFT)

        # Группа: Полоски цвета (на белом фоне)
        callout_group = ttk.LabelFrame(toolbar1, text="Сноски цвета", padding=(8, 4))
        callout_group.pack(side=tk.LEFT)
        self.callout_btn = tk.Button(
            callout_group,
            text=" Точка",
            image=self.icons["add"],
            compound=tk.LEFT,
            relief=tk.GROOVE,
            bd=1,
            command=self.toggle_callout_mode,
            padx=6,
            pady=2,
        )
        self.callout_btn.pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(callout_group, text=" Авто", image=self.icons["auto"], compound=tk.LEFT, command=self.auto_callouts).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Spinbox(callout_group, from_=1, to=10, textvariable=self.auto_count_var, width=2).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(callout_group, text=" Сброс", image=self.icons["clear"], compound=tk.LEFT, command=self.clear_callouts).pack(side=tk.LEFT, padx=(0, 6))
        for key, label in (("top", "В"), ("bottom", "Н"), ("left", "Л"), ("right", "П")):
            ttk.Checkbutton(callout_group, text=label, variable=self.side_vars[key], command=self.update_preview).pack(side=tk.LEFT)
        ttk.Label(callout_group, text=" Линии:").pack(side=tk.LEFT, padx=(4, 2))
        ttk.Spinbox(callout_group, from_=1, to=5, textvariable=self.line_size_var, width=2, command=self.update_preview).pack(side=tk.LEFT)
        ttk.Label(callout_group, text=" Поле:").pack(side=tk.LEFT, padx=(4, 2))
        ttk.Spinbox(callout_group, from_=1, to=5, textvariable=self.bar_size_var, width=2, command=self.update_preview).pack(side=tk.LEFT)

        # Второй ряд: Наложение и сила
        toolbar2 = ttk.Frame(self.root, padding=(12, 2, 12, 6))
        toolbar2.pack(fill=tk.X)

        effect_group = ttk.LabelFrame(toolbar2, text="Наложение", padding=(8, 4))
        effect_group.pack(fill=tk.X, expand=True)

        self.preset_var = tk.StringVar(value=PRESETS[0])
        preset_cb = ttk.Combobox(effect_group, textvariable=self.preset_var, values=PRESETS, state="readonly", width=25)
        preset_cb.pack(side=tk.LEFT, padx=(0, 10))
        preset_cb.bind("<<ComboboxSelected>>", lambda e: self.update_preview())

        ttk.Label(effect_group, text="Сила / Размер:").pack(side=tk.LEFT, padx=(0, 6))
        self.strength_var = tk.DoubleVar(value=0.35)
        self.slider = ttk.Scale(
            effect_group,
            from_=0.0,
            to=1.0,
            variable=self.strength_var,
            command=lambda v: self.update_preview(),
        )
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.slider.bind("<Button-1>", self._on_slider_click)
        self.slider.bind("<B1-Motion>", self._on_slider_click)

        self.filter_btn = ttk.Checkbutton(
            effect_group,
            text="Фильтр вкл.",
            variable=self.filter_enabled_var,
            command=self.update_preview,
        )
        self.filter_btn.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Checkbutton(
            effect_group,
            text="Чёткие пиксели",
            variable=self.crisp_pixels_var,
            command=self._draw_preview,
        ).pack(side=tk.LEFT)

        # Область предпросмотра
        self.canvas = tk.Canvas(self.root, bg="#222222", highlightthickness=1, highlightbackground="#444444")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=12, pady=(4, 6))
        self.canvas.bind("<Configure>", lambda e: self._draw_preview())
        self.canvas.bind("<Control-MouseWheel>", self._on_zoom)
        self.canvas.bind("<ButtonPress-1>", self._on_pan_start)
        self.canvas.bind("<B1-Motion>", self._on_pan_move)
        self.canvas.bind("<ButtonRelease-1>", lambda e: setattr(self, "_drag_start", None))
        self.canvas.bind("<Motion>", self._on_canvas_hover)
        self.canvas.bind("<Double-Button-1>", self._on_zoom_reset)

        # Нижняя строка состояния
        self.info_var = tk.StringVar(value="Готово. Перетащите картинку в окно, нажмите «Открыть...» или Ctrl+V.")
        status_bar = ttk.Label(self.root, textvariable=self.info_var, anchor=tk.W, padding=(12, 2, 12, 8))
        status_bar.pack(fill=tk.X)

    def _set_target_color(self, r: int, g: int, b: int):
        self.target_rgb = (r, g, b)
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        fg_color = "#000000" if luminance > 140 else "#ffffff"
        self.color_btn.configure(bg=hex_color, fg=fg_color)
        self.update_preview()

    def pick_color(self):
        color = colorchooser.askcolor(color=self.target_rgb, title="Выберите цвет, которого не будет на картинке")
        if color and color[0] is not None:
            r, g, b = (int(round(c)) for c in color[0])
            self._set_target_color(r, g, b)

    def toggle_eyedropper(self):
        if self.preview_src is None:
            messagebox.showinfo("Нет изображения", "Сначала откройте картинку.")
            return
        self.eyedropper_active = not self.eyedropper_active
        if self.eyedropper_active:
            self.callout_mode = False
        self._update_mode_ui()
        if self.eyedropper_active:
            self.info_var.set("Режим пипетки ВКЛ: кликните по любому месту на картинке, чтобы выбрать цвет.")

    def toggle_callout_mode(self):
        if self.preview_src is None:
            messagebox.showinfo("Нет изображения", "Сначала откройте картинку.")
            return
        self.callout_mode = not self.callout_mode
        if self.callout_mode:
            self.eyedropper_active = False
        self._update_mode_ui()
        if self.callout_mode:
            self.info_var.set("Режим полосок ВКЛ: кликните по картинке, чтобы вынести цвет на белый фон.")

    def auto_callouts(self):
        if self.preview_src is None:
            self.info_var.set("Сначала откройте картинку.")
            return

        # Анализируем уменьшенную сетку (например, 64x64), чтобы быстро найти характерные точки
        small = self.preview_src.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        arr = np.array(small, dtype=np.float32)  # (64, 64, 3)
        target = np.array(self.target_rgb, dtype=np.float32)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

        # Избегаем самых краёв (отступ 4 пикселя на сетке 64x64)
        margin = 4
        ys, xs = np.mgrid[margin:64 - margin, margin:64 - margin]
        sub_arr = arr[margin:64 - margin, margin:64 - margin]
        sub_luma = luma[margin:64 - margin, margin:64 - margin]

        count = max(1, min(10, int(self.auto_count_var.get())))
        # Разбиваем картинку на count вертикальных зон, чтобы каждая точка была над своим
        # прямоугольником и линии шли ровно (без лишних ступенек)
        pts: list[tuple[float, float]] = []
        w_sub = sub_arr.shape[1]
        for i in range(count):
            x_start = int(round(i * w_sub / count))
            x_end = max(x_start + 1, int(round((i + 1) * w_sub / count)))
            zone_arr = sub_arr[:, x_start:x_end]
            zone_luma = sub_luma[:, x_start:x_end]
            zone_xs = xs[:, x_start:x_end]
            zone_ys = ys[:, x_start:x_end]

            if i == 0:
                idx = np.unravel_index(np.argmin(np.linalg.norm(zone_arr - target, axis=2)), zone_luma.shape)
            elif i % 3 == 1:
                idx = np.unravel_index(np.argmax(zone_luma), zone_luma.shape)
            elif i % 3 == 2:
                idx = np.unravel_index(np.argmin(zone_luma), zone_luma.shape)
            else:
                med = float(np.median(zone_luma))
                idx = np.unravel_index(np.argmin(np.abs(zone_luma - med)), zone_luma.shape)

            pts.append((float(zone_xs[idx]) / 63.0, float(zone_ys[idx]) / 63.0))

        self.callout_points = pts
        self.update_preview()
        self.info_var.set(f"Авто-сноски: выбрано точек — {count}.")

    def undo_callout(self):
        if self.callout_points:
            self.callout_points.pop()
            self.update_preview()

    def clear_callouts(self):
        self.callout_points.clear()
        self.callout_mode = False
        self._update_mode_ui()
        self.update_preview()

    def _update_mode_ui(self):
        self.canvas.configure(cursor="crosshair" if (self.eyedropper_active or self.callout_mode) else "")
        if self.eyedropper_active:
            self.eyedropper_btn.configure(text=" Пипетка (ВКЛ)", bg="#d0e8ff", relief=tk.SUNKEN)
        else:
            self.eyedropper_btn.configure(text=" Пипетка", bg="SystemButtonFace", relief=tk.GROOVE)
        if self.callout_mode:
            self.callout_btn.configure(text=" Точка (ВКЛ)", bg="#d0e8ff", relief=tk.SUNKEN)
        else:
            self.callout_btn.configure(text=" Точка", bg="SystemButtonFace", relief=tk.GROOVE)

    def _on_slider_click(self, event):
        w = self.slider.winfo_width()
        if w > 0:
            ratio = max(0.0, min(1.0, event.x / w))
            self.strength_var.set(ratio)
            self.update_preview()
            return "break"

    def open_image(self):
        path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[("Изображения", "*.png *.jpg *.jpeg *.bmp *.webp"), ("Все файлы", "*.*")],
        )
        if path:
            self.load_image_from_path(path)

    def _on_drop(self, event):
        data = event.data.strip()
        if data.startswith("{") and "}" in data:
            path = data[1:data.index("}")]
        else:
            path = data.split()[0]
        if path:
            self.load_image_from_path(path)

    def paste_from_clipboard(self, event=None):
        try:
            data = ImageGrab.grabclipboard()
            if isinstance(data, Image.Image):
                self._set_loaded_image(data.convert("RGB"))
            elif isinstance(data, list) and data:
                self.load_image_from_path(data[0])
        except Exception as exc:
            messagebox.showerror("Ошибка", f"Не удалось вставить из буфера:\n{exc}")

    def load_image_from_path(self, path: str):
        try:
            img = Image.open(path)
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                img = img.convert("RGBA")
            else:
                img = img.convert("RGB")
            self._set_loaded_image(img)
        except Exception as exc:
            messagebox.showerror("Ошибка", f"Не удалось открыть файл:\n{exc}")

    def _set_loaded_image(self, img: Image.Image):
        self.orig_image = img
        # Создаём быструю копию для предпросмотра (до 1000 px), чтобы не лагало
        self.preview_src = self.orig_image.copy()
        self.preview_src.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        self._on_zoom_reset()
        self.update_preview()

    def _get_selected_sides(self) -> list[str]:
        sides = [k for k, v in self.side_vars.items() if v.get()]
        return sides if sides else ["bottom"]

    def _build_full_result(self) -> Image.Image:
        if self.filter_enabled_var.get():
            full_result, _ = apply_illusion(
                self.orig_image,
                self.target_rgb,
                self.preset_var.get(),
                self.strength_var.get(),
            )
        else:
            full_result = self.orig_image.copy()
        out, _ = render_color_callouts(
            full_result,
            self.callout_points,
            self._get_selected_sides(),
            line_scale=self.line_size_var.get() / 3.0,
            bar_scale=self.bar_size_var.get() / 3.0,
        )
        return out

    def copy_to_clipboard(self, event=None):
        if self.orig_image is None:
            self.info_var.set("Сначала откройте картинку.")
            return
        try:
            full_result = self._build_full_result()
            output = io.BytesIO()
            full_result.convert("RGB").save(output, "BMP")
            data = output.getvalue()[14:]  # Убираем 14-байтный заголовок BMP для CF_DIB
            output.close()

            CF_DIB = 8
            GMEM_MOVEABLE = 0x0002
            kernel32 = ctypes.windll.kernel32
            user32 = ctypes.windll.user32
            kernel32.GlobalAlloc.restype = ctypes.c_void_p
            kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
            kernel32.GlobalLock.restype = ctypes.c_void_p
            kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
            user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]

            h_mem = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
            p_mem = kernel32.GlobalLock(h_mem)
            ctypes.memmove(p_mem, data, len(data))
            kernel32.GlobalUnlock(h_mem)

            user32.OpenClipboard(0)
            user32.EmptyClipboard()
            user32.SetClipboardData(CF_DIB, h_mem)
            user32.CloseClipboard()
            self.info_var.set("Картинка скопирована в буфер обмена (Ctrl+C).")
        except Exception as exc:
            messagebox.showerror("Ошибка", f"Не удалось скопировать в буфер:\n{exc}")

    def save_image(self):
        if self.orig_image is None:
            self.info_var.set("Сначала откройте картинку.")
            return
        path = filedialog.asksaveasfilename(
            title="Сохранить результат",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg"), ("BMP", "*.bmp")],
        )
        if not path:
            return
        try:
            full_result = self._build_full_result()
            full_result.save(path)
            self.info_var.set(f"Сохранено: {path}")
        except Exception as exc:
            messagebox.showerror("Ошибка", f"Не удалось сохранить:\n{exc}")

    def update_preview(self):
        if self.preview_src is None:
            return
        if not self.filter_enabled_var.get():
            base_preview = self.preview_src.copy()
            self.info_var.set("Фильтр выключен (показан оригинал).")
        else:
            base_preview, info = apply_illusion(
                self.preview_src,
                self.target_rgb,
                self.preset_var.get(),
                self.strength_var.get(),
            )
            self.info_var.set(info)
        self.result_preview, self.callout_hitboxes = render_color_callouts(
            base_preview,
            self.callout_points,
            self._get_selected_sides(),
            line_scale=self.line_size_var.get() / 3.0,
            bar_scale=self.bar_size_var.get() / 3.0,
        )
        self._draw_preview()

    def _on_canvas_hover(self, event):
        self.canvas.delete("hover_del")
        if self.eyedropper_active or self.callout_mode:
            return
        if self.preview_src is None or self.result_preview is None or not self.callout_hitboxes:
            self.canvas.configure(cursor="")
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        rw, rh = self.result_preview.size
        scale = min(cw / rw, ch / rh) * self.zoom_factor
        ix = int(round((event.x - (cw / 2.0 + self.pan_x)) / scale + rw / 2.0))
        iy = int(round((event.y - (ch / 2.0 + self.pan_y)) / scale + rh / 2.0))

        for rx0, ry0, rx1, ry1, _ in self.callout_hitboxes:
            if rx0 <= ix <= rx1 and ry0 <= iy <= ry1:
                self.canvas.configure(cursor="hand2")
                cx_scr = ( (rx0 + rx1) / 2.0 - rw / 2.0 ) * scale + cw / 2.0 + self.pan_x
                cy_scr = ( (ry0 + ry1) / 2.0 - rh / 2.0 ) * scale + ch / 2.0 + self.pan_y
                r = 11
                self.canvas.create_oval(cx_scr - r, cy_scr - r, cx_scr + r, cy_scr + r, fill="#d93838", outline="#ffffff", width=1.5, tags="hover_del")
                self.canvas.create_line(cx_scr - 4, cy_scr - 4, cx_scr + 4, cy_scr + 4, fill="#ffffff", width=2, tags="hover_del")
                self.canvas.create_line(cx_scr + 4, cy_scr - 4, cx_scr - 4, cy_scr + 4, fill="#ffffff", width=2, tags="hover_del")
                return
        self.canvas.configure(cursor="")

    def _on_zoom(self, event):
        if self.result_preview is None:
            return
        factor = 1.2 if event.delta > 0 else (1.0 / 1.2)
        new_zoom = max(0.2, min(40.0, self.zoom_factor * factor))
        if new_zoom != self.zoom_factor:
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            ratio = new_zoom / self.zoom_factor
            dx = event.x - (cw / 2.0)
            dy = event.y - (ch / 2.0)
            self.pan_x = dx - (dx - self.pan_x) * ratio
            self.pan_y = dy - (dy - self.pan_y) * ratio
            self.zoom_factor = new_zoom
            self._draw_preview()

    def _on_zoom_reset(self, event=None):
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._draw_preview()

    def _on_pan_start(self, event):
        if self.preview_src is not None and self.result_preview is not None:
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            rw, rh = self.result_preview.size
            iw, ih = self.preview_src.size
            scale = min(cw / rw, ch / rh) * self.zoom_factor
            img_x = (event.x - (cw / 2.0 + self.pan_x)) / scale + rw / 2.0
            img_y = (event.y - (ch / 2.0 + self.pan_y)) / scale + rh / 2.0
            ix = int(round(img_x))
            iy = int(round(img_y))

            # Клик по сноске в любой белой области удаляет именно эту сноску
            if not self.eyedropper_active and not self.callout_mode and self.callout_hitboxes:
                for rx0, ry0, rx1, ry1, pt in self.callout_hitboxes:
                    if rx0 <= ix <= rx1 and ry0 <= iy <= ry1:
                        self._drag_start = None
                        if pt in self.callout_points:
                            self.callout_points.remove(pt)
                            self.update_preview()
                        return

            # Переводим координаты в систему исходного изображения (с учётом левого/верхнего белого поля)
            sides = self._get_selected_sides()
            has_left = any(
                min(sides, key=lambda s: {"top": p[1], "bottom": 1 - p[1], "left": p[0], "right": 1 - p[0]}[s]) == "left"
                for p in self.callout_points
            )
            has_top = any(
                min(sides, key=lambda s: {"top": p[1], "bottom": 1 - p[1], "left": p[0], "right": 1 - p[0]}[s]) == "top"
                for p in self.callout_points
            )
            bar_scale = self.bar_size_var.get() / 3.0
            m_left = max(24, int(round(iw * 0.14 * bar_scale))) if has_left else 0
            m_top = max(24, int(round(ih * 0.14 * bar_scale))) if has_top else 0
            src_x = ix - m_left
            src_y = iy - m_top

            if (self.eyedropper_active or self.callout_mode) and 0 <= src_x < iw and 0 <= src_y < ih:
                if self.eyedropper_active:
                    px_val = self.preview_src.getpixel((src_x, src_y))
                    r, g, b = px_val[0], px_val[1], px_val[2]
                    self.eyedropper_active = False
                    self._update_mode_ui()
                    self._set_target_color(r, g, b)
                elif self.callout_mode:
                    self.callout_points.append((src_x / max(1, iw - 1), src_y / max(1, ih - 1)))
                    self.callout_mode = False
                    self._update_mode_ui()
                    self.update_preview()
                return
        self._drag_start = (event.x, event.y)

    def _on_pan_move(self, event):
        if self._drag_start is None or self.result_preview is None:
            return
        dx = event.x - self._drag_start[0]
        dy = event.y - self._drag_start[1]
        self._drag_start = (event.x, event.y)
        self.pan_x += dx
        self.pan_y += dy
        self._draw_preview()

    def _draw_preview(self):
        if self.result_preview is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return
        iw, ih = self.result_preview.size
        scale = min(cw / iw, ch / ih) * self.zoom_factor

        # Вырезаем только видимую область картинки, чтобы при сильном зуме не создавать гигантские буферы
        cx = cw / 2.0 + self.pan_x
        cy = ch / 2.0 + self.pan_y

        src_x0 = max(0.0, (0.0 - cx) / scale + iw / 2.0)
        src_y0 = max(0.0, (0.0 - cy) / scale + ih / 2.0)
        src_x1 = min(float(iw), (cw - cx) / scale + iw / 2.0)
        src_y1 = min(float(ih), (ch - cy) / scale + ih / 2.0)

        self.canvas.delete("all")
        if src_x1 <= src_x0 or src_y1 <= src_y0:
            return

        crop_box = (int(src_x0), int(src_y0), min(iw, int(np.ceil(src_x1))), min(ih, int(np.ceil(src_y1))))
        cropped = self.result_preview.crop(crop_box)

        dst_x0 = (crop_box[0] - iw / 2.0) * scale + cx
        dst_y0 = (crop_box[1] - ih / 2.0) * scale + cy
        dst_w = max(1, int(round((crop_box[2] - crop_box[0]) * scale)))
        dst_h = max(1, int(round((crop_box[3] - crop_box[1]) * scale)))

        resample = Image.Resampling.NEAREST if (self.crisp_pixels_var.get() or self.zoom_factor > 2.0) else Image.Resampling.BILINEAR
        img_resized = cropped.resize((dst_w, dst_h), resample)
        self.preview_tk = ImageTk.PhotoImage(img_resized)
        self.canvas.create_image(int(round(dst_x0)), int(round(dst_y0)), image=self.preview_tk, anchor=tk.NW)


if __name__ == "__main__":
    root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
    app = IllusionApp(root)
    if len(sys.argv) > 1:
        arg_path = sys.argv[1].strip('"').strip("'")
        if os.path.isfile(arg_path):
            root.after(250, lambda p=arg_path: app.load_image_from_path(p))
        else:
            app.info_var.set(f"Файл не найден: {arg_path}")
    root.mainloop()

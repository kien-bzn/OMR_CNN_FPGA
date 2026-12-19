#!/usr/bin/env python3
"""Interactive Desktop Viewer for the OMR CNN FPGA Accelerator.

Place inside PC_side/ next to omr_fpga_pipeline.py and template.jpg:
    python ui_viewer.py
"""
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk
import serial
import serial.tools.list_ports

import omr_fpga_pipeline as pipe


class OMRFPGAGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("OMR CNN FPGA Accelerator — Bubble Classification Viewer (EP4CE6E22)")
        self.geometry("1420x860")
        self.minsize(1180, 720)

        # Cached template geometry
        self.template_path = Path(__file__).with_name("template.jpg")
        self.template_img = None
        self.markers = None
        self.layout = None

        # Active sheet state
        self.photo_path: Path | None = None
        self.rect_bgr: np.ndarray | None = None
        self.grid_overlay_bgr: np.ndarray | None = None
        self.records: list[dict] = []
        self.has_predictions = False
        self.selected_bubble_id: int | None = None

        # Worker thread state (polled safely by main thread)
        self.worker_running = False
        self.worker_status = "Ready. Load a test sheet photo to begin."
        self.progress_val = 0
        self.progress_max = 1
        self.last_wall_s = 0.0
        self.last_retries = 0
        self.fpga_compute_ms = (pipe.FPGA_COMPUTE_CYCLES / (pipe.FPGA_CLK_MHZ * 1e6)) * 1000.0

        # Rendering caches
        self.sheet_scale = 1.0
        self.filtered_indices: list[int] = []
        self.audit_cell_w = 136
        self.audit_cell_h = 86
        self.audit_cols = 4
        self._sheet_photo = None
        self._audit_photo = None
        self._detail_raw_photo = None
        self._detail_fpga_photo = None

        self._build_ui()
        self._refresh_ports()
        self._load_template_cache()

    # ------------------------------------------------------------------
    # UI Layout
    # ------------------------------------------------------------------
    def _build_ui(self):
        # 1. Top Control Bar
        top = ttk.Frame(self, padding=(10, 8))
        top.pack(fill=tk.X)

        ttk.Label(top, text="COM Port:").pack(side=tk.LEFT)
        self.port_var = tk.StringVar(value="COM3")
        self.port_combo = ttk.Combobox(top, textvariable=self.port_var, width=10, state="readonly")
        self.port_combo.pack(side=tk.LEFT, padx=(4, 2))

        ttk.Button(top, text="↻", width=3, command=self._refresh_ports).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Label(top, text="Baud:").pack(side=tk.LEFT)
        self.baud_var = tk.IntVar(value=pipe.DEFAULT_BAUD)
        ttk.Entry(top, textvariable=self.baud_var, width=8).pack(side=tk.LEFT, padx=(4, 10))

        self.dry_run_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Dry Run (No FPGA)", variable=self.dry_run_var).pack(side=tk.LEFT, padx=(0, 12))

        self.btn_load = ttk.Button(top, text="1. Load Sheet Photo...", command=self._on_load_photo)
        self.btn_load.pack(side=tk.LEFT, padx=4)

        self.btn_run = ttk.Button(top, text="2. Run FPGA Inference", command=self._on_run_fpga, state=tk.DISABLED)
        self.btn_run.pack(side=tk.LEFT, padx=4)

        self.btn_export = ttk.Button(top, text="3. Export Images & CSV", command=self._on_export, state=tk.DISABLED)
        self.btn_export.pack(side=tk.LEFT, padx=4)

        # Progress bar on right of top bar
        self.prog_var = tk.DoubleVar(value=0.0)
        self.prog_bar = ttk.Progressbar(top, variable=self.prog_var, maximum=100, length=210)
        self.prog_bar.pack(side=tk.RIGHT, padx=(8, 0))
        self.prog_lbl = ttk.Label(top, text="0 / 0")
        self.prog_lbl.pack(side=tk.RIGHT)

        # 2. Main Split Area (Left: Full Sheet Viewer | Right: Crop Audit & Inspector)
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 6))

        # --- Left Pane: Full Sheet ---
        left_frame = ttk.LabelFrame(paned, text="Test Sheet View (Click any bubble to inspect)", padding=6)
        paned.add(left_frame, weight=3)

        mode_bar = ttk.Frame(left_frame)
        mode_bar.pack(fill=tk.X, pady=(0, 6))

        self.view_mode_var = tk.StringVar(value="overlay")
        for val, lbl in [
            ("raw", "Rectified Sheet"),
            ("grid", "OpenCV Crop Grid (36×36)"),
            ("overlay", "FPGA Prediction Overlay"),
        ]:
            ttk.Radiobutton(
                mode_bar, text=lbl, value=val, variable=self.view_mode_var, command=self._redraw_sheet
            ).pack(side=tk.LEFT, padx=(0, 12))

        legend = ttk.Label(
            mode_bar,
            text="Legend:  [F] Filled (Green)   [·] Empty (Gray)   [X] Crossed (Red)   [?] Faint (Orange)",
            foreground="#444444",
        )
        legend.pack(side=tk.RIGHT)

        self.sheet_canvas = tk.Canvas(left_frame, bg="#222222", highlightthickness=0, cursor="crosshair")
        self.sheet_canvas.pack(fill=tk.BOTH, expand=True)
        self.sheet_canvas.bind("<Configure>", lambda _e: self._redraw_sheet())
        self.sheet_canvas.bind("<Button-1>", self._on_sheet_click)

        # --- Right Pane: Bubble Inspector + Scrollable 16x16 Audit Grid ---
        right_frame = ttk.Frame(paned)
        paned.add(right_frame, weight=2)

        # Selected Bubble Detail Card
        detail_box = ttk.LabelFrame(right_frame, text="Selected Bubble Comparison", padding=8)
        detail_box.pack(fill=tk.X, pady=(0, 6))

        img_pair = ttk.Frame(detail_box)
        img_pair.pack(side=tk.LEFT)

        raw_col = ttk.Frame(img_pair)
        raw_col.pack(side=tk.LEFT, padx=(0, 10))
        self.lbl_detail_raw = tk.Label(raw_col, bg="#dddddd", width=72, height=72)
        self.lbl_detail_raw.pack()
        ttk.Label(raw_col, text="Raw 36×36", font=("Segoe UI", 8)).pack()

        fpga_col = ttk.Frame(img_pair)
        fpga_col.pack(side=tk.LEFT, padx=(0, 12))
        self.lbl_detail_fpga = tk.Label(fpga_col, bg="#dddddd", width=72, height=72)
        self.lbl_detail_fpga.pack()
        ttk.Label(fpga_col, text="FPGA 16×16", font=("Segoe UI", 8)).pack()

        self.detail_text = tk.StringVar(value="Click a bubble on the sheet or audit grid\nto inspect its 16×16 tensor and latency.")
        ttk.Label(detail_box, textvariable=self.detail_text, justify=tk.LEFT, font=("Segoe UI", 9)).pack(
            side=tk.LEFT, fill=tk.BOTH, expand=True
        )

        # Filter Bar for Audit Grid
        audit_box = ttk.LabelFrame(right_frame, text="Actual 16×16 Input vs. FPGA Label", padding=6)
        audit_box.pack(fill=tk.BOTH, expand=True)

        filter_bar = ttk.Frame(audit_box)
        filter_bar.pack(fill=tk.X, pady=(0, 6))

        self.filter_var = tk.StringVar(value="ALL")
        self.filter_buttons = {}
        for key, label in [("ALL", "All (0)"), ("0", "Filled (0)"), ("1", "Empty (0)"), ("2", "Crossed (0)"), ("3", "Faint (0)")]:
            rb = ttk.Radiobutton(
                filter_bar, text=label, value=key, variable=self.filter_var, command=self._rebuild_audit_grid
            )
            rb.pack(side=tk.LEFT, padx=(0, 6))
            self.filter_buttons[key] = rb

        grid_container = ttk.Frame(audit_box)
        grid_container.pack(fill=tk.BOTH, expand=True)

        self.audit_canvas = tk.Canvas(grid_container, bg="#f5f5f5", highlightthickness=0)
        v_scroll = ttk.Scrollbar(grid_container, orient=tk.VERTICAL, command=self.audit_canvas.yview)
        self.audit_canvas.configure(yscrollcommand=v_scroll.set)

        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.audit_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.audit_canvas.bind("<Button-1>", self._on_audit_click)
        self.audit_canvas.bind("<MouseWheel>", lambda e: self.audit_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units"))

        # 3. Bottom Telemetry Strip
        bottom = ttk.Frame(self, padding=(10, 4, 10, 8))
        bottom.pack(fill=tk.X)

        self.status_var = tk.StringVar(value=self.worker_status)
        ttk.Label(bottom, textvariable=self.status_var, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)

        self.metrics_var = tk.StringVar(value="FPGA Compute: 0.1924 ms/bubble @ 50 MHz | UART RTT: — | Throughput: —")
        ttk.Label(bottom, textvariable=self.metrics_var, foreground="#333333").pack(side=tk.RIGHT)

    # ------------------------------------------------------------------
    # Initialization & Port Discovery
    # ------------------------------------------------------------------
    def _refresh_ports(self):
        ports = [p.device for p in serial.tools.list_ports.comports()]
        if not ports:
            ports = ["COM3"]
        self.port_combo["values"] = ports
        if self.port_var.get() not in ports:
            self.port_var.set(ports[0])

    def _load_template_cache(self):
        if not self.template_path.exists():
            messagebox.showwarning(
                "Template Missing",
                f"Could not find {self.template_path}.\nPlace template.jpg in PC_side/ before loading a sheet.",
            )
            return
        try:
            tpl = pipe.read(self.template_path)
            if tpl.shape[1] != pipe.TEMPLATE_W:
                raise SystemExit(f"Template width must be {pipe.TEMPLATE_W} px.")
            self.template_img = tpl
            self.markers = pipe.find_squares(cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY))
            self.layout = pipe.build_layout(pipe.find_circles(tpl))
        except SystemExit as e:
            messagebox.showerror("Template Error", str(e))

    # ------------------------------------------------------------------
    # Step 1: Load & Crop Photo in Background Thread
    # ------------------------------------------------------------------
    def _on_load_photo(self):
        if self.worker_running:
            return
        if self.template_img is None:
            self._load_template_cache()
            if self.template_img is None:
                return

        file_str = filedialog.askopenfilename(
            title="Select Test Paper Scan / Photo",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")],
        )
        if not file_str:
            return

        self.photo_path = Path(file_str)
        self.worker_running = True
        self._set_buttons_enabled(False)
        self.progress_val = 0
        self.progress_max = len(self.layout)
        self.worker_status = f"Aligning & cropping {self.photo_path.name}..."

        threading.Thread(target=self._worker_preprocess, daemon=True).start()
        self.after(50, self._poll_preprocess)

    def _worker_preprocess(self):
        try:
            t0 = time.perf_counter()
            photo = pipe.read(self.photo_path)
            rect, nmark = pipe.rectify(photo, self.template_img, self.markers)
            centres = pipe.refine(rect, self.layout)

            grid_overlay = rect.copy()
            recs = []
            for bubble_id, ((folder, name, *_), (x, y)) in enumerate(zip(self.layout, centres)):
                crop = cv2.getRectSubPix(rect, (pipe.SIZE, pipe.SIZE), (float(x), float(y)))
                cv2.rectangle(
                    grid_overlay,
                    (int(x) - pipe.SIZE // 2, int(y) - pipe.SIZE // 2),
                    (int(x) + pipe.SIZE // 2, int(y) + pipe.SIZE // 2),
                    (0, 180, 0),
                    1,
                )
                pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                ink_arr = pipe.process_image_gray(pil_crop)

                recs.append({
                    "bubble_id": bubble_id,
                    "folder": folder,
                    "name": name,
                    "x": float(x),
                    "y": float(y),
                    "raw_crop": crop,
                    "ink_arr": ink_arr,
                    "fpga_pred": 1,
                    "rtt_ms": 0.0,
                    "retries": 0,
                })
                self.progress_val = bubble_id + 1

            prep_ms = (time.perf_counter() - t0) * 1000.0
            self.rect_bgr = rect
            self.grid_overlay_bgr = grid_overlay
            self.records = recs
            self.has_predictions = False
            self.selected_bubble_id = 0 if recs else None
            self.worker_status = (
                f"Loaded {self.photo_path.name}: {len(recs)} bubbles cropped in {prep_ms:.0f} ms "
                f"({nmark}/{len(self.markers)} squares matched)."
            )
        except SystemExit as e:
            self.worker_status = f"Error: {e}"
            self.after(0, lambda msg=str(e): messagebox.showerror("Sheet Alignment Error", msg))
        except Exception as e:
            self.worker_status = f"Error: {e}"
            self.after(0, lambda msg=str(e): messagebox.showerror("Error", msg))
        finally:
            self.worker_running = False

    def _poll_preprocess(self):
        self._update_progress_widgets()
        if self.worker_running:
            self.after(50, self._poll_preprocess)
        else:
            self._set_buttons_enabled(True)
            if self.records:
                self.view_mode_var.set("grid")
                self._update_filter_counts()
                self._redraw_sheet()
                self._rebuild_audit_grid()
                self._select_bubble(0)

    # ------------------------------------------------------------------
    # Step 2: Stream Bubbles to FPGA over UART in Background Thread
    # ------------------------------------------------------------------
    def _on_run_fpga(self):
        if self.worker_running or not self.records:
            return

        self.worker_running = True
        self._set_buttons_enabled(False)
        self.progress_val = 0
        self.progress_max = len(self.records)
        port = self.port_var.get()
        baud = self.baud_var.get()
        dry_run = self.dry_run_var.get()
        self.worker_status = (
            "Running Dry-Run simulation..." if dry_run else f"Streaming {len(self.records)} bubbles to FPGA on {port}..."
        )

        threading.Thread(target=self._worker_uart, args=(port, baud, dry_run), daemon=True).start()
        self.after(50, self._poll_uart)

    def _worker_uart(self, port: str, baud: int, dry_run: bool):
        retries_total = 0
        t0 = time.perf_counter()
        try:
            if dry_run:
                for idx, rec in enumerate(self.records):
                    # Heuristic preview only when board is unplugged
                    ink_mean = float(rec["ink_arr"].mean())
                    rec["fpga_pred"] = 0 if ink_mean > 55 else (3 if ink_mean > 18 else 1)
                    rec["rtt_ms"] = 0.0
                    rec["retries"] = 0
                    self.progress_val = idx + 1
                    time.sleep(0.001)
            else:
                with serial.Serial(port, baudrate=baud, timeout=0.5) as ser:
                    time.sleep(0.1)
                    ser.reset_input_buffer()
                    for idx, rec in enumerate(self.records):
                        pred, rtt_ms, retries = pipe.send_bubble_stop_and_wait(
                            ser, rec["bubble_id"], rec["ink_arr"]
                        )
                        rec["fpga_pred"] = pred
                        rec["rtt_ms"] = rtt_ms
                        rec["retries"] = retries
                        retries_total += retries
                        self.progress_val = idx + 1

            self.last_wall_s = time.perf_counter() - t0
            self.last_retries = retries_total
            self.has_predictions = True
            mode_tag = "Dry-Run preview" if dry_run else f"FPGA ({port})"
            self.worker_status = f"Completed {len(self.records)} bubbles via {mode_tag} in {self.last_wall_s:.2f}s."
        except Exception as e:
            self.worker_status = f"UART Error: {e}"
            self.after(0, lambda msg=str(e): messagebox.showerror("FPGA Communication Error", msg))
        finally:
            self.worker_running = False

    def _poll_uart(self):
        self._update_progress_widgets()
        if self.worker_running:
            self.after(50, self._poll_uart)
        else:
            self._set_buttons_enabled(True)
            if self.has_predictions:
                self.view_mode_var.set("overlay")
                self._update_filter_counts()
                self._redraw_sheet()
                self._rebuild_audit_grid()
                if self.selected_bubble_id is not None:
                    self._select_bubble(self.selected_bubble_id)

                avg_rtt = sum(r["rtt_ms"] for r in self.records) / max(1, len(self.records))
                bps = len(self.records) / max(self.last_wall_s, 1e-6)
                self.metrics_var.set(
                    f"FPGA Compute: {self.fpga_compute_ms:.4f} ms/bubble | "
                    f"Avg UART RTT: {avg_rtt:.2f} ms | Speed: {bps:.1f} bubbles/s | Retries: {self.last_retries}"
                )

    # ------------------------------------------------------------------
    # Step 3: Export Static Comparison Images & CSV
    # ------------------------------------------------------------------
    def _on_export(self):
        if not self.records or self.photo_path is None:
            return
        out_root = Path(__file__).with_name("output") / self.photo_path.stem
        out_root.mkdir(parents=True, exist_ok=True)
        pipe.render_outputs(out_root, self.rect_bgr, self.grid_overlay_bgr, self.records, self.fpga_compute_ms)
        self.status_var.set(f"Exported overlays, audit grid & CSV to: {out_root}")
        messagebox.showinfo("Export Complete", f"Saved comparison files to:\n{out_root.resolve()}")

    # ------------------------------------------------------------------
    # Visualization & Interactive Selection Helpers
    # ------------------------------------------------------------------
    def _set_buttons_enabled(self, enabled: bool):
        state_normal = tk.NORMAL if enabled else tk.DISABLED
        self.btn_load.config(state=state_normal)
        self.btn_run.config(state=state_normal if self.records else tk.DISABLED)
        self.btn_export.config(state=state_normal if self.records else tk.DISABLED)

    def _update_progress_widgets(self):
        self.status_var.set(self.worker_status)
        pct = (100.0 * self.progress_val / max(1, self.progress_max))
        self.prog_var.set(pct)
        self.prog_lbl.config(text=f"{self.progress_val} / {self.progress_max}")

    def _update_filter_counts(self):
        counts = {0: 0, 1: 0, 2: 0, 3: 0}
        for r in self.records:
            counts[r["fpga_pred"]] = counts.get(r["fpga_pred"], 0) + 1
        self.filter_buttons["ALL"].config(text=f"All ({len(self.records)})")
        self.filter_buttons["0"].config(text=f"Filled ({counts[0]})")
        self.filter_buttons["1"].config(text=f"Empty ({counts[1]})")
        self.filter_buttons["2"].config(text=f"Crossed ({counts[2]})")
        self.filter_buttons["3"].config(text=f"Faint ({counts[3]})")

    def _compose_sheet_image(self) -> np.ndarray | None:
        if self.rect_bgr is None:
            return None
        mode = self.view_mode_var.get()
        if mode == "raw":
            img = self.rect_bgr.copy()
        elif mode == "grid":
            img = self.grid_overlay_bgr.copy()
        else:
            img = self.rect_bgr.copy()
            r_vis = 13
            for rec in self.records:
                pred = rec["fpga_pred"]
                cx, cy = int(round(rec["x"])), int(round(rec["y"]))
                color = pipe.CLASS_COLORS_BGR[pred]
                if pred == 1:
                    cv2.circle(img, (cx, cy), 3, color, -1)
                elif pred == 2:
                    r = max(6, r_vis - 2)
                    cv2.line(img, (cx - r, cy - r), (cx + r, cy + r), color, 2)
                    cv2.line(img, (cx - r, cy + r), (cx + r, cy - r), color, 2)
                else:
                    cv2.circle(img, (cx, cy), r_vis, color, 2)
                    tag = "F" if pred == 0 else "?"
                    cv2.putText(img, tag, (cx - 5, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        if self.selected_bubble_id is not None and 0 <= self.selected_bubble_id < len(self.records):
            sel = self.records[self.selected_bubble_id]
            sx, sy = int(round(sel["x"])), int(round(sel["y"]))
            cv2.rectangle(img, (sx - 21, sy - 21), (sx + 21, sy + 21), (255, 220, 0), 3)
        return img

    def _redraw_sheet(self):
        img_bgr = self._compose_sheet_image()
        if img_bgr is None:
            return
        cw = max(300, self.sheet_canvas.winfo_width())
        ch = max(300, self.sheet_canvas.winfo_height())
        ih, iw = img_bgr.shape[:2]
        self.sheet_scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * self.sheet_scale)), max(1, int(ih * self.sheet_scale))

        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self._sheet_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.sheet_canvas.delete("all")
        self.sheet_canvas.create_image(0, 0, anchor=tk.NW, image=self._sheet_photo)

    def _rebuild_audit_grid(self):
        if not self.records:
            return
        flt = self.filter_var.get()
        if flt == "ALL":
            self.filtered_indices = list(range(len(self.records)))
        else:
            target = int(flt)
            self.filtered_indices = [i for i, r in enumerate(self.records) if r["fpga_pred"] == target]

        n = len(self.filtered_indices)
        rows = max(1, (n + self.audit_cols - 1) // self.audit_cols)
        grid_h = rows * self.audit_cell_h
        grid_w = self.audit_cols * self.audit_cell_w
        canvas_img = np.full((grid_h, grid_w, 3), 245, dtype=np.uint8)

        for pos, rec_idx in enumerate(self.filtered_indices):
            rec = self.records[rec_idx]
            r_idx, c_idx = divmod(pos, self.audit_cols)
            x0, y0 = c_idx * self.audit_cell_w, r_idx * self.audit_cell_h
            pred = rec["fpga_pred"]
            color = pipe.CLASS_COLORS_BGR[pred]

            if rec["bubble_id"] == self.selected_bubble_id:
                cv2.rectangle(canvas_img, (x0 + 2, y0 + 2), (x0 + self.audit_cell_w - 3, y0 + self.audit_cell_h - 3), (255, 220, 0), 2)

            vis = 255 - rec["ink_arr"]
            vis_up = cv2.resize(vis, (48, 48), interpolation=cv2.INTER_NEAREST)
            ix = x0 + (self.audit_cell_w - 48) // 2
            canvas_img[y0 + 6 : y0 + 54, ix : ix + 48] = cv2.cvtColor(vis_up, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(canvas_img, (ix - 1, y0 + 5), (ix + 49, y0 + 55), color, 2)

            tag = f"#{rec['bubble_id']} {pipe.CLASS_NAMES[pred]}"
            cv2.putText(canvas_img, tag, (x0 + 8, y0 + 73), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (25, 25, 25), 1)

        rgb = cv2.cvtColor(canvas_img, cv2.COLOR_BGR2RGB)
        self._audit_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.audit_canvas.delete("all")
        self.audit_canvas.create_image(0, 0, anchor=tk.NW, image=self._audit_photo)
        self.audit_canvas.configure(scrollregion=(0, 0, grid_w, grid_h))

    def _select_bubble(self, bubble_id: int, scroll_audit: bool = False):
        if not (0 <= bubble_id < len(self.records)):
            return
        self.selected_bubble_id = bubble_id
        rec = self.records[bubble_id]

        # Update detail thumbnails (72x72)
        raw_rgb = cv2.cvtColor(cv2.resize(rec["raw_crop"], (72, 72), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB)
        fpga_vis = cv2.resize(255 - rec["ink_arr"], (72, 72), interpolation=cv2.INTER_NEAREST)
        self._detail_raw_photo = ImageTk.PhotoImage(Image.fromarray(raw_rgb))
        self._detail_fpga_photo = ImageTk.PhotoImage(Image.fromarray(fpga_vis))
        self.lbl_detail_raw.config(image=self._detail_raw_photo)
        self.lbl_detail_fpga.config(image=self._detail_fpga_photo)

        pred = rec["fpga_pred"]
        pred_str = f"{pred} — {pipe.CLASS_NAMES[pred]}" if self.has_predictions else "Pending FPGA run"
        self.detail_text.set(
            f"ID: #{rec['bubble_id']}   |   Section: {rec['folder']}\n"
            f"Position Label: {rec['name']}\n"
            f"Sheet Coords: ({rec['x']:.1f}, {rec['y']:.1f})\n"
            f"FPGA Prediction: {pred_str}\n"
            f"UART RTT: {rec['rtt_ms']:.2f} ms   |   CNN Compute: {self.fpga_compute_ms:.4f} ms"
        )

        self._redraw_sheet()
        self._rebuild_audit_grid()

        if scroll_audit and bubble_id in self.filtered_indices:
            pos = self.filtered_indices.index(bubble_id)
            row = pos // self.audit_cols
            total_rows = max(1, (len(self.filtered_indices) + self.audit_cols - 1) // self.audit_cols)
            self.audit_canvas.yview_moveto(max(0.0, (row - 1) / total_rows))

    def _on_sheet_click(self, event):
        if not self.records or self.sheet_scale <= 0:
            return
        tx = event.x / self.sheet_scale
        ty = event.y / self.sheet_scale
        dists = [np.hypot(r["x"] - tx, r["y"] - ty) for r in self.records]
        best_id = int(np.argmin(dists))
        if dists[best_id] <= 25.0:
            self._select_bubble(best_id, scroll_audit=True)

    def _on_audit_click(self, event):
        if not self.filtered_indices:
            return
        cx = int(self.audit_canvas.canvasx(event.x))
        cy = int(self.audit_canvas.canvasy(event.y))
        col = cx // self.audit_cell_w
        row = cy // self.audit_cell_h
        if 0 <= col < self.audit_cols:
            pos = row * self.audit_cols + col
            if 0 <= pos < len(self.filtered_indices):
                self._select_bubble(self.filtered_indices[pos], scroll_audit=False)


if __name__ == "__main__":
    app = OMRFPGAGUI()
    app.mainloop()
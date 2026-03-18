"""
gui.py
------
Tkinter GUI for the Face + Gender + Object/Animal Detection System.
"""

import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import threading

import cv2
from PIL import Image, ImageTk

from main_video import face_system


class FaceRecognitionGUI:
    """Main application window."""

    def __init__(self, root: tk.Tk):
        self.root       = root
        self.is_running = False
        self._seen_gui: set[str] = set()

        self.root.title("Face + Gender + Object/Animal Detection")
        self.root.geometry("1280x720")
        self.root.resizable(True, True)

        self._build_ui()

    # ── UI ─────────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=3)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        # Left — camera feed
        cam = ttk.LabelFrame(self.root, text="Camera Feed")
        cam.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        cam.rowconfigure(0, weight=1)
        cam.columnconfigure(0, weight=1)

        self.video_label = ttk.Label(cam, background="black")
        self.video_label.grid(row=0, column=0, sticky="nsew")

        # Right panel
        right = ttk.Frame(self.root)
        right.grid(row=0, column=1, sticky="nsew", padx=(0, 8), pady=8)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(3, weight=1)

        # Status
        self.status_var = tk.StringVar(value="● Stopped")
        ttk.Label(right, textvariable=self.status_var,
                  font=("Helvetica", 11, "bold"),
                  foreground="gray").grid(row=0, column=0, sticky="w",
                                          padx=4, pady=(4, 0))

        # ── Recognition controls ───────────────────────────────────────────────
        rec = ttk.LabelFrame(right, text="Recognition")
        rec.grid(row=1, column=0, sticky="ew", pady=(4, 4))
        rec.columnconfigure(0, weight=1)

        self.start_btn = ttk.Button(rec, text="▶  Start", command=self.start_recognition)
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=6, pady=4)

        self.stop_btn = ttk.Button(rec, text="■  Stop", command=self.stop_recognition,
                                   state=tk.DISABLED)
        self.stop_btn.grid(row=1, column=0, sticky="ew", padx=6, pady=4)

        self.enroll_btn = ttk.Button(rec, text="📷  Enroll New Face",
                                     command=self.enroll_face, state=tk.DISABLED)
        self.enroll_btn.grid(row=2, column=0, sticky="ew", padx=6, pady=4)

        ttk.Button(rec, text="📋  Export CSV",
                   command=self.export_attendance).grid(
            row=3, column=0, sticky="ew", padx=6, pady=4)

        ttk.Button(rec, text="🗑  Clear List",
                   command=self.clear_attendance).grid(
            row=4, column=0, sticky="ew", padx=6, pady=(4, 6))

        # ── Detection controls ────────────────────────────────────────────────
        det = ttk.LabelFrame(right, text="Gender + Object Detection")
        det.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        det.columnconfigure(0, weight=1)

        self.det_status_var = tk.StringVar(value="Status: Off")
        ttk.Label(det, textvariable=self.det_status_var,
                  font=("Helvetica", 9),
                  foreground="gray").grid(row=0, column=0, sticky="w",
                                          padx=6, pady=(4, 0))

        self.start_det_btn = ttk.Button(det, text="▶  Start Detection",
                                        command=self.start_classification,
                                        state=tk.DISABLED)
        self.start_det_btn.grid(row=1, column=0, sticky="ew", padx=6, pady=4)

        self.stop_det_btn = ttk.Button(det, text="■  Stop Detection",
                                       command=self.stop_classification,
                                       state=tk.DISABLED)
        self.stop_det_btn.grid(row=2, column=0, sticky="ew", padx=6, pady=(0, 2))

        # Colour legend
        legend_frame = ttk.Frame(det)
        legend_frame.grid(row=3, column=0, sticky="ew", padx=6, pady=(2, 6))
        for i, (colour, label) in enumerate([
            ("#00E6E6", "Animal"),
            ("#1EA5FF", "Person (YOLO)"),
            ("#32C832", "Object"),
        ]):
            dot = tk.Label(legend_frame, text="●", fg=colour,
                           font=("Helvetica", 10), background="")
            dot.grid(row=i, column=0, sticky="w")
            tk.Label(legend_frame, text=label,
                     font=("Helvetica", 9)).grid(row=i, column=1, sticky="w", padx=(2, 0))

        # ── Attendance list ────────────────────────────────────────────────────
        att = ttk.LabelFrame(right, text="Attendance")
        att.grid(row=3, column=0, sticky="nsew")
        att.rowconfigure(0, weight=1)
        att.columnconfigure(0, weight=1)

        self.att_list = tk.Listbox(att, font=("Courier", 10),
                                   selectbackground="#0A66C2",
                                   activestyle="none")
        sb = ttk.Scrollbar(att, orient="vertical", command=self.att_list.yview)
        self.att_list.configure(yscrollcommand=sb.set)
        self.att_list.grid(row=0, column=0, sticky="nsew", padx=(4, 0), pady=4)
        sb.grid(row=0, column=1, sticky="ns", pady=4)

        self.count_var = tk.StringVar(value="0 present")
        ttk.Label(att, textvariable=self.count_var,
                  font=("Helvetica", 9),
                  foreground="gray").grid(row=1, column=0,
                                          sticky="w", padx=6, pady=(0, 4))

    # ── Recognition control ────────────────────────────────────────────────────

    def start_recognition(self) -> None:
        self.is_running = True
        self._seen_gui.clear()
        face_system.start_recognition()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.enroll_btn.config(state=tk.NORMAL)
        self.start_det_btn.config(state=tk.NORMAL)
        self.status_var.set("● Running")
        threading.Thread(target=self._frame_loop, daemon=True).start()

    def stop_recognition(self) -> None:
        self.is_running = False
        face_system.stop_recognition()
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.enroll_btn.config(state=tk.DISABLED)
        self.start_det_btn.config(state=tk.DISABLED)
        self.stop_det_btn.config(state=tk.DISABLED)
        self.status_var.set("● Stopped")
        self.det_status_var.set("Status: Off")

    # ── Frame loop ─────────────────────────────────────────────────────────────

    def _frame_loop(self) -> None:
        while self.is_running:
            frame, attendance = face_system.process_frame()
            if frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.root.after(0, self._update_video, img)
            self.root.after(0, self._update_attendance, attendance)

    def _update_video(self, img) -> None:
        self.video_label.config(image=img)
        self.video_label.image = img

    def _update_attendance(self, attendance: list) -> None:
        for r in attendance:
            name = r["name"]
            if name not in self._seen_gui:
                self._seen_gui.add(name)
                self.att_list.insert(tk.END, f"  {r['time'][-8:]}  {name}")
                self.att_list.yview_moveto(1.0)
        self.count_var.set(f"{len(self._seen_gui)} present")

    # ── Enrollment ─────────────────────────────────────────────────────────────

    def enroll_face(self) -> None:
        name = simpledialog.askstring("Enroll New Face", "Enter person's name:")
        if not name:
            return
        ok, msg = face_system.take_manual_screenshot(name)
        if ok:
            messagebox.showinfo("Enrolled", msg)
        else:
            messagebox.showwarning("Enrollment Failed", msg)

    # ── Detection control ──────────────────────────────────────────────────────

    def start_classification(self) -> None:
        ok, msg = face_system.start_classification()
        if ok:
            self.start_det_btn.config(state=tk.DISABLED)
            self.stop_det_btn.config(state=tk.NORMAL)
            self.det_status_var.set("Status: Running")
        else:
            messagebox.showwarning("Detection Error", msg)

    def stop_classification(self) -> None:
        face_system.stop_classification()
        self.start_det_btn.config(state=tk.NORMAL)
        self.stop_det_btn.config(state=tk.DISABLED)
        self.det_status_var.set("Status: Off")

    # ── Export / clear ─────────────────────────────────────────────────────────

    def export_attendance(self) -> None:
        ok, msg = face_system.export_attendance()
        if ok:
            messagebox.showinfo("Exported", msg)
        else:
            messagebox.showwarning("Nothing to export", msg)

    def clear_attendance(self) -> None:
        face_system.attendance.clear()
        face_system.seen_names.clear()
        self._seen_gui.clear()
        self.att_list.delete(0, tk.END)
        self.count_var.set("0 present")

    # ── Cleanup ────────────────────────────────────────────────────────────────

    def on_close(self) -> None:
        self.is_running = False
        face_system.cleanup()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app  = FaceRecognitionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()

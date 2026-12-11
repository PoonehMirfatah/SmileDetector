import math
from pathlib import Path
from time import perf_counter
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    import cv2
    import torch
    from PIL import Image, ImageTk

    from face_alignment import FaceAligner
    from model_variants import MODEL_NAMES, load_variant, variant_weights
    from smile import make_face_detector
    from video import annotate_frame
except (ImportError, OSError) as error:
    startup_error = str(error)
else:
    startup_error = None


PROJECT = Path(__file__).resolve().parent
BG = "#f1f5f9"
PANEL = "#ffffff"
INK = "#172635"
MUTED = "#526476"
BLUE = "#1c5875"
GREEN = "#16803c"
ORANGE = "#ae4818"
SCREEN = "#101c29"
FONT = "Segoe UI"


class SmileApp:
    def __init__(self, root):
        self.root = root
        self.capture = None
        self.model = None
        self.model_name = "baseline"
        self.detector = None
        self.aligner = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.source = None
        self.frame = None
        self.preview = None
        self.playing = False
        self.finished = False
        self.play_job = None
        self.seek_job = None
        self.fps = 25
        self.total_frames = 0
        self.frame_index = -1

        root.title("HappyFace | Smile Detection")
        root.geometry("1080x690")
        root.minsize(850, 595)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.build_ui()
        self.set_controls()

    def build_ui(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("App.TButton", font=(FONT, 10), padding=(12, 8),
                        foreground=INK, background="#e7edf4", bordercolor="#d7e0e9")
        style.map("App.TButton", background=[("active", "#dce8f0")],
                  foreground=[("disabled", "#8492a0")])
        style.configure("Primary.App.TButton", foreground="white", background=BLUE, bordercolor=BLUE)
        style.map("Primary.App.TButton", background=[("active", "#16465d"), ("disabled", "#e7edf4")],
                  foreground=[("disabled", "#8492a0")])

        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=24, pady=(17, 13))
        tk.Label(header, text="HappyFace", font=(FONT, 24, "bold"), bg=BG, fg=INK).pack(side="left")
        tk.Label(header, text="Smile detection", font=(FONT, 12), bg=BG, fg=MUTED).pack(side="left", padx=16)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 20))
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)
        player = tk.Frame(body, bg=PANEL, highlightbackground="#dce4ed", highlightthickness=1)
        player.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        self.source_title = tk.Label(player, text="Preview", bg=PANEL, fg=INK,
                                     font=(FONT, 11, "bold"), anchor="w")
        self.source_title.pack(fill="x", padx=13, pady=(9, 8))
        self.canvas = tk.Canvas(player, bg=SCREEN, height=1, width=1, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw_preview)

        controls = tk.Frame(player, bg=PANEL)
        controls.pack(fill="x", padx=12, pady=(9, 10))
        self.play_button = self.button(controls, "Play", self.toggle_play, primary=True, width=7)
        self.restart_button = self.button(controls, "Restart", self.restart)
        self.stop_button = self.button(controls, "Stop", self.stop)
        for button in (self.play_button, self.restart_button, self.stop_button):
            button.pack(side="left", padx=(0, 6))
        self.progress = tk.DoubleVar(value=0)
        self.timeline = ttk.Scale(controls, orient="horizontal", variable=self.progress, command=self.seek)
        self.timeline.pack(side="left", fill="x", expand=True, padx=(8, 10))
        self.time_label = tk.Label(controls, text="–:–– / –:––", bg=PANEL, fg=MUTED,
                                   font=("Consolas", 11))
        self.time_label.pack(side="right")

        side = tk.Frame(body, bg=PANEL, padx=15, pady=12, width=226,
                        highlightbackground="#dce4ed", highlightthickness=1)
        side.grid(row=0, column=1, sticky="ns")
        self.section_label(side, "Source")
        self.button(side, "Open Video…", self.open_file, primary=True, width=18).pack(fill="x", pady=(2, 6))
        self.button(side, "Webcam", self.open_webcam, width=18).pack(fill="x")
        self.section_label(side, "Demo Clips", top=18)
        self.button(side, "Group Demo", self.open_group, width=18).pack(fill="x", pady=(2, 6))
        self.button(side, "Portrait Demo", self.open_portrait, width=18).pack(fill="x")
        self.section_label(side, "Model", top=13)
        self.model_picker = ttk.Combobox(side, values=list(MODEL_NAMES.values()), state="readonly", width=24)
        self.model_picker.current(0)
        self.model_picker.pack(fill="x")
        self.model_picker.bind("<<ComboboxSelected>>", self.switch_model)
        self.section_label(side, "Current Frame", top=13)
        self.counts = []
        for title, color in [("Faces", INK), ("Smile", GREEN), ("No smile", ORANGE)]:
            line = tk.Frame(side, bg=PANEL)
            line.pack(fill="x", pady=2)
            tk.Label(line, text=title, font=(FONT, 10), bg=PANEL, fg=color).pack(side="left")
            count = tk.Label(line, text="–", font=(FONT, 12, "bold"), bg=PANEL, fg=color)
            count.pack(side="right")
            self.counts.append(count)

        self.status = tk.Label(side, text="Ready", bg=PANEL, fg=MUTED, font=(FONT, 10),
                               anchor="w", justify="left", wraplength=178)
        self.status.pack(side="bottom", fill="x", pady=(8, 0))

    def section_label(self, parent, text, top=0):
        tk.Label(parent, text=text, bg=PANEL, fg=INK, font=(FONT, 11, "bold"), anchor="w").pack(
            fill="x", pady=(top, 6))

    def button(self, parent, text, command, primary=False, width=None):
        return ttk.Button(parent, text=text, command=command, width=width,
                          style="Primary.App.TButton" if primary else "App.TButton")

    def open_file(self):
        filename = filedialog.askopenfilename(parent=self.root, title="Open a video",
                                              filetypes=[("Video files", "*.mp4 *.webm *.avi *.mov *.mkv *.wmv"),
                                                         ("All files", "*.*")])
        if filename:
            self.open_source(filename, Path(filename).name)

    def open_group(self):
        self.open_source(str(PROJECT / "demo/dublin.mp4"), "Group Demo")

    def open_portrait(self):
        self.open_source(str(PROJECT / "demo/portrait.webm"), "Portrait Demo")

    def open_webcam(self):
        self.open_source(0, "Webcam")

    def open_source(self, source, title):
        self.stop()
        self.status.config(text=f"Opening {title}…")
        self.root.update_idletasks()
        try:
            if self.model is None:
                self.detector = make_face_detector()
                self.load_selected_model(self.model_name)
            self.capture = cv2.VideoCapture(source)
            if not self.capture.isOpened():
                if isinstance(source, int):
                    raise RuntimeError("Check the camera connection and Windows camera permissions.")
                raise RuntimeError("The video is missing or its format cannot be read.")
            self.source = source
            self.source_title.config(text=title)
            fps = self.capture.get(cv2.CAP_PROP_FPS)
            self.fps = fps if math.isfinite(fps) and fps > 0 else 25
            frame_count = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
            self.total_frames = int(frame_count) if isinstance(source, str) and 0 < frame_count < math.inf else 0
            self.timeline.configure(to=max(1, self.total_frames - 1))
            if not self.read_frame():
                raise RuntimeError("The source opened but did not return a frame.")
            if isinstance(source, int):
                self.toggle_play()
            else:
                self.status.config(text="Video ready")
            self.set_controls()
        except (OSError, RuntimeError, cv2.error) as error:
            self.show_error("Could not open source", error)

    def load_selected_model(self, name):
        aligner = FaceAligner() if name == "aligned" else None
        self.model = load_variant(name, PROJECT / variant_weights(name), self.device)
        self.aligner = aligner
        self.model_name = name

    def switch_model(self, event=None):
        names = list(MODEL_NAMES)
        name = names[self.model_picker.current()]
        if name == self.model_name:
            return
        try:
            self.load_selected_model(name)
            if self.capture is not None and not self.playing:
                if isinstance(self.source, str) and self.total_frames > 1:
                    self.cancel_job("seek_job")
                    self.jump_to(self.frame_index)
                else:
                    self.read_frame()
        except (OSError, RuntimeError, cv2.error) as error:
            self.model_picker.current(names.index(self.model_name))
            messagebox.showerror("Could not switch model", str(error), parent=self.root)

    def read_frame(self):
        ok, frame = self.capture.read()
        if not ok:
            return False
        predictions = annotate_frame(frame, self.detector, self.model, self.device, self.aligner)
        self.frame = frame
        self.frame_index += 1
        self.progress.set(self.frame_index)
        smiles = predictions.count(1)
        self.update_counts((len(predictions), smiles, len(predictions) - smiles))
        self.update_time()
        self.draw_preview()
        return True

    def toggle_play(self):
        if self.capture is None:
            return
        if self.playing:
            self.pause()
            self.status.config(text="Paused")
        else:
            if self.finished:
                self.restart()
                if self.capture is None:
                    return
            self.cancel_job("seek_job")
            self.playing = True
            self.status.config(text="Camera live" if isinstance(self.source, int) else "Playing")
            self.play_job = self.root.after(1, self.play_frame)
        self.set_controls()

    def play_frame(self):
        self.play_job = None
        start = perf_counter()
        try:
            if not self.read_frame():
                self.pause()
                if isinstance(self.source, int):
                    self.show_error("Camera stopped", "The camera stopped returning frames.")
                else:
                    self.finished = True
                    self.status.config(text="End of video")
                return
        except (OSError, RuntimeError, cv2.error) as error:
            self.show_error("Playback failed", error)
            return
        delay = round(1000 * (1 / self.fps - (perf_counter() - start)))
        self.play_job = self.root.after(max(1, delay), self.play_frame)

    def pause(self):
        self.cancel_job("play_job")
        self.playing = False
        self.set_controls()

    def restart(self):
        if isinstance(self.source, str):
            self.cancel_job("seek_job")
            self.jump_to(0)

    def seek(self, position):
        if self.capture is None or self.total_frames < 2:
            return
        self.pause()
        self.cancel_job("seek_job")
        self.seek_job = self.root.after(65, self.jump_to, round(float(position)))

    def jump_to(self, index):
        self.seek_job = None
        try:
            if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise RuntimeError("This file does not support seeking.")
            self.frame_index = index - 1
            if not self.read_frame():
                raise RuntimeError("Could not read a frame at this position.")
            self.finished = False
            if not self.playing:
                self.status.config(text="Paused")
        except (OSError, RuntimeError, cv2.error) as error:
            self.show_error("Could not move within video", error)

    def update_time(self):
        if isinstance(self.source, str):
            current = self.frame_index / self.fps
            total = self.total_frames / self.fps
            duration = self.timecode(total) if self.total_frames else "–:––"
            self.time_label.config(text=f"{self.timecode(current)} / {duration}")
        else:
            self.time_label.config(text="LIVE")

    @staticmethod
    def timecode(seconds):
        tenths = round(seconds * 10)
        return f"{tenths // 600:02d}:{tenths // 10 % 60:02d}.{tenths % 10}"

    def set_controls(self):
        opened = self.capture is not None
        self.play_button.config(text="Pause" if self.playing else "Play",
                                state="normal" if opened else "disabled")
        self.stop_button.config(state="normal" if opened else "disabled")
        self.restart_button.config(state="normal" if isinstance(self.source, str) else "disabled")
        self.timeline.config(state="normal" if self.total_frames > 1 else "disabled")

    def update_counts(self, counts):
        for label, count in zip(self.counts, counts):
            label.config(text=count)

    def draw_preview(self, event=None):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.canvas.delete("all")
        if self.frame is None:
            self.canvas.create_text(width // 2, height // 2 - 12, text="No video loaded",
                                    fill="#eef5fa", font=(FONT, 20, "bold"))
            self.canvas.create_text(width // 2, height // 2 + 22, text="Open a video, use your webcam, or try a demo clip.",
                                    fill="#a6b9ca", font=(FONT, 11))
            return
        frame_height, frame_width = self.frame.shape[:2]
        scale = min(width / frame_width, height / frame_height)
        size = (max(1, round(frame_width * scale)), max(1, round(frame_height * scale)))
        frame = cv2.resize(self.frame, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self.preview = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        self.canvas.create_image(width // 2, height // 2, image=self.preview)

    def cancel_job(self, attribute):
        job = getattr(self, attribute)
        if job is not None:
            self.root.after_cancel(job)
            setattr(self, attribute, None)

    def show_error(self, title, error):
        self.stop()
        self.status.config(text=title)
        messagebox.showerror(title, str(error), parent=self.root)

    def stop(self):
        self.cancel_job("play_job")
        self.cancel_job("seek_job")
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.source = self.frame = self.preview = None
        self.frame_index = -1
        self.total_frames = 0
        self.playing = self.finished = False
        self.progress.set(0)
        self.time_label.config(text="–:–– / –:––")
        self.source_title.config(text="Preview")
        self.status.config(text="Ready")
        self.update_counts(("–", "–", "–"))
        self.set_controls()
        self.draw_preview()

    def close(self):
        self.stop()
        self.root.destroy()


def main():
    root = tk.Tk()
    root.withdraw()
    if startup_error:
        messagebox.showerror("Cannot start HappyFace",
                             f"Install the project requirements first.\n\n{startup_error}", parent=root)
        root.destroy()
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    SmileApp(root)
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()

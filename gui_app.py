import io
import queue
import threading
import traceback
import tkinter as tk
from contextlib import redirect_stdout, redirect_stderr
from tkinter import messagebox
from tkinter.scrolledtext import ScrolledText
from tkinter import ttk

from config import (
    ensure_project_structure,
    FACE_DB_PATH,
    VOICE_DB_PATH,
    MULTIMODAL_ACCESS_THRESHOLD,
)
from utils.storage import load_pickle
from face.face_register import register_face_user
from voice.voice_register import register_voice_user
from main import authenticate_user_with_details


class QueueWriter(io.StringIO):
    def __init__(self, out_queue: queue.Queue):
        super().__init__()
        self.out_queue = out_queue

    def write(self, s):
        if s:
            self.out_queue.put(("log", s))
        return len(s)

    def flush(self):
        return None


class MultimodalAuthGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Multi-Modal Biometric Authentication")
        self.root.geometry("1080x760")
        self.root.minsize(980, 680)
        self.root.configure(bg="#081028")

        self.queue = queue.Queue()
        self.busy = False
        self.current_action = ""
        self.pending_result = None
        self._pulse_index = 0

        ensure_project_structure()
        self._setup_styles()
        self._build_layout()
        self._animate_status_dot()
        self._poll_queue()

    def _setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use("clam")

        self.style.configure(
            "Work.Horizontal.TProgressbar",
            troughcolor="#13203f",
            bordercolor="#13203f",
            background="#18d1b5",
            lightcolor="#18d1b5",
            darkcolor="#12a58f",
            thickness=8,
        )

    def _build_layout(self):
        top = tk.Frame(self.root, bg="#081028", padx=24, pady=18)
        top.pack(fill="x")

        title = tk.Label(
            top,
            text="Biometric Access Console",
            fg="#e7f2ff",
            bg="#081028",
            font=("Segoe UI Semibold", 26),
        )
        title.pack(anchor="w")

        subtitle = tk.Label(
            top,
            text="Interactive face + voice verification dashboard",
            fg="#96a9d6",
            bg="#081028",
            font=("Segoe UI", 11),
        )
        subtitle.pack(anchor="w", pady=(4, 0))

        body = tk.Frame(self.root, bg="#081028", padx=20, pady=8)
        body.pack(fill="both", expand=True)

        left = tk.Frame(body, bg="#0d1733", bd=0, highlightthickness=1, highlightbackground="#1f2f58")
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))

        right = tk.Frame(body, bg="#0d1733", bd=0, highlightthickness=1, highlightbackground="#1f2f58")
        right.pack(side="right", fill="both", expand=True, padx=(10, 0))

        self._build_controls(left)
        self._build_logs(right)

    def _build_controls(self, parent):
        controls = tk.Frame(parent, bg="#0d1733", padx=18, pady=16)
        controls.pack(fill="x")

        tk.Label(
            controls,
            text="Username",
            fg="#cfe0ff",
            bg="#0d1733",
            font=("Segoe UI Semibold", 11),
        ).grid(row=0, column=0, sticky="w")

        self.username_var = tk.StringVar()
        username_entry = tk.Entry(
            controls,
            textvariable=self.username_var,
            fg="#f8fbff",
            bg="#13203f",
            insertbackground="#f8fbff",
            relief="flat",
            font=("Segoe UI", 12),
            width=30,
        )
        username_entry.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(6, 12), ipady=7)
        username_entry.focus_set()

        self.btn_face = self._make_action_button(
            controls, "Register Face", "#1d7af2", self.on_register_face
        )
        self.btn_face.grid(row=2, column=0, padx=(0, 8), pady=4, sticky="ew")

        self.btn_voice = self._make_action_button(
            controls, "Register Voice", "#0ea47c", self.on_register_voice
        )
        self.btn_voice.grid(row=2, column=1, padx=8, pady=4, sticky="ew")

        self.btn_login = self._make_action_button(
            controls, "Login", "#8b5cf6", self.on_login
        )
        self.btn_login.grid(row=2, column=2, padx=8, pady=4, sticky="ew")

        self.btn_clear = self._make_action_button(
            controls, "Clear Logs", "#475569", self.on_clear_logs
        )
        self.btn_clear.grid(row=2, column=3, padx=(8, 0), pady=4, sticky="ew")

        controls.grid_columnconfigure(0, weight=1)
        controls.grid_columnconfigure(1, weight=1)
        controls.grid_columnconfigure(2, weight=1)
        controls.grid_columnconfigure(3, weight=1)

        status_panel = tk.Frame(parent, bg="#0f1d3f", padx=16, pady=14, highlightthickness=1, highlightbackground="#22447d")
        status_panel.pack(fill="x", padx=16, pady=(4, 12))

        row1 = tk.Frame(status_panel, bg="#0f1d3f")
        row1.pack(fill="x")

        self.status_dot = tk.Label(
            row1,
            text="\u25CF",
            fg="#22c55e",
            bg="#0f1d3f",
            font=("Segoe UI", 14),
        )
        self.status_dot.pack(side="left")

        self.status_label = tk.Label(
            row1,
            text="Idle",
            fg="#dbeafe",
            bg="#0f1d3f",
            font=("Segoe UI Semibold", 11),
        )
        self.status_label.pack(side="left", padx=(8, 0))

        self.progress = ttk.Progressbar(
            status_panel,
            mode="indeterminate",
            style="Work.Horizontal.TProgressbar",
        )
        self.progress.pack(fill="x", pady=(10, 0))

        score_panel = tk.Frame(parent, bg="#0d1733", padx=16, pady=10)
        score_panel.pack(fill="both", expand=True)

        tk.Label(
            score_panel,
            text="Latest Multimodal Score",
            fg="#d6e6ff",
            bg="#0d1733",
            font=("Segoe UI Semibold", 12),
        ).pack(anchor="w", pady=(0, 8))

        cards = tk.Frame(score_panel, bg="#0d1733")
        cards.pack(fill="x")

        face_card, self.face_value = self._make_score_card(cards, "Face Score", "#4f8cff")
        face_card.grid(row=0, column=0, padx=(0, 10), sticky="nsew")

        phrase_card, self.phrase_value = self._make_score_card(
            cards, "Passphrase Score", "#1fbf9f"
        )
        phrase_card.grid(row=0, column=1, padx=10, sticky="nsew")

        voice_card, self.voice_value = self._make_score_card(cards, "Voice Score", "#a56dff")
        voice_card.grid(row=0, column=2, padx=10, sticky="nsew")

        final_card, self.final_value = self._make_score_card(cards, "Final Score", "#f59e0b")
        final_card.grid(row=0, column=3, padx=(10, 0), sticky="nsew")

        cards.grid_columnconfigure(0, weight=1)
        cards.grid_columnconfigure(1, weight=1)
        cards.grid_columnconfigure(2, weight=1)
        cards.grid_columnconfigure(3, weight=1)

        self.decision_label = tk.Label(
            score_panel,
            text=f"Decision: WAITING (threshold {MULTIMODAL_ACCESS_THRESHOLD:.2f})",
            fg="#bfdbfe",
            bg="#0d1733",
            font=("Segoe UI Semibold", 13),
        )
        self.decision_label.pack(anchor="w", pady=(14, 0))

    def _build_logs(self, parent):
        log_header = tk.Frame(parent, bg="#0d1733", padx=16, pady=16)
        log_header.pack(fill="x")

        tk.Label(
            log_header,
            text="Live Process Logs",
            fg="#e2eeff",
            bg="#0d1733",
            font=("Segoe UI Semibold", 12),
        ).pack(anchor="w")

        tk.Label(
            log_header,
            text="Camera/microphone/model messages appear here in real time",
            fg="#8aa4d8",
            bg="#0d1733",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(4, 0))

        self.log_box = ScrolledText(
            parent,
            bg="#081028",
            fg="#e5f0ff",
            insertbackground="#e5f0ff",
            relief="flat",
            borderwidth=0,
            font=("Consolas", 10),
            wrap="word",
        )
        self.log_box.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self.log_box.configure(state="disabled")

        self._append_log("GUI started. Enter username and choose an action.\n")

    def _make_action_button(self, parent, text, color, command):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            fg="#f8fbff",
            bg=color,
            activeforeground="#ffffff",
            activebackground=color,
            relief="flat",
            bd=0,
            padx=10,
            pady=9,
            cursor="hand2",
            font=("Segoe UI Semibold", 10),
        )
        normal_color = color
        hover_color = self._adjust_color(color, 1.15)

        btn.bind("<Enter>", lambda _e: btn.configure(bg=hover_color, activebackground=hover_color))
        btn.bind("<Leave>", lambda _e: btn.configure(bg=normal_color, activebackground=normal_color))
        return btn

    def _make_score_card(self, parent, label, color):
        card = tk.Frame(parent, bg="#101d3a", padx=10, pady=10, highlightthickness=1, highlightbackground="#233760")
        tk.Label(
            card,
            text=label,
            fg="#9cb8ee",
            bg="#101d3a",
            font=("Segoe UI", 9),
        ).pack(anchor="w")
        value_label = tk.Label(
            card,
            text="0.0000",
            fg=color,
            bg="#101d3a",
            font=("Segoe UI Semibold", 15),
        )
        value_label.pack(anchor="w", pady=(4, 0))
        return card, value_label

    def _adjust_color(self, hex_color, factor):
        hex_color = hex_color.lstrip("#")
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        r = min(255, int(r * factor))
        g = min(255, int(g * factor))
        b = min(255, int(b * factor))
        return f"#{r:02x}{g:02x}{b:02x}"

    def _append_log(self, text: str):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def _animate_status_dot(self):
        idle_colors = ["#22c55e", "#34d399", "#22c55e", "#16a34a"]
        busy_colors = ["#f59e0b", "#fbbf24", "#f59e0b", "#f97316"]
        palette = busy_colors if self.busy else idle_colors
        self.status_dot.configure(fg=palette[self._pulse_index % len(palette)])
        self._pulse_index += 1
        self.root.after(220, self._animate_status_dot)

    def _poll_queue(self):
        try:
            while True:
                item = self.queue.get_nowait()
                kind = item[0]
                if kind == "log":
                    self._append_log(item[1])
                elif kind == "done":
                    self._on_task_complete()
                elif kind == "result":
                    self.pending_result = item[1]
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _set_busy(self, busy: bool, message: str):
        self.busy = busy
        self.status_label.configure(text=message)
        state = "disabled" if busy else "normal"
        for btn in (self.btn_face, self.btn_voice, self.btn_login, self.btn_clear):
            btn.configure(state=state)
        if busy:
            self.progress.start(12)
        else:
            self.progress.stop()

    def _run_in_worker(self, action_name: str, func):
        if self.busy:
            return
        self.pending_result = None
        self.current_action = action_name
        self._set_busy(True, f"{action_name} running...")

        def worker():
            writer = QueueWriter(self.queue)
            try:
                with redirect_stdout(writer), redirect_stderr(writer):
                    result = func()
                self.queue.put(("result", result))
            except Exception:
                self.queue.put(("log", traceback.format_exc()))
                self.queue.put(("result", None))
            finally:
                self.queue.put(("done", None))

        threading.Thread(target=worker, daemon=True).start()

    def _on_task_complete(self):
        result = self.pending_result
        self._set_busy(False, f"{self.current_action} completed")

        if self.current_action == "Login" and isinstance(result, dict):
            self._update_score_cards(result)
            anti_pass = bool(result.get("antispoof_pass", True))
            anti_score = float(result.get("antispoof_score", 0.0))
            reject_reason = str(result.get("reject_reason", "")).strip()
            if result.get("granted"):
                self.decision_label.configure(
                    text=(
                        f"Decision: ACCESS GRANTED (score {result['final_score']:.4f}, "
                        f"anti-spoof {anti_score:.3f} {'PASS' if anti_pass else 'FAIL'})"
                    ),
                    fg="#4ade80",
                )
            else:
                reason_text = ""
                if reject_reason:
                    reason_text = f", reason: {reject_reason}"
                self.decision_label.configure(
                    text=(
                        f"Decision: ACCESS DENIED (score {result['final_score']:.4f}, "
                        f"anti-spoof {anti_score:.3f} {'PASS' if anti_pass else 'FAIL'}"
                        f"{reason_text})"
                    ),
                    fg="#f87171",
                )
        elif self.current_action.startswith("Register"):
            ok = bool(result)
            if ok:
                self._append_log(f"\n{self.current_action} finished successfully.\n")
            else:
                self._append_log(f"\n{self.current_action} did not complete.\n")

    def _update_score_cards(self, details: dict):
        self.face_value.configure(text=f"{details.get('face_score', 0.0):.4f}")
        self.phrase_value.configure(text=f"{details.get('phrase_score', 0.0):.4f}")
        self.voice_value.configure(text=f"{details.get('voice_score', 0.0):.4f}")
        self.final_value.configure(text=f"{details.get('final_score', 0.0):.4f}")

    def _get_username(self):
        username = self.username_var.get().strip()
        if not username:
            messagebox.showwarning("Missing Username", "Please enter a username first.")
            return ""
        return username

    def _ask_overwrite_if_exists(self, db_path: str, username: str, label: str):
        db = load_pickle(db_path, default={})
        if username not in db:
            return False
        return messagebox.askyesno(
            "Profile Exists",
            f"{label} profile already exists for '{username}'.\nOverwrite it?",
        )

    def on_register_face(self):
        username = self._get_username()
        if not username:
            return

        overwrite = self._ask_overwrite_if_exists(FACE_DB_PATH, username, "Face")
        self._run_in_worker(
            "Register Face",
            lambda: register_face_user(username=username, force_overwrite=overwrite),
        )

    def on_register_voice(self):
        username = self._get_username()
        if not username:
            return

        overwrite = self._ask_overwrite_if_exists(VOICE_DB_PATH, username, "Voice")
        self._run_in_worker(
            "Register Voice",
            lambda: register_voice_user(username=username, force_overwrite=overwrite),
        )

    def on_login(self):
        username = self._get_username()
        if not username:
            return

        self._run_in_worker(
            "Login",
            lambda: authenticate_user_with_details(username=username, verbose=False),
        )

    def on_clear_logs(self):
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")
        self._append_log("Logs cleared.\n")


def main():
    root = tk.Tk()
    app = MultimodalAuthGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()

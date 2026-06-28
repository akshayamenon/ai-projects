"""Desktop GUI for the RAG pipeline.

Generic by design: this file only talks to the RAGBackend interface
(backends/base.py). It doesn't know or care which embedding model or
LLM a backend uses. Add a new backend in backends/ and it shows up in
the dropdown automatically — this file never needs to change.
"""
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from dotenv import load_dotenv

from backends import AVAILABLE_BACKENDS


class RAGApp(tk.Tk):
    def __init__(self):
        super().__init__()
        load_dotenv()

        self.title("Simple RAG")
        self.geometry("760x640")
        self.minsize(600, 500)

        self.backend_classes = {cls.name: cls for cls in AVAILABLE_BACKENDS}
        self.backend = None
        self.selected_file = None

        self._build_layout()
        self._on_backend_change()  # instantiate the default backend

    # ---------- layout ----------

    def _build_layout(self):
        pad = {"padx": 10, "pady": 6}

        # Backend selector
        top = ttk.Frame(self)
        top.pack(fill="x", **pad)
        ttk.Label(top, text="RAG backend:").pack(side="left")
        self.backend_var = tk.StringVar(value=AVAILABLE_BACKENDS[0].name)
        backend_menu = ttk.OptionMenu(
            top, self.backend_var, self.backend_var.get(),
            *self.backend_classes.keys(),
            command=lambda _: self._on_backend_change(),
        )
        backend_menu.pack(side="left", padx=8)

        # File picker + ingest
        file_frame = ttk.LabelFrame(self, text="1. Document")
        file_frame.pack(fill="x", **pad)

        row = ttk.Frame(file_frame)
        row.pack(fill="x", padx=8, pady=8)
        self.file_label = ttk.Label(row, text="No file selected", foreground="gray")
        self.file_label.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse...", command=self._browse_file).pack(side="right")

        settings_row = ttk.Frame(file_frame)
        settings_row.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Label(settings_row, text="chunk_size:").pack(side="left")
        self.chunk_size_var = tk.StringVar(value="200")
        ttk.Entry(settings_row, textvariable=self.chunk_size_var, width=6).pack(side="left", padx=(4, 12))
        ttk.Label(settings_row, text="overlap:").pack(side="left")
        self.overlap_var = tk.StringVar(value="20")
        ttk.Entry(settings_row, textvariable=self.overlap_var, width=6).pack(side="left", padx=4)

        self.ingest_btn = ttk.Button(file_frame, text="Ingest document", command=self._on_ingest)
        self.ingest_btn.pack(padx=8, pady=(0, 8), anchor="w")

        # Question + query
        query_frame = ttk.LabelFrame(self, text="2. Ask a question")
        query_frame.pack(fill="x", **pad)

        q_row = ttk.Frame(query_frame)
        q_row.pack(fill="x", padx=8, pady=8)
        self.question_var = tk.StringVar()
        question_entry = ttk.Entry(q_row, textvariable=self.question_var)
        question_entry.pack(side="left", fill="x", expand=True)
        question_entry.bind("<Return>", lambda _e: self._on_query())

        ttk.Label(q_row, text="top_k:").pack(side="left", padx=(8, 2))
        self.top_k_var = tk.StringVar(value="4")
        ttk.Entry(q_row, textvariable=self.top_k_var, width=4).pack(side="left")

        self.query_btn = ttk.Button(query_frame, text="Ask", command=self._on_query)
        self.query_btn.pack(padx=8, pady=(0, 8), anchor="w")

        # Output
        output_frame = ttk.LabelFrame(self, text="Output")
        output_frame.pack(fill="both", expand=True, **pad)

        self.output_text = tk.Text(output_frame, wrap="word", state="disabled")
        scrollbar = ttk.Scrollbar(output_frame, command=self.output_text.yview)
        self.output_text.configure(yscrollcommand=scrollbar.set)
        self.output_text.pack(side="left", fill="both", expand=True, padx=(8, 0), pady=8)
        scrollbar.pack(side="right", fill="y", pady=8)

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(self, textvariable=self.status_var, relief="sunken", anchor="w").pack(fill="x")

    # ---------- backend wiring ----------

    def _on_backend_change(self):
        backend_cls = self.backend_classes[self.backend_var.get()]
        self.backend = backend_cls()
        self._log(f"Backend set to: {self.backend.name}")

    # ---------- actions ----------

    def _browse_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("Documents", "*.txt *.md *.pdf"), ("All files", "*.*")]
        )
        if path:
            self.selected_file = path
            self.file_label.config(text=path, foreground="black")

    def _on_ingest(self):
        if not self.selected_file:
            messagebox.showwarning("No file", "Choose a document first.")
            return
        try:
            chunk_size = int(self.chunk_size_var.get())
            overlap = int(self.overlap_var.get())
        except ValueError:
            messagebox.showerror("Invalid input", "chunk_size and overlap must be integers.")
            return

        self._set_busy(True, "Ingesting (downloading/loading embedding model on first run)...")
        self._run_async(
            lambda: self.backend.ingest(self.selected_file, chunk_size=chunk_size, overlap=overlap),
            on_done=lambda status: self._log(f"\n[Ingest] {status}"),
        )

    def _on_query(self):
        question = self.question_var.get().strip()
        if not question:
            return
        if not self.backend.is_ready():
            messagebox.showwarning("No index", "Ingest a document first.")
            return
        try:
            top_k = int(self.top_k_var.get())
        except ValueError:
            messagebox.showerror("Invalid input", "top_k must be an integer.")
            return

        self._set_busy(True, "Retrieving + asking Claude...")
        self._run_async(
            lambda: self.backend.query(question, top_k=top_k),
            on_done=lambda result: self._show_query_result(question, result),
        )

    def _show_query_result(self, question: str, result: dict):
        lines = [f"\nQ: {question}", "\nRetrieved chunks:"]
        for chunk, score in result["chunks"]:
            preview = chunk[:100].replace("\n", " ")
            lines.append(f"  [{score:.3f}] {preview}...")
        lines.append(f"\nAnswer:\n{result['answer']}\n")
        self._log("\n".join(lines))

    # ---------- async + logging helpers ----------

    def _run_async(self, work_fn, on_done):
        def runner():
            try:
                result = work_fn()
                self.after(0, lambda: (self._set_busy(False), on_done(result)))
            except Exception as exc:
                # Python deletes `exc` the moment this except block exits.
                # self.after() runs the lambda later, on the Tk main loop —
                # by then `exc` no longer exists, so capture the message as
                # a plain string now, while it's still alive.
                error_message = str(exc)
                self.after(0, lambda: (self._set_busy(False), self._log(f"\nERROR: {error_message}")))

        threading.Thread(target=runner, daemon=True).start()

    def _set_busy(self, busy: bool, message: str = "Ready"):
        self.status_var.set(message)
        state = "disabled" if busy else "normal"
        self.ingest_btn.config(state=state)
        self.query_btn.config(state=state)
        if not busy:
            self.status_var.set("Ready")

    def _log(self, text: str):
        self.output_text.config(state="normal")
        self.output_text.insert("end", text + "\n")
        self.output_text.see("end")
        self.output_text.config(state="disabled")


if __name__ == "__main__":
    app = RAGApp()
    app.mainloop()
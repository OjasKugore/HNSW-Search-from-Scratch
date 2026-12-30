"""Windows-friendly Python/Tkinter interface for the C HNSW GloVe word search engine.

Mirrors the macOS Vector Search app by wrapping hnsw_demo.exe:
  - Auto-builds & caches a binary .idx index for the selected GloVe file
  - Word search with clickable examples and double-click-to-pivot results
  - Quick / Balanced / Thorough modes (ef_search = 20 / 50 / 200)
  - Optional exact-search comparison (--verify) showing Recall@k & latency
  - Tools to run unit tests, benchmark, and open visualizer.html
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = REPO_ROOT / ".build" / "glove_ui"
DEMO_EXE = REPO_ROOT / ("hnsw_demo.exe" if os.name == "nt" else "hnsw_demo")
TEST_EXE = REPO_ROOT / ("test_hnsw.exe" if os.name == "nt" else "test_hnsw")
BENCH_EXE = REPO_ROOT / ("hnsw_bench.exe" if os.name == "nt" else "hnsw_bench")
VISUALIZER_HTML = REPO_ROOT / "visualizer.html"

SEARCH_MODES = {
    "Quick (ef=20)": 20,
    "Balanced (ef=50)": 50,
    "Thorough (ef=200)": 200,
}

DEFAULT_EXAMPLES = ["king", "queen", "paris", "computer", "water", "music", "happy", "car"]

RESULT_RE = re.compile(r"^\s*(\d+)\.\s+(\S+)\s+([0-9]+(?:\.[0-9]+)?)\s*$", re.MULTILINE)
NODES_RE = re.compile(r"Nodes:\s*(\d+),\s*dimensions:\s*(\d+)")
RECALL_RE = re.compile(r"Recall@\d+:\s*([0-9.]+)")
TIME_RE = re.compile(r"Mean query time:\s*HNSW\s*([0-9.]+)\s*us,\s*brute force\s*([0-9.]+)\s*us")


def find_default_dataset() -> Path | None:
    candidates = [
        DATA_DIR / "glove.6B.50d.first-50000.txt",
        DATA_DIR / "glove.6B.50d.txt",
        DATA_DIR / "sample_vectors.txt",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def parse_demo_output(text: str) -> dict:
    matches = []
    for rank, word, dist_str in RESULT_RE.findall(text):
        dist = float(dist_str)
        matches.append((int(rank), word, dist, max(-1.0, min(1.0, 1.0 - dist))))

    stats = {}
    if m := NODES_RE.search(text):
        stats["nodes"] = int(m.group(1))
        stats["dim"] = int(m.group(2))
    if m := RECALL_RE.search(text):
        stats["recall"] = float(m.group(1))
    if m := TIME_RE.search(text):
        stats["hnsw_us"] = float(m.group(1))
        stats["exact_us"] = float(m.group(2))

    return {"matches": matches, "stats": stats}


def read_vocab_preview(txt_path: Path, limit: int = 50000) -> set[str]:
    vocab: set[str] = set()
    try:
        with txt_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    vocab.add(parts[0])
                if len(vocab) >= limit:
                    break
    except OSError:
        pass
    return vocab


class GloveSearchApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("HNSW GloVe Vector Search")
        self.root.geometry("760x600")
        self.root.minsize(640, 520)

        self.index_path: Path | None = None
        self.source_label: str = "No dataset loaded"
        self.busy: bool = False
        self.example_buttons: list[ttk.Button] = []

        self.query_var = tk.StringVar()
        self.mode_var = tk.StringVar(value="Balanced (ef=50)")
        self.k_var = tk.IntVar(value=5)
        self.verify_var = tk.BooleanVar(value=True)
        self.dataset_var = tk.StringVar(value="Loading default dataset...")
        self.status_var = tk.StringVar(value="Ready.")

        self._configure_style()
        self._build_ui()

        if not DEMO_EXE.is_file():
            self.dataset_var.set(f"Missing {DEMO_EXE.name} — build with mingw32-make first.")
            self.status_var.set("Run 'mingw32-make' inside the repository folder.")
            return

        default_data = find_default_dataset()
        if default_data:
            self.load_source(default_data)
        else:
            self.dataset_var.set("No GloVe file found in data/. Click 'Load File...' to select one.")

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("vista" if os.name == "nt" else "clam")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("Segoe UI", 14, "bold"))
        style.configure("Subtitle.TLabel", font=("Segoe UI", 9), foreground="#555555")
        style.configure("Status.TLabel", font=("Segoe UI", 9), foreground="#333333")
        style.configure("Treeview", rowheight=26, font=("Segoe UI", 10))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill=tk.BOTH, expand=True)

        # Header
        header = ttk.Frame(outer)
        header.pack(fill=tk.X, pady=(0, 10))

        title_box = ttk.Frame(header)
        title_box.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(title_box, text="HNSW GloVe Vector Search", style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(title_box, textvariable=self.dataset_var, style="Subtitle.TLabel").pack(anchor=tk.W)

        ttk.Button(header, text="Load File...", command=self._choose_file).pack(side=tk.RIGHT, padx=(8, 0))

        # Search row
        search_frame = ttk.Frame(outer)
        search_frame.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(search_frame, text="Word:").pack(side=tk.LEFT, padx=(0, 6))
        self.entry = ttk.Entry(search_frame, textvariable=self.query_var, font=("Segoe UI", 11))
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.entry.bind("<Return>", lambda _e: self.run_search())

        self.search_btn = ttk.Button(search_frame, text="Search", command=self.run_search)
        self.search_btn.pack(side=tk.LEFT, padx=(8, 0))

        # Examples row
        self.examples_frame = ttk.Frame(outer)
        self.examples_frame.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(self.examples_frame, text="Examples:", style="Subtitle.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        self._populate_examples(DEFAULT_EXAMPLES[:6])

        # Options row
        opts = ttk.Frame(outer)
        opts.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(opts, text="Mode:").pack(side=tk.LEFT, padx=(0, 4))
        mode_box = ttk.Combobox(
            opts,
            textvariable=self.mode_var,
            values=list(SEARCH_MODES.keys()),
            state="readonly",
            width=18,
        )
        mode_box.pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(opts, text="Top k:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Spinbox(opts, from_=1, to=50, textvariable=self.k_var, width=4).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Checkbutton(
            opts,
            text="Compare with exact search (--verify)",
            variable=self.verify_var,
        ).pack(side=tk.LEFT)

        # Results table
        table_frame = ttk.Frame(outer)
        table_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        columns = ("rank", "word", "distance", "similarity")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="browse")
        self.tree.heading("rank", text="#")
        self.tree.heading("word", text="Neighbor Word")
        self.tree.heading("distance", text="Cosine Distance")
        self.tree.heading("similarity", text="Cosine Similarity")

        self.tree.column("rank", width=50, anchor=tk.CENTER, stretch=False)
        self.tree.column("word", width=260, anchor=tk.W)
        self.tree.column("distance", width=160, anchor=tk.E)
        self.tree.column("similarity", width=160, anchor=tk.E)

        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.tree.bind("<Double-1>", self._on_row_double_click)

        # Status bar
        status_frame = ttk.Frame(outer, padding=(0, 4))
        status_frame.pack(fill=tk.X)
        ttk.Label(status_frame, textvariable=self.status_var, style="Status.TLabel").pack(side=tk.LEFT)

        # Tools bar
        tools = ttk.Separator(outer, orient=tk.HORIZONTAL)
        tools.pack(fill=tk.X, pady=(6, 8))

        footer = ttk.Frame(outer)
        footer.pack(fill=tk.X)
        ttk.Button(footer, text="Run Engine Tests", command=self._run_tests).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(footer, text="Benchmark (N=1000)", command=self._run_benchmark).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(footer, text="Open Visualizer", command=self._open_visualizer).pack(side=tk.LEFT)
        ttk.Label(
            footer,
            text="Double-click any result to search it",
            style="Subtitle.TLabel",
        ).pack(side=tk.RIGHT)

        self.entry.focus_set()

    def _populate_examples(self, words: list[str]) -> None:
        for btn in self.example_buttons:
            btn.destroy()
        self.example_buttons.clear()
        for w in words:
            btn = ttk.Button(
                self.examples_frame,
                text=w,
                command=lambda word=w: self._search_example(word),
            )
            btn.pack(side=tk.LEFT, padx=(0, 4))
            self.example_buttons.append(btn)

    def _search_example(self, word: str) -> None:
        self.query_var.set(word)
        self.run_search()

    def _on_row_double_click(self, _event: tk.Event) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        values = self.tree.item(selected[0], "values")
        if len(values) >= 2:
            self.query_var.set(values[1])
            self.run_search()

    def _choose_file(self) -> None:
        path_str = filedialog.askopenfilename(
            title="Select GloVe vectors (.txt) or saved HNSW index (.idx)",
            initialdir=str(DATA_DIR if DATA_DIR.is_dir() else REPO_ROOT),
            filetypes=[
                ("GloVe / HNSW files", "*.txt *.idx"),
                ("Text vector files", "*.txt"),
                ("Saved HNSW index", "*.idx"),
                ("All files", "*.*"),
            ],
        )
        if path_str:
            self.load_source(Path(path_str))

    def _set_busy(self, busy: bool) -> None:
        self.busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.search_btn.configure(state=state)
        self.root.configure(cursor="watch" if busy else "")

    def load_source(self, path: Path) -> None:
        if self.busy:
            return
        self._set_busy(True)
        self.source_label = path.name
        self.dataset_var.set(f"Loading {path.name}...")
        self.status_var.set("Building or opening HNSW index...")

        def worker() -> None:
            try:
                examples = DEFAULT_EXAMPLES[:6]
                if path.suffix.lower() == ".idx":
                    idx_path = path
                    info_proc = subprocess.run(
                        [str(DEMO_EXE), "--load", str(idx_path), "--queries", "1", "--k", "1"],
                        capture_output=True,
                        text=True,
                        cwd=str(REPO_ROOT),
                    )
                    if info_proc.returncode != 0:
                        raise RuntimeError(info_proc.stderr.strip() or f"Failed to load {path.name}")
                    parsed = parse_demo_output(info_proc.stdout)
                else:
                    CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    idx_path = CACHE_DIR / f"{path.stem}.idx"
                    need_build = (
                        not idx_path.is_file()
                        or idx_path.stat().st_mtime < path.stat().st_mtime
                    )
                    if need_build:
                        build_proc = subprocess.run(
                            [str(DEMO_EXE), "--vectors", str(path), "--save", str(idx_path)],
                            capture_output=True,
                            text=True,
                            cwd=str(REPO_ROOT),
                        )
                        if build_proc.returncode != 0:
                            raise RuntimeError(build_proc.stderr.strip() or f"Failed to index {path.name}")
                        parsed = parse_demo_output(build_proc.stdout)
                    else:
                        info_proc = subprocess.run(
                            [str(DEMO_EXE), "--load", str(idx_path), "--queries", "1", "--k", "1"],
                            capture_output=True,
                            text=True,
                            cwd=str(REPO_ROOT),
                        )
                        if info_proc.returncode != 0:
                            raise RuntimeError(info_proc.stderr.strip() or f"Failed to load cached {idx_path.name}")
                        parsed = parse_demo_output(info_proc.stdout)

                    vocab = read_vocab_preview(path)
                    matched_examples = [w for w in DEFAULT_EXAMPLES if w in vocab][:6]
                    if matched_examples:
                        examples = matched_examples

                self.root.after(0, lambda: self._on_loaded(idx_path, path.name, parsed["stats"], examples))
            except Exception as exc:
                self.root.after(0, lambda err=str(exc): self._on_error(err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_loaded(self, idx_path: Path, name: str, stats: dict, examples: list[str]) -> None:
        self.index_path = idx_path
        nodes = stats.get("nodes")
        dim = stats.get("dim")
        if nodes and dim:
            self.dataset_var.set(f"Dataset: {name}  ({nodes:,} words, {dim}D cosine)  •  Cached: {idx_path.name}")
        else:
            self.dataset_var.set(f"Dataset: {name}")
        self._populate_examples(examples)
        self.status_var.set("Index ready. Type a word and press Enter.")
        self._set_busy(False)

    def _on_error(self, message: str) -> None:
        self._set_busy(False)
        self.status_var.set(f"Error: {message}")
        messagebox.showerror("HNSW Search Error", message)

    def run_search(self) -> None:
        if self.busy:
            return
        if not self.index_path or not self.index_path.is_file():
            self.status_var.set("Load a GloVe dataset first.")
            return
        word = self.query_var.get().strip()
        if not word:
            self.status_var.set("Enter a word to search.")
            return
        try:
            k = max(1, min(50, int(self.k_var.get())))
        except (tk.TclError, ValueError):
            k = 5
            self.k_var.set(5)

        ef = SEARCH_MODES.get(self.mode_var.get(), 50)
        verify = self.verify_var.get()
        cmd = [
            str(DEMO_EXE),
            "--load",
            str(self.index_path),
            "--query",
            word,
            "--k",
            str(k),
            "--ef-search",
            str(ef),
        ]
        if verify:
            cmd.append("--verify")

        self._set_busy(True)
        self.status_var.set(f"Searching for '{word}' (ef_search={ef})...")

        def worker() -> None:
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
                if proc.returncode != 0:
                    err = proc.stderr.strip() or f"Query failed for '{word}'."
                    self.root.after(0, lambda e=err: self._on_search_failed(e))
                    return
                parsed = parse_demo_output(proc.stdout)
                self.root.after(0, lambda: self._on_search_done(word, ef, parsed))
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): self._on_error(e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_search_failed(self, err: str) -> None:
        self._set_busy(False)
        for row in self.tree.get_children():
            self.tree.delete(row)
        self.status_var.set(err)

    def _on_search_done(self, word: str, ef: int, parsed: dict) -> None:
        self._set_busy(False)
        for row in self.tree.get_children():
            self.tree.delete(row)

        matches = parsed["matches"]
        for rank, nbr_word, dist, sim in matches:
            self.tree.insert("", tk.END, values=(rank, nbr_word, f"{dist:.6f}", f"{sim:.6f}"))

        stats = parsed["stats"]
        if "recall" in stats and "hnsw_us" in stats:
            self.status_var.set(
                f"'{word}' (ef={ef})  •  Recall@{len(matches)}: {stats['recall']*100:.1f}%  •  "
                f"HNSW: {stats['hnsw_us']:.1f} µs  vs  Exact: {stats['exact_us']:.1f} µs"
            )
        else:
            self.status_var.set(f"Showing top {len(matches)} neighbors of '{word}' (ef={ef}).")

    def _show_output_window(self, title: str, cmd: list[str]) -> None:
        win = tk.Toplevel(self.root)
        win.title(title)
        win.geometry("680x380")

        txt = tk.Text(win, font=("Consolas", 10), wrap=tk.NONE, state=tk.NORMAL)
        txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        txt.insert(tk.END, f"Running: {' '.join(cmd)}\n\n")
        txt.configure(state=tk.DISABLED)

        def worker() -> None:
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
                out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
                out += f"\n[Exit code: {proc.returncode}]"
            except Exception as exc:
                out = f"Error: {exc}"

            def update() -> None:
                if txt.winfo_exists():
                    txt.configure(state=tk.NORMAL)
                    txt.insert(tk.END, out)
                    txt.configure(state=tk.DISABLED)

            self.root.after(0, update)

        threading.Thread(target=worker, daemon=True).start()

    def _run_tests(self) -> None:
        if not TEST_EXE.is_file():
            messagebox.showinfo("Not Built", f"{TEST_EXE.name} not found. Run 'mingw32-make test' first.")
            return
        self._show_output_window("HNSW Engine Unit Tests", [str(TEST_EXE)])

    def _run_benchmark(self) -> None:
        if not BENCH_EXE.is_file():
            messagebox.showinfo("Not Built", f"{BENCH_EXE.name} not found. Run 'mingw32-make benchmark N=1000' first.")
            return
        self._show_output_window("HNSW Benchmark (N=1000)", [str(BENCH_EXE), "1000"])

    def _open_visualizer(self) -> None:
        if not VISUALIZER_HTML.is_file():
            messagebox.showerror("Missing File", f"Could not find {VISUALIZER_HTML}")
            return
        webbrowser.open(VISUALIZER_HTML.as_uri())


def main() -> None:
    root = tk.Tk()
    GloveSearchApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

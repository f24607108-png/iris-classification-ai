"""
Project 2: Data Classification Using AI — GUI Version (Pro / Polished UI)
DecodeLabs Industrial Training Kit - Batch 2026

Same pipeline as classifier_gui.py, redesigned for a friendlier, more
professional look: card-based layout, brighter accent colors, live
sliders, quick-fill sample buttons, and color-coded results.

Pipeline (IPO framework):
  INPUT   -> Load Iris dataset, scale features
  PROCESS -> Train/test split, K-Nearest Neighbors classifier
  OUTPUT  -> Accuracy, Confusion Matrix, F1 score, live prediction
"""

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# -------------------------------------------------------------------
# COLOR PALETTE
# -------------------------------------------------------------------
COLOR_BG = "#F1F5FB"        # app background, soft blue-grey
COLOR_CARD = "#FFFFFF"      # card background
COLOR_PRIMARY = "#2563EB"   # bright blue — main actions
COLOR_PRIMARY_DARK = "#1E3A8A"
COLOR_ACCENT = "#06B6D4"    # teal accent
COLOR_SUCCESS = "#10B981"   # green — predictions / success
COLOR_WARNING = "#F59E0B"   # amber — hints
COLOR_TEXT = "#1E293B"      # near-black slate
COLOR_SUBTEXT = "#64748B"   # muted grey
COLOR_BORDER = "#E2E8F0"

SPECIES_COLORS = {
    "setosa": "#10B981",
    "versicolor": "#F59E0B",
    "virginica": "#EF4444",
}

SPECIES_ICON = {"setosa": "🌱", "versicolor": "🌼", "virginica": "🌺"}

FONT_TITLE = ("Segoe UI", 20, "bold")
FONT_SUBTITLE = ("Segoe UI", 10)
FONT_SECTION = ("Segoe UI", 12, "bold")
FONT_LABEL = ("Segoe UI", 10)
FONT_LABEL_BOLD = ("Segoe UI", 10, "bold")
FONT_BIG_NUMBER = ("Segoe UI", 26, "bold")
FONT_BTN = ("Segoe UI", 11, "bold")
FONT_MONO = ("Consolas", 10)


def card(parent, **kwargs):
    """A simple flat 'card' panel with padding and a subtle border."""
    frame = tk.Frame(parent, bg=COLOR_CARD, highlightbackground=COLOR_BORDER,
                      highlightthickness=1, bd=0, **kwargs)
    return frame


class ClassifierGUI:
    def __init__(self, root):
        self.root = root
        root.title("Project 2 — Iris Data Classification (KNN)")
        root.geometry("880x720")
        root.minsize(820, 680)
        root.configure(bg=COLOR_BG)

        self._configure_style()

        self.model = None
        self.scaler = None
        self.feature_names = None
        self.target_names = None

        self._build_header()
        self._build_controls()
        self._build_tabs()

    # -----------------------------------------------------------
    # STYLE
    # -----------------------------------------------------------
    def _configure_style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TNotebook", background=COLOR_BG, borderwidth=0)
        style.configure(
            "TNotebook.Tab", padding=(16, 10), font=("Segoe UI", 10, "bold"),
            background=COLOR_CARD, foreground=COLOR_SUBTEXT
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", COLOR_PRIMARY)],
            foreground=[("selected", "white")],
        )

        style.configure(
            "Horizontal.TScale", background=COLOR_CARD, troughcolor=COLOR_BORDER
        )

    # -----------------------------------------------------------
    # HEADER
    # -----------------------------------------------------------
    def _build_header(self):
        header = tk.Frame(self.root, bg=COLOR_PRIMARY_DARK)
        header.pack(fill="x")

        inner = tk.Frame(header, bg=COLOR_PRIMARY_DARK)
        inner.pack(fill="x", padx=24, pady=16)

        tk.Label(
            inner, text="🌸 Iris Flower Classifier", bg=COLOR_PRIMARY_DARK, fg="white",
            font=FONT_TITLE
        ).pack(anchor="w")
        tk.Label(
            inner,
            text="Project 2 · Supervised Learning with K-Nearest Neighbors · DecodeLabs Training Kit",
            bg=COLOR_PRIMARY_DARK, fg="#C7D2FE", font=FONT_SUBTITLE
        ).pack(anchor="w", pady=(2, 0))

    # -----------------------------------------------------------
    # CONTROLS CARD
    # -----------------------------------------------------------
    def _build_controls(self):
        outer = tk.Frame(self.root, bg=COLOR_BG)
        outer.pack(fill="x", padx=20, pady=16)

        panel = card(outer, padx=18, pady=14)
        panel.pack(fill="x")

        tk.Label(panel, text="⚙️  Model Settings", bg=COLOR_CARD, fg=COLOR_TEXT,
                  font=FONT_SECTION).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 10))

        # K slider
        tk.Label(panel, text="Neighbors (K)", bg=COLOR_CARD, fg=COLOR_SUBTEXT, font=FONT_LABEL).grid(
            row=1, column=0, sticky="w"
        )
        self.k_var = tk.IntVar(value=5)
        self.k_value_label = tk.Label(panel, text="5", bg=COLOR_CARD, fg=COLOR_PRIMARY, font=FONT_LABEL_BOLD)
        self.k_value_label.grid(row=1, column=1, sticky="w", padx=(6, 0))
        k_slider = ttk.Scale(
            panel, from_=1, to=15, orient="horizontal", variable=self.k_var,
            command=lambda v: self.k_value_label.config(text=str(int(float(v)))),
            length=200
        )
        k_slider.grid(row=2, column=0, columnspan=2, sticky="w", pady=(2, 12))

        # Test size slider
        tk.Label(panel, text="Test set size", bg=COLOR_CARD, fg=COLOR_SUBTEXT, font=FONT_LABEL).grid(
            row=1, column=2, sticky="w", padx=(24, 0)
        )
        self.test_size_var = tk.DoubleVar(value=0.2)
        self.test_size_label = tk.Label(panel, text="20%", bg=COLOR_CARD, fg=COLOR_PRIMARY, font=FONT_LABEL_BOLD)
        self.test_size_label.grid(row=1, column=3, sticky="w", padx=(6, 0))
        ts_slider = ttk.Scale(
            panel, from_=0.1, to=0.4, orient="horizontal", variable=self.test_size_var,
            command=lambda v: self.test_size_label.config(text=f"{int(float(v)*100)}%"),
            length=200
        )
        ts_slider.grid(row=2, column=2, columnspan=2, sticky="w", padx=(24, 0), pady=(2, 12))

        # Train button
        self.train_btn = tk.Button(
            panel, text="▶  Train & Evaluate Model", command=self.train_model,
            bg=COLOR_PRIMARY, fg="white", font=FONT_BTN, relief="flat",
            activebackground=COLOR_PRIMARY_DARK, activeforeground="white",
            padx=18, pady=8, cursor="hand2", bd=0
        )
        self.train_btn.grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))

        self.status_label = tk.Label(
            panel, text="● Not trained yet", bg=COLOR_CARD, fg=COLOR_SUBTEXT, font=("Segoe UI", 9, "italic")
        )
        self.status_label.grid(row=3, column=2, columnspan=2, sticky="w", padx=(24, 0), pady=(4, 0))

        panel.grid_columnconfigure(4, weight=1)

    # -----------------------------------------------------------
    # TABS
    # -----------------------------------------------------------
    def _build_tabs(self):
        wrapper = tk.Frame(self.root, bg=COLOR_BG)
        wrapper.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        notebook = ttk.Notebook(wrapper)
        notebook.pack(fill="both", expand=True)

        self.metrics_frame = tk.Frame(notebook, bg=COLOR_BG)
        notebook.add(self.metrics_frame, text="  📊  Results  ")
        self._build_metrics_tab()

        self.plot_frame = tk.Frame(notebook, bg=COLOR_BG)
        notebook.add(self.plot_frame, text="  🧩  Confusion Matrix  ")
        self._build_plot_tab()

        self.predict_frame = tk.Frame(notebook, bg=COLOR_BG)
        notebook.add(self.predict_frame, text="  🔮  Try a Prediction  ")
        self._build_prediction_tab()

    # --- Results tab -------------------------------------------------
    def _build_metrics_tab(self):
        top_row = tk.Frame(self.metrics_frame, bg=COLOR_BG)
        top_row.pack(fill="x", pady=(16, 10), padx=4)

        self.accuracy_card, self.accuracy_value = self._make_stat_card(
            top_row, "Accuracy", "—", COLOR_PRIMARY
        )
        self.accuracy_card.pack(side="left", expand=True, fill="both", padx=(0, 8))

        self.f1_card, self.f1_value = self._make_stat_card(
            top_row, "F1 Score (weighted)", "—", COLOR_ACCENT
        )
        self.f1_card.pack(side="left", expand=True, fill="both", padx=(8, 0))

        report_card = card(self.metrics_frame, padx=14, pady=12)
        report_card.pack(fill="both", expand=True, padx=4, pady=(6, 16))

        tk.Label(report_card, text="Classification Report", bg=COLOR_CARD, fg=COLOR_TEXT,
                  font=FONT_SECTION).pack(anchor="w", pady=(0, 8))

        self.metrics_text = tk.Text(
            report_card, height=12, font=FONT_MONO, bg="#F8FAFC", fg=COLOR_TEXT,
            relief="flat", padx=10, pady=10, wrap="none"
        )
        self.metrics_text.pack(fill="both", expand=True)
        self.metrics_text.insert("1.0", "Click 'Train & Evaluate Model' above to run the pipeline.")
        self.metrics_text.config(state="disabled")

    def _make_stat_card(self, parent, title, value, color):
        c = card(parent, padx=16, pady=14)
        tk.Label(c, text=title, bg=COLOR_CARD, fg=COLOR_SUBTEXT, font=FONT_LABEL).pack(anchor="w")
        value_label = tk.Label(c, text=value, bg=COLOR_CARD, fg=color, font=FONT_BIG_NUMBER)
        value_label.pack(anchor="w", pady=(4, 0))
        return c, value_label

    # --- Confusion matrix tab -----------------------------------------
    def _build_plot_tab(self):
        panel = card(self.plot_frame, padx=14, pady=14)
        panel.pack(fill="both", expand=True, padx=4, pady=16)

        tk.Label(panel, text="Confusion Matrix", bg=COLOR_CARD, fg=COLOR_TEXT,
                  font=FONT_SECTION).pack(anchor="w", pady=(0, 8))
        tk.Label(
            panel, text="Rows = actual species, Columns = predicted species. "
                        "Darker diagonal = better performance.",
            bg=COLOR_CARD, fg=COLOR_SUBTEXT, font=("Segoe UI", 9)
        ).pack(anchor="w", pady=(0, 10))

        self.figure = Figure(figsize=(5.5, 4.5), dpi=100)
        self.figure.patch.set_facecolor(COLOR_CARD)
        self.canvas = FigureCanvasTkAgg(self.figure, master=panel)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    # --- Prediction tab -------------------------------------------------
    def _build_prediction_tab(self):
        panel = card(self.predict_frame, padx=18, pady=16)
        panel.pack(fill="both", expand=True, padx=4, pady=16)

        tk.Label(panel, text="Classify a New Flower", bg=COLOR_CARD, fg=COLOR_TEXT,
                  font=FONT_SECTION).pack(anchor="w")
        tk.Label(
            panel, text="Train the model first, then enter measurements (or use a quick-fill sample).",
            bg=COLOR_CARD, fg=COLOR_SUBTEXT, font=("Segoe UI", 9)
        ).pack(anchor="w", pady=(2, 14))

        # Quick-fill sample buttons
        quick_row = tk.Frame(panel, bg=COLOR_CARD)
        quick_row.pack(anchor="w", pady=(0, 16))
        tk.Label(quick_row, text="Quick fill:", bg=COLOR_CARD, fg=COLOR_SUBTEXT, font=FONT_LABEL).pack(side="left", padx=(0, 8))

        samples = {
            "🌱 Setosa-like": (5.1, 3.5, 1.4, 0.2),
            "🌼 Versicolor-like": (6.0, 2.8, 4.3, 1.3),
            "🌺 Virginica-like": (6.7, 3.1, 5.6, 2.1),
        }
        for label, values in samples.items():
            btn = tk.Button(
                quick_row, text=label, command=lambda v=values: self._fill_sample(v),
                bg="#EEF2FF", fg=COLOR_PRIMARY_DARK, font=("Segoe UI", 9, "bold"),
                relief="flat", padx=10, pady=4, cursor="hand2", bd=0
            )
            btn.pack(side="left", padx=4)

        # Input form
        labels = ["Sepal length (cm)", "Sepal width (cm)", "Petal length (cm)", "Petal width (cm)"]
        defaults = [5.8, 3.0, 4.2, 1.3]
        self.feature_vars = []

        form = tk.Frame(panel, bg=COLOR_CARD)
        form.pack(anchor="w", pady=(0, 16))

        for i, (label, default) in enumerate(zip(labels, defaults)):
            row = tk.Frame(form, bg=COLOR_CARD)
            row.grid(row=i // 2, column=i % 2, padx=(0, 30), pady=6, sticky="w")
            tk.Label(row, text=label, bg=COLOR_CARD, fg=COLOR_SUBTEXT, font=FONT_LABEL, width=18, anchor="w").pack(side="left")
            var = tk.DoubleVar(value=default)
            entry = tk.Entry(row, textvariable=var, width=8, font=FONT_LABEL, relief="solid", bd=1,
                              highlightthickness=1, highlightcolor=COLOR_PRIMARY, highlightbackground=COLOR_BORDER)
            entry.pack(side="left", padx=(6, 0), ipady=3)
            self.feature_vars.append(var)

        predict_btn = tk.Button(
            panel, text="🔮  Predict Species", command=self.predict_new_sample,
            bg=COLOR_SUCCESS, fg="white", font=FONT_BTN, relief="flat",
            activebackground="#0D9488", activeforeground="white",
            padx=18, pady=8, cursor="hand2", bd=0
        )
        predict_btn.pack(anchor="w", pady=(4, 16))

        self.prediction_card = card(panel, padx=16, pady=14)
        self.prediction_card.pack(fill="x")
        self.prediction_icon = tk.Label(self.prediction_card, text="🌸", bg=COLOR_CARD, font=("Segoe UI", 24))
        self.prediction_icon.pack(side="left", padx=(0, 12))
        self.prediction_result = tk.Label(
            self.prediction_card, text="Prediction will appear here.",
            bg=COLOR_CARD, font=("Segoe UI", 13, "bold"), fg=COLOR_SUBTEXT, justify="left"
        )
        self.prediction_result.pack(side="left")

    def _fill_sample(self, values):
        for var, val in zip(self.feature_vars, values):
            var.set(val)

    # -----------------------------------------------------------
    # PIPELINE: INPUT -> PROCESS -> OUTPUT
    # -----------------------------------------------------------
    def train_model(self):
        self.train_btn.config(state="disabled", text="⏳  Training...")
        self.status_label.config(text="● Training in progress...", fg=COLOR_WARNING)
        self.root.update_idletasks()

        try:
            # ---- INPUT ----
            data = load_iris()
            X, y = data.data, data.target
            self.feature_names = data.feature_names
            self.target_names = data.target_names

            # ---- PROCESS ----
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size_var.get(), random_state=42, stratify=y
            )

            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)

            k = int(self.k_var.get())
            self.model = KNeighborsClassifier(n_neighbors=k)
            self.model.fit(X_train_scaled, y_train)

            # ---- OUTPUT ----
            predictions = self.model.predict(X_test_scaled)
            acc = accuracy_score(y_test, predictions)
            f1 = f1_score(y_test, predictions, average="weighted")
            cm = confusion_matrix(y_test, predictions)
            report = classification_report(y_test, predictions, target_names=self.target_names)

            self._show_metrics(acc, f1, report, k, len(X_train), len(X_test))
            self._plot_confusion_matrix(cm)

            self.status_label.config(
                text=f"● Trained on {len(X_train)} samples · tested on {len(X_test)} samples",
                fg=COLOR_SUCCESS
            )

        except Exception as e:
            self.status_label.config(text="● Training failed", fg="#EF4444")
            messagebox.showerror("Error", f"Something went wrong:\n{e}")
        finally:
            self.train_btn.config(state="normal", text="▶  Train & Evaluate Model")

    def _show_metrics(self, acc, f1, report, k, n_train, n_test):
        self.accuracy_value.config(text=f"{acc:.1%}")
        self.f1_value.config(text=f"{f1:.1%}")

        self.metrics_text.config(state="normal")
        self.metrics_text.delete("1.0", tk.END)
        summary = (
            f"K-Nearest Neighbors  ·  k = {k}\n"
            f"Training samples: {n_train}    Testing samples: {n_test}\n"
            f"{'-'*55}\n\n"
            f"{report}"
        )
        self.metrics_text.insert("1.0", summary)
        self.metrics_text.config(state="disabled")

    def _plot_confusion_matrix(self, cm):
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(COLOR_CARD)
        cax = ax.imshow(cm, cmap="Blues")
        ax.set_title("Confusion Matrix", fontsize=12, fontweight="bold", color=COLOR_TEXT)
        ax.set_xlabel("Predicted", color=COLOR_SUBTEXT)
        ax.set_ylabel("Actual", color=COLOR_SUBTEXT)
        ax.set_xticks(range(len(self.target_names)))
        ax.set_yticks(range(len(self.target_names)))
        ax.set_xticklabels(self.target_names, rotation=20, color=COLOR_TEXT)
        ax.set_yticklabels(self.target_names, color=COLOR_TEXT)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=13, fontweight="bold",
                         color="white" if cm[i, j] > cm.max() / 2 else COLOR_TEXT)

        self.figure.colorbar(cax, fraction=0.046, pad=0.04)
        self.figure.tight_layout()
        self.canvas.draw()

    def predict_new_sample(self):
        if self.model is None:
            messagebox.showwarning("Not trained", "Please train the model first using the button above.")
            return
        try:
            sample = np.array([[v.get() for v in self.feature_vars]])
            sample_scaled = self.scaler.transform(sample)
            pred = self.model.predict(sample_scaled)[0]
            probs = self.model.predict_proba(sample_scaled)[0]
            species = self.target_names[pred]
            confidence = probs[pred]

            color = SPECIES_COLORS.get(species, COLOR_PRIMARY)
            icon = SPECIES_ICON.get(species, "🌸")

            self.prediction_icon.config(text=icon)
            self.prediction_result.config(
                text=f"Predicted species: {species.capitalize()}\nConfidence: {confidence:.0%}",
                fg=color
            )
        except Exception as e:
            messagebox.showerror("Error", f"Could not predict:\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ClassifierGUI(root)
    root.mainloop()

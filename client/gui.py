"""
client/gui.py
=============
GUI Tkinter con:
  - Grabación de voz → transcripción → clasificación
  - Resumen consolidado (suma/resta de todas las transacciones)
  - Feedback por transacción (etiqueta e importe)
  - Reentrenamiento online enviando correcciones al servidor
  - Carga de CSV para entrenamiento por lotes

Requisitos:
    pip install sounddevice requests numpy
"""

import io
import os
import wave
import json
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import sounddevice as sd
import requests

API_URL        = "http://localhost:8000/analizar"
HEALTH_URL     = "http://localhost:8000/health"
FEEDBACK_URL   = "http://localhost:8000/feedback"
TRAIN_CSV_URL  = "http://localhost:8000/entrenar_csv"

SAMPLE_RATE  = 16000
CHANNELS     = 1
SAMPLE_WIDTH = 2


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Clasificador de gastos e ingresos")
        self.resizable(False, False)
        self.configure(bg="#f5f5f0")

        self._grabando       = False
        self._frames         = []
        self._stream         = None
        self._hilo           = None
        self._ultimo_resultado = None  # guarda el JSON de la última predicción

        self._construir_ui()
        self._verificar_servidor()

    # ══════════════════════════════════════════════════════════
    # UI
    # ══════════════════════════════════════════════════════════

    def _construir_ui(self):
        BG   = "#f5f5f0"
        CARD = "#ffffff"
        PAD  = 16

        # ── Cabecera ──────────────────────────────────────────
        cab = tk.Frame(self, bg=BG)
        cab.pack(fill="x", padx=PAD, pady=(PAD, 4))

        tk.Label(cab, text="Clasificador de voz",
                 bg=BG, fg="#1a1a18",
                 font=("Helvetica", 18, "bold")).pack(side="left")

        self.lbl_servidor = tk.Label(cab, text="⬤  Conectando...",
                                     bg=BG, fg="#888780",
                                     font=("Helvetica", 10))
        self.lbl_servidor.pack(side="right", padx=4)

        # Contador de feedback pendiente
        self.lbl_feedback_pending = tk.Label(
            self, text="", bg=BG, fg="#BA7517",
            font=("Helvetica", 9)
        )
        self.lbl_feedback_pending.pack(anchor="e", padx=PAD)

        tk.Label(self, text="Pulsa grabar, habla y suelta para clasificar",
                 bg=BG, fg="#73726c",
                 font=("Helvetica", 11)).pack(pady=(0, PAD))

        # ── Botones principales ───────────────────────────────
        fila_btns = tk.Frame(self, bg=BG)
        fila_btns.pack(pady=(0, PAD))

        self.btn_grabar = tk.Button(
            fila_btns, text="● Grabar", width=12, height=2,
            bg="#378ADD", fg="white",
            activebackground="#185FA5", activeforeground="white",
            relief="flat", bd=0, font=("Helvetica", 12, "bold"),
            cursor="hand2", command=self._toggle_grabacion,
        )
        self.btn_grabar.pack(side="left", padx=4)

        tk.Button(
            fila_btns, text="🎵 Audio", width=10, height=2,
            bg="#7F77DD", fg="white",
            activebackground="#534AB7", activeforeground="white",
            relief="flat", bd=0, font=("Helvetica", 12, "bold"),
            cursor="hand2", command=self._cargar_audio,
        ).pack(side="left", padx=4)

        tk.Button(
            fila_btns, text="⬆ CSV", width=10, height=2,
            bg="#639922", fg="white",
            activebackground="#3B6D11", activeforeground="white",
            relief="flat", bd=0, font=("Helvetica", 12, "bold"),
            cursor="hand2", command=self._cargar_csv,
        ).pack(side="left", padx=4)

        # ── Transcripción ─────────────────────────────────────
        marco_tx = tk.Frame(self, bg=CARD, bd=1, relief="solid")
        marco_tx.pack(padx=PAD, pady=(0, 8), fill="x")
        tk.Label(marco_tx, text="Transcripción",
                 bg=CARD, fg="#888780",
                 font=("Helvetica", 9)).pack(anchor="w", padx=10, pady=(8, 0))
        self.lbl_transcripcion = tk.Label(
            marco_tx, text="—", bg=CARD, fg="#1a1a18",
            font=("Helvetica", 12), wraplength=440, justify="left",
        )
        self.lbl_transcripcion.pack(anchor="w", padx=10, pady=(2, 10))

        # ── Consolidado ───────────────────────────────────────
        self.frame_consolidado = tk.Frame(self, bg=BG)
        self.frame_consolidado.pack(padx=PAD, pady=(0, 4), fill="x")

        # ── Desglose por transacción ──────────────────────────
        self.frame_resultados = tk.Frame(self, bg=BG)
        self.frame_resultados.pack(padx=PAD, pady=(0, PAD), fill="x")

        self.geometry("480x560")

    # ══════════════════════════════════════════════════════════
    # GRABACIÓN
    # ══════════════════════════════════════════════════════════

    def _toggle_grabacion(self):
        if not self._grabando:
            self._iniciar_grabacion()
        else:
            self._detener_grabacion()

    def _iniciar_grabacion(self):
        self._grabando = True
        self._frames   = []
        self.btn_grabar.config(text="■  Detener", bg="#e24b4a",
                               activebackground="#a32d2d")
        self.lbl_transcripcion.config(text="Grabando…", fg="#1a1a18")
        for w in self.frame_resultados.winfo_children():
            w.destroy()
        for w in self.frame_consolidado.winfo_children():
            w.destroy()

        def callback(indata, frames, time, status):
            self._frames.append(indata.copy())

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=CHANNELS,
            dtype="int16", callback=callback,
        )
        self._stream.start()

    def _detener_grabacion(self):
        self._grabando = False
        self.btn_grabar.config(text="Procesando…", state="disabled",
                               bg="#888780")
        self._stream.stop()
        self._stream.close()
        self._stream = None
        threading.Thread(target=self._procesar, daemon=True).start()

    # ══════════════════════════════════════════════════════════
    # PROCESAMIENTO
    # ══════════════════════════════════════════════════════════

    def _procesar(self):
        wav_bytes = self._frames_a_wav(self._frames)
        try:
            resp = requests.post(
                API_URL,
                files={"audio": ("audio.wav", wav_bytes, "audio/wav")},
                timeout=60,
            )
            resp.raise_for_status()
            datos = resp.json()
        except requests.exceptions.ConnectionError:
            self.after(0, self._error_ui,
                       "No se pudo conectar.\n¿Está Docker corriendo?")
            return
        except Exception as e:
            self.after(0, self._error_ui, f"Error: {e}")
            return

        self._ultimo_resultado = datos
        self.after(0, self._actualizar_ui, datos)

    def _frames_a_wav(self, frames):
        audio = np.concatenate(frames, axis=0)
        buf   = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio.tobytes())
        return buf.getvalue()

    # ══════════════════════════════════════════════════════════
    # UI — ACTUALIZAR
    # ══════════════════════════════════════════════════════════

    def _actualizar_ui(self, datos):
        self.btn_grabar.config(text="● Grabar", state="normal",
                               bg="#378ADD", activebackground="#185FA5")
        tx = datos.get("transcripcion", "")
        self.lbl_transcripcion.config(
            text=tx if tx else "(sin transcripción)", fg="#1a1a18"
        )
        self._mostrar_consolidado(datos.get("consolidado"))
        self._mostrar_transacciones(datos.get("transacciones", []))

    def _mostrar_consolidado(self, cons):
        for w in self.frame_consolidado.winfo_children():
            w.destroy()
        if not cons:
            return

        es_ingreso = cons["etiqueta_neta"] == "ingreso"
        bg = "#1D9E75" if es_ingreso else "#D85A30"
        icono = "💰" if es_ingreso else "💸"

        card = tk.Frame(self.frame_consolidado, bg=bg, pady=10, padx=14)
        card.pack(fill="x", pady=(0, 6))

        fila = tk.Frame(card, bg=bg)
        fila.pack(fill="x")

        etiq = cons["etiqueta_neta"].upper()
        tk.Label(fila, text=f"{icono}  RESULTADO NETO: {etiq}",
                 bg=bg, fg="white",
                 font=("Helvetica", 14, "bold")).pack(side="left")

        if cons["total"] is not None:
            signo = "+" if cons["total"] >= 0 else ""
            tk.Label(fila,
                     text=f"{signo}{cons['total']:,.2f} €",
                     bg=bg, fg="white",
                     font=("Helvetica", 14, "bold")).pack(side="right")

        n  = cons["n_transacciones"]
        ni = cons["n_con_importe"]
        tk.Label(card,
                 text=f"{n} transacción{'es' if n>1 else ''} · "
                      f"{ni} con importe detectado",
                 bg=bg, fg="white",
                 font=("Helvetica", 9)).pack(anchor="w", pady=(4, 0))

    def _mostrar_transacciones(self, transacciones):
        for w in self.frame_resultados.winfo_children():
            w.destroy()

        if not transacciones:
            tk.Label(self.frame_resultados,
                     text="No se detectó ninguna transacción.",
                     bg="#f5f5f0", fg="#888780",
                     font=("Helvetica", 11)).pack()
            return

        for idx, r in enumerate(transacciones):
            self._tarjeta_transaccion(idx, r)

        self.update_idletasks()
        h = max(560, self.winfo_reqheight() + 20)
        self.geometry(f"480x{h}")

    def _tarjeta_transaccion(self, idx, r):
        """Genera una tarjeta con botones de feedback para una transacción."""
        BG   = "#f5f5f0"
        es_ingreso = r["etiqueta"] == "ingreso"
        color_bg   = "#e8f5ee" if es_ingreso else "#faecea"
        color_fg   = "#0f6e56" if es_ingreso else "#993c1d"
        icono      = "💰" if es_ingreso else "💸"

        card = tk.Frame(self.frame_resultados,
                        bg=color_bg, pady=8, padx=12)
        card.pack(fill="x", pady=3)

        # Fila etiqueta + importe
        fila = tk.Frame(card, bg=color_bg)
        fila.pack(fill="x")

        tk.Label(fila, text=f"{icono}  {r['etiqueta'].upper()}",
                 bg=color_bg, fg=color_fg,
                 font=("Helvetica", 13, "bold")).pack(side="left")

        imp_str = "n/d"
        if r.get("importe_con_signo") is not None:
            s = "+" if r["importe_con_signo"] > 0 else ""
            imp_str = f"{s}{r['importe_con_signo']:,.2f} €"
            tk.Label(fila, text=imp_str,
                     bg=color_bg, fg=color_fg,
                     font=("Helvetica", 13, "bold")).pack(side="right")

        tk.Label(card,
                 text=f"Confianza: {r['confianza']:.1f}%  ·  \"{r['texto']}\"",
                 bg=color_bg, fg=color_fg,
                 font=("Helvetica", 9),
                 wraplength=420, justify="left").pack(anchor="w", pady=(2, 6))

        # Fila de feedback
        fb = tk.Frame(card, bg=color_bg)
        fb.pack(fill="x")

        tk.Label(fb, text="¿Correcto?",
                 bg=color_bg, fg=color_fg,
                 font=("Helvetica", 9)).pack(side="left", padx=(0, 6))

        tk.Button(fb, text="✓ Sí", width=6,
                  bg="#1D9E75", fg="white", relief="flat", bd=0,
                  font=("Helvetica", 9, "bold"), cursor="hand2",
                  command=lambda i=idx: self._feedback_correcto(i)
                  ).pack(side="left", padx=2)

        tk.Button(fb, text="✗ No", width=6,
                  bg="#D85A30", fg="white", relief="flat", bd=0,
                  font=("Helvetica", 9, "bold"), cursor="hand2",
                  command=lambda i=idx: self._feedback_incorrecto(i)
                  ).pack(side="left", padx=2)

    # ══════════════════════════════════════════════════════════
    # FEEDBACK
    # ══════════════════════════════════════════════════════════

    def _feedback_correcto(self, idx):
        if not self._ultimo_resultado:
            return
        r = self._ultimo_resultado["transacciones"][idx]
        payload = {
            "texto":    r["texto"],
            "etiqueta": r["etiqueta"],
            "importe":  r.get("importe"),
            "correcto": True,
        }
        threading.Thread(
            target=self._enviar_feedback, args=(payload, idx, True),
            daemon=True
        ).start()

    def _feedback_incorrecto(self, idx):
        if not self._ultimo_resultado:
            return
        r = self._ultimo_resultado["transacciones"][idx]
        dlg = _DialogFeedback(self, r)
        self.wait_window(dlg)
        if dlg.resultado:
            payload = {
                "texto":             r["texto"],
                "etiqueta":          dlg.resultado["etiqueta"],
                "importe":           dlg.resultado["importe"],
                "etiqueta_original": r["etiqueta"],
                "correcto":          False,
            }
            threading.Thread(
                target=self._enviar_feedback, args=(payload, idx, False),
                daemon=True
            ).start()

    def _enviar_feedback(self, payload, idx, correcto):
        try:
            resp = requests.post(FEEDBACK_URL, json=payload, timeout=10)
            resp.raise_for_status()
            datos = resp.json()
            n     = datos.get("n_pendientes", "?")
            if correcto:
                msg = f"✓ Guardado  ({n} pendientes)"
            else:
                msg = f"✓ Corrección guardada  ({n} pendientes)"
            self.after(0, self._marcar_feedback, idx, correcto, msg)
            # Actualizar contador en cabecera
            self.after(0, self._actualizar_contador_feedback, n)
        except Exception as e:
            self.after(0, self._marcar_feedback, idx, False,
                       f"Error al guardar: {e}")

    def _marcar_feedback(self, idx, correcto, msg):
        """Desactiva los botones de la tarjeta idx y muestra el mensaje."""
        cards = [w for w in self.frame_resultados.winfo_children()
                 if isinstance(w, tk.Frame)]
        if idx >= len(cards):
            return
        card = cards[idx]
        color = "#1D9E75" if correcto else "#D85A30"
        # Buscar la fila de feedback y reemplazarla por el mensaje
        for child in card.winfo_children():
            if isinstance(child, tk.Frame):
                for w in child.winfo_children():
                    if isinstance(w, tk.Button):
                        child.destroy()
                        tk.Label(card, text=msg,
                                 bg=card.cget("bg"), fg=color,
                                 font=("Helvetica", 9, "bold")).pack(anchor="w")
                        return

    # ══════════════════════════════════════════════════════════
    # CARGAR AUDIO DESDE FICHERO
    # ══════════════════════════════════════════════════════════

    def _cargar_audio(self):
        """Abre un fichero de audio y lo envía al servidor para analizar."""
        ruta = filedialog.askopenfilename(
            title="Selecciona un audio",
            filetypes=[
                ("Audio files", "*.wav *.mp3 *.ogg *.m4a *.flac *.webm"),
                ("WAV files",   "*.wav"),
                ("MP3 files",   "*.mp3"),
                ("All files",   "*.*"),
            ]
        )
        if not ruta:
            return

        self.lbl_transcripcion.config(
            text=f"Procesando {os.path.basename(ruta)}…", fg="#888780"
        )
        for w in self.frame_resultados.winfo_children():
            w.destroy()
        for w in self.frame_consolidado.winfo_children():
            w.destroy()

        threading.Thread(
            target=self._procesar_fichero_audio,
            args=(ruta,), daemon=True
        ).start()

    def _procesar_fichero_audio(self, ruta):
        """
        Convierte el fichero a WAV mono 16kHz si es necesario
        y lo envía al endpoint /analizar.
        """
        try:
            wav_bytes = self._convertir_a_wav(ruta)
        except Exception as e:
            self.after(0, self._error_ui, f"Error al leer audio:\n{e}")
            return

        try:
            resp = requests.post(
                API_URL,
                files={"audio": ("audio.wav", wav_bytes, "audio/wav")},
                timeout=120,
            )
            resp.raise_for_status()
            datos = resp.json()
        except requests.exceptions.ConnectionError:
            self.after(0, self._error_ui,
                       "No se pudo conectar.\n¿Está Docker corriendo?")
            return
        except Exception as e:
            self.after(0, self._error_ui, f"Error del servidor:\n{e}")
            return

        self._ultimo_resultado = datos
        self.after(0, self._actualizar_ui, datos)

    def _convertir_a_wav(self, ruta: str) -> bytes:
        """
        Convierte cualquier formato de audio a WAV mono 16-bit 16kHz.
        Usa soundfile para WAV/FLAC/OGG y ffmpeg para MP3/M4A/WEBM.
        """
        import subprocess, shutil

        ext = os.path.splitext(ruta)[1].lower()

        # WAV nativo — leer y recodificar al formato que espera Vosk
        if ext == ".wav":
            try:
                import soundfile as sf
                data, sr = sf.read(ruta, dtype="int16", always_2d=False)
                if data.ndim > 1:
                    data = data[:, 0]  # mono
                # Resamplear si es necesario
                if sr != SAMPLE_RATE:
                    data = self._resamplear(data, sr, SAMPLE_RATE)
                buf = io.BytesIO()
                with wave.open(buf, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(SAMPLE_RATE)
                    wf.writeframes(data.tobytes())
                return buf.getvalue()
            except ImportError:
                pass  # soundfile no disponible → intentar con ffmpeg

        # Otros formatos → ffmpeg
        if shutil.which("ffmpeg"):
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                ruta_tmp = tmp.name
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", ruta,
                     "-ar", str(SAMPLE_RATE), "-ac", "1",
                     "-sample_fmt", "s16", ruta_tmp],
                    check=True,
                    capture_output=True,
                )
                with open(ruta_tmp, "rb") as f:
                    return f.read()
            finally:
                try:
                    os.unlink(ruta_tmp)
                except Exception:
                    pass

        # Fallback: leer como WAV directamente (puede fallar si no es WAV puro)
        with open(ruta, "rb") as f:
            return f.read()

    def _resamplear(self, data, sr_orig, sr_dest):
        """Resampleo simple por interpolación lineal."""
        import numpy as np
        n_orig  = len(data)
        n_dest  = int(n_orig * sr_dest / sr_orig)
        indices = np.linspace(0, n_orig - 1, n_dest)
        return np.interp(indices, np.arange(n_orig), data).astype(np.int16)

    # ══════════════════════════════════════════════════════════
    # CARGAR CSV
    # ══════════════════════════════════════════════════════════

    def _cargar_csv(self):
        ruta = filedialog.askopenfilename(
            title="Selecciona CSV de entrenamiento",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if not ruta:
            return

        # Validar que tenga las columnas correctas
        try:
            import csv
            with open(ruta, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                cols = reader.fieldnames or []
            if "oracion" not in cols or "etiqueta" not in cols:
                messagebox.showerror(
                    "CSV inválido",
                    "El CSV debe tener columnas 'oracion' y 'etiqueta'.\n"
                    f"Columnas encontradas: {', '.join(cols)}"
                )
                return
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo leer el CSV:\n{e}")
            return

        if not messagebox.askyesno(
            "Confirmar entrenamiento",
            f"¿Entrenar el modelo con:\n{os.path.basename(ruta)}?\n\n"
            "El servidor procesará el fichero y reentrenará."
        ):
            return

        threading.Thread(
            target=self._enviar_csv, args=(ruta,), daemon=True
        ).start()

    def _enviar_csv(self, ruta):
        self.after(0, self.lbl_transcripcion.config,
                   {"text": f"Enviando CSV al servidor…", "fg": "#888780"})
        try:
            with open(ruta, "rb") as f:
                resp = requests.post(
                    TRAIN_CSV_URL,
                    files={"csv": (os.path.basename(ruta), f, "text/csv")},
                    timeout=300,
                )
            resp.raise_for_status()
            datos = resp.json()
            msg = (f"CSV añadido al dataset.\n\n"
                   f"Frases nuevas añadidas : {datos.get('n_nuevas', '?')}\n"
                   f"Total en dataset       : {datos.get('n_total', '?')}\n\n"
                   f"Ejecuta train_model.py para reentrenar el modelo\n"
                   f"con los nuevos datos.")
            self.after(0, messagebox.showinfo, "CSV guardado", msg)
            self.after(0, self.lbl_transcripcion.config,
                       {"text": "CSV guardado en dataset ✓", "fg": "#1D9E75"})
        except requests.exceptions.ConnectionError:
            self.after(0, messagebox.showerror, "Error",
                       "No se pudo conectar con el servidor.")
        except Exception as e:
            self.after(0, messagebox.showerror, "Error",
                       f"Error al enviar CSV:\n{e}")
        finally:
            self.after(0, self.lbl_transcripcion.config, {"fg": "#1a1a18"})

    # ══════════════════════════════════════════════════════════
    # HELPERS
    # ══════════════════════════════════════════════════════════

    def _error_ui(self, mensaje):
        self.btn_grabar.config(text="● Grabar", state="normal",
                               bg="#378ADD", activebackground="#185FA5")
        self.lbl_transcripcion.config(text=mensaje, fg="#e24b4a")

    def _actualizar_contador_feedback(self, n):
        if n and int(n) > 0:
            self.lbl_feedback_pending.config(
                text=f"⚠ {n} correcciones pendientes de aplicar — ejecuta train_model.py"
            )
        else:
            self.lbl_feedback_pending.config(text="")

    def _verificar_servidor(self):
        def check():
            try:
                r = requests.get(HEALTH_URL, timeout=3)
                if r.status_code == 200:
                    self.after(0, self.lbl_servidor.config,
                               {"text": "⬤  Conectado", "fg": "#0f6e56"})
                    # Consultar feedback pendiente al conectar
                    try:
                        r2 = requests.get(
                            FEEDBACK_URL.replace("/feedback", "/feedback/count"),
                            timeout=3
                        )
                        if r2.status_code == 200:
                            n = r2.json().get("n_pendientes", 0)
                            self.after(0, self._actualizar_contador_feedback, n)
                    except Exception:
                        pass
                    return
            except Exception:
                pass
            self.after(0, self.lbl_servidor.config,
                       {"text": "⬤  Sin servidor", "fg": "#e24b4a"})
            self.after(5000, self._verificar_servidor)

        threading.Thread(target=check, daemon=True).start()

    def destroy(self):
        if hasattr(self, "_stream") and self._stream:
            self._stream.stop()
            self._stream.close()
        super().destroy()


# ══════════════════════════════════════════════════════════════
# DIÁLOGO DE CORRECCIÓN
# ══════════════════════════════════════════════════════════════

class _DialogFeedback(tk.Toplevel):
    """Ventana para corregir etiqueta e importe de una transacción."""

    def __init__(self, parent, r):
        super().__init__(parent)
        self.title("Corregir predicción")
        self.resizable(False, False)
        self.configure(bg="#f5f5f0")
        self.grab_set()
        self.resultado = None

        BG = "#f5f5f0"

        tk.Label(self, text=f"\"{r['texto']}\"",
                 bg=BG, fg="#1a1a18", font=("Helvetica", 10),
                 wraplength=340, justify="left").pack(padx=20, pady=(16, 8))

        # Etiqueta
        tk.Label(self, text="Etiqueta correcta:",
                 bg=BG, fg="#444441",
                 font=("Helvetica", 10)).pack(anchor="w", padx=20)

        self._etiq = tk.StringVar(value=r["etiqueta"])
        fila_etiq = tk.Frame(self, bg=BG)
        fila_etiq.pack(anchor="w", padx=20, pady=4)
        tk.Radiobutton(fila_etiq, text="💰 Ingreso", variable=self._etiq,
                       value="ingreso", bg=BG,
                       font=("Helvetica", 10)).pack(side="left", padx=8)
        tk.Radiobutton(fila_etiq, text="💸 Gasto", variable=self._etiq,
                       value="gasto", bg=BG,
                       font=("Helvetica", 10)).pack(side="left", padx=8)

        # Importe
        imp_actual = r.get("importe")
        tk.Label(self, text="Importe correcto (euros, ej: 50.00):",
                 bg=BG, fg="#444441",
                 font=("Helvetica", 10)).pack(anchor="w", padx=20, pady=(8, 0))

        self._imp = tk.Entry(self, font=("Helvetica", 11), width=16)
        if imp_actual is not None:
            self._imp.insert(0, f"{imp_actual:.2f}")
        self._imp.pack(anchor="w", padx=20, pady=4)

        tk.Label(self, text="(Deja vacío si no hay importe)",
                 bg=BG, fg="#888780",
                 font=("Helvetica", 8)).pack(anchor="w", padx=20)

        # Botones
        fila_btns = tk.Frame(self, bg=BG)
        fila_btns.pack(pady=16)
        tk.Button(fila_btns, text="Guardar corrección",
                  bg="#378ADD", fg="white", relief="flat", bd=0,
                  font=("Helvetica", 10, "bold"), cursor="hand2",
                  command=self._guardar).pack(side="left", padx=8)
        tk.Button(fila_btns, text="Cancelar",
                  bg="#888780", fg="white", relief="flat", bd=0,
                  font=("Helvetica", 10), cursor="hand2",
                  command=self.destroy).pack(side="left", padx=8)

    def _guardar(self):
        etiqueta = self._etiq.get()
        imp_str  = self._imp.get().strip().replace(",", ".")
        importe  = None
        if imp_str:
            try:
                importe = float(imp_str)
            except ValueError:
                messagebox.showerror("Error", "Importe inválido.", parent=self)
                return
        self.resultado = {"etiqueta": etiqueta, "importe": importe}
        self.destroy()


if __name__ == "__main__":
    app = App()
    app.mainloop()

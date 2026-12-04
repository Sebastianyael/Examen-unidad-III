"""Interfaz grafica (Tkinter) del Sistema Inteligente de Logistica.

Usa los modulos de src/ sin modificarlos. Ejecutar desde la raiz del proyecto:
    python gui.py
"""
import matplotlib

matplotlib.use("Agg")  # debe ir antes de importar los modulos de src

import contextlib
import os
import queue
import threading
import tkinter as tk
import tkinter.font as tkfont
import traceback
from fractions import Fraction
from tkinter import messagebox, ttk

import pandas as pd

from src import config
from src.generacion_datos import generar_datos
from src.kmeans import segmentar_clusters
from src.random_forest import entrenar_random_forest
from src.verificacion import verificar

# ----------------------------------------------------------------------
# Paleta de colores (tema oscuro)
# ----------------------------------------------------------------------
BG = "#0b1220"
PANEL = "#111a2e"
CARD = "#18233a"
BORDE = "#27344d"
HOVER = "#223152"
DESHAB = "#243049"
TEXTO = "#e5e9f0"
MUTED = "#8b9ab5"
AZUL = "#4f8ef7"
CIAN = "#22d3ee"
MORADO = "#a78bfa"
NARANJA = "#fb923c"
VERDE = "#34d399"
ROJO = "#f87171"
AMARILLO = "#fbbf24"

TOTAL_MIN = 20_000  # K-Means grafica una muestra de 15,000 envios

PASOS = [
    ("datos", "1", "Generar datos", CIAN),
    ("rf", "2", "Random Forest", AZUL),
    ("kmeans", "3", "K-Means", MORADO),
    ("cnn", "4", "CNN", NARANJA),
    ("ver", "5", "Verificar", VERDE),
]


def ruta_resultado(nombre):
    return config.ruta(config.DIR_RESULTADOS, nombre)


class EscritorCola:
    """Reemplaza stdout/stderr: manda lo que imprimen los modulos a la consola de la GUI."""

    def __init__(self, cola, ignorar_cr=False):
        self.cola = cola
        self.ignorar_cr = ignorar_cr

    def write(self, texto):
        if texto and not (self.ignorar_cr and "\r" in texto):
            self.cola.put(("log", texto))
        return len(texto)

    def flush(self):
        pass

    def isatty(self):
        return False


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Sistema Inteligente de Logistica - Logistica Mexicana S.A. de C.V.")
        self.geometry("1320x860")
        self.minsize(1100, 720)
        self.configure(bg=BG)

        self.cola = queue.Queue()
        self.datos = None
        self.ocupado = False
        self.configurado = False
        self.params = {}
        self.botones = []
        self.botones_pasos = {}

        self.var_total = tk.IntVar(value=config.TOTAL_ENVIOS)
        self.var_epocas = tk.IntVar(value=5)
        self.var_cnn = tk.BooleanVar(value=True)
        self.var_estado = tk.StringVar(value="Listo")

        self._preparar_fuentes()
        self._preparar_estilos()
        self._crear_widgets()
        self._set_estado("Listo", VERDE)
        self.after(100, self._procesar_cola)

    # ------------------------------------------------------------------
    # Fuentes y estilos
    # ------------------------------------------------------------------
    def _preparar_fuentes(self):
        disponibles = set(tkfont.families(self))

        def elegir(opciones, defecto):
            for nombre in opciones:
                if nombre in disponibles:
                    return nombre
            return defecto

        fam = elegir(["Segoe UI", "Ubuntu", "Noto Sans", "DejaVu Sans", "Helvetica"], "Helvetica")
        mono = elegir(["Cascadia Mono", "Consolas", "DejaVu Sans Mono", "Ubuntu Mono"], "Courier")
        for nombre in ("TkDefaultFont", "TkHeadingFont", "TkTextFont"):
            tkfont.nametofont(nombre).configure(family=fam, size=10)
        self.fam = fam
        self.f_base = (fam, 10)
        self.f_neg = (fam, 10, "bold")
        self.f_peq = (fam, 9)
        self.f_sec = (fam, 12, "bold")
        self.f_titulo = (fam, 17, "bold")
        self.f_kpi = (fam, 24, "bold")
        self.f_mono = (mono, 10)

    def _preparar_estilos(self):
        st = ttk.Style(self)
        st.theme_use("clam")

        st.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=TEXTO,
                     rowheight=26, borderwidth=0, relief="flat")
        st.map("Treeview", background=[("selected", AZUL)], foreground=[("selected", "#ffffff")])
        st.configure("Treeview.Heading", background=BORDE, foreground=TEXTO, relief="flat",
                     font=self.f_neg, padding=(6, 6))
        st.map("Treeview.Heading", background=[("active", HOVER)])

        for orientacion in ("Vertical", "Horizontal"):
            st.configure(f"{orientacion}.TScrollbar", background=BORDE, troughcolor=CARD,
                         bordercolor=CARD, arrowcolor=TEXTO, lightcolor=BORDE, darkcolor=BORDE,
                         relief="flat")

        st.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 0, 0, 0))
        st.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(20, 9),
                     borderwidth=0, font=self.f_neg)
        st.map("TNotebook.Tab", background=[("selected", AZUL), ("active", HOVER)],
               foreground=[("selected", "#ffffff"), ("active", TEXTO)])

        st.configure("Barra.Horizontal.TProgressbar", troughcolor=PANEL, background=AZUL,
                     bordercolor=PANEL, lightcolor=AZUL, darkcolor=AZUL, thickness=4)

    # ------------------------------------------------------------------
    # Piezas reutilizables
    # ------------------------------------------------------------------
    def _boton(self, padre, texto, comando, bg, hover, fg=TEXTO, **kw):
        fuente = kw.pop("font", self.f_neg)
        b = tk.Button(padre, text=texto, command=comando, bg=bg, fg=fg, activebackground=hover,
                      activeforeground=fg, disabledforeground=MUTED, relief="flat", bd=0,
                      highlightthickness=0, cursor="hand2", font=fuente, **kw)
        b.bind("<Enter>", lambda e: b["state"] == "normal" and b.configure(bg=hover))
        b.bind("<Leave>", lambda e: b["state"] == "normal" and b.configure(bg=bg))
        self.botones.append((b, bg))
        return b

    def _panel(self, padre, titulo=None):
        marco = tk.Frame(padre, bg=CARD, highlightthickness=1, highlightbackground=BORDE)
        if titulo:
            tk.Label(marco, text=titulo, bg=CARD, fg=TEXTO, font=self.f_sec,
                     anchor="w").pack(fill="x", padx=14, pady=(12, 8))
        return marco

    def _tarjeta(self, padre, titulo, color, valor="-", sub=None):
        """Tarjeta de indicador. Devuelve (marco, var_valor, var_sub)."""
        marco = tk.Frame(padre, bg=CARD, highlightthickness=1, highlightbackground=BORDE)
        tk.Frame(marco, bg=color, height=3).pack(fill="x")
        tk.Label(marco, text=titulo.upper(), bg=CARD, fg=MUTED, font=self.f_peq,
                 anchor="w").pack(fill="x", padx=14, pady=(10, 0))
        var = tk.StringVar(value=valor)
        tk.Label(marco, textvariable=var, bg=CARD, fg=TEXTO, font=self.f_kpi,
                 anchor="w").pack(fill="x", padx=14, pady=(0, 2 if sub is not None else 12))
        var_sub = None
        if sub is not None:
            var_sub = tk.StringVar(value=sub)
            tk.Label(marco, textvariable=var_sub, bg=CARD, fg=MUTED, font=self.f_peq,
                     anchor="w").pack(fill="x", padx=14, pady=(0, 12))
        return marco, var, var_sub

    def _fila_tarjetas(self, padre, definiciones):
        """Crea una fila de tarjetas iguales. definiciones: (clave, titulo, color)."""
        fila = tk.Frame(padre, bg=BG)
        fila.pack(fill="x")
        variables = {}
        for i, (clave, titulo, color) in enumerate(definiciones):
            marco, var, _ = self._tarjeta(fila, titulo, color)
            marco.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 10, 0))
            fila.columnconfigure(i, weight=1, uniform="kpi")
            variables[clave] = var
        return variables

    def _crear_tabla(self, padre, alto=8):
        marco = tk.Frame(padre, bg=CARD)
        marco.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        tabla = ttk.Treeview(marco, show="headings", height=alto)
        sy = ttk.Scrollbar(marco, orient="vertical", command=tabla.yview)
        sx = ttk.Scrollbar(marco, orient="horizontal", command=tabla.xview)
        tabla.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        tabla.grid(row=0, column=0, sticky="nsew")
        sy.grid(row=0, column=1, sticky="ns")
        sx.grid(row=1, column=0, sticky="ew")
        marco.rowconfigure(0, weight=1)
        marco.columnconfigure(0, weight=1)
        tabla.tag_configure("par", background=CARD)
        tabla.tag_configure("impar", background="#1e2b45")
        return tabla

    def _etiqueta_imagen(self, padre, texto):
        etiqueta = tk.Label(padre, text=texto, bg=CARD, fg=MUTED, font=self.f_base)
        etiqueta.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        return etiqueta

    # ------------------------------------------------------------------
    # Construccion de la interfaz
    # ------------------------------------------------------------------
    def _crear_widgets(self):
        self._crear_encabezado()
        self.progreso = ttk.Progressbar(self, mode="indeterminate",
                                        style="Barra.Horizontal.TProgressbar")
        self.progreso.pack(fill="x")

        self.cuerpo = tk.Frame(self, bg=BG)
        self.cuerpo.pack(fill="both", expand=True)
        self._crear_lateral()

        contenido = tk.Frame(self.cuerpo, bg=BG)
        contenido.pack(side="left", fill="both", expand=True, padx=16, pady=16)
        self.nb = ttk.Notebook(contenido)
        self.nb.pack(fill="both", expand=True)
        self._tab_consola()
        self._tab_datos()
        self._tab_rf()
        self._tab_kmeans()
        self._tab_cnn()
        self._tab_verificacion()

    def _crear_encabezado(self):
        cab = tk.Frame(self, bg=PANEL, height=72)
        cab.pack(fill="x")
        cab.pack_propagate(False)
        textos = tk.Frame(cab, bg=PANEL)
        textos.pack(side="left", padx=22)
        tk.Label(textos, text="Sistema Inteligente de Logistica", bg=PANEL, fg=TEXTO,
                 font=self.f_titulo).pack(anchor="w", pady=(12, 0))
        tk.Label(textos, text="Logistica Mexicana S.A. de C.V.  |  Random Forest, K-Means y CNN",
                 bg=PANEL, fg=MUTED, font=self.f_peq).pack(anchor="w")

        chip = tk.Frame(cab, bg=CARD, highlightthickness=1, highlightbackground=BORDE)
        chip.pack(side="right", padx=22)
        self.chip_punto = tk.Label(chip, text="\u25cf", bg=CARD, fg=VERDE, font=self.f_neg)
        self.chip_punto.pack(side="left", padx=(12, 4), pady=8)
        tk.Label(chip, textvariable=self.var_estado, bg=CARD, fg=TEXTO,
                 font=self.f_base).pack(side="left", padx=(0, 14))

    def _crear_lateral(self):
        lado = tk.Frame(self.cuerpo, bg=PANEL, width=280)
        lado.pack(side="left", fill="y")
        lado.pack_propagate(False)

        tk.Label(lado, text="PASOS", bg=PANEL, fg=MUTED, font=self.f_peq,
                 anchor="w").pack(fill="x", padx=20, pady=(20, 8))

        acciones = {
            "datos": ("Generando datos", self._t_datos, None),
            "rf": ("Entrenando Random Forest", self._t_rf, "datos"),
            "kmeans": ("Segmentando con K-Means", self._t_kmeans, "datos"),
            "cnn": ("Entrenando la CNN", self._t_cnn, None),
            "ver": ("Verificando", self._t_verificar, "cluster"),
        }
        for clave, numero, titulo, color in PASOS:
            fila = tk.Frame(lado, bg=PANEL)
            fila.pack(fill="x", padx=14, pady=2)
            tk.Frame(fila, bg=color, width=4).pack(side="left", fill="y")
            nombre, tarea, requiere = acciones[clave]
            base = f"   {numero}    {titulo}"
            boton = self._boton(
                fila, base,
                lambda n=nombre, t=tarea, r=requiere: self._ejecutar(n, t, r),
                PANEL, HOVER, anchor="w", pady=11)
            boton.pack(side="left", fill="x", expand=True)
            self.botones_pasos[clave] = (boton, base)

        tk.Frame(lado, bg=BORDE, height=1).pack(fill="x", padx=20, pady=18)
        tk.Label(lado, text="PARAMETROS", bg=PANEL, fg=MUTED, font=self.f_peq,
                 anchor="w").pack(fill="x", padx=20, pady=(0, 8))
        self._parametro(lado, "Total de envios", self.var_total, TOTAL_MIN, 1_000_000, 20_000)
        self._parametro(lado, "Epocas de la CNN", self.var_epocas, 1, 20, 1)
        tk.Checkbutton(lado, text="Incluir CNN en 'Ejecutar todo'", variable=self.var_cnn,
                       bg=PANEL, fg=TEXTO, selectcolor=BG, activebackground=PANEL,
                       activeforeground=TEXTO, highlightthickness=0, bd=0, font=self.f_peq,
                       anchor="w").pack(fill="x", padx=20, pady=(4, 0))

        self.btn_todo = self._boton(
            lado, "\u25b6   Ejecutar todo", lambda: self._ejecutar("Ejecutando todo el flujo", self._t_todo),
            VERDE, "#10b981", fg="#04281c", font=(self.fam, 12, "bold"), pady=13)
        self.btn_todo.pack(side="bottom", fill="x", padx=20, pady=20)

    def _parametro(self, padre, texto, variable, minimo, maximo, paso):
        tk.Label(padre, text=texto, bg=PANEL, fg=TEXTO, font=self.f_peq,
                 anchor="w").pack(fill="x", padx=20)
        tk.Spinbox(padre, from_=minimo, to=maximo, increment=paso, textvariable=variable,
                   bg=CARD, fg=TEXTO, buttonbackground=BORDE, insertbackground=TEXTO,
                   relief="flat", highlightthickness=1, highlightbackground=BORDE,
                   highlightcolor=AZUL, font=self.f_base).pack(fill="x", padx=20, pady=(3, 10))

    def _nueva_tab(self, titulo):
        tab = tk.Frame(self.nb, bg=BG, pady=14)
        self.nb.add(tab, text=titulo)
        return tab

    # --- Consola ------------------------------------------------------
    def _tab_consola(self):
        self.tab_consola = self._nueva_tab("Consola")
        barra = tk.Frame(self.tab_consola, bg=BG)
        barra.pack(fill="x", pady=(0, 8))
        tk.Label(barra, text="Salida del programa", bg=BG, fg=TEXTO,
                 font=self.f_sec).pack(side="left")
        limpiar = self._boton(barra, "Limpiar", self._limpiar_consola, CARD, HOVER,
                              font=self.f_peq, padx=14, pady=4)
        limpiar.pack(side="right")
        self.botones.pop()  # 'Limpiar' siempre queda habilitado

        marco = tk.Frame(self.tab_consola, bg=CARD, highlightthickness=1, highlightbackground=BORDE)
        marco.pack(fill="both", expand=True)
        self.consola = tk.Text(marco, state="disabled", wrap="word", bg="#070d19", fg="#cbd5e1",
                               insertbackground=TEXTO, relief="flat", bd=0, padx=12, pady=10,
                               font=self.f_mono, selectbackground=AZUL)
        scroll = ttk.Scrollbar(marco, orient="vertical", command=self.consola.yview)
        self.consola.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.consola.pack(side="left", fill="both", expand=True)
        self.consola.tag_configure("titulo", foreground=CIAN, font=(self.f_mono[0], 10, "bold"))
        self.consola.tag_configure("err", foreground=ROJO)
        self.consola.tag_configure("ok", foreground=VERDE, font=(self.f_mono[0], 10, "bold"))

    # --- Datos --------------------------------------------------------
    def _tab_datos(self):
        self.tab_datos = self._nueva_tab("Datos")
        self.kpi_datos = self._fila_tarjetas(self.tab_datos, [
            ("registros", "Registros", CIAN), ("retraso", "Con retraso", ROJO),
            ("a_tiempo", "A tiempo", VERDE), ("variables", "Variables", MORADO)])
        panel = self._panel(self.tab_datos, "Vista previa (primeros 200 envios)")
        panel.pack(fill="both", expand=True, pady=(12, 0))
        self.tabla_datos = self._crear_tabla(panel, alto=14)

    # --- Random Forest ------------------------------------------------
    def _tab_rf(self):
        self.tab_rf = self._nueva_tab("Random Forest")
        self.metricas = self._fila_tarjetas(self.tab_rf, [
            ("accuracy", "Accuracy", AZUL), ("precision", "Precision", CIAN),
            ("recall", "Recall", MORADO), ("f1", "F1-score", NARANJA)])
        cuerpo = tk.Frame(self.tab_rf, bg=BG)
        cuerpo.pack(fill="both", expand=True, pady=(12, 0))

        izq = self._panel(cuerpo, "Importancia de variables")
        izq.pack(side="left", fill="y", padx=(0, 12))
        self.canvas_imp = tk.Canvas(izq, width=380, height=190, bg=CARD, highlightthickness=0)
        self.canvas_imp.pack(padx=14, pady=(0, 14))
        self.canvas_imp.create_text(190, 95, text="Entrena el modelo para ver el grafico",
                                    fill=MUTED, font=self.f_peq)

        der = self._panel(cuerpo, "Matriz de confusion")
        der.pack(side="left", fill="both", expand=True)
        self.img_rf = self._etiqueta_imagen(der, "Sin resultados todavia")

    # --- K-Means ------------------------------------------------------
    def _tab_kmeans(self):
        self.tab_km = self._nueva_tab("K-Means")
        fila = tk.Frame(self.tab_km, bg=BG)
        fila.pack(fill="both", expand=True)
        izq = self._panel(fila, "Segmentacion de envios (muestra de 15,000)")
        izq.pack(side="left", fill="both", expand=True)
        self.img_km = self._etiqueta_imagen(izq, "Sin resultados todavia")

        self.fr_clusters = tk.Frame(fila, bg=BG, width=250)
        self.fr_clusters.pack(side="left", fill="y", padx=(12, 0))
        self.fr_clusters.pack_propagate(False)

        panel = self._panel(self.tab_km, "Perfil de cada cluster")
        panel.pack(fill="x", pady=(12, 0))
        cont = tk.Frame(panel, bg=CARD, height=165)
        cont.pack(fill="x")
        cont.pack_propagate(False)
        self.tabla_km = self._crear_tabla(cont, alto=4)

    # --- CNN ----------------------------------------------------------
    def _tab_cnn(self):
        self.tab_cnn = self._nueva_tab("CNN")
        izq = tk.Frame(self.tab_cnn, bg=BG, width=260)
        izq.pack(side="left", fill="y", padx=(0, 12))
        izq.pack_propagate(False)
        marco, self.var_cnn_acc, _ = self._tarjeta(izq, "Accuracy en prueba", NARANJA)
        marco.pack(fill="x")
        marco, self.var_cnn_epocas, _ = self._tarjeta(izq, "Epocas entrenadas", MORADO)
        marco.pack(fill="x", pady=(10, 0))
        tk.Label(izq, text="Red convolucional entrenada con MNIST.\nEs independiente de los "
                 "datos de envios.", bg=BG, fg=MUTED, font=self.f_peq, justify="left",
                 wraplength=240, anchor="w").pack(fill="x", pady=(14, 0))

        der = self._panel(self.tab_cnn, "Prediccion de ejemplo")
        der.pack(side="left", fill="both", expand=True)
        self.img_cnn = self._etiqueta_imagen(der, "Sin resultados todavia")

    # --- Verificacion -------------------------------------------------
    def _tab_verificacion(self):
        self.tab_ver = self._nueva_tab("Verificacion")
        self.banner = tk.Frame(self.tab_ver, bg=CARD, highlightthickness=1,
                               highlightbackground=BORDE)
        self.banner.pack(fill="x")
        self.lbl_ver = tk.Label(self.banner, text="Sin verificar todavia", bg=CARD, fg=MUTED,
                                font=(self.fam, 15, "bold"), anchor="w")
        self.lbl_ver.pack(fill="x", padx=18, pady=18)

        panel = self._panel(self.tab_ver, "Comprobaciones")
        panel.pack(fill="both", expand=True, pady=(12, 0))
        self.fr_checks = tk.Frame(panel, bg=CARD)
        self.fr_checks.pack(fill="both", expand=True, padx=14, pady=(0, 14))

    # ------------------------------------------------------------------
    # Ejecucion en segundo plano
    # ------------------------------------------------------------------
    def _leer_params(self):
        try:
            total = int(self.var_total.get())
        except (tk.TclError, ValueError):
            total = config.TOTAL_ENVIOS
        try:
            epocas = int(self.var_epocas.get())
        except (tk.TclError, ValueError):
            epocas = 5
        return {"total": max(TOTAL_MIN, min(total, 1_000_000)),
                "epocas": max(1, min(epocas, 50)),
                "cnn": bool(self.var_cnn.get())}

    def _ejecutar(self, nombre, tarea, requiere=None):
        if self.ocupado:
            return
        if requiere == "datos" and self.datos is None:
            messagebox.showwarning("Faltan datos", "Primero genera los datos (paso 1).")
            return
        if requiere == "cluster" and (self.datos is None or "cluster" not in self.datos.columns):
            messagebox.showwarning("Faltan pasos", "Antes ejecuta Generar datos y K-Means.")
            return

        self.params = self._leer_params()
        self.var_total.set(self.params["total"])
        self._set_ocupado(True, nombre)
        self.nb.select(self.tab_consola)

        def trabajo():
            salida = EscritorCola(self.cola)
            error = EscritorCola(self.cola, ignorar_cr=True)
            try:
                with contextlib.redirect_stdout(salida), contextlib.redirect_stderr(error):
                    tarea()
            except Exception:
                self.cola.put(("err", "\n[ERROR]\n" + traceback.format_exc()))
                self._ui(lambda: self._fin(False))
            else:
                self._ui(lambda: self._fin(True))

        threading.Thread(target=trabajo, daemon=True).start()

    def _ui(self, funcion):
        """Pide al hilo principal que ejecute una funcion (Tkinter no es thread-safe)."""
        self.cola.put(("call", funcion))

    def _procesar_cola(self):
        while True:
            try:
                tipo, dato = self.cola.get_nowait()
            except queue.Empty:
                break
            try:
                if tipo == "log":
                    self._log(dato)
                elif tipo == "err":
                    self._log(dato, "err")
                else:
                    dato()
            except Exception:
                self._log("\n[ERROR EN LA INTERFAZ]\n" + traceback.format_exc(), "err")
        self.after(100, self._procesar_cola)

    def _log(self, texto, etiqueta=None):
        if etiqueta is None:
            if texto.startswith(("ACTIVIDAD", "VERIFICACION", "SISTEMA INTELIGENTE")):
                etiqueta = "titulo"
            elif "TODAS LAS VALIDACIONES" in texto or texto.startswith("ACCURACY CNN"):
                etiqueta = "ok"
        self.consola.configure(state="normal")
        if etiqueta:
            self.consola.insert("end", texto, etiqueta)
        else:
            self.consola.insert("end", texto)
        self.consola.see("end")
        self.consola.configure(state="disabled")

    def _limpiar_consola(self):
        self.consola.configure(state="normal")
        self.consola.delete("1.0", "end")
        self.consola.configure(state="disabled")

    def _set_estado(self, texto, color):
        self.var_estado.set(texto)
        self.chip_punto.configure(fg=color)

    def _set_ocupado(self, ocupado, mensaje=None):
        self.ocupado = ocupado
        for boton, bg in self.botones:
            boton.configure(state="disabled" if ocupado else "normal",
                            bg=DESHAB if ocupado else bg)
        if ocupado:
            self.progreso.start(12)
            self._set_estado((mensaje or "Trabajando") + "...", AMARILLO)
        else:
            self.progreso.stop()

    def _fin(self, ok):
        self._set_ocupado(False)
        if ok:
            self._set_estado("Listo: proceso terminado", VERDE)
        else:
            self._set_estado("Error: revisa la consola", ROJO)
            self.nb.select(self.tab_consola)

    def _marcar(self, clave, hecho=True):
        boton, base = self.botones_pasos[clave]
        boton.configure(text=base + ("     \u2714" if hecho else ""))

    # ------------------------------------------------------------------
    # Tareas (se ejecutan en el hilo de trabajo)
    # ------------------------------------------------------------------
    def _preparar(self):
        if not self.configurado:
            config.configurar()
            self.configurado = True

    def _t_datos(self):
        self._preparar()
        config.TOTAL_ENVIOS = self.params["total"]
        self.datos = generar_datos(self.params["total"])
        datos = self.datos
        self._ui(lambda: self._mostrar_datos(datos))

    def _t_rf(self):
        self._preparar()
        _, metricas = entrenar_random_forest(self.datos)
        self._ui(lambda: self._mostrar_rf(metricas))

    def _t_kmeans(self):
        self._preparar()
        self.datos, _, _ = segmentar_clusters(self.datos)
        perfil = pd.read_csv(ruta_resultado("perfil_clusters.csv"))
        perfil.insert(1, "envios", self.datos["cluster"].value_counts().sort_index().values)
        self._ui(lambda: self._mostrar_kmeans(perfil))

    def _t_cnn(self):
        self._preparar()
        from src.cnn import entrenar_cnn  # se importa aqui: carga PyTorch solo si se usa
        epocas = self.params["epocas"]
        _, accuracy = entrenar_cnn(epocas)
        self._ui(lambda: self._mostrar_cnn(accuracy, epocas))

    def _t_verificar(self):
        datos = self.datos
        ok = True
        try:
            verificar(datos)
        except AssertionError:
            ok = False
            print("\n[FALLO] Una de las validaciones no se cumplio.")
        comprobaciones = [
            (f"El total de registros es {config.TOTAL_ENVIOS:,} (hay {len(datos):,})",
             len(datos) == config.TOTAL_ENVIOS),
            ("No hay valores nulos", int(datos.isnull().sum().sum()) == 0),
            ("Existen exactamente 3 clusters", datos["cluster"].nunique() == 3),
            ("La variable retraso solo contiene 0 y 1", bool(datos["retraso"].isin([0, 1]).all())),
        ]
        self._ui(lambda: self._mostrar_verificacion(ok, comprobaciones))

    def _t_todo(self):
        self._t_datos()
        self._t_rf()
        self._t_kmeans()
        if self.params["cnn"]:
            self._t_cnn()
        self._t_verificar()

    # ------------------------------------------------------------------
    # Mostrar resultados (se ejecutan en el hilo principal)
    # ------------------------------------------------------------------
    def _llenar_tabla(self, tabla, df, decimales=4):
        tabla.delete(*tabla.get_children())
        columnas = list(df.columns)
        tabla["columns"] = columnas
        for col in columnas:
            tabla.heading(col, text=col)
            tabla.column(col, width=max(95, len(str(col)) * 10), anchor="center")
        for i, fila in enumerate(df.itertuples(index=False)):
            valores = [f"{v:.{decimales}f}" if isinstance(v, float) else v for v in fila]
            tabla.insert("", "end", values=valores, tags=("par" if i % 2 == 0 else "impar",))

    def _poner_imagen(self, etiqueta, ruta, max_ancho, max_alto):
        if not os.path.exists(ruta):
            etiqueta.configure(image="", text="(imagen no disponible)")
            return
        imagen = tk.PhotoImage(file=ruta)
        escala = min(max_ancho / imagen.width(), max_alto / imagen.height(), 1)
        if escala < 1:
            fr = Fraction(escala).limit_denominator(8)
            imagen = imagen.zoom(max(fr.numerator, 1)).subsample(fr.denominator)
        etiqueta.configure(image=imagen, text="")
        etiqueta.image = imagen  # evita que Tk la libere

    def _dibujar_barras(self, df):
        canvas = self.canvas_imp
        canvas.delete("all")
        maximo = float(df["importancia"].max()) or 1.0
        canvas.configure(height=len(df) * 38 + 10)
        x0, x1 = 150, 318
        for i, fila in enumerate(df.itertuples(index=False)):
            y = 20 + i * 38
            color = NARANJA if i == 0 else AZUL
            canvas.create_text(0, y, text=str(fila.variable), anchor="w", fill=TEXTO,
                               font=self.f_base)
            canvas.create_rectangle(x0, y - 8, x1, y + 8, fill=BG, outline="")
            largo = x0 + (x1 - x0) * float(fila.importancia) / maximo
            canvas.create_rectangle(x0, y - 8, largo, y + 8, fill=color, outline="")
            canvas.create_text(x1 + 8, y, text=f"{float(fila.importancia) * 100:.1f}%",
                               anchor="w", fill=MUTED, font=self.f_peq)

    def _mostrar_datos(self, datos):
        pct = datos["retraso"].mean() * 100
        self.kpi_datos["registros"].set(f"{len(datos):,}")
        self.kpi_datos["retraso"].set(f"{pct:.1f}%")
        self.kpi_datos["a_tiempo"].set(f"{100 - pct:.1f}%")
        self.kpi_datos["variables"].set(str(datos.shape[1] - 1))
        self._llenar_tabla(self.tabla_datos, datos.head(200), decimales=3)
        for clave in ("rf", "kmeans", "ver"):
            self._marcar(clave, False)
        self._marcar("datos")
        self.nb.select(self.tab_datos)

    def _mostrar_rf(self, metricas):
        for clave, var in self.metricas.items():
            var.set(f"{metricas[clave]:.4f}")
        self._dibujar_barras(pd.read_csv(ruta_resultado("importancia_variables.csv")))
        self._poner_imagen(self.img_rf, ruta_resultado("matriz_confusion.png"), 560, 400)
        self._marcar("rf")
        self.nb.select(self.tab_rf)

    def _mostrar_kmeans(self, perfil):
        for hijo in self.fr_clusters.winfo_children():
            hijo.destroy()
        riesgo = perfil["porcentaje_retrasos"]
        colores = [CIAN, MORADO, NARANJA, AZUL, VERDE, ROJO]
        for i, fila in perfil.iterrows():
            titulo = f"Cluster {int(fila['cluster'])}"
            if len(perfil) > 1 and fila["porcentaje_retrasos"] == riesgo.max():
                titulo += "  |  mayor riesgo"
            elif len(perfil) > 1 and fila["porcentaje_retrasos"] == riesgo.min():
                titulo += "  |  menor riesgo"
            marco, var, var_sub = self._tarjeta(
                self.fr_clusters, titulo, colores[i % len(colores)],
                valor=f"{fila['porcentaje_retrasos']:.1f}%", sub=f"{int(fila['envios']):,} envios")
            marco.pack(fill="x", pady=(0 if i == 0 else 10, 0))
        self._llenar_tabla(self.tabla_km, perfil, decimales=2)
        self._poner_imagen(self.img_km, ruta_resultado("segmentacion_kmeans.png"), 560, 360)
        self._marcar("kmeans")
        self.nb.select(self.tab_km)

    def _mostrar_cnn(self, accuracy, epocas):
        self.var_cnn_acc.set(f"{accuracy * 100:.2f}%")
        self.var_cnn_epocas.set(str(epocas))
        self._poner_imagen(self.img_cnn, ruta_resultado("prediccion_cnn.png"), 400, 400)
        self._marcar("cnn")
        self.nb.select(self.tab_cnn)

    def _mostrar_verificacion(self, ok, comprobaciones):
        if ok:
            self.lbl_ver.configure(text="\u2714  Todas las validaciones fueron correctas", fg=VERDE)
        else:
            self.lbl_ver.configure(text="\u2718  Hay validaciones que fallaron", fg=ROJO)
        for hijo in self.fr_checks.winfo_children():
            hijo.destroy()
        for texto, cumple in comprobaciones:
            fila = tk.Frame(self.fr_checks, bg=CARD)
            fila.pack(fill="x", pady=5)
            tk.Label(fila, text="\u2714" if cumple else "\u2718", bg=CARD,
                     fg=VERDE if cumple else ROJO, font=self.f_sec, width=3).pack(side="left")
            tk.Label(fila, text=texto, bg=CARD, fg=TEXTO, font=self.f_base,
                     anchor="w").pack(side="left")
        self._marcar("ver", ok)
        self.nb.select(self.tab_ver)


if __name__ == "__main__":
    try:
        App().mainloop()
    except tk.TclError as error:
        print("No se pudo abrir la ventana:", error)
        print("En WSL revisa que exista DISPLAY (echo $DISPLAY) y que tengas python3-tk instalado.")


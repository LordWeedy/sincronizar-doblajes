#!/usr/bin/env python3
"""
Sincronizar_Doblaje_Gui.py - GUI de sincronizar_doblaje.py (Sync Master)

Sincroniza pistas de audio dobladas con la pista original de cada vídeo guiándose
por la música y los efectos (no por el diálogo): detecta las cortinillas y cambios
de escena en los que el doblaje dura más o menos, corta en sus silencios y aplica el
retraso que tenga la pista original, de modo que el resultado se muxea con delay 0. Si
van a distinta velocidad, se adapta el original; el doblaje no se estira nunca. Los
subtítulos (del doblaje, del original o de otra versión: se averigua con la voz) se
corrigen y se llevan al resultado.

Se añaden (o se arrastran a la ventana) los audios doblados, los vídeos originales
y, si los hay, los subtítulos .srt. Se emparejan por episodio
(6x05 <-> S06E05) y cada pareja se procesa con sincronizar_doblaje.py en un proceso
aparte, de uno en uno.

Requiere Python 3 con tkinter. Lo demás lo descarga la propia GUI la primera vez que se
abre si no está en el equipo: numpy, scipy y tkinterdnd2 en un entorno .venv junto a
este script (sin tocar el Python del usuario), y ffmpeg/ffprobe en una carpeta "ffmpeg"
junto a él. Si se abre con un Python sin numpy/scipy y ese .venv ya existe, se relanza
con él. Para un equipo sin Python: "Iniciar Sincronizar Doblaje.bat".
"""

import base64
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
import zlib

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

VERSION = '1.4.38'
AQUI = os.path.dirname(os.path.abspath(__file__))
# el icono de las ondas (pedido del usuario, 29-10-2026), en la esquina de la ventana y en la barra de tareas
ICONO = os.path.join(AQUI, "Sync_Master.ico")
ID_APLICACION = "SyncMaster.SincronizaDoblajes"
SCRIPT = os.path.join(AQUI, "sincronizar_doblaje.py")
VENV_DIR = os.path.join(AQUI, ".venv")
VENV_PY = os.path.join(VENV_DIR, "Scripts", "python.exe")
VENV_PYW = os.path.join(VENV_DIR, "Scripts", "pythonw.exe")
FFMPEG_LOCAL = os.path.join(AQUI, "ffmpeg")
if os.path.isfile(os.path.join(FFMPEG_LOCAL, "ffmpeg.exe")) and FFMPEG_LOCAL not in os.environ.get("PATH", ""):
    os.environ["PATH"] = FFMPEG_LOCAL + os.pathsep + os.environ.get("PATH", "")

sys.path.insert(0, AQUI)


def modulo_instalado(nombre):
    """Si el módulo está instalado, sin cargarlo. Una carpeta suya que se quedó vacía (borrado a medias) es un
    «paquete de espacio de nombres», sin archivo: no cuenta."""
    try:
        spec = importlib.util.find_spec(nombre)
    except (ImportError, ValueError):
        return False
    return spec is not None and spec.origin not in (None, "namespace")


def con_el_venv():
    """Si esta ventana va con el Python del .venv del programa."""
    return (os.path.normcase(os.path.dirname(os.path.abspath(sys.executable)))
            == os.path.normcase(os.path.dirname(VENV_PY)))


# Actualizaciones (actualizador.py): lo primero, por si la última se quedó a medias (se deshace y se vuelve a abrir).
# Sin esos archivos, o si fallan, el programa funciona igual, solo que sin actualizaciones.
try:
    import actualizador
    import actualizador_ventana
except Exception:
    actualizador = actualizador_ventana = None
ARRANQUE_ACT = None
if actualizador is not None:
    try:
        ARRANQUE_ACT = actualizador.al_arrancar(AQUI, VERSION)
    except Exception:
        ARRANQUE_ACT = None
try:
    import sincronizar_doblaje as sd
    # (1.4.35) desde la 1.4.33 scipy se carga la primera vez que se usa, así que el motor se importaba sin él y la
    # ventana se abría sin poder analizar (y sin ofrecer descargarlo): se mira si está, sin cargarlo
    for _modulo in ("numpy", "scipy"):
        if not modulo_instalado(_modulo):
            raise ImportError(f"No module named '{_modulo}'")
    ERROR_IMPORT = None
except ImportError as error_import:
    # Abierta con un Python sin numpy/scipy: se relanza con el entorno .venv de al lado.
    if (os.path.exists(VENV_PYW) and not os.environ.get("SINCRO_GUI_RELANZADA")
            and os.path.normcase(sys.executable) != os.path.normcase(VENV_PYW)):
        subprocess.Popen([VENV_PYW, os.path.abspath(__file__)] + sys.argv[1:],
                         env=dict(os.environ, SINCRO_GUI_RELANZADA="1"))
        sys.exit(0)
    sd = None
    ERROR_IMPORT = str(error_import)

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    DND_FILES = TkinterDnD = None

EXTENSIONES_VIDEO = ('.mkv', '.mp4', '.m4v', '.avi', '.mov', '.wmv', '.ts', '.m2ts')
FORMATOS_AUDIO = {"flac": "FLAC", "aac": "AAC", "ac3": "AC3", "opus": "Opus",     # --formato del motor
                  "original": "Original"}       # (Original: cada pista con sus parámetros; sin canales ni kb/s)
CANALES_AUDIO = {"igual": "Como el castellano", "2.0": "Estéreo 2.0"}               # --canales del motor
KBPS_AUTO = "Automático"                                                           # --kbps sin poner
EXTENSIONES_SUB = ('.srt',)
EN_CURSO = ("En cola", "Analizando…", "Montando…", "Forzados…", "Codificando…", "Comprobando uniones…",
            "Otras pistas…", "Subtítulos…", "Muxeando…")


def open_subprocess(command, **kwargs):
    kwargs.setdefault('text', True)
    kwargs.setdefault('encoding', 'utf-8')
    kwargs.setdefault('errors', 'replace')
    if os.name == 'nt':
        try:
            kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW
        except AttributeError:
            pass
    return subprocess.Popen(command, **kwargs)


def run_subprocess(command, **kwargs):
    kwargs.setdefault('text', True)
    if os.name == 'nt':
        try:
            kwargs['creationflags'] = subprocess.CREATE_NO_WINDOW
        except AttributeError:
            pass
    return subprocess.run(command, **kwargs)


def python_analisis():
    """python.exe del mismo entorno. Con pythonw.exe cada ffmpeg que lanza el análisis
    abriría su propia ventana de consola; python.exe con CREATE_NO_WINDOW no."""
    carpeta, exe = os.path.split(sys.executable)
    consola = os.path.join(carpeta, "python.exe")
    if exe.lower() == "pythonw.exe" and os.path.exists(consola):
        return consola
    return sys.executable


def borrar(rutas):
    """Borra archivos a medias; reintenta un momento si ffmpeg aún los tiene abiertos."""
    for ruta in rutas:
        for _ in range(10):
            try:
                if ruta and os.path.exists(ruta):
                    os.remove(ruta)
                break
            except PermissionError:
                time.sleep(0.3)
            except OSError:
                break


# --- Registro del análisis en curso, para poder terminarlo de inmediato con
# "Detener" o si se cierra la ventana a mitad de un episodio ---
_current_process_lock = threading.Lock()
_current_process = None


def _registrar_proceso_activo(proceso):
    global _current_process
    with _current_process_lock:
        _current_process = proceso


def _limpiar_proceso_activo():
    global _current_process
    with _current_process_lock:
        _current_process = None


def terminar_proceso_activo():
    """Termina (o mata si no responde) el análisis en curso ahora mismo, si lo hay."""
    with _current_process_lock:
        proceso = _current_process
    if proceso and proceso.poll() is None:
        try:
            if os.name == 'nt':
                # /T: también los ffmpeg que haya lanzado el análisis
                run_subprocess(["taskkill", "/F", "/T", "/PID", str(proceso.pid)], capture_output=True)
            else:
                proceso.terminate()
            proceso.wait(timeout=5)
            if proceso.poll() is None:
                proceso.kill()
                proceso.wait(timeout=5)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Comprobación de dependencias (ffmpeg / ffprobe / módulos de Python)
# ---------------------------------------------------------------------------

DEPENDENCIES = [
    {'key': 'ffmpeg', 'label': 'ffmpeg', 'desc': 'decodificar y codificar el audio (imprescindible)'},
    {'key': 'ffprobe', 'label': 'ffprobe', 'desc': 'leer códec, canales y retraso de cada pista (imprescindible)'},
    {'key': 'mkvmerge', 'label': 'mkvmerge (MKVToolNix)', 'opcional': True,
     'desc': 'muxear con la etiqueta de idioma es-ES (opcional: sin él se muxea con ffmpeg y el idioma queda «spa»)'},
]
MODULOS = [
    {'key': 'numpy', 'label': 'numpy', 'opcional': False, 'desc': 'análisis del audio (imprescindible)'},
    {'key': 'scipy', 'label': 'scipy', 'opcional': False, 'desc': 'correlación y remuestreo (imprescindible)'},
    {'key': 'tkinterdnd2', 'label': 'tkinterdnd2', 'opcional': True,
     'desc': 'arrastrar y soltar archivos (opcional: sin él, usa los botones Añadir)'},
]


def check_dependency_binary(command, version_flags=("--version", "-V", "-version")):
    path = shutil.which(command)
    result = {'found': path is not None, 'path': path, 'version': None}
    if not result['found']:
        return result
    for flag in version_flags:
        try:
            proc = run_subprocess([command, flag], capture_output=True, check=False, timeout=3)
            if proc.returncode != 0:
                continue
            output = ((proc.stdout or "") + (proc.stderr or "")).strip()
            if output:
                result['version'] = output.splitlines()[0][:120]
                break
        except Exception:
            continue
    return result


def check_module(nombre):
    if not modulo_instalado(nombre):
        return {'found': False, 'version': None}
    try:
        modulo = __import__(nombre)
        return {'found': True, 'version': getattr(modulo, '__version__', None)}
    except Exception:
        return {'found': False, 'version': None}


# ---------------------------------------------------------------------------
# Primera ejecución: descargar lo que falte
# ---------------------------------------------------------------------------

PAQUETES = ["numpy", "scipy", "tkinterdnd2"]
# (1.4.35) Primero, la copia en GitHub de las mismas compilaciones de gyan.dev, con su SHA-256 en la API de GitHub:
# desde gyan.dev iba a 53 KB/s (casi una hora) y desde GitHub a 55 MB/s. Luego, las de siempre: (zip, lista de sumas
# SHA-256). Si una fuente falla, o va tan lenta que tardaría más de MAX_DESCARGA_S, se prueba la siguiente.
GITHUB_GYAN = "https://api.github.com/repos/GyanD/codexffmpeg/releases/latest"
MAX_DESCARGA_S = 600
FUENTES_FFMPEG = [
    ("https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
     "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip.sha256"),
    ("https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
     "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/checksums.sha256"),
]


def ffmpeg_disponible():
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def ejecutar(cmd, log):
    """Ejecuta un comando mandando su salida a log; error si no termina bien."""
    proceso = open_subprocess(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    for linea in iter(proceso.stdout.readline, ''):
        if linea.strip():
            log("  " + linea.rstrip())
    if proceso.wait() != 0:
        raise RuntimeError(f"falló: {' '.join(os.path.basename(c) if i == 0 else c for i, c in enumerate(cmd))}")


def instalar_modulos(log, progreso):
    """numpy, scipy y tkinterdnd2 en un entorno .venv junto al programa (el Python del usuario no se toca). Si esta
    ventana no va con ese .venv, además se ponen al día (arregla un numpy viejo o un scipy roto del .venv); si va con
    él, no: Windows no deja cambiar los que tiene cargados, y solo se instala lo que falte."""
    if not os.path.exists(VENV_PY):
        log(f"Creando el entorno {VENV_DIR} ...")
        ejecutar([python_analisis(), "-m", "venv", VENV_DIR], log)
    log("Descargando e instalando " + ", ".join(PAQUETES) + " ...")
    ejecutar([VENV_PY, "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off"]
             + ([] if con_el_venv() else ["--upgrade"]) + PAQUETES, log)
    ejecutar([VENV_PY, "-c", "import numpy, scipy.signal; print('numpy', numpy.__version__, 'listo')"], log)


def _abrir_url(url, timeout=60):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Sincronizar-Doblaje"}),
                                  timeout=timeout)


def _suma_publicada(url_sumas, nombre):
    with _abrir_url(url_sumas, 30) as r:
        texto = r.read().decode("utf-8", "replace")
    for linea in texto.splitlines():
        partes = linea.split()
        if len(partes) == 1 and re.fullmatch(r"[0-9a-fA-F]{64}", partes[0]):
            return partes[0].lower()                    # archivo con solo la suma (gyan.dev)
        if len(partes) >= 2 and partes[-1].lstrip("*") == nombre:
            return partes[0].lower()                    # "suma  nombre" (GitHub)
    raise RuntimeError("no se encontró la suma SHA-256 publicada")


def _fuente_github_gyan():
    """(zip «essentials» de la última versión de gyan en GitHub, su SHA-256), según la API de GitHub."""
    with _abrir_url(GITHUB_GYAN, 30) as r:
        datos = json.loads(r.read().decode("utf-8"))
    for a in datos.get("assets", []):
        if re.fullmatch(r"ffmpeg-[\d.]+-essentials_build\.zip", str(a.get("name", ""))):
            suma = str(a.get("digest") or "")
            if re.fullmatch(r"sha256:[0-9a-fA-F]{64}", suma):
                return a["browser_download_url"], suma[7:].lower()
    raise RuntimeError("la última versión en GitHub no trae el zip «essentials» con su suma SHA-256")


def demasiado_lenta(hecho, total, segundos):
    """Si a la velocidad que lleva la descarga tardaría en total más de MAX_DESCARGA_S (se mira a partir de 20 s)."""
    return segundos >= 20 and total > 0 and hecho > 0 and segundos * total / hecho > MAX_DESCARGA_S


def instalar_ffmpeg(log, progreso):
    """ffmpeg.exe y ffprobe.exe en la carpeta "ffmpeg" junto al programa; se comprueba su SHA-256."""
    os.makedirs(FFMPEG_LOCAL, exist_ok=True)
    zip_tmp = os.path.join(FFMPEG_LOCAL, "descarga.zip")
    ultimo_error = None

    def de_github():
        log("Buscando la última versión de ffmpeg (gyan.dev) en GitHub ...")
        return _fuente_github_gyan()

    def publicada(url, url_sumas):
        return lambda: (url, _suma_publicada(url_sumas, url.rsplit("/", 1)[1]))
    fuentes = [de_github] + [publicada(url, url_sumas) for url, url_sumas in FUENTES_FFMPEG]
    for n, fuente in enumerate(fuentes):
        ultima = n == len(fuentes) - 1
        try:
            url, esperada = fuente()
            log(f"Descargando {url}")
            suma = hashlib.sha256()
            t0 = time.monotonic()
            with _abrir_url(url) as r, open(zip_tmp, "wb") as f:
                total, hecho = int(r.headers.get("Content-Length") or 0), 0
                while True:
                    bloque = r.read(1 << 20)
                    if not bloque:
                        break
                    f.write(bloque)
                    suma.update(bloque)
                    hecho += len(bloque)
                    progreso(hecho, total)
                    segundos = time.monotonic() - t0
                    if not ultima and demasiado_lenta(hecho, total, segundos):
                        raise RuntimeError(f"va demasiado lenta ({hecho / 1024 / segundos:.0f} KB/s): "
                                           "se prueba la siguiente")
            if suma.hexdigest() != esperada:
                raise RuntimeError("la suma SHA-256 no coincide con la publicada")
            log("  Suma SHA-256 comprobada. Extrayendo ffmpeg.exe y ffprobe.exe ...")
            extraidos = set()
            with zipfile.ZipFile(zip_tmp) as z:
                for miembro in z.namelist():
                    base = os.path.basename(miembro)
                    if base in ("ffmpeg.exe", "ffprobe.exe") and base not in extraidos:
                        with z.open(miembro) as origen, open(os.path.join(FFMPEG_LOCAL, base), "wb") as destino:
                            shutil.copyfileobj(origen, destino)
                        extraidos.add(base)
            if len(extraidos) < 2:
                raise RuntimeError("el zip no trae ffmpeg.exe y ffprobe.exe")
            break
        except Exception as e:
            ultimo_error = e
            log(f"  No se pudo con esta fuente: {e}")
        finally:
            borrar([zip_tmp])
    else:
        raise RuntimeError(f"no se pudo descargar ffmpeg ({ultimo_error})")
    if FFMPEG_LOCAL not in os.environ.get("PATH", ""):
        os.environ["PATH"] = FFMPEG_LOCAL + os.pathsep + os.environ.get("PATH", "")
    log(f"ffmpeg listo en {FFMPEG_LOCAL}")


class Instalador:
    """Pregunta si descargar lo que falta y, si se acepta, lo hace enseñando el progreso.
    al_terminar(ok) recibe True si todo fue bien, False si falló y None si se rechazó."""

    def __init__(self, ventana, mensaje, tareas, palette, al_terminar):
        self.win, self.tareas, self.pal, self.al_terminar = ventana, tareas, palette, al_terminar
        self.q = queue.Queue()
        self.ok = None
        ventana.title("Sync Master · componentes")
        ventana.configure(background=palette['bg'])
        ventana.resizable(False, False)
        self.marco = tk.Frame(ventana, background=palette['bg'], padx=22, pady=16)
        self.marco.pack(fill="both", expand=True)
        self.titulo = tk.StringVar(value=mensaje)
        tk.Label(self.marco, textvariable=self.titulo, background=palette['bg'], foreground=palette['fg'],
                 wraplength=560, justify="left").pack(anchor="w")
        self.botones = tk.Frame(self.marco, background=palette['bg'])
        self.botones.pack(pady=(16, 0))
        ttk.Button(self.botones, text="Descargar e instalar", command=self._empezar).pack(side="left", padx=5)
        ttk.Button(self.botones, text="Ahora no", command=lambda: self._cerrar(None)).pack(side="left", padx=5)
        ventana.protocol("WM_DELETE_WINDOW", lambda: self._cerrar(None))

    def _empezar(self):
        self.botones.destroy()
        self.detalle = tk.StringVar(value="")
        self.barra = ttk.Progressbar(self.marco, mode="indeterminate", length=560)
        self.barra.pack(fill="x", pady=(12, 2))
        tk.Label(self.marco, textvariable=self.detalle, background=self.pal['bg'], foreground=self.pal['muted'],
                 anchor="w").pack(fill="x")
        self.texto = tk.Text(self.marco, height=14, width=78, state=tk.DISABLED, wrap="word",
                             background=self.pal['entry_bg'], foreground=self.pal['entry_fg'])
        self.texto.pack(fill="both", expand=True, pady=(6, 0))
        self.cerrar = ttk.Button(self.marco, text="Cerrar", state=tk.DISABLED, command=lambda: self._cerrar(self.ok))
        self.cerrar.pack(pady=(10, 0))
        self.win.protocol("WM_DELETE_WINDOW", lambda: None)     # no se cierra a medias
        self.barra.start(12)
        threading.Thread(target=self._trabajar, daemon=True).start()
        self.win.after(100, self._sondear)

    def _trabajar(self):
        for titulo, funcion in self.tareas:
            self.q.put(("titulo", titulo))
            try:
                funcion(lambda m: self.q.put(("log", m)), lambda h, t: self.q.put(("prog", (h, t))))
            except Exception as e:
                self.q.put(("log", f"ERROR: {e}"))
                self.q.put(("fin", False))
                return
        self.q.put(("fin", True))

    def _sondear(self):
        try:
            while True:
                tipo, dato = self.q.get_nowait()
                if tipo == "titulo":
                    self.titulo.set(dato)
                    self.detalle.set("")
                    self.barra.configure(mode="indeterminate")
                    self.barra.start(12)
                elif tipo == "log":
                    self.texto.config(state=tk.NORMAL)
                    self.texto.insert(tk.END, dato + "\n")
                    self.texto.see(tk.END)
                    self.texto.config(state=tk.DISABLED)
                elif tipo == "prog":
                    hecho, total = dato
                    if total:
                        self.barra.stop()
                        self.barra.configure(mode="determinate", maximum=total, value=hecho)
                        self.detalle.set(f"{hecho / 1048576:.1f} de {total / 1048576:.1f} MB")
                elif tipo == "fin":
                    self.ok = dato
                    self.barra.stop()
                    self.barra.configure(mode="determinate", maximum=1, value=1 if dato else 0)
                    self.titulo.set("Listo: ya está todo lo necesario." if dato else
                                    "No se pudo completar la descarga; el detalle está abajo.")
                    self.cerrar.config(state=tk.NORMAL)
                    self.win.protocol("WM_DELETE_WINDOW", lambda: self._cerrar(self.ok))
                    if dato:
                        self.win.after(1200, lambda: self._cerrar(True))
                    return
        except queue.Empty:
            pass
        self.win.after(100, self._sondear)

    def _cerrar(self, ok):
        if self.win is not None:
            self.win, ventana = None, self.win
            self.al_terminar(ok)
            try:
                ventana.destroy()
            except tk.TclError:
                pass


def mensaje_componentes(modulos, ffmpeg):
    """modulos: True (numpy y scipy, al abrir) o la lista de los que hay que instalar (el botón de la ventana)."""
    partes = []
    if modulos:
        nombres = ["numpy", "scipy"] if modulos is True else list(modulos)
        lista = ", ".join(nombres[:-1]) + (" y " if len(nombres) > 1 else "") + nombres[-1]
        partes.append(lista + (", para analizar el audio (unos 60 MB)" if {"numpy", "scipy"} & set(nombres) else
                               ", para arrastrar archivos a la ventana") +
                      ". Se instalan en una carpeta «.venv» junto al programa, sin tocar el Python del equipo.")
    if ffmpeg:
        partes.append("ffmpeg y ffprobe, para leer y escribir el audio (unos 110 MB, la compilación de gyan.dev). "
                      "Se guardan en una carpeta «ffmpeg» junto al programa.")
    return ("Faltan componentes para que el programa funcione:\n\n• " + "\n• ".join(partes) +
            "\n\n¿Descargarlos ahora? Solo hace falta la primera vez.")


# ---------------------------------------------------------------------------
# Informe de sincronizar_doblaje.py -> datos para la GUI
# ---------------------------------------------------------------------------

RE_CORTE = re.compile(r"^Corte\s+(\S+)\s+(inserta|recorta)\s+(\d+) ms\s+\[(.+?), suelo (-?\d+) dB\]")
RE_MUSICA = re.compile(r"^Sin corte\s+(\S+)-(\S+)\s+la música del doblaje va ([+-]?[\d.]+) s")
RE_DERIVA = re.compile(r"^Deriva de velocidad: ([+-]?[\d.]+) ppm \(([+-]?\d+) ms")
RE_INICIO = re.compile(r"^Inicio: (recortados|añadidos) (\d+) ms")
RE_RETRASO = re.compile(r"^Retraso de la pista original aplicado al principio: (\d+) ms")
# («desviación típica» hasta la 1.4.4: era la mediana del desfase y se llama así desde la 1.4.5)
RE_VERIF = re.compile(r"^Verificación(?: \((?:con la pista guía|con el vídeo)\))?: "
                      r"(?:desviación típica|mediana) ([\d.]+) ms, p90 ([\d.]+) ms")
# con guía, la verificación con la propia pista doblada (1.4.4): es la que dice cómo ha quedado el castellano
RE_VERIF_CAST = re.compile(r"^Verificación \(con el castellano\): mediana ([\d.]+) ms, p90 ([\d.]+) ms")
RE_PISTA = re.compile(r"^Se sincroniza la pista (\d+)(?:; guía: pista (\d+))?")
RE_SUBS = re.compile(r"^Subtítulos: (\d+) líneas .*-> (.+)$")
RE_MUX = re.compile(r"^Muxeado: (.+) \((primer audio.+)\)$")     # la ruta puede llevar paréntesis
RE_RELLENO = re.compile(r"^Relleno\s+(\S+)\s+(\d+) ms\s+con el audio original \((\S+)-(\S+) del original, "
                        r"([+-]?[\d.]+) dB\)")
RE_MUX_EXISTE = re.compile(r"^Ya existe el vídeo muxeado, no se toca: (.+)$")
RE_MUX_ERROR = re.compile(r"^No se pudo muxear: (.+)$")
RE_FORZ = re.compile(r"^Forzados quemados: (\d+) subtítulos .*-> (.+)$")
RE_TIEMPO = re.compile(r"^Tiempo(?: total, con el muxeado| hasta el error)?: (.+)$")
RE_FORZ_EXISTE = re.compile(r"^Forzados: ya existe (.+); se usa ese$")
RE_FORZ_VO = re.compile(r"^Forzados de la VO: (\d+) subtítulos .*-> (.+)$")
RE_PISTA_EXTRA = re.compile(r"^Pista del doblaje (\d+): (.+?): sincronizada con los mismos cortes -> (.+?)"
                            r"(?: \((?:intacta|FLAC|AAC|AC3|E-AC3|Opus)[^)]*\))?$")
RE_VELOCIDAD = re.compile(r"^Velocidad(?: \([^)]*\))?: (.+?); se adapta el original")
RE_VARIABLE = re.compile(r"^Velocidad variable: el castellano se estira siguiendo la del original \((.+?)\)")
RE_REPARTO = re.compile(r"^Deriva(?: que queda)?: ([+-]?\d+) ms en todo el episodio; se reparte.*±(\d+) ms\)$")
RE_AUDIO_DOBLADO = re.compile(r"^Audio doblado: (.+)$")
RE_SUB_DOB = re.compile(r"^Subtítulo del doblaje (\d+): (.+?): (?:(\d+) líneas ajustadas -> (.+)|ya existe (.+); se usa ese"
                        r"|(es de imagen).*|no se ha podido extraer.*)$")


def a_segundos(texto):
    minutos, segundos = texto.split(":")
    return int(minutos) * 60 + float(segundos)


def leer_lineas(ruta):
    try:
        with open(ruta, encoding="utf-8", errors="replace") as f:
            return f.read().splitlines()
    except OSError:
        return []


class Globo:
    """Texto de ayuda que aparece al dejar el cursor quieto sobre un control, y se va al salir o al pulsar. Las
    explicaciones de cada opción iban escritas al lado y formaban un ladrillo (pedido del usuario, 21-10-2026).
    paleta: función que da los colores del tema del momento (claro u oscuro)."""

    def __init__(self, widget, texto, paleta, espera=450, ancho=460):
        self.widget, self.texto, self.paleta, self.espera, self.ancho = widget, texto, paleta, espera, ancho
        self.ventana = self.pendiente = None
        widget.bind("<Enter>", self._programar, add="+")
        widget.bind("<Leave>", self._ocultar, add="+")
        widget.bind("<ButtonPress>", self._ocultar, add="+")

    def _programar(self, _=None):
        self._cancelar()
        self.pendiente = self.widget.after(self.espera, self._mostrar)

    def _cancelar(self):
        if self.pendiente:
            self.widget.after_cancel(self.pendiente)
            self.pendiente = None

    def _mostrar(self):
        self.pendiente = None
        if self.ventana or not self.widget.winfo_viewable():
            return
        pal = self.paleta()
        self.ventana = v = tk.Toplevel(self.widget)
        v.wm_overrideredirect(True)
        v.attributes("-topmost", True)
        tk.Label(v, text=self.texto, justify="left", wraplength=self.ancho, background=pal['entry_bg'],
                 foreground=pal['fg'], relief="solid", borderwidth=1, padx=8, pady=6).pack()
        v.update_idletasks()
        # debajo del control y sin salirse de la pantalla (si no cabe debajo, encima)
        w, h = v.winfo_width(), v.winfo_height()
        x = min(self.widget.winfo_rootx() + 12, v.winfo_screenwidth() - w - 8)
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        if y + h > v.winfo_screenheight() - 8:
            y = self.widget.winfo_rooty() - h - 4
        v.wm_geometry(f"+{max(0, x)}+{max(0, y)}")

    def _ocultar(self, _=None):
        self._cancelar()
        if self.ventana:
            self.ventana.destroy()
            self.ventana = None


def leer_informe(lineas):
    """Extrae del informe (o de la salida en vivo) los cortes, avisos y el mapa de tiempos."""
    r = dict(cortes=[], musica=[], rellenos=[], avisos=[], mapa=None, deriva=None, inicio=None,
             retraso=None, verif=None, verif_cast=None, subs=None, error=None, pista=None, guia=None, pistas=None, video=False,
             mux=None, mux_info=None, mux_error=None, forzados=None, forz_nota=None, forz_vo=None, subs_dob=[],
             pistas_extra=[],
             velocidad=None, audio_doblado=None, reparto=None, pista_ori=None, variable=None, tiempo=None,
             solo_video=None, referencia_fija=None, detalle=[], otro_montaje=None)
    en_avisos = en_detalle = False
    for linea in lineas:
        # (1.4.26: los avisos con sus datos, en «Detalle de los avisos:»; la lista «Avisos:» va en palabras sencillas)
        if linea.startswith("Detalle de los avisos:"):
            en_detalle = True
            continue
        if en_detalle and linea.startswith("    · "):
            r['detalle'].append(linea[6:])
            continue
        en_detalle = False
        if linea.startswith("Señal de análisis: vídeo"):
            r['video'] = True
        elif linea.startswith("Vídeo final verificado: "):      # --solo-video: el MKV es lo único que queda
            r['solo_video'] = linea[len("Vídeo final verificado: "):]
        elif linea.startswith(("Aviso: no se limpian los auxiliares:", "Aviso: no se ha podido borrar el auxiliar ",
                               "Aviso: archivo conservado por protección de entradas o de ruta:")):
            r['avisos'].append(linea[len("Aviso: "):])
        elif linea.startswith(sd.MARCA_REFERENCIA if sd else "Referencia fija: "):
            r['referencia_fija'] = linea.split(": ", 1)[1]
        elif (m := RE_VELOCIDAD.match(linea)):
            r['velocidad'] = m[1]
        elif (m := RE_VARIABLE.match(linea)):
            r['variable'] = m[1]
        elif (m := RE_REPARTO.match(linea)):
            r['reparto'] = (int(m[1]), int(m[2]))
        elif (m := RE_AUDIO_DOBLADO.match(linea)):
            r['audio_doblado'] = m[1]
        elif (m := RE_PISTA_EXTRA.match(linea)):
            r['pistas_extra'].append((int(m[1]), m[2], m[3]))
        elif (m := RE_SUB_DOB.match(linea)):
            # (n.º, descripción, ruta ajustada o None, de imagen)
            r['subs_dob'].append((int(m[1]), m[2], m[4] or m[5], bool(m[6])))
        elif (m := RE_FORZ.match(linea)):
            r['forzados'] = (int(m[1]), m[2])
        elif (m := RE_FORZ_EXISTE.match(linea)):
            r['forzados'] = (None, m[1])
        elif linea.startswith("Forzados: "):
            r['forz_nota'] = linea[len("Forzados: "):]
        elif (m := RE_FORZ_VO.match(linea)):
            r['forz_vo'] = (int(m[1]), m[2])
        elif linea.startswith("Forzados de la VO: ") and not linea.endswith("..."):    # (no las de en marcha)
            r['forz_nota'] = linea[len("Forzados de la VO: "):]
        elif (m := RE_MUX.match(linea)):
            r['mux'], r['mux_info'], r['mux_error'] = m[1], m[2], None
        elif (m := RE_RELLENO.match(linea)):
            r['rellenos'].append(dict(t=a_segundos(m[1]), txt=m[1], ms=int(m[2]), o0=m[3], o1=m[4], db=float(m[5])))
        elif (m := RE_MUX_EXISTE.match(linea)):
            r['mux'], r['mux_info'] = m[1], "ya existía; no se ha tocado"
        elif (m := RE_MUX_ERROR.match(linea)):
            r['mux_error'] = m[1]
        elif (m := RE_CORTE.match(linea)):
            r['cortes'].append(dict(t=a_segundos(m[1]), txt=m[1], accion=m[2], ms=int(m[3]),
                                    tipo=m[4], suelo=int(m[5])))
        elif (m := RE_MUSICA.match(linea)):
            r['musica'].append(dict(t0=a_segundos(m[1]), t1=a_segundos(m[2]),
                                    txt=f"{m[1]}-{m[2]}", d=float(m[3])))
        elif (m := RE_DERIVA.match(linea)):
            r['deriva'] = (float(m[1]), int(m[2]))
        elif (m := RE_INICIO.match(linea)):
            r['inicio'] = (m[1], int(m[2]))
        elif (m := RE_RETRASO.match(linea)):
            r['retraso'] = int(m[1])
        elif (m := RE_VERIF.match(linea)):
            r['verif'] = (float(m[1]), float(m[2]))
        elif (m := RE_VERIF_CAST.match(linea)):
            r['verif_cast'] = (float(m[1]), float(m[2]))
        elif (m := RE_SUBS.match(linea)):
            r['subs'] = (int(m[1]), m[2])
        elif (m := RE_PISTA.match(linea)):
            r['pista'], r['guia'] = int(m[1]), (int(m[2]) if m[2] else None)
        elif linea.startswith("Pistas del doblaje: "):
            r['pistas'] = linea[len("Pistas del doblaje: "):]
        elif (m := re.match(r"Pista del original: (\d+):", linea)):
            r['pista_ori'] = int(m[1])
        elif (m := RE_TIEMPO.match(linea)):
            # el del análisis, con su desglose; si luego se muxea, el total con el muxeado delante
            if linea.startswith("Tiempo hasta el error"):
                r['tiempo'] = f"hasta el error, {m[1]}"
            elif linea.startswith("Tiempo total") and r['tiempo']:
                r['tiempo'] = f"{m[1]} en total con el muxeado; el análisis, {r['tiempo']}"
            else:
                r['tiempo'] = m[1]
        elif linea.startswith("Otro montaje: "):        # (1.4.29: al acabar la tanda va en una ventana)
            r['otro_montaje'] = linea[len("Otro montaje: "):]
        elif linea.startswith("Mapa: "):
            try:
                r['mapa'] = json.loads(linea[6:])
            except ValueError:
                pass
        elif linea.startswith("ERROR"):
            r['error'] = linea
        elif linea.startswith("Avisos:"):
            en_avisos = True
        elif en_avisos and linea.startswith("  - "):
            r['avisos'].append(linea[4:])
        else:
            en_avisos = False
    for c in r['cortes']:
        c['aviso'] = any(a.startswith(f"corte {c['txt']}") for a in r['detalle'] or r['avisos'])
    if r['referencia_fija']:            # con el original fijo, el vídeo no cambia de velocidad
        r['velocidad'] = None
    return r


def resumen_corto(res):
    if not res:
        return ""
    if res['error']:
        return res['error'].replace("ERROR: ", "")[:90] + (
            f" · al cabo de {tiempo_corto(res['tiempo'])}" if res['tiempo'] else "")
    n = len(res['cortes'])
    # sin mapa no hay análisis en el informe (p. ej. solo se ha muxeado un audio hecho fuera)
    partes = [f"{n} corte{'s' if n != 1 else ''}"] if res['mapa'] or n else []
    if res.get('otro_montaje'):
        partes.insert(0, "OTRO MONTAJE")
    if res['subs'] and not res['mapa']:         # solo subtítulos
        partes.append(f"{res['subs'][0]} subtítulos")
    if res.get('verif_cast'):
        # con guía, la de la guía sale siempre bien (se mide consigo misma): la del castellano
        partes.append(f"{res['verif_cast'][0]:.1f} ms (castellano)")
    elif res['verif']:
        partes.append(f"{res['verif'][0]:.1f} ms" + (" (vídeo)" if res['video'] else ""))
    if res['musica']:
        partes.append("música desplazada")
    if res['rellenos']:
        partes.append(f"{sum(r['ms'] for r in res['rellenos']) / 1000:.0f} s de la RAW")
    n_forz = ((res['forzados'] or (0,))[0] or 0) + ((res['forz_vo'] or (0,))[0] or 0)
    if n_forz:
        partes.append(f"{n_forz} forzados")
    if res['mux_error']:
        partes.append("sin muxear")
    elif res['mux']:
        partes.append("muxeado")
    if res['tiempo']:
        partes.append(tiempo_corto(res['tiempo']))
    return " · ".join(partes)


def texto_avisos(res):
    """« · 1 a revisar · 3 avisos» (los que dicen que algo puede estar mal y los que solo piden escuchar)."""
    n_rev = sum(1 for a in res['avisos'] if a.startswith("[revisar] "))
    n = len(res['avisos']) - n_rev
    return ((f" · {n_rev} a revisar" if n_rev else "") + (f" · {n} aviso{'s' if n > 1 else ''}" if n else ""))


def tiempo_corto(t):
    """La primera duración del texto del tiempo («14 min 5 s»): la total, o la del análisis si no se muxeó."""
    m = re.search(r"\d+ min \d+ s|\d+ s", t)
    return m[0] if m else t


# ---------------------------------------------------------------------------
# Lista de trabajos
# ---------------------------------------------------------------------------

class Trabajo:
    """Una fila de la lista: un doblaje con su original y, si lo hay, su subtítulo."""

    def __init__(self, clave):
        self.pareja_manual = False      # doblaje y original elegidos a mano: manda sobre los nombres
        self.clave = clave              # (temporada, episodio) o None
        self.doblaje = self.original = self.sub = None
        self.sub_quitado = False        # el usuario quitó el subtítulo: no se vuelve a poner solo
        self.sub_auto = False           # el subtítulo lo ha puesto el programa (el .srt que se llama como el original)
        self.nombre_mux = None         # nombre y título del vídeo muxeado puestos a mano; None = plantilla
        self.correcciones = ""          # ajustes a mano del castellano (sd.leer_correcciones), p. ej. "-100; 15:44-16:09 +700"
        self.plan_mux = None            # el que se usa al procesar (se calcula al empezar)
        self.estado = None              # None = según lo que falte
        self.log = []
        self.res = None
        self.salida = None
        self.inicio = None
        self.quitado = False

    def completo(self):
        return bool(self.doblaje and self.original)

    def solo_subs(self):
        """Vídeo y subtítulo sin doblaje: el vídeo ya está hecho (un final con su audio) y solo se le ajusta el
        subtítulo, comparándolo con su voz, y se muxea en un MKV nuevo si está marcado muxear. Solo si el subtítulo
        lo ha puesto el usuario: un original sin doblaje con su .srt al lado no se procesa por su cuenta."""
        return bool(self.original and self.sub and not self.doblaje and not self.sub_auto)

    def procesable(self):
        return self.completo() or self.solo_subs()

    def texto_estado(self):
        if self.estado:
            return self.estado
        if self.solo_subs():
            return "Solo subtítulos"
        if not self.doblaje:
            return "Falta doblaje"
        if not self.original:
            return "Falta la RAW"
        return "Listo · con correcciones a mano" if self.correcciones else "Listo"

    def etiqueta(self):
        if self.pareja_manual:
            return "Manual"
        return f"{self.clave[0]}x{self.clave[1]:02d}" if self.clave else "—"


def rol_por_extension(ruta):
    ext = os.path.splitext(ruta)[1].lower()
    if ext in EXTENSIONES_SUB:
        return "sub"
    if ext in EXTENSIONES_VIDEO:
        return "original"
    if ext in sd.AUDIO_EXT:
        return "doblaje"
    return None


# ===========================================================================
# GUI
# ===========================================================================

LIGHT_PALETTE = {
    'fondo': '#EDEFF3', 'bg': '#FFFFFF', 'fg': '#1C2230', 'muted': '#5F6B7E', 'linea': '#D5DAE2',
    'entry_bg': '#F4F6F9', 'entry_fg': '#1C2230',
    'button_bg': '#E8EBF0', 'boton_hover': '#DDE1E8', 'boton_pulsado': '#D2D7E0',
    'select_bg': '#1F7FD1', 'select_fg': '#FFFFFF',
    'acento': '#1F7FD1', 'acento_fg': '#FFFFFF', 'acento_hover': '#2A8BE0', 'acento_pulsado': '#176BB3',
    'acento_apagado': '#A9C9E8', 'acento_apagado_fg': '#F4F8FC',
    'doblaje': '#7C4DDB', 'raw': '#1F7FD1',
    'fila_par': '#F7F8FA', 'fila_sel': '#DCEBFA', 'fila_sel_fg': '#1C2230',
    'casilla_borde': '#9AA3B2', 'casilla_hover': '#7D8798', 'pulgar': '#C5CBD5',
    'grid': '#E3E6EB', 'curva': '#1F7FD1',
    'ok': '#2E8B4A', 'error': '#C83A3A', 'aviso': '#B26B00', 'zona': '#f6dfb0', 'relleno': '#7b5cc4',
}
DARK_PALETTE = {
    'fondo': '#14171D', 'bg': '#1B1F27', 'fg': '#E6E9EF', 'muted': '#8B93A5', 'linea': '#2E3440',
    'entry_bg': '#232833', 'entry_fg': '#E6E9EF',
    'button_bg': '#2A303C', 'boton_hover': '#343B49', 'boton_pulsado': '#3C4454',
    'select_bg': '#2C5A80', 'select_fg': '#FFFFFF',
    'acento': '#4FB3F6', 'acento_fg': '#0B1620', 'acento_hover': '#6CC2F8', 'acento_pulsado': '#3E9FE0',
    'acento_apagado': '#2B4A63', 'acento_apagado_fg': '#7FA3BF',
    'doblaje': '#B794F6', 'raw': '#4FB3F6',
    'fila_par': '#1F232C', 'fila_sel': '#203A52', 'fila_sel_fg': '#FFFFFF',
    'casilla_borde': '#4A5263', 'casilla_hover': '#5D6679', 'pulgar': '#3A4150',
    'grid': '#2E3440', 'curva': '#4FB3F6',
    'ok': '#5BC98C', 'error': '#EF6461', 'aviso': '#F2B54A', 'zona': '#5b4a26', 'relleno': '#b39ddb',
}

# ---------------------------------------------------------------------------
# Aspecto (pedido del usuario, 29-10-2026: una GUI más moderna). tkinter no tiene esquinas redondeadas: los recuadros,
# botones, campos y casillas son imágenes PNG con transparencia hechas al vuelo. Son grandes a propósito: Tk las
# estira repitiendo su centro, y con imágenes pequeñas tardaba 28 s en pintar la ventana.
# ---------------------------------------------------------------------------
FUENTE = "Segoe UI"


def _rgb(color):
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def _png_rgba(ancho, alto, filas):
    """PNG con transparencia a partir de sus filas (bytes RGBA), en base64 para tk.PhotoImage."""
    def trozo(tipo, datos):
        return struct.pack(">I", len(datos)) + tipo + datos + struct.pack(">I", zlib.crc32(tipo + datos) & 0xffffffff)
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + trozo(b"IHDR", struct.pack(">IIBBBBB", ancho, alto, 8, 6, 0, 0, 0))
                            + trozo(b"IDAT", zlib.compress(b"".join(b"\x00" + f for f in filas)))
                            + trozo(b"IEND", b""))


def _cubre(d):
    return max(0.0, min(1.0, 0.5 - d))


def _d_redondo(px, py, x0, y0, x1, y1, r):
    """Distancia con signo al rectángulo redondeado (negativa dentro): da los bordes suavizados."""
    cx, cy, hx, hy = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    qx, qy = abs(px - cx) - (hx - r), abs(py - cy) - (hy - r)
    return min(max(qx, qy), 0) + math.hypot(max(qx, 0), max(qy, 0)) - r


def _d_segmento(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy)))
    return math.hypot(px - ax - t * vx, py - ay - t * vy)


def _mezcla(a, b, t):
    return tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def caja_png(ancho, alto, r, relleno, borde=None, franja=None, subrayado=None):
    """Rectángulo redondeado, con borde de 1 px, franja de color a la izquierda o subrayado abajo (opcionales). Solo
    las esquinas y los bordes van pixel a pixel: las filas y columnas del medio se repiten."""
    rf, rb = _rgb(relleno), _rgb(borde or relleno)
    fr, sub = (_rgb(franja) if franja else None), (_rgb(subrayado) if subrayado else None)

    def pixel(x, y):
        fuera = _cubre(_d_redondo(x, y, 0, 0, ancho, alto, r))
        color = _mezcla(rb, rf, _cubre(_d_redondo(x, y, 1, 1, ancho - 1, alto - 1, max(r - 1, 0))))
        if fr and x < 4:
            color = fr
        if sub and y > alto - 3:
            color = sub
        return bytes((*color, round(255 * fuera)))

    m = max(r + 2, 5)

    def fila(y):
        cy = y + 0.5
        if ancho <= 2 * m:
            return b"".join(pixel(x + 0.5, cy) for x in range(ancho))
        return (b"".join(pixel(x + 0.5, cy) for x in range(m)) + pixel(ancho / 2, cy) * (ancho - 2 * m)
                + b"".join(pixel(x + 0.5, cy) for x in range(ancho - m, ancho)))
    if alto <= 2 * m:
        filas = [fila(y) for y in range(alto)]
    else:
        filas = ([fila(y) for y in range(m)] + [fila(alto / 2 - 0.5)] * (alto - 2 * m)
                 + [fila(y) for y in range(alto - m, alto)])
    return _png_rgba(ancho, alto, filas)


def casilla_png(marcada, fondo, borde, acento, marca, t=18):
    rf, rb, ra, rm = _rgb(fondo), _rgb(borde), _rgb(acento), _rgb(marca)

    def pixel(x, y):
        if x >= t:
            return bytes(4)
        if marcada:
            d = min(_d_segmento(x, y, 4.5, 10, 7.8, 13.3), _d_segmento(x, y, 7.8, 13.3, 13.8, 6))
            color = _mezcla(ra, rm, _cubre(d - 1.0))
        else:
            color = _mezcla(rb, rf, _cubre(_d_redondo(x, y, 1.5, 2.5, t - 1.5, t - 0.5, 3.5)))
        return bytes((*color, round(255 * _cubre(_d_redondo(x, y, 0, 1, t, t + 1, 5)))))
    return _png_rgba(t + 8, t + 2, [b"".join(pixel(x + 0.5, y + 0.5) for x in range(t + 8)) for y in range(t + 2)])


def punto_png(color, t=10):
    rgb = _rgb(color)
    return _png_rgba(t + 6, t, [b"".join(bytes((*rgb, round(255 * _cubre(math.hypot(x + 0.5 - t / 2, y + 0.5 - t / 2)
                                                                           - t / 2 + 1.5)))) for x in range(t + 6))
                                for y in range(t)])


def flecha_png(color):
    rgb = _rgb(color)
    return _png_rgba(18, 10, [b"".join(bytes((*rgb, round(255 * _cubre(min(_d_segmento(x + .5, y + .5, 4, 3, 8, 7),
                                                                           _d_segmento(x + .5, y + .5, 8, 7, 12, 3))
                                                                       - 0.8)))) for x in range(18))
                              for y in range(10)])


class Aspecto:
    """Los estilos ttk de la ventana. Las imágenes se crean una vez y al cambiar de tema se repintan en el sitio (un
    elemento de ttk no se puede volver a crear)."""

    # botón: (color de detrás, normal, al pasar, pulsado, desactivado, texto, texto desactivado)
    BOTONES = {
        "TButton": ("bg", "button_bg", "boton_hover", "boton_pulsado", "entry_bg", "fg", "muted"),
        "Zona.TButton": ("entry_bg", "button_bg", "boton_hover", "boton_pulsado", "button_bg", "fg", "muted"),
        "Acento.TButton": ("bg", "acento", "acento_hover", "acento_pulsado", "acento_apagado", "acento_fg",
                           "acento_apagado_fg"),
        "Fantasma.TButton": ("bg", "bg", "entry_bg", "button_bg", "bg", "fg", "muted"),
    }
    # el punto de cada fila de la lista, según su etiqueta (App._tag)
    PUNTOS = {"ok": "ok", "aviso": "aviso", "error": "error", "curso": "curva", "apagado": "linea", "": "muted"}
    ZONAS = (("Doblaje", "doblaje"), ("Original", "raw"))

    def __init__(self, root):
        self.root = root
        self.imgs = {}

    def punto(self, tag):
        return self.imgs.get(f"punto_{tag}") or self.imgs["punto_"]

    def _imagenes(self, p):
        im = {"tarjeta": caja_png(420, 260, 10, p['bg'], p['linea'])}
        for rol, color in self.ZONAS:
            im[f"zona{rol}"] = caja_png(260, 140, 8, p['entry_bg'], p['linea'], franja=p[color])
            im[f"zona{rol}Activa"] = caja_png(260, 140, 8, p['entry_bg'], p[color], franja=p[color])
        for estilo, colores in self.BOTONES.items():
            for estado, clave in zip(("normal", "hover", "pulsado", "apagado"), colores[1:5]):
                im[f"{estilo}:{estado}"] = caja_png(150, 40, 7, p[clave])
        im["campo"] = caja_png(220, 36, 7, p['entry_bg'], p['linea'])
        im["campo_foco"] = caja_png(220, 36, 7, p['entry_bg'], p['acento'])
        im["campo_apagado"] = caja_png(220, 36, 7, p['bg'], p['linea'])
        im["flecha"] = flecha_png(p['muted'])
        for marcada in (False, True):
            for encima in (False, True):
                im[f"casilla_{marcada}_{encima}"] = casilla_png(
                    marcada, p['entry_bg'], p['casilla_hover' if encima else 'casilla_borde'],
                    p['acento_hover' if encima else 'acento'], p['acento_fg'])
        im["pulgar"] = caja_png(8, 160, 4, p['pulgar'])
        im["surco"] = caja_png(300, 8, 4, p['button_bg'])
        im["pbar"] = caja_png(300, 8, 4, p['acento'])
        im["pestana"] = caja_png(90, 34, 0, p['bg'])
        im["pestana_sel"] = caja_png(90, 34, 0, p['bg'], subrayado=p['acento'])
        for tag, clave in self.PUNTOS.items():
            im[f"punto_{tag}"] = punto_png(p[clave])
        return im

    def aplicar(self, s, p):
        for nombre, datos in self._imagenes(p).items():
            if nombre in self.imgs:
                self.imgs[nombre].configure(data=datos)
            else:
                self.imgs[nombre] = tk.PhotoImage(master=self.root, data=datos)
        if "SM.tarjeta" not in s.element_names():
            self._crear(s)
        self._configurar(s, p)

    def _crear(self, s):
        i, e = self.imgs, s.element_create
        caja = dict(border=12, sticky="nsew", width=28, height=28)
        e("SM.tarjeta", "image", i["tarjeta"], **caja)
        s.layout("Tarjeta.TFrame", [("Frame.background", {"sticky": "nsew", "children": [
            ("SM.tarjeta", {"sticky": "nsew"})]})])
        for rol, _ in self.ZONAS:
            for activa in ("", "Activa"):
                e(f"SM.zona{rol}{activa}", "image", i[f"zona{rol}{activa}"], **caja)
                s.layout(f"Zona{rol}{activa}.TFrame", [("Frame.background", {"sticky": "nsew", "children": [
                    (f"SM.zona{rol}{activa}", {"sticky": "nsew"})]})])
        for estilo in self.BOTONES:
            el = "SM.boton_" + estilo.replace(".", "_")
            e(el, "image", i[f"{estilo}:normal"], ("disabled", i[f"{estilo}:apagado"]),
              ("pressed", i[f"{estilo}:pulsado"]), ("active", i[f"{estilo}:hover"]),
              border=8, padding=(8, 5), sticky="nsew", width=20, height=20)
            s.layout(estilo, [("Button.background", {"sticky": "nsew", "children": [(el, {"sticky": "nsew", "children": [
                ("Button.focus", {"sticky": "nsew", "children": [("Button.padding", {"sticky": "nsew", "children": [
                    ("Button.label", {"sticky": "nsew"})]})]})]})]})])
        e("SM.campo", "image", i["campo"], ("disabled", i["campo_apagado"]), ("focus", i["campo_foco"]),
          border=8, padding=(8, 5), sticky="nsew", width=20, height=20)
        s.layout("TEntry", [("Entry.background", {"sticky": "nsew", "children": [("SM.campo", {"sticky": "nsew",
                 "children": [("Entry.padding", {"sticky": "nsew", "children": [
                     ("Entry.textarea", {"sticky": "nsew"})]})]})]})])
        e("SM.downarrow", "image", i["flecha"], sticky="")
        s.layout("TCombobox", [("Combobox.background", {"sticky": "nsew", "children": [("SM.campo", {"sticky": "nsew",
                 "children": [("SM.downarrow", {"side": "right", "sticky": ""}), ("Combobox.padding", {
                     "sticky": "nsew", "children": [("Combobox.textarea", {"sticky": "nsew"})]})]})]})])
        e("SM.casilla", "image", i["casilla_False_False"], ("selected active", i["casilla_True_True"]),
          ("selected", i["casilla_True_False"]), ("active", i["casilla_False_True"]), sticky="")
        s.layout("TCheckbutton", [("Checkbutton.background", {"sticky": "nsew", "children": [("Checkbutton.padding", {
            "sticky": "nsew", "children": [("SM.casilla", {"side": "left", "sticky": ""}), ("Checkbutton.focus", {
                "side": "left", "sticky": "nsew", "children": [("Checkbutton.label", {"sticky": "nsew"})]})]})]})])
        s.layout("Treeview", [("Treeview.treearea", {"sticky": "nsew"})])
        # los nombres terminan como los de ttk («thumb», «pbar»): así los encuentran la barra y el progreso
        e("SM.thumb", "image", i["pulgar"], border=4, sticky="nsew", width=8, height=24)
        s.layout("Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
            ("SM.thumb", {"expand": "1", "sticky": "nsew"})]})])
        e("SM.surco", "image", i["surco"], border=4, padding=0, sticky="nsew", width=12, height=8)
        e("SM.pbar", "image", i["pbar"], border=4, sticky="nsew", width=12, height=8)
        s.layout("Horizontal.TProgressbar", [("SM.surco", {"sticky": "nsew", "children": [
            ("SM.pbar", {"side": "left", "sticky": "ns"})]})])
        e("SM.pestana", "image", i["pestana"], ("selected", i["pestana_sel"]), border=4, sticky="nsew", width=20,
          height=20)
        s.layout("TNotebook.Tab", [("SM.pestana", {"sticky": "nsew", "children": [("Notebook.padding", {
            "sticky": "nsew", "children": [("Notebook.label", {"sticky": ""})]})]})])
        s.layout("TNotebook", [("Notebook.client", {"sticky": "nsew"})])

    def _configurar(self, s, p):
        f = FUENTE
        s.configure(".", background=p['bg'], foreground=p['fg'], font=(f, 10), borderwidth=0, focuscolor=p['muted'],
                    troughcolor=p['bg'], selectbackground=p['select_bg'], selectforeground=p['select_fg'],
                    insertcolor=p['fg'])
        s.map(".", background=[("disabled", p['bg']), ("active", p['bg'])], foreground=[("disabled", p['muted'])])
        s.configure("TFrame", background=p['bg'])
        s.configure("Fondo.TFrame", background=p['fondo'])
        s.configure("Tarjeta.TFrame", background=p['fondo'])
        for rol, _ in self.ZONAS:
            for activa in ("", "Activa"):
                s.configure(f"Zona{rol}{activa}.TFrame", background=p['bg'])
        s.configure("Zona.TFrame", background=p['entry_bg'])
        s.configure("TLabel", background=p['bg'], foreground=p['fg'])
        for nombre, clave in (("Muted", "muted"), ("Aviso", "aviso"), ("Ok", "ok"), ("Enlace", "acento")):
            s.configure(f"{nombre}.TLabel", background=p['bg'], foreground=p[clave])
        s.configure("Bold.TLabel", font=(f + " Semibold", 10))
        s.configure("Titulo.TLabel", font=(f + " Semibold", 11))
        s.configure("Zona.Titulo.TLabel", background=p['entry_bg'])
        s.configure("Grupo.TLabel", foreground=p['muted'], font=(f + " Semibold", 9))
        s.configure("Detalle.TLabel", font=(f + " Semibold", 13))
        s.configure("Marca.TLabel", font=(f + " Semibold", 19))
        for estilo, (detras, *_, texto, apagado) in self.BOTONES.items():
            s.configure(estilo, background=p[detras], foreground=p[texto], padding=(8, 1), anchor="center",
                        focusthickness=1, focuscolor=p['muted'])
            s.map(estilo, foreground=[("disabled", p[apagado])],
                  background=[("disabled", p[detras]), ("pressed", p[detras]), ("active", p[detras])])
        s.configure("Acento.TButton", font=(f + " Semibold", 11), padding=(20, 5))
        s.configure("Peq.Acento.TButton", font=(f, 10), padding=(8, 1))
        s.configure("Grande.TButton", padding=(16, 5))
        s.configure("TEntry", background=p['bg'], foreground=p['entry_fg'], fieldbackground=p['entry_bg'],
                    padding=(3, 0), insertcolor=p['fg'])
        s.map("TEntry", foreground=[("disabled", p['muted'])], background=[("disabled", p['bg'])])
        s.configure("TCombobox", background=p['bg'], foreground=p['entry_fg'], padding=(3, 0), arrowsize=0)
        s.map("TCombobox", fieldbackground=[("readonly", p['entry_bg'])], background=[("readonly", p['bg'])],
              foreground=[("disabled", p['muted']), ("readonly", p['entry_fg'])],
              selectbackground=[("readonly", p['entry_bg'])], selectforeground=[("readonly", p['entry_fg'])])
        s.configure("TCheckbutton", background=p['bg'], foreground=p['fg'], padding=(0, 4), focuscolor=p['bg'])
        s.map("TCheckbutton", background=[("active", p['bg']), ("disabled", p['bg'])],
              foreground=[("disabled", p['muted'])])
        s.configure("TRadiobutton", background=p['bg'], foreground=p['fg'], indicatorbackground=p['entry_bg'],
                    indicatorforeground=p['acento'])
        s.map("TRadiobutton", background=[("active", p['bg'])])
        s.configure("Treeview", background=p['bg'], fieldbackground=p['bg'], foreground=p['fg'], rowheight=30)
        s.map("Treeview", background=[("selected", p['fila_sel'])], foreground=[("selected", p['fila_sel_fg'])])
        s.configure("Treeview.Heading", background=p['bg'], foreground=p['muted'], font=(f + " Semibold", 9),
                    relief="flat", padding=(6, 6), lightcolor=p['bg'], darkcolor=p['bg'], bordercolor=p['linea'])
        s.map("Treeview.Heading", background=[("active", p['bg'])])
        s.configure("Vertical.TScrollbar", troughcolor=p['bg'], background=p['bg'], bordercolor=p['bg'],
                    lightcolor=p['bg'], darkcolor=p['bg'], width=8)
        s.configure("Fondo.Vertical.TScrollbar", troughcolor=p['fondo'], background=p['fondo'])
        s.configure("Horizontal.TScrollbar", troughcolor=p['bg'], background=p['button_bg'], bordercolor=p['bg'],
                    lightcolor=p['button_bg'], darkcolor=p['button_bg'], arrowcolor=p['muted'], gripcount=0)
        s.configure("Horizontal.TProgressbar", background=p['bg'])
        s.configure("TNotebook", background=p['bg'], tabmargins=0, bordercolor=p['bg'], lightcolor=p['bg'],
                    darkcolor=p['bg'])
        s.configure("TNotebook.Tab", background=p['bg'], foreground=p['muted'], padding=(6, 6, 6, 8),
                    font=(f + " Semibold", 10))
        s.map("TNotebook.Tab", foreground=[("selected", p['fg'])], background=[("selected", p['bg']),
                                                                              ("active", p['bg'])])
        s.configure("TLabelframe", background=p['bg'], bordercolor=p['linea'], lightcolor=p['bg'], darkcolor=p['bg'])
        s.configure("TLabelframe.Label", background=p['bg'], foreground=p['fg'])
        s.configure("TMenubutton", background=p['button_bg'], foreground=p['fg'])
        s.map("TMenubutton", background=[('active', p['select_bg'])], foreground=[('active', p['select_fg'])])

    def listas(self, combos, p):
        """La lista que despliega cada desplegable (un Listbox de tk, fuera de los estilos ttk)."""
        for opcion, valor in (("background", p['entry_bg']), ("foreground", p['entry_fg']),
                              ("selectBackground", p['select_bg']), ("selectForeground", p['select_fg'])):
            self.root.option_add(f"*TCombobox*Listbox.{opcion}", valor)
        for cb in combos:
            try:
                lista = f"{cb.tk.call('ttk::combobox::PopdownWindow', cb)}.f.l"
                cb.tk.call(lista, "configure", "-background", p['entry_bg'], "-foreground", p['entry_fg'],
                           "-selectbackground", p['select_bg'], "-selectforeground", p['select_fg'])
            except tk.TclError:
                pass

def themed_messagebox(parent, title, message, palette, buttons="ok"):
    """
    Cuadro de diálogo modal dibujado a mano con los colores del tema actual
    (claro/oscuro). tkinter.messagebox SIEMPRE usa el aspecto nativo del
    sistema operativo y no respeta los estilos ttk de la app.

    buttons: "ok" (un solo botón; siempre devuelve True), "okcancel"
    (Aceptar/Cancelar) o "yesno" (Sí/No); en los dos últimos devuelve True si
    se acepta/Sí, False si se cancela/No o se cierra la ventana.
    """
    dialog = tk.Toplevel(parent)
    dialog.title(title)
    dialog.configure(background=palette['bg'])
    dialog.transient(parent)
    dialog.resizable(False, False)

    resultado = {"value": False}

    frame = tk.Frame(dialog, background=palette['bg'], padx=25, pady=20)
    frame.pack(fill="both", expand=True)

    tk.Label(frame, text=message, background=palette['bg'], foreground=palette['fg'],
             wraplength=420, justify="left").pack(pady=(0, 20))

    btn_frame = tk.Frame(frame, background=palette['bg'])
    btn_frame.pack()

    def aceptar():
        resultado["value"] = True
        dialog.destroy()

    def cancelar():
        resultado["value"] = False
        dialog.destroy()

    if buttons == "okcancel":
        ttk.Button(btn_frame, text="Aceptar", command=aceptar, width=10).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Cancelar", command=cancelar, width=10).pack(side="left", padx=5)
        dialog.protocol("WM_DELETE_WINDOW", cancelar)
    elif buttons == "yesno":
        ttk.Button(btn_frame, text="Sí", command=aceptar, width=10).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="No", command=cancelar, width=10).pack(side="left", padx=5)
        dialog.protocol("WM_DELETE_WINDOW", cancelar)
    else:
        ttk.Button(btn_frame, text="Aceptar", command=aceptar, width=10).pack()
        dialog.protocol("WM_DELETE_WINDOW", aceptar)

    dialog.update_idletasks()
    try:
        x = parent.winfo_rootx() + (parent.winfo_width() // 2) - (dialog.winfo_width() // 2)
        y = parent.winfo_rooty() + (parent.winfo_height() // 2) - (dialog.winfo_height() // 2)
        dialog.geometry(f"+{max(x, 0)}+{max(y, 0)}")
    except Exception:
        pass

    dialog.grab_set()
    dialog.wait_window()
    return resultado["value"]


def themed_askstring(parent, title, message, initial, palette, auto_label=None):
    """Pide un texto con los colores del tema. Devuelve el texto, "" si se pulsa auto_label
    (volver a lo automático) o None si se cancela."""
    dialog = tk.Toplevel(parent)
    dialog.title(title)
    dialog.configure(background=palette['bg'])
    dialog.transient(parent)
    dialog.resizable(False, False)
    resultado = {"value": None}
    frame = tk.Frame(dialog, background=palette['bg'], padx=25, pady=20)
    frame.pack(fill="both", expand=True)
    tk.Label(frame, text=message, background=palette['bg'], foreground=palette['fg'],
             wraplength=640, justify="left").pack(anchor="w", pady=(0, 10))
    texto = tk.StringVar(value=initial)
    entrada = ttk.Entry(frame, textvariable=texto, width=95)
    entrada.pack(fill="x", pady=(0, 20))
    btn_frame = tk.Frame(frame, background=palette['bg'])
    btn_frame.pack()

    def cerrar(valor):
        resultado["value"] = valor
        dialog.destroy()

    ttk.Button(btn_frame, text="Aceptar", width=10, command=lambda: cerrar(texto.get().strip())).pack(side="left", padx=5)
    if auto_label:
        ttk.Button(btn_frame, text=auto_label, command=lambda: cerrar("")).pack(side="left", padx=5)
    ttk.Button(btn_frame, text="Cancelar", width=10, command=lambda: cerrar(None)).pack(side="left", padx=5)
    dialog.protocol("WM_DELETE_WINDOW", lambda: cerrar(None))
    dialog.bind("<Return>", lambda e: cerrar(texto.get().strip()))
    dialog.bind("<Escape>", lambda e: cerrar(None))
    dialog.update_idletasks()
    try:
        x = parent.winfo_rootx() + (parent.winfo_width() // 2) - (dialog.winfo_width() // 2)
        y = parent.winfo_rooty() + (parent.winfo_height() // 2) - (dialog.winfo_height() // 2)
        dialog.geometry(f"+{max(x, 0)}+{max(y, 0)}")
    except Exception:
        pass
    entrada.focus_set()
    entrada.icursor("end")
    dialog.grab_set()
    dialog.wait_window()
    return resultado["value"]


AJUSTES = os.path.join(AQUI, "Sincronizar_Doblaje_ajustes.json")


# --- Función para manejar el cierre de la ventana ---
def on_closing(root, app):
    """Se llama al intentar cerrar la ventana principal."""
    ocupado = app.worker_thread is not None and app.worker_thread.is_alive()
    mensaje = ("Hay un episodio sincronizándose; se detendrá y se borrará lo que lleve a medias.\n"
               "¿Seguro que quieres salir?") if ocupado else "¿Seguro que quieres salir?"
    if themed_messagebox(root, "Salir", mensaje, app._get_palette(), buttons="okcancel"):
        app.stop_event.set()
        terminar_proceso_activo()
        borrar(app.en_curso_salidas)
        root.destroy()


class App:

    def _get_palette(self):
        return DARK_PALETTE if self.dark_mode_var.get() else LIGHT_PALETTE

    def _show_info(self, title, message):
        themed_messagebox(self.master, title, message, self._get_palette(), buttons="ok")

    def _show_warning(self, title, message):
        themed_messagebox(self.master, title, message, self._get_palette(), buttons="ok")

    def _show_error(self, title, message):
        themed_messagebox(self.master, title, message, self._get_palette(), buttons="ok")

    def _ask_yesno(self, title, message):
        return themed_messagebox(self.master, title, message, self._get_palette(), buttons="yesno")

    def _ask_okcancel(self, title, message):
        return themed_messagebox(self.master, title, message, self._get_palette(), buttons="okcancel")

    def __init__(self, master, dnd=False):
        self.master = master
        # la versión del código cargado al abrir: una ventana abierta antes de actualizar sigue con el código de antes
        # (23-10-2026: una ventana del Servidor seguía con el fallo de la tanda ya arreglado y no había forma de verlo).
        # En la copia de desarrollo el número no cambia hasta publicar: ahí va también la fecha del código (la misma
        # que apunta el motor en la primera línea de cada informe: sd.VERSION_PROGRAMA).
        version = VERSION
        if str(getattr(sd, "VERSION_PROGRAMA", "")).startswith(VERSION):
            version = sd.VERSION_PROGRAMA
        master.title(f"Sync Master — sincroniza doblajes con la RAW · versión {version}")
        master.geometry("1060x900")
        master.minsize(980, 600)

        self.dnd = dnd
        self.dark_mode_var = tk.BooleanVar(value=True)       # tema oscuro de serie (pedido del usuario, 13-10-2026)
        self.dependency_status = {}
        self.dependency_row_vars = {}
        self.dependency_icon_labels = {}

        self.trabajos = []
        self.archivos_media = set()     # doblajes y originales cargados (para elegirlos en «Editar pareja»)
        self._por_iid = {}
        self.output_folder = tk.StringVar()
        self.sobrescribir = tk.BooleanVar(value=False)
        self.rellenar = tk.BooleanVar(value=True)
        self.otras_pistas = tk.BooleanVar(value=True)
        self.estirar_variable = tk.BooleanVar(value=False)    # velocidad variable (VHS): estirar en vez de cortar
        self.forzados = tk.BooleanVar(value=False)
        self.forzados_vo = tk.BooleanVar(value=False)  # forzados de lo que va en VO (Whisper y traductor)
        self.cortes_whisper = tk.BooleanVar(value=False)   # recortes y uniones comprobados con Whisper
        self.limpiar = tk.BooleanVar(value=False)     # VHS: quitar el ruido de la cinta del castellano (limpiar_vhs)
        self.mantener_original = tk.BooleanVar(value=False)  # --mantener-original: el vídeo original no se toca
        self.imagen_parcial = tk.BooleanVar(value=False)    # --imagen-parcial: con guía, la imagen solo donde haga falta
        self.solo_video = tk.BooleanVar(value=False)  # --solo-video: tras muxear y verificar, solo queda el MKV
        self.decodificar = tk.StringVar(value="cpu")      # clave de sd.DECODIFICADORES
        self.formato = tk.StringVar(value="flac")         # clave de FORMATOS_AUDIO
        self.canales = tk.StringVar(value="igual")        # clave de CANALES_AUDIO
        self.kbps = tk.StringVar(value="")                # kb/s del audio ("" = automáticos)
        self.respuesta_tanda = None     # «hacer lo mismo con el resto de esta tanda» al preguntar sin cortes
        self.muxear = tk.BooleanVar(value=True)
        self.mux_idioma = tk.StringVar(value="es-ES")
        self.mux_titulo = tk.StringVar(value="Castellano")
        self.plantilla = tk.StringVar(value="")
        self._cache_nombres = {}        # (función, archivo) -> nombre del episodio o título del archivo
        if actualizador is not None:
            try:                        # si no puede, los deja como estaban
                actualizador.migrar_ajustes(AQUI, AJUSTES)
            except Exception:
                pass
        self._cargar_ajustes()
        self.act = None                 # actualizaciones: versión, botón «Actualizar» y su ventana
        if actualizador is not None:
            try:
                versiones = {"Sincronizar_Doblaje_Gui": VERSION, "sincronizar_doblaje": getattr(sd, "VERSION", None),
                             "limpiar_vhs": getattr(getattr(sd, "limpiar_vhs", None), "VERSION", None),
                             "forzados_vo": getattr(getattr(sd, "forzados_vo", None), "VERSION", None),
                             "actualizador": actualizador.VERSION, "actualizador_ventana": actualizador_ventana.VERSION}
                self.act = actualizador_ventana.Integracion(self, actualizador, AQUI, versiones, ARRANQUE_ACT,
                                                            Trabajo, leer_informe, EN_CURSO, self._get_palette)
            except Exception:
                self.act = None

        self.progress_queue = queue.Queue()
        self.stop_event = threading.Event()
        self.worker_thread = None
        self.actual = None              # (trabajo, n, total) del episodio en curso
        self.en_curso_salidas = []      # salidas del episodio en curso, para borrarlas si se cancela
        self._terminados = 0
        self.otro_montaje_tanda = []        # los de la tanda con un doblaje de otro montaje (_avisar_otro_montaje)

        self._setup_gui()
        self.apply_theme()
        self._comprobar_dependencias_aparte()
        self.master.after(150, self._poll_queue)
        if not ffmpeg_disponible():
            self.master.after(600, self._offer_downloads)
        if self.act is not None:
            try:
                self.act.empezar()
            except Exception:
                pass
        # numpy demasiado viejo (sd.numpy_viejo) o scipy con el filtro de mediana roto (sd.scipy_mediana_rota; la
        # 1.15.1): por qué falla y cómo actualizarlo, al acabar la comprobación del arranque (_fin_dependencias_al_abrir)

    def _modulos_por_instalar(self):
        """Los módulos que «Descargar lo que falta» arregla instalándolos en el .venv del programa: los que faltan
        (también tkinterdnd2, opcional) y, si esta ventana no va con ese .venv, los viejos o rotos (el .venv se pone al
        día y la ventana se vuelve a abrir con él)."""
        out = []
        for dep in MODULOS:
            estado = self.dependency_status.get(dep['key'])
            if estado is None or estado.get('found'):
                continue
            if (estado.get('viejo') or estado.get('roto')) and con_el_venv():
                continue        # cargados en esta ventana: se actualizan con ella cerrada (lo explica su aviso)
            out.append(dep['key'])
        return out

    def _hay_que_descargar(self):
        return bool(self._modulos_por_instalar()) or not ffmpeg_disponible()

    def _offer_downloads(self):
        """Descarga lo que falte: los módulos de Python (en el .venv del programa) y ffmpeg. (1.4.35) Hasta la 1.4.34,
        solo ffmpeg: numpy y scipy se daban por instalados porque sin ellos la ventana no se abría, pero desde la 1.4.33
        scipy se carga al usarlo y sí se abría sin él: decía «Pulsa Descargar lo que falta» y el botón no hacía nada."""
        modulos = self._modulos_por_instalar()
        tareas = ([("Instalando " + ", ".join(modulos) + "...", instalar_modulos)] if modulos else []) + \
                 ([] if ffmpeg_disponible() else [("Descargando ffmpeg...", instalar_ffmpeg)])
        if not tareas:
            self._show_info("Nada que descargar", "Ya está todo lo necesario.")
            return
        ventana = tk.Toplevel(self.master)
        ventana.transient(self.master)

        def fin(ok):
            ventana.grab_release()
            if ok and modulos and not con_el_venv() and os.path.exists(VENV_PYW):
                # esta ventana va con otro Python: se vuelve a abrir con el .venv, que ya tiene lo necesario
                subprocess.Popen([VENV_PYW, os.path.abspath(__file__)],
                                 env=dict(os.environ, SINCRO_GUI_RELANZADA="1"))
                self.master.after(300, self.master.destroy)
                return
            importlib.invalidate_caches()       # lo recién instalado en el .venv de esta ventana se ve sin reabrirla
            self.check_dependencies()
            if ok:
                self.status_text.set("Descargado lo que faltaba. Ya se puede sincronizar." + (
                    " Para arrastrar archivos a la ventana, ciérrala y vuelve a abrirla."
                    if "tkinterdnd2" in modulos else ""))

        Instalador(ventana, mensaje_componentes(modulos, not ffmpeg_disponible()), tareas, self._get_palette(), fin)
        ventana.update_idletasks()
        try:
            x = self.master.winfo_rootx() + (self.master.winfo_width() - ventana.winfo_width()) // 2
            y = self.master.winfo_rooty() + 120
            ventana.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        except tk.TclError:
            pass
        ventana.grab_set()

    # ------------------------------------------------------------------
    def _tarjeta(self, padre, fila, pady=(0, 12), padding=18):
        """Un recuadro redondeado de la página, a todo lo ancho."""
        t = ttk.Frame(padre, style="Tarjeta.TFrame", padding=padding)
        t.grid(row=fila, column=0, padx=16, pady=pady, sticky="ew")
        t.grid_columnconfigure(0, weight=1)
        return t

    def _dibujar_onda(self, p):
        """El sello de la cabecera: la onda del doblaje y la de la RAW, alineadas."""
        cv = self.onda
        cv.delete("all")
        cv.configure(background=p['bg'])

        def curva(y0, amp):
            puntos = []
            for x in range(0, 75, 2):
                env = math.sin(math.pi * x / 74) ** 1.2
                puntos += [x, y0 + amp * env * (0.65 * math.sin(x * 0.42) + 0.35 * math.sin(x * 1.13))]
            return puntos
        for x in (14, 30, 46, 60):
            cv.create_line(x, 9, x, 31, fill=p['linea'])
        cv.create_line(*curva(11, 9), fill=p['doblaje'], width=2, smooth=True)
        cv.create_line(*curva(29, 8), fill=p['raw'], width=2, smooth=True)

    def _setup_gui(self):
        # los estilos antes que los widgets: los recuadros usan los suyos
        self.aspecto = Aspecto(self.master)
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass
        self.aspecto.aplicar(style, self._get_palette())
        self._combos = []

        self.canvas = canvas = tk.Canvas(self.master, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.master, orient="vertical", command=canvas.yview,
                                  style="Fondo.Vertical.TScrollbar")
        self.scrollable_frame = ttk.Frame(canvas, style="Fondo.TFrame", padding=(0, 14, 0, 14))
        self.scrollable_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        ventana = canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        # el contenido ocupa todo el ancho de la ventana
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(ventana, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y", padx=(0, 2))
        self.master.bind_all("<MouseWheel>", self._on_mousewheel)

        master = self.scrollable_frame
        master.grid_columnconfigure(0, weight=1)

        # --- Cabecera: el nombre, la versión (y «Actualizar»), el tema y las dependencias ---
        cab = self._tarjeta(master, 0, padding=(18, 14))
        cab.grid_columnconfigure(1, weight=1)
        marca = ttk.Frame(cab)
        marca.grid(row=0, column=0, sticky="w")
        self.onda = tk.Canvas(marca, width=74, height=40, highlightthickness=0)
        self.onda.pack(side="left", padx=(0, 14))
        nombre = ttk.Frame(marca)
        nombre.pack(side="left")
        ttk.Label(nombre, text="Sync Master", style="Marca.TLabel").pack(anchor="w")
        ttk.Label(nombre, text="Sincroniza doblajes con la RAW", style="Muted.TLabel").pack(anchor="w")
        derecha = ttk.Frame(cab)
        derecha.grid(row=0, column=1, sticky="e")
        if self.act is not None:        # la versión y, si hay una nueva, «Actualizar»
            try:
                self.act.crear_barra(derecha).pack(side="left", padx=(0, 18))
                self.act.etiqueta.configure(style="Muted.TLabel")
                self.act.boton.configure(style="Peq.Acento.TButton")
            except Exception:
                pass
        ttk.Label(derecha, text="Tema", style="Muted.TLabel").pack(side="left", padx=(0, 8))
        self.theme_mode_var = tk.StringVar(value="Oscuro" if self.dark_mode_var.get() else "Claro")
        self.theme_menu = ttk.Combobox(derecha, textvariable=self.theme_mode_var, values=("Claro", "Oscuro"),
                                       state="readonly", width=7)
        self.theme_menu.pack(side="left")
        self.theme_menu.bind("<<ComboboxSelected>>", self._on_theme_mode_change)
        self._combos.append(self.theme_menu)

        # Dependencias externas: plegadas en una línea con el resumen; «Mostrar» despliega el detalle (pedido del
        # usuario, 21-10-2026: ocupaban mucho). Si falta algo obligatorio, se despliegan solas
        deps_frame = ttk.Frame(cab)
        deps_frame.grid(row=1, column=0, columnspan=2, pady=(10, 0), sticky="ew")
        deps_frame.grid_columnconfigure(0, weight=1)
        cabecera = ttk.Frame(deps_frame)
        cabecera.grid(row=0, column=0, sticky="ew")
        self.deps_resumen = tk.StringVar(value="⏳ Comprobando...")
        self.deps_resumen_label = ttk.Label(cabecera, textvariable=self.deps_resumen, cursor="hand2")
        self.deps_resumen_label.pack(side="left")
        self.deps_resumen_label.bind("<Button-1>", lambda e: self._plegar_dependencias())
        self.deps_boton = ttk.Button(cabecera, text="Mostrar ▾", style="Fantasma.TButton",
                                     command=self._plegar_dependencias)
        self.deps_boton.pack(side="right")
        self.deps_abiertas = False
        deps_frame = self.deps_detalle = ttk.Frame(deps_frame, padding=(0, 8, 0, 0))   # (el detalle, que se pliega)
        deps_frame.grid_columnconfigure(1, weight=1)
        for i, dep in enumerate(DEPENDENCIES + MODULOS):
            icon_var = tk.StringVar(value="⏳")
            text_var = tk.StringVar(value=f"{dep['label']}: comprobando...")
            self.dependency_row_vars[dep['key']] = {'icon': icon_var, 'text': text_var}
            icon_label = tk.Label(deps_frame, textvariable=icon_var, width=2, anchor="w")
            icon_label.grid(row=i, column=0, padx=(0, 4), pady=1, sticky="w")
            self.dependency_icon_labels[dep['key']] = icon_label
            ttk.Label(deps_frame, textvariable=text_var, wraplength=900, justify="left").grid(
                row=i, column=1, padx=(0, 5), pady=1, sticky="w"
            )
        n = len(DEPENDENCIES + MODULOS)
        ttk.Label(deps_frame, text=f"Análisis con: {python_analisis()}", style="Muted.TLabel").grid(
            row=n, column=0, columnspan=2, pady=(2, 0), sticky="w")
        botones_deps = ttk.Frame(deps_frame)
        botones_deps.grid(row=n + 1, column=0, columnspan=2, pady=(8, 0), sticky="w")
        ttk.Button(botones_deps, text="Verificar de nuevo", command=self.check_dependencies).pack(side="left")
        self.descargar_button = ttk.Button(botones_deps, text="Descargar lo que falta",
                                           command=self._offer_downloads)
        self.descargar_button.pack(side="left", padx=(8, 0))

        # --- Episodios: un recuadro para los doblajes, otro para las RAW, y la lista ---
        files_frame = self._tarjeta(master, 1)
        titulo = ttk.Frame(files_frame)
        titulo.grid(row=0, column=0, pady=(0, 12), sticky="ew")
        ttk.Label(titulo, text="Episodios", style="Titulo.TLabel").pack(side="left")
        ttk.Label(titulo, style="Muted.TLabel",
                  text="Se emparejan por episodio (6x05 ↔ S06E05 ↔ S06 E05)").pack(side="left", padx=(12, 0))
        como = ttk.Label(titulo, style="Enlace.TLabel", text="ⓘ Cómo funciona", cursor="question_arrow")
        como.pack(side="left", padx=(12, 0))
        Globo(como, "Añade el doblaje (el vídeo o el audio en castellano) y la RAW (el vídeo original): el "
                    "programa hace el resto solo.\n\nSi el doblaje trae varias pistas de audio, mejor con su "
                    "idioma puesto (castellano, inglés...): así la versión original sirve de guía para medir, "
                    "que es lo más fiable. Un AVI no puede guardarlo: pásalo a MKV con MKVToolNix (sin "
                    "recodificar) y pónselo ahí.\n\nSubtítulos: si hay un .srt con el mismo nombre que la "
                    "RAW, se usa y se ajusta, sea de la versión que sea.\n\nSolo para ajustar un subtítulo a "
                    "un vídeo ya terminado: añade el vídeo como RAW y el .srt, sin doblaje.\n\nClic derecho en "
                    "una fila para cambiarla o quitarla.", self._get_palette, ancho=520)
        ttk.Button(titulo, text="Vaciar lista", style="Fantasma.TButton", command=self._clear_list).pack(side="right")
        ttk.Button(titulo, text="Quitar seleccionados", style="Fantasma.TButton",
                   command=self._remove_selected).pack(side="right", padx=(0, 4))

        zonas = ttk.Frame(files_frame)
        zonas.grid(row=1, column=0, pady=(0, 14), sticky="ew")
        zonas.grid_columnconfigure(0, weight=1, uniform="zona")
        zonas.grid_columnconfigure(1, weight=1, uniform="zona")
        self.zonas = {}
        for col, (rol, titulo_zona, texto) in enumerate((
                ("doblaje", "Doblajes", "audio o vídeo con el doblaje (y sus subtítulos, dentro o en .srt)"),
                ("original", "RAW", "vídeo (o audio) en versión original, con el que se sincroniza"))):
            zona = ttk.Frame(zonas, style=self._estilo_zona(rol, False), padding=(20, 12, 16, 14))
            zona.grid(row=0, column=col, padx=(0, 7) if col == 0 else (7, 0), sticky="nsew")
            zona.rol = rol
            ttk.Label(zona, text=titulo_zona, style="Zona.Titulo.TLabel").pack(anchor="w")
            aviso = tk.Label(zona, text=("Arrastra aquí: " if self.dnd else "") + texto, anchor="w", justify="left",
                             wraplength=420)
            aviso.pack(anchor="w", fill="x", pady=(2, 10))
            botones_zona = ttk.Frame(zona, style="Zona.TFrame")
            botones_zona.pack(anchor="w")
            ttk.Button(botones_zona, text="Añadir archivos...", style="Zona.TButton",
                       command=lambda r=rol: self._browse_files(r)).pack(side="left", padx=(0, 8))
            ttk.Button(botones_zona, text="Añadir carpeta...", style="Zona.TButton",
                       command=lambda r=rol: self._browse_folder(r)).pack(side="left")
            self.zonas[rol] = aviso
            if self.dnd:
                for widget in (zona, aviso):
                    widget.drop_target_register(DND_FILES)
                    widget.dnd_bind("<<Drop>>", lambda e, r=rol: self._on_drop(e, r))
                    widget.dnd_bind("<<DropEnter>>", lambda e, a=aviso: self._drop_highlight(e, a, True))
                    widget.dnd_bind("<<DropLeave>>", lambda e, a=aviso: self._drop_highlight(e, a, False))

        tree_frame = ttk.Frame(files_frame)
        tree_frame.grid(row=2, column=0, sticky="ew")
        tree_frame.grid_columnconfigure(0, weight=1)
        # el episodio va en la columna del árbol (#0), con un punto del color de su estado
        columnas = ("doblaje", "original", "sub", "estado", "resultado")
        self.tree = ttk.Treeview(tree_frame, columns=columnas, show="tree headings", height=9, selectmode="extended")
        self.tree.heading("#0", text="Ep.", anchor="w")
        self.tree.column("#0", width=80, minwidth=60, stretch=False, anchor="w")
        for col, titulo_col, ancho, estirar in (
                ("doblaje", "Doblaje", 200, True), ("original", "RAW", 230, True), ("sub", "Subtítulo", 120, True),
                ("estado", "Estado", 125, False), ("resultado", "Resultado", 220, False)):
            self.tree.heading(col, text=titulo_col, anchor="w")
            self.tree.column(col, width=ancho, minwidth=40, stretch=estirar, anchor="w")
        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.grid(row=0, column=0, sticky="ew")
        vsb.grid(row=0, column=1, padx=(6, 0), sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._mostrar_detalle())
        self.tree.bind("<Button-3>", self._on_right_click)
        self.tree.bind("<Double-1>", self._doble_clic_pareja)
        self.tree.bind("<Delete>", lambda e: self._remove_selected())

        pista = "Añade los doblajes y las RAW en los recuadros de arriba"
        if self.dnd:
            pista += "\n(o suéltalos aquí: los audios cuentan como doblaje y los vídeos como RAW)"
        self.lista_vacia = tk.Label(tree_frame, text=pista, justify="center")

        self.menu_fila = tk.Menu(self.master, tearoff=0)
        self.menu_fila.add_command(label="Editar pareja...", command=self._editar_pareja)
        self.menu_fila.add_command(label="Intercambiar doblaje y RAW", command=self._intercambiar_pareja)
        self.menu_fila.add_command(label="Añadir pareja...", command=self._nueva_pareja)
        self.menu_fila.add_separator()
        self.menu_fila.add_command(label="Cambiar doblaje...", command=lambda: self._change_file("doblaje"))
        self.menu_fila.add_command(label="Cambiar RAW...", command=lambda: self._change_file("original"))
        self.menu_fila.add_command(label="Cambiar subtítulo...", command=lambda: self._change_file("sub"))
        self.menu_fila.add_command(label="Quitar subtítulo", command=self._remove_sub)
        self.menu_fila.add_separator()
        self.menu_fila.add_command(label="Nombre y título del vídeo muxeado...", command=self._edit_mux_name)
        self.menu_fila.add_command(label="Correcciones a mano...", command=self._edit_correcciones)
        self.menu_fila.add_separator()
        self.menu_fila.add_command(label="Volver a procesar", command=self._reset_selected)
        self.menu_fila.add_command(label="Abrir carpeta del resultado", command=self._open_folder)
        self.menu_fila.add_separator()
        self.menu_fila.add_command(label="Quitar de la lista", command=self._remove_selected)

        if self.dnd:
            for widget in (self.tree, self.lista_vacia):
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", lambda e: self._on_drop(e, None))

        # --- Opciones, en tres grupos: salida, sincronización y muxeado ---
        output_frame = self._tarjeta(master, 2)
        ttk.Label(output_frame, text="Opciones", style="Titulo.TLabel").grid(row=0, column=0, pady=(0, 10), sticky="w")
        grupos = ttk.Frame(output_frame)
        grupos.grid(row=1, column=0, sticky="ew")
        for i in range(3):
            grupos.grid_columnconfigure(i, weight=1, uniform="grupo")

        def grupo(col, nombre_grupo):
            g = ttk.Frame(grupos)
            g.grid(row=0, column=col, padx=(0 if col == 0 else 18, 0), sticky="nsew")
            g.grid_columnconfigure(0, weight=1)
            ttk.Label(g, text=nombre_grupo, style="Grupo.TLabel").grid(row=0, column=0, pady=(0, 6), sticky="w")
            return g

        salida = grupo(0, "Salida")
        fila_carpeta = ttk.Frame(salida)
        fila_carpeta.grid(row=1, column=0, sticky="w")
        ttk.Label(fila_carpeta, text="Carpeta (vacía: junto a cada doblaje)", style="Muted.TLabel").pack(side="left")
        salida_info = ttk.Label(fila_carpeta, style="Muted.TLabel", text="ⓘ", cursor="question_arrow")
        salida_info.pack(side="left", padx=(6, 0))
        Globo(salida_info, "Dónde se guarda lo que se crea: el castellano ya sincronizado, sus subtítulos y un "
                           "informe. Vacío: junto a cada doblaje.", self._get_palette)
        carpeta = ttk.Frame(salida)
        carpeta.grid(row=2, column=0, pady=(3, 8), sticky="ew")
        carpeta.grid_columnconfigure(0, weight=1)
        ttk.Entry(carpeta, textvariable=self.output_folder).grid(row=0, column=0, sticky="ew")
        ttk.Button(carpeta, text="Explorar...", command=self._browse_output).grid(row=0, column=1, padx=(8, 0))
        etiqueta_plantilla = ttk.Label(salida, text="Nombre y título del vídeo (vacío: como la RAW)",
                                       style="Muted.TLabel")
        etiqueta_plantilla.grid(row=3, column=0, sticky="w")
        entrada_plantilla = ttk.Entry(salida, textvariable=self.plantilla)
        entrada_plantilla.grid(row=4, column=0, pady=(3, 8), sticky="ew")
        for w in (etiqueta_plantilla, entrada_plantilla):
            Globo(w, "Cómo se llamará el vídeo final. Por ejemplo: Serie (1995) {ep} {nombre} [Dual][480p]\n\n"
                     "{ep} = 1x03, {sxe} = S01E03, {temporada}, {episodio} = 03, {nombre} = título del "
                     "episodio (clic derecho en la fila para corregirlo).\n\nVacío: se llama como la RAW. "
                     "Nunca se modifica la RAW ni se pisa un vídeo que ya exista.", self._get_palette,
                  ancho=520)
        elecciones = ttk.Frame(salida)
        elecciones.grid(row=5, column=0, pady=(0, 4), sticky="w")
        etiqueta_formato = ttk.Label(elecciones, text="Formato del audio", style="Muted.TLabel")
        etiqueta_formato.grid(row=0, column=0, padx=(0, 8), pady=(0, 6), sticky="w")
        claves_f = list(FORMATOS_AUDIO)
        combo_f = ttk.Combobox(elecciones, state="readonly", values=[FORMATOS_AUDIO[c] for c in claves_f], width=8)
        combo_f.grid(row=0, column=1, pady=(0, 6), sticky="w")
        combo_f.set(FORMATOS_AUDIO.get(self.formato.get(), FORMATOS_AUDIO["flac"]))
        for w in (etiqueta_formato, combo_f):
            Globo(w, "Formato del castellano cuando hay que rehacerlo (si lleva cortes o rellenos). Si no, se "
                     "pregunta si dejarlo tal cual.", self._get_palette)
        # los kb/s, según el formato (en FLAC no hay: no pierde nada)
        etiqueta_kbps = ttk.Label(elecciones, text="kb/s del audio", style="Muted.TLabel")
        etiqueta_kbps.grid(row=1, column=0, padx=(0, 8), pady=(0, 6), sticky="w")
        combo_k = ttk.Combobox(elecciones, state="readonly", width=11)
        combo_k.grid(row=1, column=1, pady=(0, 6), sticky="w")

        def poner_kbps(*_):
            opciones = [str(k) for k in getattr(sd, "KBPS_ELEGIBLES", {}).get(self.formato.get(), ())]
            if not opciones:
                combo_k.configure(values=["—"], state="disabled")
                combo_k.set("—")
                return
            if self.kbps.get() not in opciones:
                self.kbps.set("")
            combo_k.configure(values=[KBPS_AUTO] + opciones, state="readonly")
            combo_k.set(self.kbps.get() or KBPS_AUTO)

        def elegir_formato(_):
            self.formato.set(claves_f[combo_f.current()])
            poner_kbps()

        combo_f.bind("<<ComboboxSelected>>", elegir_formato)
        combo_k.bind("<<ComboboxSelected>>",
                     lambda e: self.kbps.set("" if combo_k.get() == KBPS_AUTO else combo_k.get()))
        poner_kbps()
        for w in (etiqueta_kbps, combo_k):
            Globo(w, "Calidad del castellano. Automático: la misma que traía. Si eliges otra, se rehace con "
                     "ella. En FLAC no se pierde nada.", self._get_palette)
        etiqueta_canales = ttk.Label(elecciones, text="Canales del audio", style="Muted.TLabel")
        etiqueta_canales.grid(row=2, column=0, padx=(0, 8), pady=(0, 6), sticky="w")
        claves_c = list(CANALES_AUDIO)
        combo_c = ttk.Combobox(elecciones, state="readonly", values=[CANALES_AUDIO[c] for c in claves_c], width=19)
        combo_c.grid(row=2, column=1, pady=(0, 6), sticky="w")
        combo_c.set(CANALES_AUDIO.get(self.canales.get(), CANALES_AUDIO["igual"]))
        combo_c.bind("<<ComboboxSelected>>", lambda e: self.canales.set(claves_c[combo_c.current()]))
        for w in (etiqueta_canales, combo_c):
            Globo(w, "Como el castellano: los mismos canales que traiga. Estéreo 2.0: lo pasa a estéreo (se "
                     "rehace el audio).", self._get_palette)
        etiqueta_deco = ttk.Label(elecciones, text="Decodificar el vídeo con", style="Muted.TLabel")
        etiqueta_deco.grid(row=3, column=0, padx=(0, 8), sticky="w")
        nombres = [v[0] for v in sd.DECODIFICADORES.values()]
        claves = list(sd.DECODIFICADORES)
        combo = ttk.Combobox(elecciones, state="readonly", values=nombres, width=16)
        combo.grid(row=3, column=1, sticky="w")
        combo.set(sd.DECODIFICADORES.get(self.decodificar.get(), sd.DECODIFICADORES["cpu"])[0])
        combo.bind("<<ComboboxSelected>>", lambda e: self.decodificar.set(claves[combo.current()]))
        for w in (etiqueta_deco, combo):
            Globo(w, "Usa la tarjeta gráfica para leer el vídeo más rápido. Si falla, usa el procesador.", self._get_palette)
        self._combos += [combo_f, combo_k, combo_c, combo]
        cb = ttk.Checkbutton(salida, text="Sobrescribir resultados que ya existan", variable=self.sobrescribir)
        cb.grid(row=6, column=0, sticky="w")
        Globo(cb, "Lo vuelve a hacer aunque ya esté hecho. Un vídeo final que ya exista no se toca: cámbiale "
                  "el nombre o bórralo antes.", self._get_palette)

        sinc = grupo(1, "Sincronización")
        cb = ttk.Checkbutton(sinc, text="Rellenar con la RAW lo que falte (1 s o más)", variable=self.rellenar)
        cb.grid(row=1, column=0, sticky="w")
        Globo(cb, "Si al castellano le falta un trozo, ahí suena el audio original en vez de silencio. El "
                  "informe dice dónde, para que lo escuches.", self._get_palette)
        cb = ttk.Checkbutton(sinc, text="Sincronizar también las demás pistas dobladas", variable=self.otras_pistas)
        cb.grid(row=2, column=0, sticky="w")
        Globo(cb, "Sincroniza también las demás pistas dobladas del doblaje (por ejemplo latino o catalán).", self._get_palette)
        cb = ttk.Checkbutton(sinc, text="VHS: estirar si la velocidad varía", variable=self.estirar_variable)
        cb.grid(row=3, column=0, sticky="w")
        Globo(cb, "Solo para doblajes de VHS cuya velocidad va cambiando.\nMarcado: el castellano se estira un "
                  "poco para ir siempre a la par, sin cortes.\nSin marcar: se ajusta con cortes pequeños en el "
                  "castellano.", self._get_palette)
        cb = ttk.Checkbutton(sinc, text="VHS: limpiar el ruido de la cinta", variable=self.limpiar)
        cb.grid(row=4, column=0, sticky="w")
        Globo(cb, "Quita el ruido de cinta del castellano (siseo, zumbido, chasquidos). Tarda unos minutos más.", self._get_palette)
        cb = ttk.Checkbutton(sinc, text="Cortes y uniones con Whisper (más lento)", variable=self.cortes_whisper)
        cb.grid(row=5, column=0, sticky="w")
        Globo(cb, "Más cuidado al cortar: escucha las frases para no partir ninguna y, al acabar, avisa si "
                  "alguna unión ha quedado mal. Unos minutos más por episodio (necesita faster-whisper).", self._get_palette)
        cb = ttk.Checkbutton(sinc, text="Mantener el vídeo de la RAW fijo", variable=self.mantener_original)
        cb.grid(row=6, column=0, sticky="w")
        Globo(cb, "Marcado: el vídeo original no se toca y es el castellano el que se ajusta a él. Sirve para "
                  "juntar doblajes de varios archivos: se hace el primero y el vídeo que sale se usa como RAW "
                  "del segundo.\nSin marcar: si el doblaje va a otra velocidad, se ajusta la velocidad del "
                  "vídeo, sin perder calidad.", self._get_palette, ancho=520)
        cb = ttk.Checkbutton(sinc, text="Leer la imagen solo donde haga falta (más rápido)", variable=self.imagen_parcial)
        cb.grid(row=7, column=0, sticky="w")
        Globo(cb, "Cuando el doblaje trae la versión original (la guía) y encaja en casi todo el episodio, lee la "
                  "imagen solo en los trozos que la necesitan, en vez de los dos vídeos enteros. Con una RAW pesada "
                  "(HEVC de 10 bits, que la gráfica no lee) ahorra mucho tiempo.\nLo que no hace es repasar con la "
                  "imagen el resto del episodio (escenas en otro orden y cosas así), igual que cuando la guía encaja "
                  "en todo. Sin marcar, como siempre.", self._get_palette, ancho=520)

        mux = grupo(2, "Muxeado")
        cb = ttk.Checkbutton(mux, text="Muxear en la RAW, como primer audio", variable=self.muxear)
        cb.grid(row=1, column=0, sticky="w")
        Globo(cb, "Crea el vídeo final: la imagen de la RAW, el castellano como audio principal, el resto de "
                  "audios y los subtítulos. La RAW no se modifica.", self._get_palette)
        pista_mux = ttk.Frame(mux)
        pista_mux.grid(row=2, column=0, pady=(4, 6), sticky="w")
        etiqueta_idioma = ttk.Label(pista_mux, text="Idioma", style="Muted.TLabel")
        etiqueta_idioma.pack(side="left", padx=(26, 6))
        entrada_idioma = ttk.Entry(pista_mux, textvariable=self.mux_idioma, width=7)
        entrada_idioma.pack(side="left", padx=(0, 12))
        for w in (etiqueta_idioma, entrada_idioma):
            Globo(w, "El idioma del castellano (es-ES; latino: es-419). Sirve para elegir la pista buena si el "
                     "doblaje trae varias y para etiquetarla en el vídeo final.", self._get_palette)
        ttk.Label(pista_mux, text="Título", style="Muted.TLabel").pack(side="left", padx=(0, 6))
        ttk.Entry(pista_mux, textvariable=self.mux_titulo, width=12).pack(side="left")
        cb = ttk.Checkbutton(mux, text="Leer los forzados de la imagen (OCR)", variable=self.forzados)
        cb.grid(row=3, column=0, sticky="w")
        Globo(cb, "Si el doblaje trae textos grabados en la imagen (carteles, frases en otro idioma), los lee "
                  "y los pone como subtítulos forzados. No se usa si el doblaje ya trae subtítulos.", self._get_palette)
        cb = ttk.Checkbutton(mux, text="Forzados de lo que va en VO (Whisper)", variable=self.forzados_vo)
        cb.grid(row=4, column=0, sticky="w")
        Globo(cb, "Donde suena el audio original (porque al castellano le faltaba ese trozo), crea subtítulos "
                  "en castellano con lo que se dice. La traducción es automática: conviene repasarla. Tarda lo "
                  "que duran esos trozos; la primera vez descarga el traductor (unos 470 MB).", self._get_palette)
        cb = ttk.Checkbutton(mux, text="Dejar solo el vídeo final", variable=self.solo_video)
        cb.grid(row=5, column=0, sticky="w")
        Globo(cb, "Al terminar el vídeo final, y solo si está bien, borra los archivos intermedios de ese "
                  "episodio. El doblaje y la RAW no se borran nunca.", self._get_palette)
        self.plantilla.trace_add("write", lambda *a: self._mostrar_detalle())
        self.muxear.trace_add("write", lambda *a: self._mostrar_detalle())

        # --- Sincronizar, detener y progreso ---
        buttons_frame = self._tarjeta(master, 3)
        buttons_frame.grid_columnconfigure(0, weight=0)
        buttons_frame.grid_columnconfigure(2, weight=1)
        self.start_button = ttk.Button(buttons_frame, text="Sincronizar", style="Acento.TButton",
                                       command=self._start_thread)
        self.start_button.grid(row=0, column=0, rowspan=2, sticky="w")
        self.stop_button = ttk.Button(buttons_frame, text="Detener", style="Grande.TButton", command=self._stop,
                                      state=tk.DISABLED)
        self.stop_button.grid(row=0, column=1, rowspan=2, padx=(10, 22))
        self.status_text = tk.StringVar(value="Listo. Añade los doblajes y sus RAW.")
        ttk.Label(buttons_frame, textvariable=self.status_text, wraplength=620).grid(row=0, column=2, sticky="w")
        self.progress = ttk.Progressbar(buttons_frame, orient="horizontal", mode="determinate")
        self.progress.grid(row=1, column=2, pady=(8, 0), sticky="ew")

        # --- Resultado del episodio seleccionado ---
        result_frame = self._tarjeta(master, 4, pady=(0, 0))
        self.detalle_titulo = tk.StringVar(value="Selecciona un episodio de la lista.")
        ttk.Label(result_frame, textvariable=self.detalle_titulo, style="Detalle.TLabel").grid(
            row=0, column=0, pady=(0, 6), sticky="w")

        self.notebook = ttk.Notebook(result_frame)
        self.notebook.grid(row=1, column=0, sticky="ew")

        resumen_tab = ttk.Frame(self.notebook, padding=(0, 10, 0, 0))
        resumen_tab.grid_columnconfigure(0, weight=1)
        self.notebook.add(resumen_tab, text="Resumen")

        info = ttk.Frame(resumen_tab)
        info.grid(row=0, column=0, pady=(0, 8), sticky="ew")
        info.grid_columnconfigure(1, weight=1)
        self.info_vars = {}
        # lo que le interesa a quien lo usa: sus archivos y qué ha salido; lo técnico está en el registro
        campos = (("doblaje", "Doblaje"), ("original", "RAW"), ("sub", "Subtítulo"),
                  ("audio", "Castellano"), ("velocidad", "Velocidad"), ("subs", "Subtítulos"), ("mux", "Vídeo muxeado"),
                  ("tiempo", "Tiempo"))
        for fila, (clave, etiqueta) in enumerate(campos):
            self.info_vars[clave] = tk.StringVar(value="—")
            ttk.Label(info, text=etiqueta, style="Muted.TLabel").grid(
                row=fila, column=0, padx=(0, 18), pady=2, sticky="nw")
            ttk.Label(info, textvariable=self.info_vars[clave], wraplength=800,
                      justify="left").grid(row=fila, column=1, pady=2, sticky="w")

        # (sin la gráfica de cortes: el usuario no la miraba y ocupaba media pantalla, 21-10-2026)
        cortes_frame = ttk.Frame(resumen_tab)
        cortes_frame.grid(row=1, column=0, pady=(0, 6), sticky="ew")
        cortes_frame.grid_columnconfigure(0, weight=1)
        columnas = ("min", "accion", "dur", "tipo", "suelo", "aviso")
        self.cortes_tree = ttk.Treeview(cortes_frame, columns=columnas, show="headings", height=5, selectmode="none")
        for col, titulo_col, ancho in (("min", "Minuto (doblaje)", 150), ("accion", "Acción", 90),
                                       ("dur", "Duración", 80), ("tipo", "Tipo", 260), ("suelo", "Suelo", 70),
                                       ("aviso", "Aviso", 160)):
            self.cortes_tree.heading(col, text=titulo_col, anchor="w")
            self.cortes_tree.column(col, width=ancho, minwidth=40, anchor="w", stretch=(col == "tipo"))
        vsb2 = ttk.Scrollbar(cortes_frame, orient="vertical", command=self.cortes_tree.yview)
        self.cortes_tree.configure(yscrollcommand=vsb2.set)
        self.cortes_tree.grid(row=0, column=0, sticky="ew")
        vsb2.grid(row=0, column=1, padx=(6, 0), sticky="ns")

        self.otros_avisos = tk.StringVar(value="")
        ttk.Label(resumen_tab, textvariable=self.otros_avisos, style="Aviso.TLabel", wraplength=960,
                  justify="left").grid(row=2, column=0, pady=(0, 8), sticky="w")

        acciones = ttk.Frame(resumen_tab)
        acciones.grid(row=3, column=0, sticky="w")
        ttk.Button(acciones, text="Abrir carpeta", command=self._open_folder).pack(side="left", padx=(0, 8))
        ttk.Button(acciones, text="Abrir informe", command=self._open_report).pack(side="left", padx=(0, 8))
        ttk.Button(acciones, text="Abrir carpeta del vídeo muxeado", command=self._open_mux).pack(side="left")

        log_tab = ttk.Frame(self.notebook, padding=(0, 10, 0, 0))
        log_tab.grid_columnconfigure(0, weight=1)
        log_tab.grid_rowconfigure(0, weight=1)
        self.notebook.add(log_tab, text="Progreso / Log")
        self.log_text = tk.Text(log_tab, height=18, state=tk.DISABLED, wrap="none", relief="flat", borderwidth=0,
                                highlightthickness=0, padx=10, pady=8, font=("Consolas", 9))
        log_scroll = ttk.Scrollbar(log_tab, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll.grid(row=0, column=1, padx=(6, 0), sticky="ns")
        for desplazable in (self.tree, self.cortes_tree, self.log_text):
            desplazable.bind("<MouseWheel>", self._rueda_interior)

        self._update_empty_hint()

    # ------------------------------------------------------------------
    def _rueda_interior(self, event):
        """(1.4.35) Encima de una lista o un texto con su propia barra (episodios, cortes, registro), la rueda los
        desplaza a ellos mientras puedan; en su principio o su final, o si no tienen nada que desplazar, sigue con la
        página. Hasta la 1.4.34, ahí la página no se movía y ellos solo cuando les sobraba contenido: la rueda se
        quedaba parada en medio de la ventana. Va en el propio widget (antes que su clase) y corta el resto."""
        pasos = int(-event.delta / 120)
        if not pasos:
            return "break"
        try:
            primero, ultimo = (float(x) for x in event.widget.yview())
        except (tk.TclError, ValueError, TypeError):
            return None
        if (pasos < 0 and primero > 0.0) or (pasos > 0 and ultimo < 1.0):
            event.widget.yview_scroll(pasos, "units")
        else:
            self.canvas.yview_scroll(pasos, "units")
        return "break"

    def _on_mousewheel(self, event):
        """La rueda desplaza la página salvo encima de listas y textos, que se desplazan solos (_rueda_interior)."""
        try:
            widget = self.master.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            return
        while widget is not None:
            if isinstance(widget, (ttk.Treeview, tk.Text)):
                return
            if widget is self.master:
                break
            widget = widget.master
        if widget is self.master:
            self.canvas.yview_scroll(int(-event.delta / 120), "units")

    def _on_theme_mode_change(self, *_args):
        """Se llama al elegir 'Claro'/'Oscuro' en el desplegable de tema."""
        self.dark_mode_var.set(self.theme_mode_var.get() == "Oscuro")
        self.apply_theme()

    def apply_theme(self):
        """Aplica la paleta clara u oscura a toda la GUI (ttk + widgets tk sueltos)."""
        palette = self._get_palette()

        style = ttk.Style()
        try:
            style.theme_use('clam')
        except tk.TclError:
            pass
        if not hasattr(self, 'aspecto'):
            self.aspecto = Aspecto(self.master)
        self.aspecto.aplicar(style, palette)
        self.aspecto.listas(getattr(self, '_combos', []), palette)

        self.master.configure(background=palette['fondo'])
        if hasattr(self, 'canvas'):
            self.canvas.configure(background=palette['fondo'])
        if hasattr(self, 'onda'):
            self._dibujar_onda(palette)
        if hasattr(self, 'log_text'):
            self.log_text.configure(
                background=palette['entry_bg'], foreground=palette['entry_fg'],
                insertbackground=palette['fg'], selectbackground=palette['select_bg'],
                selectforeground=palette['select_fg'],
            )
        if hasattr(self, 'lista_vacia'):
            self.lista_vacia.configure(background=palette['bg'], foreground=palette['muted'])
        for aviso in getattr(self, 'zonas', {}).values():
            aviso.configure(background=palette['entry_bg'], foreground=palette['muted'])
        # en la lista, el estado lo dice el punto de color: el texto solo cambia si hay error o está apagado
        arbol = getattr(self, 'tree', None)
        if arbol is not None:
            for tag in ("ok", "aviso", "curso"):
                arbol.tag_configure(tag, foreground=palette['fg'])
            arbol.tag_configure("error", foreground=palette['error'])
            arbol.tag_configure("apagado", foreground=palette['muted'])
            arbol.tag_configure("par", background=palette['fila_par'])
        arbol = getattr(self, 'cortes_tree', None)
        if arbol is not None:
            arbol.tag_configure("ok", foreground=palette['ok'])
            arbol.tag_configure("aviso", foreground=palette['aviso'])
            arbol.tag_configure("error", foreground=palette['error'])
            arbol.tag_configure("curso", foreground=palette['curva'])
            arbol.tag_configure("apagado", foreground=palette['muted'])
            arbol.tag_configure("relleno", foreground=palette['relleno'])
        for icon_label in self.dependency_icon_labels.values():
            icon_label.configure(background=palette['bg'])

        # --- Menús (son tk.Menu y no se colorean a través de ttk.Style) ---
        menu = getattr(self, 'menu_fila', None)
        if menu is not None:
            menu.configure(background=palette['entry_bg'], foreground=palette['fg'],
                           activebackground=palette['select_bg'], activeforeground=palette['select_fg'])

    def _plegar_dependencias(self, abrir=None):
        """Despliega o pliega el detalle de las dependencias (abrir: True o False para forzarlo)."""
        self.deps_abiertas = (not self.deps_abiertas) if abrir is None else abrir
        if self.deps_abiertas:
            self.deps_detalle.grid(row=1, column=0, sticky="ew")
            self.deps_boton.config(text="Ocultar ▴")
        else:
            self.deps_detalle.grid_remove()
            self.deps_boton.config(text="Mostrar ▾")

    @staticmethod
    def _medir_dependencias():
        """Lo que tarda de la comprobación (lanzar ffmpeg, ffprobe y mkvmerge, cargar los módulos y probar el filtro de
        mediana de scipy), sin tocar la ventana: al abrir se hace en otro hilo (_comprobar_dependencias_aparte)."""
        estados = {}
        for dep in DEPENDENCIES + MODULOS:
            if dep in DEPENDENCIES:
                # MKVToolNix no siempre se añade al PATH: se busca también donde lo instala
                ruta = sd.ruta_mkvmerge() if dep['key'] == 'mkvmerge' and sd else None
                status = check_dependency_binary(ruta or dep['key'])
            else:
                status = check_module(dep['key'])
                aviso = sd.numpy_viejo(status['version'], python=python_analisis()) \
                    if dep['key'] == 'numpy' and status['found'] and sd else None
                if aviso:
                    status = dict(status, found=False, viejo=True, aviso=aviso)     # (sd.NUMPY_MIN: con el 1 falla)
                aviso = sd.scipy_mediana_rota(python=python_analisis()) \
                    if dep['key'] == 'scipy' and status['found'] and sd else None
                if aviso:
                    status = dict(status, found=False, roto=True, aviso=aviso)      # (la 1.15.1: el filtro de mediana)
            estados[dep['key']] = status
        return estados

    def _comprobar_dependencias_aparte(self):
        """(1.4.33, el usuario: «tarda un rato en iniciarse el programa») Al abrir, la comprobación va en otro hilo y la
        ventana sale sin esperarla: lanzar ffmpeg, ffprobe y mkvmerge y probar scipy le costaba de 0,5 a 3 s antes de
        enseñarse. Mientras, las filas dicen «comprobando...»; antes de procesar se espera a que acabe."""
        self._deps_al_abrir = {}

        def medir():
            try:
                self._deps_al_abrir["estados"] = self._medir_dependencias()
            except Exception as e:
                self._deps_al_abrir["error"] = e

        self._hilo_deps = threading.Thread(target=medir, daemon=True)
        self._hilo_deps.start()

        def mirar():
            if self._hilo_deps is None:
                return
            if self._hilo_deps.is_alive():
                self.master.after(100, mirar)
            else:
                self._fin_dependencias_al_abrir()
        self.master.after(100, mirar)

    def _fin_dependencias_al_abrir(self):
        """Muestra la comprobación del arranque (una vez) y los avisos de numpy viejo y scipy roto, que van después de
        la señal de arranque que espera el actualizador (a los 1,5 s), que sale aunque el aviso siga abierto."""
        hilo, self._hilo_deps = getattr(self, "_hilo_deps", None), None
        if hilo is None:
            return
        hilo.join()
        estados = self._deps_al_abrir.get("estados")
        if estados is None:         # (si fallara en el hilo, como antes: aquí)
            self.check_dependencies()
            return
        self.check_dependencies(estados)
        for clave, titulo in (("numpy", "numpy demasiado viejo"), ("scipy", "scipy con un fallo")):
            aviso = estados.get(clave, {}).get("aviso")
            if aviso:
                self.master.after(2500, lambda t=titulo, a=aviso: self._show_warning(t, a))
                break

    def check_dependencies(self, estados=None):
        missing = []
        palette = self._get_palette()
        estados = estados or self._medir_dependencias()
        for dep in DEPENDENCIES + MODULOS:
            status = estados[dep['key']]
            if dep in DEPENDENCIES:
                detail = status.get('version') or status.get('path')
            else:
                detail = status['version'] or "instalado"
            self.dependency_status[dep['key']] = status
            if status['found']:
                icon, color, text = "✔", palette['ok'], f"{dep['label']}: {detail}"
            elif dep.get('opcional'):
                icon, color = "–", palette['muted']
                text = f"{dep['label']}: no instalado — {dep['desc']}"
            elif status.get('viejo'):
                icon, color = "✘", palette['error']
                text = f"{dep['label']}: {detail}, demasiado viejo — hace falta el {sd.NUMPY_MIN} o posterior"
                missing.append(f"{dep['label']} {sd.NUMPY_MIN} o posterior")
            elif status.get('roto'):
                icon, color = "✘", palette['error']
                text = f"{dep['label']}: {detail}, con un fallo en el filtro de mediana — hay que actualizarlo"
                missing.append(f"{dep['label']} sin ese fallo (actualizado)")
            else:
                icon, color = "✘", palette['error']
                text = f"{dep['label']}: NO encontrado — {dep['desc']}"
                missing.append(dep['label'])
            row_vars = self.dependency_row_vars.get(dep['key'])
            if row_vars:
                row_vars['icon'].set(icon)
                row_vars['text'].set(text)
            icon_label = self.dependency_icon_labels.get(dep['key'])
            if icon_label:
                icon_label.config(fg=color)
        if missing:
            self.status_text.set(
                "Aviso: faltan dependencias obligatorias: " + ", ".join(missing) +
                (". Actualízalo como dice el aviso y vuelve a abrir el programa (el que ya está cargado no cambia)."
                 if (self.dependency_status.get('numpy', {}).get('viejo')
                     or self.dependency_status.get('scipy', {}).get('roto')) and con_el_venv() else
                 ". Pulsa «Descargar lo que falta» o instálalas y usa «Verificar de nuevo».")
            )
        if hasattr(self, 'descargar_button'):
            self.descargar_button.config(state=tk.NORMAL if self._hay_que_descargar() else tk.DISABLED)
        if hasattr(self, 'deps_resumen'):
            opcionales = [d['label'] for d in DEPENDENCIES + MODULOS if d.get('opcional')
                          and not self.dependency_status.get(d['key'], {}).get('found')]
            if missing:
                self.deps_resumen.set("✘ Falta: " + ", ".join(missing))
                self.deps_resumen_label.configure(style="Aviso.TLabel")
                self._plegar_dependencias(True)
            else:
                self.deps_resumen.set("✔ Todo lo necesario está instalado"
                                      + (f" (sin instalar, opcional: {', '.join(opcionales)})" if opcionales else ""))
                self.deps_resumen_label.configure(style="TLabel")
        return missing

    # ------------------------------------------------------------------
    # Lista de episodios
    # ------------------------------------------------------------------
    def _browse_files(self, rol):
        patrones = " ".join("*" + e for e in sd.AUDIO_EXT + EXTENSIONES_VIDEO + EXTENSIONES_SUB)
        que = "los doblajes (y sus subtítulos)" if rol == "doblaje" else "las RAW"
        rutas = filedialog.askopenfilenames(
            title=f"Selecciona {que}",
            filetypes=[("Audio, vídeo y subtítulos", patrones), ("Todos los archivos", "*.*")])
        if rutas:
            self._add_paths(rutas, rol)

    def _browse_folder(self, rol):
        que = "los doblajes" if rol == "doblaje" else "las RAW"
        carpeta = filedialog.askdirectory(title=f"Selecciona la carpeta con {que}")
        if carpeta:
            self._add_paths([carpeta], rol)

    def _browse_output(self):
        path = filedialog.askdirectory(title="Selecciona la carpeta de salida")
        if path:
            self.output_folder.set(path)

    def _on_drop(self, event, rol):
        for aviso in self.zonas.values():
            self._drop_highlight(event, aviso, False)
        self._add_paths(self.master.tk.splitlist(event.data), rol)
        return event.action

    def _estilo_zona(self, rol, activa):
        return f"Zona{'Doblaje' if rol == 'doblaje' else 'Original'}{'Activa' if activa else ''}.TFrame"

    def _drop_highlight(self, event, aviso, activo):
        pal = self._get_palette()
        zona = aviso.master
        if getattr(zona, "rol", None):
            zona.configure(style=self._estilo_zona(zona.rol, activo))
        aviso.configure(foreground=pal['fg'] if activo else pal['muted'])
        return event.action

    def _add_paths(self, rutas, rol=None):
        """Añade archivos y carpetas (sin subcarpetas) y los empareja por episodio. `rol` fuerza
        'doblaje' u 'original' (los .srt siempre son subtítulos); sin él, se decide por la
        extensión: audio = doblaje, vídeo = original."""
        archivos = []
        for ruta in rutas:
            ruta = os.path.normpath(ruta)
            if os.path.isdir(ruta):
                archivos += [os.path.join(ruta, f) for f in sorted(os.listdir(ruta))
                             if os.path.isfile(os.path.join(ruta, f))]
            elif os.path.isfile(ruta):
                archivos.append(ruta)
        ya = {os.path.normcase(x) for j in self.trabajos for x in (j.doblaje, j.original, j.sub) if x}
        # (fuera también lo que crea el programa: el audio sincronizado y el vídeo «[con subtítulos]», que si no
        # entraba como otra RAW del mismo episodio y se volvía a procesar: Becker 1x01, 23-10-2026)
        creado = lambda r: "_SYNC" in os.path.basename(r) or " [con subtítulos]" in os.path.basename(r)
        archivos = list(dict.fromkeys(r for r in archivos if os.path.normcase(r) not in ya and not creado(r)))
        # varios vídeos soltados a la vez: el usuario dice cuál es el doblaje y cuál la RAW
        roles = self._elegir_roles(archivos) if rol is None else {}
        if roles is None:
            return
        nuevos = 0
        for ruta in archivos:
            ext = os.path.splitext(ruta)[1].lower()
            if ext in EXTENSIONES_SUB:
                rol_archivo = "sub"
            elif rol:
                rol_archivo = rol if ext in sd.AUDIO_EXT + EXTENSIONES_VIDEO else None
            else:
                rol_archivo = roles.get(ruta, rol_por_extension(ruta))
            if rol_archivo is None:
                continue
            self._place(ruta, rol_archivo, sd.episodio(os.path.basename(ruta)))
            if rol_archivo in ("doblaje", "original"):
                self.archivos_media.add(ruta)
            ya.add(os.path.normcase(ruta))
            nuevos += 1
        self._unir_pareja_unica()
        self._auto_subs()
        self.trabajos.sort(key=lambda j: (j.clave is None, j.clave or (0, 0), j.doblaje or j.original or ""))
        self._refresh_list()
        listos = sum(1 for j in self.trabajos if j.completo() and not j.estado)
        solo_subs = sum(1 for j in self.trabajos if j.solo_subs() and not j.estado)
        incompletos = sum(1 for j in self.trabajos if not j.procesable())
        mensaje = f"{nuevos} archivo(s) añadido(s). {listos} episodio(s) listos para sincronizar."
        if solo_subs:
            mensaje += f" {solo_subs} de solo subtítulos (vídeo y subtítulo sin doblaje)."
        if incompletos:
            mensaje += f" {incompletos} fila(s) incompletas (les falta el doblaje o la RAW)."
        self.status_text.set(mensaje)

    def _place(self, ruta, rol, clave):
        """Coloca un archivo en la fila de su episodio (o en una nueva). Solo se empareja solo con un episodio
        identificado y nunca en una pareja elegida a mano; ningún archivo se descarta por no tener pareja."""
        mismos = [j for j in self.trabajos if clave is not None and j.clave == clave and not j.estado
                  and not j.pareja_manual]
        mismos.sort(key=lambda j: not (j.original or "").lower().endswith(".mkv"))
        if rol == "doblaje":
            fila = next((j for j in mismos if j.doblaje is None), None)
            if fila is None:
                fila = Trabajo(clave)
                if mismos:      # otro doblaje del mismo episodio: comparte original y subtítulo
                    fila.original, fila.sub = mismos[0].original, mismos[0].sub
                self.trabajos.append(fila)
            fila.doblaje = ruta
            return
        destinos = [j for j in mismos if getattr(j, rol) is None]
        if not destinos and rol == "original" and ruta.lower().endswith(".mkv"):
            # si hay MKV y MP4 del mismo episodio, manda el MKV; el otro no se pierde: queda en su propia fila
            destinos = [j for j in mismos if j.original and not j.original.lower().endswith(".mkv")]
            for anterior in dict.fromkeys(j.original for j in destinos):
                aparte = Trabajo(clave)
                aparte.original = anterior
                self.trabajos.append(aparte)
            for j in destinos:
                if j.sub_auto:
                    j.sub, j.sub_auto = None, False
        if not destinos:
            fila = Trabajo(clave)
            self.trabajos.append(fila)
            destinos = [fila]
        for fila in destinos:
            setattr(fila, rol, ruta)
            if rol == "sub":
                fila.sub_quitado = fila.sub_auto = False

    def _auto_subs(self):
        for j in self.trabajos:
            if j.original and not j.sub and not j.sub_quitado:
                candidato = os.path.splitext(j.original)[0] + ".srt"
                if os.path.exists(candidato):
                    j.sub, j.sub_auto = candidato, True

    def _valores(self, j):
        nombre = lambda r: os.path.basename(r) if r else "—"
        return (nombre(j.doblaje), nombre(j.original), nombre(j.sub), j.texto_estado(), resumen_corto(j.res))

    def _fila(self, j, par):
        """Una fila de la lista: el episodio con un punto del color de su estado, sus columnas y su franja."""
        tag = self._tag(j)
        return dict(text=j.etiqueta(), image=self.aspecto.punto(tag), values=self._valores(j),
                    tags=(tag, "par" if par else "impar"))

    def _tag(self, j):
        estado = j.texto_estado()
        if estado in EN_CURSO:
            return "curso"
        if estado in ("Hecho", "Muxeado"):
            return "ok"
        if estado.startswith("Hecho"):
            return "aviso"
        if estado in ("Error", "Sin muxear"):
            return "error"
        if estado in ("Ya existe", "Cancelado", "Falta doblaje", "Falta la RAW"):
            return "apagado"
        return ""

    def _refresh_list(self):
        seleccion = [self._por_iid[i] for i in self.tree.selection() if i in self._por_iid]
        self.tree.delete(*self.tree.get_children())
        self._por_iid = {}
        for n, j in enumerate(self.trabajos):
            iid = str(id(j))
            self._por_iid[iid] = j
            self.tree.insert("", "end", iid=iid, **self._fila(j, n % 2))
        vivos = [str(id(j)) for j in seleccion if str(id(j)) in self._por_iid]
        if vivos:
            self.tree.selection_set(vivos)
        self._update_empty_hint()
        self._mostrar_detalle()

    def _update_row(self, j):
        iid = str(id(j))
        if self.tree.exists(iid):
            self.tree.item(iid, **self._fila(j, "par" in self.tree.item(iid, "tags")))

    def _update_empty_hint(self):
        if self.trabajos:
            self.lista_vacia.place_forget()
        else:
            self.lista_vacia.place(relx=0.5, rely=0.55, anchor="center")

    def _selected(self):
        return [self._por_iid[i] for i in self.tree.selection() if i in self._por_iid]

    def _selected_one(self):
        sel = self._selected()
        return sel[0] if sel else None

    def _on_right_click(self, event):
        iid = self.tree.identify_row(event.y)
        if not iid:
            return
        if iid not in self.tree.selection():
            self.tree.selection_set(iid)
        self.menu_fila.tk_popup(event.x_root, event.y_root)

    def _change_file(self, rol):
        j = self._selected_one()
        if not j:
            return
        if j.estado in EN_CURSO:
            self._show_warning("En proceso", "Ese episodio se está procesando; espera a que termine.")
            return
        tipos = {"doblaje": [("Audio o vídeo doblado", " ".join("*" + e for e in sd.AUDIO_EXT + EXTENSIONES_VIDEO))],
                 "original": [("Vídeo o audio de la RAW", " ".join("*" + e for e in EXTENSIONES_VIDEO + sd.AUDIO_EXT))],
                 "sub": [("Subtítulos SRT", "*.srt")]}[rol] + [("Todos los archivos", "*.*")]
        ruta = filedialog.askopenfilename(title="Selecciona el archivo", filetypes=tipos)
        if not ruta:
            return
        if rol in ("doblaje", "original"):
            # cambiar a mano el doblaje o la RAW es elegir la pareja: manda sobre los nombres
            valores = {"doblaje": j.doblaje, "original": j.original}
            valores[rol] = os.path.normpath(ruta)
            if all(valores.values()):
                try:
                    self._asignar_pareja(valores["doblaje"], valores["original"], j)
                except ValueError as e:
                    self._show_warning("Pareja", str(e))
                    return
                self._refresh_list()
                return
            j.pareja_manual = True
            self.archivos_media.add(os.path.normpath(ruta))
            j.salida = j.plan_mux = j.inicio = None
        setattr(j, rol, os.path.normpath(ruta))
        if rol == "sub":
            j.sub_quitado = j.sub_auto = False
        if j.clave is None:
            j.clave = sd.episodio(os.path.basename(ruta))
        j.estado, j.res, j.log = None, None, []
        self._auto_subs()
        self._refresh_list()

    def _remove_sub(self):
        for j in self._selected():
            if j.estado not in EN_CURSO:
                j.sub, j.sub_quitado = None, True
                self._update_row(j)
        self._mostrar_detalle()

    def _reset_selected(self):
        for j in self._selected():
            if j.estado not in EN_CURSO:
                j.estado = None
                self._update_row(j)
        self.status_text.set("Marcados para volver a procesar. Si sus resultados ya existen, "
                             "marca «Sobrescribir resultados que ya existan».")

    def _remove_selected(self):
        quitar = [j for j in self._selected() if j.estado not in EN_CURSO[1:]]
        for j in quitar:
            j.quitado = True
            self.trabajos.remove(j)
        if quitar:
            self._refresh_list()

    def _clear_list(self):
        for j in list(self.trabajos):
            if j.estado not in EN_CURSO[1:]:
                j.quitado = True
                self.trabajos.remove(j)
        self.archivos_media = {x for j in self.trabajos for x in (j.doblaje, j.original) if x}
        self._refresh_list()

    # --- parejas elegidas a mano: doblaje y RAW no necesitan nombres ni episodios que coincidan ---

    def _recoger_filas_sueltas(self, destino):
        """Retira de las demás filas los archivos que ahora forman la pareja, conservando sus subtítulos manuales."""
        for j in list(self.trabajos):
            if j is destino or j.estado or j.pareja_manual or j.completo():
                continue
            consumida = False
            for rol in ("doblaje", "original"):
                if getattr(j, rol) and getattr(j, rol) == getattr(destino, rol):
                    setattr(j, rol, None)
                    consumida = True
            if consumida and not j.doblaje and not j.original:
                if j.sub and not j.sub_auto and not destino.sub and not destino.sub_quitado:
                    destino.sub, destino.sub_auto = j.sub, False
                    j.sub = None
                if not j.sub or j.sub_auto or j.sub == destino.sub:
                    self.trabajos.remove(j)

    def _unir_pareja_unica(self):
        """Un único doblaje y un único original no necesitan nombres ni numeración coincidentes."""
        doblajes = {j.doblaje for j in self.trabajos if j.doblaje}
        originales = {j.original for j in self.trabajos if j.original}
        if len(doblajes) != 1 or len(originales) != 1:
            return
        o = next(iter(originales))
        filas = [j for j in self.trabajos if j.doblaje or j.original]
        if any(j.estado for j in filas):
            return
        destino = next(j for j in filas if j.doblaje)
        if destino.original and destino.original != o:
            return
        if not destino.original:
            destino.pareja_manual = True
        destino.original = o
        self._recoger_filas_sueltas(destino)
        sueltos = [j for j in self.trabajos if not j.doblaje and not j.original and j.sub and not j.estado]
        if len(sueltos) == 1 and not destino.sub and not destino.sub_quitado:
            destino.sub, destino.sub_auto = sueltos[0].sub, False
            self.trabajos.remove(sueltos[0])

    def _asignar_pareja(self, doblaje, original, trabajo=None):
        """Una elección explícita manda sobre los nombres y queda fijada para futuras cargas."""
        doblaje, original = os.path.normpath(doblaje), os.path.normpath(original)
        if os.path.normcase(os.path.abspath(doblaje)) == os.path.normcase(os.path.abspath(original)):
            raise ValueError("El doblaje y la RAW deben ser dos archivos distintos.")
        if trabajo is None:
            trabajo = next((j for j in self.trabajos
                            if j.doblaje == doblaje and not j.estado and not j.pareja_manual), None)
        if trabajo is None:
            trabajo = next((j for j in self.trabajos if j.original == original and not j.doblaje and not j.estado
                            and not j.pareja_manual), None)
        if trabajo is None:
            trabajo = Trabajo(None)
            self.trabajos.append(trabajo)
        if trabajo.estado in EN_CURSO:
            raise ValueError("Esa pareja está en proceso o en cola; espera a que termine.")
        if trabajo.original != original and trabajo.sub_auto:
            trabajo.sub, trabajo.sub_auto = None, False
        self.archivos_media.update(x for x in (trabajo.doblaje, trabajo.original, doblaje, original) if x)
        trabajo.doblaje, trabajo.original = doblaje, original
        trabajo.clave = sd.episodio(os.path.basename(doblaje)) or sd.episodio(os.path.basename(original))
        trabajo.pareja_manual = True
        trabajo.estado, trabajo.res, trabajo.log = None, None, []
        trabajo.salida = trabajo.plan_mux = trabajo.inicio = None
        self._recoger_filas_sueltas(trabajo)
        self._auto_subs()
        return trabajo

    def _nueva_pareja(self):
        self._dialogo_pareja()

    def _editar_pareja(self):
        trabajo = self._selected_one()
        if trabajo:
            self._dialogo_pareja(trabajo)

    def _doble_clic_pareja(self, event):
        iid = self.tree.identify_row(event.y)
        if iid:
            self.tree.selection_set(iid)
            self._editar_pareja()

    def _intercambiar_pareja(self):
        trabajo = self._selected_one()
        if not trabajo or not trabajo.completo():
            return
        try:
            self._asignar_pareja(trabajo.original, trabajo.doblaje, trabajo)
        except ValueError as e:
            self._show_warning("Pareja", str(e))
            return
        self._refresh_list()

    def _dialogo_pareja(self, trabajo=None):
        if trabajo and trabajo.estado in EN_CURSO:
            self._show_warning("En proceso", "Esa pareja está en proceso o en cola; espera a que termine.")
            return
        dialog = tk.Toplevel(self.master)
        dialog.title("Editar pareja" if trabajo else "Añadir pareja")
        dialog.transient(self.master)
        dialog.configure(background=self._get_palette()["bg"])
        dialog.resizable(True, False)
        frame = ttk.Frame(dialog, padding=15)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        ttk.Label(frame, text="Elige libremente los dos archivos. Sus títulos y números de episodio pueden ser "
                              "distintos.", wraplength=740).grid(row=0, column=0, columnspan=3, sticky="w",
                                                                 pady=(0, 12))
        variables = {rol: tk.StringVar(dialog, (getattr(trabajo, rol) or "") if trabajo else "")
                     for rol in ("doblaje", "original")}
        disponibles = sorted(self.archivos_media | {x for j in self.trabajos for x in (j.doblaje, j.original) if x})
        error = tk.StringVar(dialog)
        patrones = " ".join("*" + e for e in sd.AUDIO_EXT + EXTENSIONES_VIDEO)
        nombres = {"doblaje": "Doblaje", "original": "RAW"}

        def explorar(rol):
            ruta = filedialog.askopenfilename(parent=dialog, title=f"Selecciona: {nombres[rol]}",
                                              filetypes=[("Audio o vídeo", patrones), ("Todos los archivos", "*.*")])
            if ruta:
                variables[rol].set(os.path.normpath(ruta))

        def soltar(event, rol):
            rutas = self.master.tk.splitlist(event.data)
            if len(rutas) == 1:
                variables[rol].set(os.path.normpath(rutas[0]))
            else:
                error.set("Suelta un solo archivo en cada campo.")
            return event.action

        for fila, rol in enumerate(("doblaje", "original"), 1):
            ttk.Label(frame, text=nombres[rol] + ":").grid(row=fila, column=0, sticky="w", padx=(0, 8))
            entrada = ttk.Combobox(frame, textvariable=variables[rol], values=disponibles, width=85)
            entrada.grid(row=fila, column=1, sticky="ew", pady=5)
            ttk.Button(frame, text="Explorar...", command=lambda r=rol: explorar(r)).grid(row=fila, column=2,
                                                                                         padx=(8, 0))
            if self.dnd:
                entrada.drop_target_register(DND_FILES)
                entrada.dnd_bind("<<Drop>>", lambda e, r=rol: soltar(e, r))

        def intercambiar():
            d, o = variables["doblaje"].get(), variables["original"].get()
            variables["doblaje"].set(o)
            variables["original"].set(d)

        def aceptar():
            rutas = {r: os.path.normpath(v.get().strip().strip('"')) for r, v in variables.items()}
            for rol, ruta in rutas.items():
                if not os.path.isfile(ruta) or os.path.splitext(ruta)[1].lower() not in sd.AUDIO_EXT + EXTENSIONES_VIDEO:
                    error.set(f"Elige un archivo de audio o vídeo válido para: {nombres[rol]}.")
                    return
            try:
                pareja = self._asignar_pareja(rutas["doblaje"], rutas["original"], trabajo)
            except ValueError as e:
                error.set(str(e))
                return
            self._refresh_list()
            self.tree.selection_set(str(id(pareja)))
            self.tree.see(str(id(pareja)))
            self.status_text.set("Pareja fijada: se usarán los archivos elegidos, se llamen como se llamen.")
            dialog.destroy()

        ttk.Label(frame, textvariable=error, style="Aviso.TLabel", wraplength=740).grid(row=3, column=0, columnspan=3,
                                                                                       sticky="w", pady=(4, 8))
        botones = ttk.Frame(frame)
        botones.grid(row=4, column=0, columnspan=3, sticky="e")
        ttk.Button(botones, text="Intercambiar doblaje y RAW", command=intercambiar).pack(side="left", padx=(0, 20))
        ttk.Button(botones, text="Guardar pareja", command=aceptar).pack(side="left", padx=5)
        ttk.Button(botones, text="Cancelar", command=dialog.destroy).pack(side="left", padx=5)
        dialog.bind("<Return>", lambda e: aceptar())
        dialog.bind("<Escape>", lambda e: dialog.destroy())
        dialog.grab_set()
        dialog.wait_window()

    def _elegir_roles(self, archivos):
        """Al soltar o añadir varios vídeos sin decir qué son, el usuario elige el papel de cada uno. Devuelve
        {ruta: rol}, o None si cancela. Con un solo vídeo no se pregunta (vídeo = RAW, audio = doblaje)."""
        medios = [r for r in archivos if os.path.splitext(r)[1].lower() in sd.AUDIO_EXT + EXTENSIONES_VIDEO]
        roles = {r: rol_por_extension(r) for r in medios}
        if sum(os.path.splitext(r)[1].lower() in EXTENSIONES_VIDEO for r in medios) < 2:
            return roles
        if len(medios) == 2:
            roles[medios[0]], roles[medios[1]] = "doblaje", "original"
        nombres = {"doblaje": "Doblaje", "original": "RAW"}
        dialog = tk.Toplevel(self.master)
        dialog.title("Elegir doblajes y RAW")
        dialog.transient(self.master)
        dialog.configure(background=self._get_palette()["bg"])
        frame = ttk.Frame(dialog, padding=15)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        ttk.Label(frame, text="Selecciona uno o varios archivos y elige su papel. Después se emparejan por episodio; "
                              "si solo hay una pareja, da igual el nombre. Para otras combinaciones, clic derecho → "
                              "«Editar pareja».", wraplength=740, justify="left").grid(row=0, column=0, columnspan=2,
                                                                                    sticky="w", pady=(0, 10))
        lista = ttk.Treeview(frame, columns=("rol", "archivo"), show="headings", height=min(12, len(medios)),
                             selectmode="extended")
        lista.heading("rol", text="Usar como")
        lista.heading("archivo", text="Archivo")
        lista.column("rol", width=100, stretch=False)
        lista.column("archivo", width=640)
        lista.grid(row=1, column=0, sticky="nsew")
        barra = ttk.Scrollbar(frame, orient="vertical", command=lista.yview)
        lista.configure(yscrollcommand=barra.set)
        barra.grid(row=1, column=1, sticky="ns")
        for i, ruta in enumerate(medios):
            lista.insert("", "end", iid=str(i), values=(nombres[roles[ruta]], ruta))

        def asignar(rol):
            for iid in lista.selection():
                ruta = medios[int(iid)]
                roles[ruta] = rol
                lista.item(iid, values=(nombres[rol], ruta))

        botones = ttk.Frame(frame)
        botones.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        ttk.Button(botones, text="Usar como doblaje", command=lambda: asignar("doblaje")).pack(side="left")
        ttk.Button(botones, text="Usar como RAW", command=lambda: asignar("original")).pack(side="left", padx=5)
        resultado = {"aceptado": False}

        def aceptar():
            resultado["aceptado"] = True
            dialog.destroy()

        ttk.Button(botones, text="Añadir archivos", command=aceptar).pack(side="right", padx=5)
        ttk.Button(botones, text="Cancelar", command=dialog.destroy).pack(side="right")
        dialog.bind("<Escape>", lambda e: dialog.destroy())
        dialog.grab_set()
        dialog.wait_window()
        return roles if resultado["aceptado"] else None

    def _open_folder(self):
        j = self._selected_one()
        ruta = (j.salida or j.doblaje or j.original) if j else None
        if not ruta:
            return
        if os.path.exists(ruta):
            subprocess.Popen(["explorer", "/select,", os.path.normpath(ruta)])
        elif os.path.isdir(os.path.dirname(ruta)):
            os.startfile(os.path.dirname(ruta))

    # ------------------------------------------------------------------
    # Vídeo muxeado: ajustes, nombre y título
    # ------------------------------------------------------------------
    def _cargar_ajustes(self):
        """Opciones de muxeado de la última vez (la plantilla suele valer para toda una serie)."""
        try:
            with open(AJUSTES, encoding="utf-8") as f:
                a = json.load(f)
        except (OSError, ValueError):
            return
        # los forzados (OCR y VO) y la limpieza del ruido no se recuerdan: son de uso puntual y siempre empiezan
        # desmarcados
        for clave, var in (("rellenar", self.rellenar), ("otras_pistas", self.otras_pistas), ("muxear", self.muxear),
                           ("estirar_variable", self.estirar_variable), ("cortes_whisper", self.cortes_whisper),
                           ("decodificar", self.decodificar), ("formato", self.formato),
                           ("canales", self.canales), ("kbps", self.kbps),
                           ("mux_idioma", self.mux_idioma), ("mux_titulo", self.mux_titulo),
                           ("plantilla", self.plantilla), ("mantener_original", self.mantener_original),
                           ("solo_video", self.solo_video), ("imagen_parcial", self.imagen_parcial)):
            if clave in a:
                try:
                    var.set(a[clave])
                except (tk.TclError, ValueError):
                    pass
        if self.formato.get() not in FORMATOS_AUDIO:
            self.formato.set("flac")
        if self.canales.get() not in CANALES_AUDIO:
            self.canales.set("igual")
        if not str(self.kbps.get()).isdigit():
            self.kbps.set("")

    def _guardar_ajustes(self):
        try:
            with open(AJUSTES, "w", encoding="utf-8") as f:
                json.dump({"rellenar": self.rellenar.get(), "otras_pistas": self.otras_pistas.get(),
                           "muxear": self.muxear.get(), "estirar_variable": self.estirar_variable.get(),
                           "cortes_whisper": self.cortes_whisper.get(),
                           "decodificar": self.decodificar.get(), "formato": self.formato.get(),
                           "canales": self.canales.get(), "kbps": self.kbps.get(),
                           "mux_idioma": self.mux_idioma.get(),
                           "mux_titulo": self.mux_titulo.get(), "plantilla": self.plantilla.get(),
                           "mantener_original": self.mantener_original.get(), "solo_video": self.solo_video.get(),
                           "imagen_parcial": self.imagen_parcial.get()},
                          f, ensure_ascii=False, indent=1)
        except OSError:
            pass

    def _leer_una_vez(self, funcion, ruta):
        """Nombre del episodio o título de un archivo (ffprobe); se lee una sola vez por archivo."""
        clave = (funcion.__name__, ruta)
        if clave not in self._cache_nombres:
            try:
                self._cache_nombres[clave] = funcion(ruta) if ruta else ""
            except Exception:
                self._cache_nombres[clave] = ""
        return self._cache_nombres[clave]

    def _plan_mux(self, j):
        """Nombre y título del vídeo muxeado: el puesto a mano, el de la plantilla o None (se queda el
        nombre del original y el título del castellano)."""
        if j.nombre_mux:
            return j.nombre_mux
        plantilla = self.plantilla.get().strip()
        if not plantilla or not j.doblaje:
            return None
        ep = j.clave or sd.episodio(os.path.basename(j.doblaje))
        return sd.expandir_plantilla(plantilla, ep, self._leer_una_vez(sd.nombre_episodio, j.doblaje))

    def _texto_plan_mux(self, j):
        nombre = self._plan_mux(j)
        ruta = sd.ruta_mux(j.original, self.output_folder.get().strip() or None,
                           self.mux_titulo.get().strip() or "Castellano", nombre)
        if os.path.exists(ruta):
            return f"ya existe {os.path.basename(ruta)}; no se tocará"
        # el mismo orden que usa el script: plantilla o mano, título del castellano, título del original
        titulo = (nombre or self._leer_una_vez(sd.titulo_contenedor, j.doblaje)
                  or self._leer_una_vez(sd.titulo_contenedor, j.original))
        return (f"se creará al procesar: {os.path.basename(ruta)}   ·   título: " + (titulo or "ninguno")
                + ("   (puesto a mano)" if j.nombre_mux else ""))

    def _edit_mux_name(self):
        j = self._selected_one()
        if not j or not j.completo():
            self._show_info("Nombre del vídeo", "Selecciona un episodio con doblaje y RAW.")
            return
        if j.estado in EN_CURSO:
            self._show_warning("En proceso", "Ese episodio se está procesando; espera a que termine.")
            return
        actual = self._plan_mux(j) or os.path.splitext(os.path.basename(
            sd.ruta_mux(j.original, None, self.mux_titulo.get().strip() or "Castellano")))[0]
        nuevo = themed_askstring(
            self.master, "Nombre y título del vídeo",
            "Nombre del .mkv muxeado de este episodio, que también será su título. Los caracteres que Windows "
            "no admite en un nombre de archivo (como las comillas) solo se quitan del nombre, no del título.",
            actual, self._get_palette(), auto_label="Automático (plantilla)")
        if nuevo is None:
            return
        j.nombre_mux = nuevo or None
        if j.estado not in EN_CURSO:
            j.estado, j.res, j.log = None, None, []
        self._update_row(j)
        self._mostrar_detalle()

    def _edit_correcciones(self):
        """Ajustes a mano del castellano para lo que la medida no puede ver (sd.leer_correcciones)."""
        j = self._selected_one()
        if not j or not j.completo():
            self._show_info("Correcciones a mano", "Selecciona un episodio con doblaje y RAW.")
            return
        if j.estado in EN_CURSO:
            self._show_warning("En proceso", "Ese episodio se está procesando; espera a que termine.")
            return
        texto = j.correcciones
        while True:
            texto = themed_askstring(
                self.master, "Correcciones a mano",
                "Para lo que la imagen no puede medir. Milisegundos que se retrasa (+) o se adelanta (-) el castellano, "
                "en todo el episodio o entre dos tiempos del vídeo final (mm:ss), separados con punto y coma. Por "
                "ejemplo: -100; 15:44-16:09 +700\nLos cortes que hagan falta se ponen en el silencio más cercano. Para "
                "aplicarlas, vuelve a procesar el episodio con «Sobrescribir» marcado (el .mkv que ya exista no se "
                "toca: cámbiale el nombre o bórralo antes).",
                texto, self._get_palette(), auto_label="Sin correcciones")
            if texto is None:
                return
            try:
                sd.leer_correcciones(texto)
                break
            except ValueError as e:
                self._show_warning("Correcciones a mano", str(e))
        j.correcciones = texto.strip()
        if j.estado not in EN_CURSO:
            j.estado, j.res, j.log = None, None, []
        self._update_row(j)
        self._mostrar_detalle()

    def _open_mux(self):
        j = self._selected_one()
        mkv = j.res.get('mux') if j and j.res else None
        if mkv and os.path.exists(mkv):
            subprocess.Popen(["explorer", "/select,", os.path.normpath(mkv)])
        else:
            self._show_info("Sin vídeo muxeado", "Este episodio todavía no se ha muxeado en su RAW.")

    def _open_report(self):
        j = self._selected_one()
        informe = os.path.splitext(j.salida)[0] + "_informe.txt" if j and j.salida else None
        if informe and os.path.exists(informe):
            os.startfile(informe)
        else:
            self._show_info("Sin informe", "Este episodio todavía no tiene informe.")

    # ------------------------------------------------------------------
    # Detalle del episodio seleccionado
    # ------------------------------------------------------------------
    def _mostrar_detalle(self):
        j = self._selected_one()
        res = j.res if j else None
        v = self.info_vars
        for var in v.values():
            var.set("—")
        self.cortes_tree.delete(*self.cortes_tree.get_children())
        self.otros_avisos.set("")
        if not j:
            self.detalle_titulo.set("Selecciona un episodio de la lista.")
        else:
            self.detalle_titulo.set(f"{j.etiqueta()} · {j.texto_estado()}")
            v['doblaje'].set(j.doblaje or "—")
            v['original'].set(j.original or "—")
            v['sub'].set(j.sub or "—")
            v['audio'].set("se elige solo al procesar")
            if self.muxear.get() and j.completo():
                v['mux'].set(self._texto_plan_mux(j))
            if j.solo_subs():
                v['audio'].set("solo subtítulos: el vídeo ya está hecho; el subtítulo se compara con su voz")
                if self.muxear.get():
                    ruta = sd.ruta_mux(j.original, self.output_folder.get().strip() or None, "con subtítulos")
                    v['mux'].set(f"se creará al procesar: {os.path.basename(ruta)} (el vídeo con el subtítulo "
                                 "añadido; el de partida no se toca)")
        if res:
            if res['pista']:
                # la descripción de la pista sincronizada, sacada de la línea de pistas del registro
                desc = next((x.split(" (")[0] for x in (res['pistas'] or "").split(" · ")
                             if x.startswith(f"{res['pista']}: ")), str(res['pista']))
                texto = f"pista {desc}" if res['pistas'] else "la única pista del doblaje"
                if res['audio_doblado']:
                    texto += f": {res['audio_doblado']}"
                if res['pistas_extra']:
                    texto += "   · también: " + ", ".join(f"pista {n} ({d})" for n, d, _ in res['pistas_extra'])
                if res['video']:
                    texto += "   · medido con los cambios de plano del vídeo"
                v['audio'].set(texto)
            if res['referencia_fija']:
                v['velocidad'].set(res['referencia_fija'])
            elif res['variable']:
                v['velocidad'].set(f"variable (VHS): se estira el castellano ({res['variable']}); la RAW no se "
                                   "toca")
            elif res['velocidad']:
                v['velocidad'].set(f"{res['velocidad']}: se adaptan los fps de la RAW; el castellano no se toca")
            elif res['mapa']:
                v['velocidad'].set("la misma que la RAW" + (
                    f" (una diferencia de {abs(res['reparto'][0])} ms en todo el episodio, repartida)"
                    if res['reparto'] else ""))
            if res['subs']:
                v['subs'].set(f"{res['subs'][0]} líneas ajustadas")
            elif j.salida:
                v['subs'].set("sin subtítulo")
            if res['subs_dob']:
                hechas = [s for s in res['subs_dob'] if s[2]]
                imagen = [s for s in res['subs_dob'] if s[3]]
                partes = [f"{len(hechas)} pista(s) del doblaje ajustada(s): " + ", ".join(s[1] for s in hechas)] \
                    if hechas else []
                partes += [f"{len(imagen)} de imagen fuera (no se pueden ajustar)"] if imagen else []
                if partes:
                    dob = "; ".join(partes)
                    v['subs'].set(dob if v['subs'].get() in ("—", "sin subtítulo") else f"{v['subs'].get()} · {dob}")
            if res['forzados']:
                n, ruta = res['forzados']
                forz = (f"{n} forzados leídos con OCR" if n else "forzados del .srt que ya había") + \
                       f" ({os.path.basename(ruta)}; se puede corregir a mano antes de muxear)"
                v['subs'].set(forz if v['subs'].get() in ("—", "sin subtítulo") else f"{v['subs'].get()} · {forz}")
            elif res['forz_nota'] and not res['forz_vo']:
                v['subs'].set(f"{v['subs'].get()} · forzados: {res['forz_nota']}")
            if res['forz_vo']:
                n, ruta = res['forz_vo']
                fv = (f"{n} forzados de lo que va en VO (traducción automática; {os.path.basename(ruta)}, se puede "
                      "corregir a mano antes de muxear)")
                v['subs'].set(fv if v['subs'].get() in ("—", "sin subtítulo") else f"{v['subs'].get()} · {fv}")
            if res['mux_error']:
                v['mux'].set(f"no se ha podido muxear: {res['mux_error']}")
            elif res['mux']:
                info = res['mux_info'] or ""
                nota = ("ya existía; no se ha tocado" if "ya existía" in info else
                        "con el vídeo adaptado a la velocidad del doblaje" if "original adaptado" in info else "")
                v['mux'].set(os.path.basename(res['mux']) + (f"   ({nota})" if nota else ""))
            if res['tiempo']:
                v['tiempo'].set(res['tiempo'])
            filas = [(c['t'], (c['txt'], c['accion'].capitalize(), f"{c['ms']} ms", c['tipo'], f"{c['suelo']} dB",
                               "⚠ conviene escucharlo" if c['aviso'] else ""),
                      "aviso" if c['aviso'] else ("ok" if c['accion'] == "inserta" else "error"))
                     for c in res['cortes']]
            filas += [(z['t0'], (z['txt'], "Sin corte", "", f"música del doblaje desplazada {z['d']:+.1f} s",
                                 "", "⚠ conviene escucharlo"), "aviso") for z in res['musica']]
            # 0.001: detrás del corte del mismo instante
            filas += [(r['t'] + 0.001, (r['txt'], "Rellena", f"{r['ms']} ms",
                                        f"audio de la RAW {r['o0']}-{r['o1']} ({r['db']:+.1f} dB)",
                                        "", "⚠ escucha las uniones"), "relleno") for r in res['rellenos']]
            for _, valores, tag in sorted(filas, key=lambda f: f[0]):
                self.cortes_tree.insert("", "end", values=valores, tags=(tag,))
            if not filas and res['mapa']:
                self.cortes_tree.insert("", "end", tags=("apagado",), values=(
                    "—", "Sin cortes", "", "el castellano se ha estirado siguiendo la velocidad de la RAW"
                    if res['variable'] else "el doblaje solo necesitaba el desfase inicial"
                    + (" y adaptar la velocidad de la RAW" if res['velocidad'] else ""),
                    "", ""))
            otros = [a for a in res['avisos'] if not a.startswith(("corte ", "relleno "))
                     and "música desplazada" not in a]
            # los que piden revisar, delante y destacados; los demás solo piden escuchar
            otros = (["REVISAR: " + a[len("[revisar] "):] for a in otros if a.startswith("[revisar] ")]
                     + [a for a in otros if not a.startswith("[revisar] ")])
            if res['error']:
                otros.insert(0, res['error'])
            if res['velocidad'] and not res['mux'] and not res['error']:
                # el audio va al tiempo del original adaptado, que solo existe al muxear con el programa (Pequeñas
                # mentiras: muxeado a mano en el Blu-ray a 24 fps, el castellano iba un 4 % más rápido)
                otros.insert(0, "el doblaje va a otra velocidad: este audio solo cuadra con la RAW adaptada, que "
                                "el programa crea al muxear. Marca «Muxear en la RAW» y vuelve a procesar "
                                "(como el audio ya existe, solo muxea). Metido a mano en la RAW tal cual NO cuadra")
            if otros:
                self.otros_avisos.set("⚠ " + "\n⚠ ".join(otros))
        self._fill_log(j)

    def _fill_log(self, j):
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        if j and j.log:
            self.log_text.insert(tk.END, "\n".join(j.log) + "\n")
            self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def _avisar_otro_montaje(self):
        """Al acabar la tanda, en una ventana, los episodios cuyo doblaje parece de otro montaje (pedido del usuario,
        13-12-2026: «con una ventana, mejor que en el log, para que se pueda ver bien»; en Sissi 3 salieron 21 min con el
        audio original y nada lo decía claro). Al final y no a mitad: una ventana abierta pararía la tanda."""
        lista, self.otro_montaje_tanda = self.otro_montaje_tanda, []
        if not lista:
            return
        filas = "\n".join(f"• {j.etiqueta()} · {os.path.basename(j.doblaje or '')}\n   {j.res['otro_montaje']}"
                          for j in lista)
        self._show_warning(
            "Doblaje de otro montaje",
            ("Este doblaje parece" if len(lista) == 1 else f"Estos {len(lista)} doblajes parecen") +
            " de otro montaje de la película: hay escenas con planos que duran distinto que en la RAW, así que el "
            "castellano no puede ir a la par en todo el vídeo.\n\n" + filas +
            "\n\nSe ha guardado igualmente, pero conviene revisarlo antes de usarlo. Lo mejor es buscar un doblaje del "
            "mismo montaje que la RAW.")

    def notify_finished(self, message):
        """Avisa al usuario (sonido + ventana emergente) de que el proceso ha terminado."""
        try:
            self.master.bell()
        except Exception:
            pass
        try:
            self.master.deiconify()
            self.master.lift()
            self.master.focus_force()
        except Exception:
            pass
        try:
            themed_messagebox(self.master, "Proceso finalizado", message, self._get_palette(), buttons="ok")
        except Exception:
            pass

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.progress_queue.get_nowait()
                if kind == "inicio":
                    j, n, total = payload
                    self.actual = payload
                    j.estado, j.log, j.res, j.inicio = "Analizando…", [], None, time.time()
                    self._update_row(j)
                    iid = str(id(j))
                    if self.tree.exists(iid):
                        self.tree.selection_set(iid)
                        self.tree.see(iid)
                    self._mostrar_detalle()
                elif kind == "linea":
                    j, linea = payload
                    j.log.append(linea)
                    etapa = None
                    if linea.startswith("Deriva de velocidad"):
                        etapa = "Montando…"
                    elif linea.startswith("Buscando subtítulos quemados"):
                        etapa = "Forzados…"
                    elif linea.startswith("Sincronizando también la pista"):
                        etapa = "Otras pistas…"
                    elif linea.startswith("Verificación"):
                        etapa = "Codificando…"
                    elif linea.startswith("Guardado") and j.sub:
                        etapa = "Subtítulos…"
                    elif linea.startswith("Uniones con Whisper: escuchando"):
                        etapa = "Comprobando uniones…"     # (unos minutos: si no, seguía «Codificando…»)
                    elif linea.startswith("Muxeando en"):
                        etapa = "Muxeando…"
                    if etapa:
                        j.estado = etapa
                        self._update_row(j)
                        if self._selected_one() is j:
                            self.detalle_titulo.set(f"{j.etiqueta()} · {j.texto_estado()}")
                    if self._selected_one() is j:
                        self.log_text.config(state=tk.NORMAL)
                        self.log_text.insert(tk.END, linea + "\n")
                        self.log_text.see(tk.END)
                        self.log_text.config(state=tk.DISABLED)
                elif kind == "pregunta":
                    j, actual, nuevo, caja = payload
                    convertir, todos = self._dialogo_sin_cortes(j, actual, nuevo)
                    if todos:
                        self.respuesta_tanda = convertir
                    caja["convertir"] = convertir
                    caja["evento"].set()
                elif kind == "fin":
                    j, estado, lineas, salida = payload
                    j.estado = estado
                    if lineas is not None:
                        j.log = list(lineas)
                    j.res = leer_informe(j.log) if j.log and estado != "Cancelado" else None
                    if j.res and j.res.get('otro_montaje') and j not in self.otro_montaje_tanda:
                        self.otro_montaje_tanda.append(j)
                    if salida:
                        j.salida = salida
                    self._terminados += 1
                    self.progress['value'] = self._terminados
                    self._update_row(j)
                    if self._selected_one() is j:
                        self._mostrar_detalle()
                elif kind == "done":
                    self.actual = None
                    if self.act is not None:
                        self.act.marcar_ocupado(False)
                    for j in self.trabajos:
                        if j.estado in EN_CURSO:
                            j.estado = None
                            self._update_row(j)
                    self.status_text.set(str(payload))
                    self.start_button.config(state=tk.NORMAL, text="Sincronizar")
                    self.stop_button.config(state=tk.DISABLED)
                    self._mostrar_detalle()
                    self._avisar_otro_montaje()
                    self.notify_finished(str(payload))
        except queue.Empty:
            pass
        if self.actual:
            j, n, total = self.actual
            if j.inicio and j.estado in EN_CURSO:
                s = int(time.time() - j.inicio)
                self.status_text.set(f"Procesando ({n}/{total}): {j.etiqueta()} · {j.estado} · "
                                     f"{s // 60}:{s % 60:02d}")
        self.master.after(150, self._poll_queue)

    def _start_thread(self):
        if self.worker_thread is not None and self.worker_thread.is_alive():
            return
        trabajos = [j for j in self.trabajos
                    if j.procesable() and not ((j.estado or "").startswith("Hecho") or j.estado == "Muxeado")]
        if not trabajos:
            incompletos = sum(1 for j in self.trabajos if not j.procesable())
            self._show_warning("Nada que procesar",
                               "No hay episodios listos: cada fila necesita un doblaje y su RAW (o, para "
                               "solo ajustar un subtítulo, el vídeo y el subtítulo)." +
                               (f"\n\nHay {incompletos} fila(s) incompletas." if incompletos else "") +
                               "\n\nPara rehacer uno ya hecho: clic derecho → «Volver a procesar».")
            return
        self._fin_dependencias_al_abrir()   # (si la comprobación del arranque aún no ha acabado, se espera: 1.4.33)
        missing = [d['label'] for d in DEPENDENCIES + MODULOS
                   if not d.get('opcional') and not self.dependency_status.get(d['key'], {}).get('found')]
        if missing:
            if not self._ask_yesno(
                "Faltan dependencias",
                "Faltan: " + ", ".join(missing) + ".\n¿Quieres continuar de todas formas? (probablemente fallará)"
            ):
                return
        carpeta = self.output_folder.get().strip()
        if carpeta and not os.path.isdir(carpeta):
            self._show_error("Carpeta de salida", f"La carpeta de salida no existe:\n{carpeta}")
            return
        # el idioma del castellano: el del muxeado, que va también en el nombre del audio sincronizado
        idioma = self.mux_idioma.get().strip() or "es-ES"
        if not re.fullmatch(r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*", idioma):
            self._show_error("Idioma", "Usa una etiqueta de idioma como es-ES, es-419, ca-ES o spa.")
            return
        mux = None
        if self.muxear.get():
            mux = (idioma, self.mux_titulo.get().strip() or "Castellano")
            for j in trabajos:          # aquí (hilo de la ventana): lee la plantilla y el título del castellano
                j.plan_mux = self._plan_mux(j)
        self._guardar_ajustes()

        self.stop_event.clear()
        for j in trabajos:
            j.estado = "En cola"
            self._update_row(j)
        self._terminados = 0
        self.otro_montaje_tanda = []
        self.progress.configure(maximum=len(trabajos), value=0)
        self.start_button.config(state=tk.DISABLED, text="Sincronizando…")
        self.stop_button.config(state=tk.NORMAL)
        self.status_text.set(f"Sincronizando {len(trabajos)} episodio(s)...")

        self.worker_thread = threading.Thread(
            target=self._worker,
            args=(trabajos, carpeta, idioma, self.sobrescribir.get(), mux, self.rellenar.get(),
                  (self.mux_idioma.get().strip() or "es-ES") if self.forzados.get() else None,
                  self.decodificar.get(), self.otras_pistas.get(), self.formato.get(), self.estirar_variable.get(),
                  self.limpiar.get(), self.canales.get(), self.kbps.get(), self.forzados_vo.get(),
                  self.cortes_whisper.get(), self.mantener_original.get(), self.solo_video.get(),
                  self.imagen_parcial.get()),
            daemon=True,
        )
        self.respuesta_tanda = None
        if self.act is not None:        # con una tanda en marcha no se actualiza (ni desde otra ventana)
            self.act.marcar_ocupado(True, f"una tanda de {len(trabajos)} episodio(s)")
        self.worker_thread.start()

    def _stop(self):
        self.stop_event.set()
        terminar_proceso_activo()
        self.status_text.set("Deteniendo: se cancela el episodio en curso y se borra lo que llevaba...")

    def _preguntar_sin_cortes(self, j, actual, nuevo):
        """(Hilo de trabajo) El castellano de j no tiene cortes: ¿se convierte a `nuevo` o va intacto (`actual`)?
        Lo pregunta la ventana (o se usa lo elegido para toda la tanda) y aquí se espera la respuesta."""
        if self.respuesta_tanda is not None:
            return self.respuesta_tanda
        caja = {"evento": threading.Event(), "convertir": False}
        self.progress_queue.put(("pregunta", (j, actual, nuevo, caja)))
        while not caja["evento"].wait(0.2):
            if self.stop_event.is_set():
                return False
        return caja["convertir"]

    def _dialogo_sin_cortes(self, j, actual, nuevo):
        """Ventana: dejar intacto el castellano sin cortes o convertirlo. Devuelve (convertir, para toda la tanda)."""
        palette = self._get_palette()
        dialog = tk.Toplevel(self.master)
        dialog.title("Castellano sin cortes")
        dialog.configure(background=palette['bg'])
        dialog.transient(self.master)
        dialog.resizable(False, False)
        res = {"convertir": False}
        todos = tk.BooleanVar(value=False)
        frame = tk.Frame(dialog, background=palette['bg'], padx=25, pady=20)
        frame.pack(fill="both", expand=True)
        tk.Label(frame, background=palette['bg'], foreground=palette['fg'], wraplength=440, justify="left",
                 text=f"{j.etiqueta()}: el castellano no necesita cortes ni rellenos, así que puede ir tal cual, sin "
                      f"recodificar y sin perder nada ({actual}).\n\n¿Lo dejo intacto o lo convierto a {nuevo}?"
                 ).pack(anchor="w", pady=(0, 12))
        ttk.Checkbutton(frame, text="Hacer lo mismo con el resto de esta tanda", variable=todos).pack(anchor="w",
                                                                                                    pady=(0, 15))
        botones = tk.Frame(frame, background=palette['bg'])
        botones.pack()

        def cerrar(convertir):
            res["convertir"] = convertir
            dialog.destroy()

        ttk.Button(botones, text=f"Dejar intacto ({actual})", command=lambda: cerrar(False)).pack(side="left", padx=5)
        ttk.Button(botones, text=f"Convertir a {nuevo}", command=lambda: cerrar(True)).pack(side="left", padx=5)
        dialog.protocol("WM_DELETE_WINDOW", lambda: cerrar(False))
        dialog.update_idletasks()
        try:
            x = self.master.winfo_rootx() + (self.master.winfo_width() // 2) - (dialog.winfo_width() // 2)
            y = self.master.winfo_rooty() + (self.master.winfo_height() // 2) - (dialog.winfo_height() // 2)
            dialog.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        except Exception:
            pass
        dialog.lift()
        self.master.bell()
        dialog.grab_set()
        dialog.wait_window()
        return res["convertir"], todos.get()

    # ------------------------------------------------------------------
    def _ejecutar(self, cmd, j, entorno):
        """(Hilo de trabajo) Lanza el script, pasa cada línea a la ventana y contesta sus preguntas. (líneas, código)."""
        lineas = []
        try:
            proceso = open_subprocess(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, bufsize=1, env=entorno)
            _registrar_proceso_activo(proceso)
            try:
                for linea in iter(proceso.stdout.readline, ''):
                    linea = linea.rstrip("\r\n")
                    if linea.startswith(sd.PREGUNTA_SIN_CORTES):
                        # sin cortes: ¿intacto o al formato elegido? Se pregunta en la ventana y se contesta
                        actual, _, nuevo = linea[len(sd.PREGUNTA_SIN_CORTES):].partition("|")
                        convertir = self._preguntar_sin_cortes(j, actual, nuevo)
                        try:
                            proceso.stdin.write(("convertir" if convertir else "intacto") + "\n")
                            proceso.stdin.flush()
                        except OSError:
                            pass
                        continue
                    lineas.append(linea)
                    self.progress_queue.put(("linea", (j, linea)))
                codigo = proceso.wait()
            finally:
                _limpiar_proceso_activo()
                try:
                    proceso.stdin.close()
                except OSError:
                    pass
        except OSError as e:
            lineas.append(f"ERROR: no se pudo lanzar el análisis: {e}")
            codigo = -1
        return lineas, codigo

    def _solo_subs(self, j, carpeta, idioma, sobrescribir, mux, entorno, solo_video=False):
        """(Hilo de trabajo) Una fila de solo subtítulos: el subtítulo ajustado al vídeo, que ya está hecho, comparándolo
        con su voz, y, si se muxea, un MKV nuevo con él (el vídeo de partida no se toca). Devuelve cómo ha ido:
        "hecho", "avisos", "error", "existe" o "cancelado", y si se ha muxeado.
        solo_video: tras muxear y verificar el MKV, se borran los auxiliares (--solo-video)."""
        salida = sd.ruta_subs_solo(j.original, idioma, carpeta or None)
        informe = os.path.splitext(salida)[0] + "_informe.txt"
        mkv = sd.ruta_mux(j.original, carpeta or None, "con subtítulos") if mux else None
        hacer_mux = bool(mkv and not os.path.exists(mkv))
        if solo_video and mkv and not hacer_mux:     # (con --solo-video lo único que queda es el MKV)
            lineas = leer_lineas(informe) + [f"Ya existe el vídeo muxeado, no se toca: {mkv}"]
            self.progress_queue.put(("fin", (j, "Ya existe", lineas, mkv)))
            return "existe", False
        # hecho: el subtítulo o, si se muxea, el vídeo con él (al muxear no se deja copia del subtítulo)
        if os.path.exists(salida) or (mkv and not hacer_mux):
            if not sobrescribir:
                lineas = leer_lineas(informe) + ([f"Ya existe el vídeo muxeado, no se toca: {mkv}"] if mkv else [])
                self.progress_queue.put(("fin", (j, "Ya existe", lineas, salida)))
                return "existe", False
            borrar((salida, informe))
        self.en_curso_salidas = [salida, informe] + ([mkv] if hacer_mux else [])
        cmd = [python_analisis(), SCRIPT, "--solo-subs", j.original, "--subs", j.sub, "-o", salida, "--idioma", idioma]
        if hacer_mux:
            cmd += (["--solo-video"] if solo_video else []) + ["--muxear", mkv, "--mux-idioma", mux[0],
                                                                "--mux-titulo", mux[1]]
        lineas, codigo = self._ejecutar(cmd, j, entorno)
        if self.stop_event.is_set():
            borrar(self.en_curso_salidas)
            self.en_curso_salidas = []
            lineas.append("Cancelado por el usuario; se han borrado los archivos a medias.")
            self.progress_queue.put(("fin", (j, "Cancelado", lineas, None)))
            return "cancelado", False
        self.en_curso_salidas = []
        res = leer_informe(lineas)
        final = res['solo_video'] if res['solo_video'] and os.path.isfile(res['solo_video']) else None
        muxeado = bool(hacer_mux and os.path.exists(mkv) and not res['mux_error'])
        if codigo != 0 or res['error'] or not (final or os.path.exists(salida) or muxeado):
            if not res['error']:
                lineas.append(f"ERROR: el análisis terminó con código {codigo}")
            borrar((salida, informe) + ((mkv,) if hacer_mux else ()))
            self.progress_queue.put(("fin", (j, "Error", lineas, None)))
            return "error", False
        if mkv and not hacer_mux:
            lineas.append(f"Ya existe el vídeo muxeado, no se toca: {mkv}")
        estado = "Hecho" + texto_avisos(res)
        if res['mux_error']:
            estado += " · sin muxear"
        self.progress_queue.put(("fin", (j, estado, lineas, final or salida)))
        return ("avisos" if res['avisos'] else "hecho"), muxeado

    def _worker(self, *args):
        """(Hilo de trabajo) La tanda (_tanda). Pase lo que pase, la ventana recibe «done»: si el hilo muriera sin
        avisar, se quedaría en «Analizando…» con el botón de empezar bloqueado (así se veía el fallo del 23-10-2026)."""
        try:
            self._tanda(*args)
        except Exception as e:
            import traceback
            donde = traceback.extract_tb(e.__traceback__)[-1]
            self.progress_queue.put(("done", f"Proceso parado por un fallo interno de la GUI: {type(e).__name__}: {e} "
                                             f"[{donde.name}, línea {donde.lineno}]."))

    def _tanda(self, trabajos, carpeta, idioma, sobrescribir, mux=None, rellenar=True, forzados=None, deco="cpu",
               otras_pistas=True, formato="flac", estirar=False, limpiar=False, canales="igual", kbps="",
               forzados_vo=False, cortes_whisper=False, mantener_original=False, solo_video=False,
               imagen_parcial=False):
        """mux: (idioma, título) para meter el audio en el vídeo original, o None.
        imagen_parcial: con guía, la imagen solo se lee donde hace falta (--imagen-parcial).
        mantener_original: el vídeo original no se toca; el doblaje va a su reloj (--mantener-original).
        solo_video: al muxear, se verifica el MKV y se borran los auxiliares (--solo-video).
        rellenar: lo que le falte al doblaje se rellena con el audio original.
        forzados: idioma con el que leer (OCR) los forzados quemados en la imagen del doblaje, o None.
        deco: con qué se decodifica el vídeo (clave de sd.DECODIFICADORES).
        otras_pistas: las demás pistas dobladas del doblaje se sincronizan y muxean también.
        formato: el del audio doblado si hay que recodificarlo (clave de FORMATOS_AUDIO); sin cortes, se pregunta.
        estirar: si la velocidad del doblaje varía (VHS), se estira el castellano en vez de cortarlo.
        limpiar: el castellano se limpia del ruido de la cinta (VHS) antes de montarlo.
        canales: los del audio doblado (clave de CANALES_AUDIO). kbps: sus kb/s ("" = automáticos; no en FLAC).
        forzados_vo: lo que va con el audio de la RAW, transcrito y traducido en _forzados.srt (forzados_vo).
        cortes_whisper: los recortes y las uniones, comprobados con Whisper (--cortes-whisper)."""
        if formato == "original":       # conserva los canales y los kb/s de cada pista
            canales, kbps = "igual", ""
        total = len(trabajos)
        hechos = con_avisos = errores = saltados = muxeados = 0
        # SYNC_MASTER_VENTANA: el motor apunta en el informe si esta ventana es de otra versión que él
        entorno = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", SYNC_MASTER_VENTANA=VERSION)

        for n, j in enumerate(trabajos, 1):
            if self.stop_event.is_set():
                break
            if j.quitado:
                continue
            self.progress_queue.put(("inicio", (j, n, total)))
            # un fallo inesperado en un episodio no para la tanda: su fila queda en error con el motivo y se sigue
            # (el 23-10-2026 un fallo así, sin avisar, dejó sin hacer todos los de «solo subtítulos» tras el primero)
            try:
                if j.solo_subs():
                    como, muxeado = self._solo_subs(j, carpeta, idioma, sobrescribir, mux, entorno, solo_video)
                    if como == "cancelado":
                        break
                    hechos += como in ("hecho", "avisos")
                    con_avisos += como == "avisos"
                    errores += como == "error"
                    saltados += como == "existe"
                    muxeados += muxeado
                    continue
                try:
                    salida = sd.ruta_salida(j.doblaje, idioma, carpeta or None)
                except Exception as e:
                    self.progress_queue.put(("fin", (j, "Error", [f"ERROR: no se pudo leer el doblaje: {e}"], None)))
                    errores += 1
                    continue
                base = os.path.splitext(salida)[0]
                sub_out = base + ".srt" if j.sub else None
                informe = base + "_informe.txt"
                forz_out = sd.ruta_forzados(salida) if forzados or forzados_vo else None
                try:                # subtítulos de texto que trae el doblaje: se ajustan en _sub1.srt, _sub2.ass...
                    subs_dob = [sd.ruta_sub_doblaje(salida, s) for s in sd.pistas_sub_doblaje(j.doblaje) if s["ext"]]
                except Exception:
                    subs_dob = []
                try:                # las otras pistas de audio que pueden salir (_pista2_[cat].eac3...)
                    pistas_extra = [sd.ruta_pista_extra(salida, s) for s in sd.pistas_audio(j.doblaje)]
                except Exception:
                    pistas_extra = []
                subs_dob += pistas_extra        # se tratan igual: se respetan las de antes, se borran las de ahora
                # el .mkv final nunca se sobrescribe: puede ser uno que hayas muxeado tú
                mkv = sd.ruta_mux(j.original, carpeta or None, mux[1], j.plan_mux) if mux else None
                hacer_mux = bool(mkv and not os.path.exists(mkv))
                solo_mux = False
                if solo_video and mkv and not hacer_mux:
                    # con --solo-video los auxiliares ya no están: el trabajo hecho es el MKV
                    lineas = leer_lineas(informe) + [f"Ya existe el vídeo muxeado, no se toca: {mkv}"]
                    self.progress_queue.put(("fin", (j, "Ya existe", lineas, mkv)))
                    saltados += 1
                    continue
                if any(x and os.path.exists(x) for x in (salida, sub_out)):
                    if not sobrescribir:
                        if not (hacer_mux and os.path.exists(salida)):
                            lineas = leer_lineas(informe)
                            if mkv and not hacer_mux:
                                lineas.append(f"Ya existe el vídeo muxeado, no se toca: {mkv}")
                            self.progress_queue.put(("fin", (j, "Ya existe", lineas, salida)))
                            saltados += 1
                            continue
                        if sd.leer_mapa(salida) and sub_out and not os.path.exists(sub_out):
                            # al muxear no se deja copia del subtítulo ajustado: sin él el vídeo iría sin subtítulo, y
                            # rehacerlo con el mapa no averigua para qué versión estaba hecho (eso lo hacen las voces)
                            self.progress_queue.put(("linea", (j, "El subtítulo ajustado ya no está (al muxear no se "
                                                                  "deja copia): se vuelve a sincronizar para meterlo")))
                            borrar((salida, informe))
                        elif sd.leer_mapa(salida):
                            solo_mux = True     # el audio ya está: solo falta meterlo en el vídeo
                        else:
                            # sin su informe no se sabe la velocidad ni los cortes: muxearlo así podía dejarlo desfasado
                            # (Pequeñas mentiras: borrado el informe, el original no se habría adaptado a 25 fps)
                            self.progress_queue.put(("linea", (j, "Falta el informe del audio sincronizado (guarda la "
                                                                  "velocidad y los cortes): se vuelve a sincronizar")))
                            borrar((salida,))
                    else:
                        borrar((salida, sub_out, informe, forz_out) + tuple(subs_dob))
                self.en_curso_salidas = [] if solo_mux else [x for x in (salida, sub_out, informe) if x]
                # los forzados y subtítulos de antes (quizá corregidos a mano) se respetan; los que se creen ahora, no
                forz_nuevo = bool(forz_out and not os.path.exists(forz_out))
                if forz_nuevo:
                    self.en_curso_salidas.append(forz_out)
                subs_nuevos = [x for x in subs_dob if not os.path.exists(x)]
                self.en_curso_salidas += subs_nuevos
                if hacer_mux:
                    self.en_curso_salidas.append(mkv)

                cmd = [python_analisis(), SCRIPT, j.doblaje, j.original, "-o", salida]
                if solo_mux:
                    cmd += ["--solo-muxear"]
                else:
                    if j.sub:
                        cmd += ["--subs", j.sub]
                    if not rellenar:
                        cmd += ["--sin-relleno-original"]
                    cmd += ["--formato", formato if formato in FORMATOS_AUDIO else "flac", "--sin-cortes", "preguntar"]
                    if canales == "2.0":
                        cmd += ["--canales", "2.0"]
                    if str(kbps).isdigit() and formato in getattr(sd, "KBPS_ELEGIBLES", {}):
                        cmd += ["--kbps", str(kbps)]
                    if estirar:
                        cmd += ["--estirar-variable"]
                    if limpiar:
                        cmd += ["--limpiar"]
                    if cortes_whisper:
                        cmd += ["--cortes-whisper"]
                    if imagen_parcial:
                        cmd += ["--imagen-parcial"]
                    if j.correcciones:
                        cmd += ["--correcciones", j.correcciones]
                if forzados:                # el idioma del OCR es el de la pista muxeada
                    cmd += ["--forzados", "--mux-idioma", forzados]
                if forzados_vo:
                    cmd += ["--forzados-vo"]
                if deco != "cpu" and deco in sd.DECODIFICADORES:
                    cmd += ["--decodificar", deco]
                if not otras_pistas:
                    cmd += ["--solo-pista-principal"]
                if mantener_original:
                    cmd += ["--mantener-original"]
                if hacer_mux:
                    if solo_video:
                        cmd += ["--solo-video"]
                    cmd += ["--muxear", mkv, "--mux-idioma", mux[0], "--mux-titulo", mux[1]]
                    if j.plan_mux:          # sin él, el script copia el título del castellano si lo tiene
                        cmd += ["--titulo-video", j.plan_mux]
                # (con --solo-video el informe se borra al acabar: lo de antes se lee ya)
                informe_previo = leer_lineas(informe) if solo_mux else []
                lineas, codigo = self._ejecutar(cmd, j, entorno)

                if self.stop_event.is_set():
                    borrar(self.en_curso_salidas)
                    self.en_curso_salidas = []
                    lineas.append("Cancelado por el usuario; se han borrado los archivos a medias.")
                    self.progress_queue.put(("fin", (j, "Cancelado", lineas, None)))
                    break
                self.en_curso_salidas = []

                if solo_mux:
                    # el informe ya lleva la línea del muxeado si ha ido bien (la añade el script)
                    res = leer_informe(lineas)
                    final = res['solo_video'] if res['solo_video'] and os.path.isfile(res['solo_video']) else None
                    previo = leer_lineas(informe) if os.path.exists(informe) else list(informe_previo)
                    if not any(RE_MUX.match(x) for x in previo):     # sin informe (audio hecho fuera)
                        previo += [x for x in lineas if RE_MUX.match(x)]
                    if final:       # lo de la limpieza (--solo-video), que el informe borrado ya no lleva
                        previo += [x for x in lineas if x.startswith(("Limpieza: ", "Vídeo final verificado: ",
                                                                      "Aviso: "))]
                    if codigo != 0 or res['error'] or res['mux_error']:
                        previo.append(f"No se pudo muxear: {res['mux_error'] or res['error'] or codigo}")
                        self.progress_queue.put(("fin", (j, "Sin muxear", previo, salida)))
                        errores += 1
                    else:
                        self.progress_queue.put(("fin", (j, "Muxeado", previo, final or salida)))
                        muxeados += 1
                    continue

                res = leer_informe(lineas)
                final = res['solo_video'] if res['solo_video'] and os.path.isfile(res['solo_video']) else None
                if codigo != 0 or res['error'] or not (final or os.path.exists(salida)):
                    if not res['error']:
                        lineas.append(f"ERROR: el análisis terminó con código {codigo}")
                    borrar((salida, sub_out, informe) + ((forz_out,) if forz_nuevo else ()) + tuple(subs_nuevos))
                    if hacer_mux:
                        borrar((mkv,))
                    self.progress_queue.put(("fin", (j, "Error", lineas, None)))
                    errores += 1
                    continue
                if mkv and not hacer_mux:
                    lineas.append(f"Ya existe el vídeo muxeado, no se toca: {mkv}")
                if res['avisos']:
                    estado = "Hecho" + texto_avisos(res)
                    con_avisos += 1
                else:
                    estado = "Hecho"
                if res['mux_error']:
                    estado += " · sin muxear"
                elif hacer_mux:
                    muxeados += 1
                hechos += 1
                self.progress_queue.put(("fin", (j, estado, lineas, final or salida)))
            except Exception as e:
                import traceback
                donde = traceback.extract_tb(e.__traceback__)[-1]
                self.en_curso_salidas = []
                self.progress_queue.put(("fin", (j, "Error", [f"ERROR interno de la GUI: {type(e).__name__}: {e} "
                                                              f"[{donde.name}, línea {donde.lineno}]"], None)))
                errores += 1

        partes = [f"{hechos}/{total} episodio(s) sincronizados"]
        if muxeados:
            partes.append(f"{muxeados} muxeado(s) en su RAW")
        if con_avisos:
            partes.append(f"{con_avisos} con avisos (en naranja: conviene escuchar esos puntos)")
        if saltados:
            partes.append(f"{saltados} ya existían (marca «Sobrescribir» para rehacerlos)")
        if errores:
            partes.append(f"{errores} con error")
        if self.stop_event.is_set():
            partes.append("detenido por el usuario")
        self.progress_queue.put(("done", "Proceso terminado: " + ", ".join(partes) + "."))


def primera_ejecucion():
    """Este Python no tiene numpy/scipy: se ofrece descargarlos (y ffmpeg si falta) y se relanza."""
    root = tk.Tk()
    poner_icono(root)
    tareas = [("Instalando numpy y scipy...", instalar_modulos)]
    if not ffmpeg_disponible():
        tareas.append(("Descargando ffmpeg...", instalar_ffmpeg))

    def fin(ok):
        if ok and os.path.exists(VENV_PYW):
            subprocess.Popen([VENV_PYW, os.path.abspath(__file__)] + sys.argv[1:],
                             env=dict(os.environ, SINCRO_GUI_RELANZADA="1"))
        elif ok is None:
            messagebox.showinfo("Sync Master",
                                "Sin numpy y scipy el programa no puede analizar el audio.\n"
                                "La próxima vez que lo abras se volverá a ofrecer la descarga.")

    Instalador(root, mensaje_componentes(True, len(tareas) > 1), tareas, LIGHT_PALETTE, fin)
    root.mainloop()


def id_de_aplicacion():
    """Antes de abrir ninguna ventana: sin esto, Windows agrupa la ventana con las de Python y en la barra de tareas
    sale el icono de Python en vez del del programa."""
    if os.name == "nt":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(ID_APLICACION)
        except (AttributeError, OSError):
            pass


def poner_icono(root):
    """El icono para esta ventana y las que se abran después (diálogos, actualización)."""
    try:
        root.iconbitmap(default=ICONO)
    except tk.TclError:
        pass


def main():
    id_de_aplicacion()
    if sd is None:
        primera_ejecucion()
        return
    dnd = False
    root = None
    if TkinterDnD is not None:
        try:
            root = TkinterDnD.Tk()
            dnd = True
        except Exception:
            root = None
    if root is None:
        root = tk.Tk()
    poner_icono(root)
    app = App(root, dnd=dnd)
    root.protocol("WM_DELETE_WINDOW", lambda: on_closing(root, app))
    if len(sys.argv) > 1:       # archivos soltados sobre el acceso directo
        root.after(300, lambda: app._add_paths(sys.argv[1:]))
    root.mainloop()


if __name__ == "__main__":
    main()

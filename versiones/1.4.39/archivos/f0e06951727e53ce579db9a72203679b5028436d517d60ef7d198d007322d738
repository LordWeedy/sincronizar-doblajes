#!/usr/bin/env python3
"""
sincronizar_doblaje.py - Sincroniza una pista doblada con la pista original de un vídeo.

Se guía por la música y los efectos (canal lateral L-R, donde casi no hay diálogo),
no por el diálogo. Detecta dónde cambia el desfase (cortinillas en negro, cortes de
escena con frames de más o de menos), corta en el punto más silencioso del doblaje,
inserta relleno (silencio o el propio ruido de fondo del doblaje) o recorta y aplica el
retraso que tenga la pista original dentro de su MKV, de modo que el resultado se muxea
con delay 0. Si el doblaje va a otra velocidad (PAL, 23,976 frente a 24, el reloj de una
grabación), el doblaje no se estira: se adapta el original al muxear.

Si el doblaje se mezcló con otra música u otras risas y su audio apenas se parece al original,
y los dos archivos son vídeos, se mide con los cambios de plano (iguales en las dos versiones):
precisión de fotograma, y el audio queda como iba con su propio vídeo.

Uso:
  python sincronizar_doblaje.py DOBLAJE ORIGINAL [-o SALIDA] [--subs SUBTITULO.srt]
                                [--pista N] [--guia N] [--pista-original N] [--medir auto|audio|video]
  python sincronizar_doblaje.py --lote CARPETA_DOBLAJES CARPETA_ORIGINALES

ORIGINAL puede ser el MKV (se usa su versión original: si trae varias pistas, la del idioma que
también está en el doblaje, o la primera; y su retraso) o un audio suelto.
DOBLAJE puede ser un audio o un vídeo. Si trae varias pistas y una de ellas es la versión
original (ripeos duales; se sabe por el idioma o, si no lo tiene, por el parecido), se usa de
guía: se mide con ella, que coincide casi exactamente con el original, y los cortes se aplican
a la pista doblada (la del idioma del muxeado, si hay varias).
En modo lote se emparejan por episodio (6x05 <-> S06E05) y no se sobrescribe nada que exista.
Los subtítulos (el .srt suelto y los de texto que traiga el doblaje) pueden estar hechos para el
doblaje, para el original o para otra versión (otra velocidad, otro desfase, otro montaje): se
averigua comparando cuándo hay subtítulo con cuándo se habla en cada uno, se corrigen sus erratas
de tiempos (cifras mal tecleadas, duraciones imposibles, solapes, bloques desplazados) y se llevan
al resultado. En modo lote se usa el .srt que tenga el mismo nombre que el MKV. Se guardan junto
al audio sincronizado con su mismo nombre.
Con --limpiar (doblajes de VHS), la pista que se sincroniza se limpia al cargarla para montarla (limpiar_vhs.py, en
esta misma carpeta): continua, cortes de la captura, chasquidos, zumbido y siseo; los silencios de los cortes y el
relleno con el original ya se buscan en el audio limpio.
Con --forzados-vo, lo que va con el audio original y lleva voz se transcribe con Whisper y se traduce al castellano en
_forzados.srt (forzados_vo.py, en esta misma carpeta; opcional: faster-whisper y sentencepiece).
Requiere ffmpeg/ffprobe en el PATH y numpy + scipy.
"""
import argparse, atexit, base64, difflib, functools, gc, glob, hashlib, importlib.util, inspect, json, os, re, shutil, \
    subprocess, sys, tempfile, threading, time
from collections import Counter, deque
from contextlib import contextmanager
from contextvars import ContextVar
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import numpy as np
import limpiar_vhs
import forzados_vo

# (1.4.33, el usuario: «tarda un rato en iniciarse el programa») scipy se carga la primera vez que se usa, no al importar
# el motor: la ventana lo importa por sus utilidades (nombres, informes, versiones) y no analiza nada (el análisis va en
# otro proceso), y cargar scipy.signal y scipy.ndimage le costaba 2 s al abrir, y más de 8 s con el disco frío. El
# análisis lo carga en cuanto lo necesita: el mismo trabajo, en otro momento, y las mismas funciones.
_SCIPY = {}


def _scipy(modulo):
    m = _SCIPY.get(modulo)
    if m is None:
        m = _SCIPY[modulo] = importlib.import_module(modulo)
    return m


def _de_scipy(modulo, nombre):
    def funcion(*args, **kwargs):
        return getattr(_scipy(modulo), nombre)(*args, **kwargs)
    funcion.__name__ = funcion.__qualname__ = nombre
    funcion.__doc__ = f"{modulo}.{nombre} (scipy se carga la primera vez que se usa)"
    return funcion


class _ModuloScipy:
    """Un módulo de scipy que se carga la primera vez que se usa algo suyo."""
    def __init__(self, modulo):
        self._modulo = modulo

    def __getattr__(self, nombre):
        return getattr(_scipy(self._modulo), nombre)


binary_dilation, gaussian_filter1d, label, maximum_filter, median_filter, uniform_filter1d, zoom = (
    _de_scipy("scipy.ndimage", n) for n in ("binary_dilation", "gaussian_filter1d", "label", "maximum_filter",
                                             "median_filter", "uniform_filter1d", "zoom"))
butter, fftconvolve, resample_poly, sosfilt, sosfiltfilt = (
    _de_scipy("scipy.signal", n) for n in ("butter", "fftconvolve", "resample_poly", "sosfilt", "sosfiltfilt"))
sp_fft = _ModuloScipy("scipy.fft")

VERSION = '1.4.39'


def _version_programa():
    """La versión del código que hace el trabajo. En la copia de desarrollo (la de siempre con la herramienta de
    publicar al lado, o el src\\ de un clon de git) el número no cambia hasta publicar: va también la fecha del código
    (la del .py del programa más reciente)."""
    aqui = os.path.dirname(os.path.realpath(__file__))
    v = VERSION
    if os.path.isfile(os.path.join(aqui, "publicacion", "publicar_version.py")) or \
            os.path.exists(os.path.join(os.path.dirname(aqui), ".git")):
        try:
            v += " · desarrollo, código del " + time.strftime("%d-%m-%Y %H:%M", time.localtime(max(
                os.path.getmtime(f) for f in glob.glob(os.path.join(aqui, "*.py"))
                if not os.path.basename(f).startswith("probar_"))))
        except (OSError, ValueError):
            pass
    return v


# (27-11-2026, pedido del usuario: «igual estoy mandando informes de cosas que o bien se han corregido o bien se han
# estropeado») la primera línea de cada informe y diagnóstico dice con qué versión se hizo. Se mira al cargar: es la del
# código que se ejecuta aunque luego cambie el de la carpeta. La ventana la usa en su título.
VERSION_PROGRAMA = _version_programa()


# (27-11-2026) Con numpy 1, en Windows, los enteros de np.arange son de 32 bits y desbordan: los golpes de los efectos
# reventaban a partir de 5,6 min de audio, al final de la tanda (Sissi 1955, 106 min: se perdió entera). El usuario
# prefiere avisar de por qué falla y cómo actualizarlo a adaptar el programa a numpy 1: se avisa al empezar (el motor no
# empieza; la ventana lo dice al abrir). No al importar: el actualizador importa el motor para ver que la versión carga
NUMPY_MIN = 2


def numpy_viejo(version=None, python=None):
    """Si el numpy de este Python es anterior a NUMPY_MIN, el aviso (por qué falla y cómo actualizarlo); si no, None."""
    version = version or np.__version__
    try:
        mayor = int(re.match(r"\d+", version).group())
    except (AttributeError, TypeError, ValueError):
        return None
    if mayor >= NUMPY_MIN:
        return None
    return (f"numpy {version} es demasiado viejo: el programa necesita numpy {NUMPY_MIN} o posterior. Con numpy {mayor}, "
            "en episodios y películas de más de unos 5 minutos el análisis puede fallar al final y perderse la tanda "
            "entera. Para actualizarlo (junto con scipy, que tiene que ir con él), en una consola:\n"
            f"  \"{python or sys.executable}\" -m pip install --upgrade numpy scipy")


def scipy_mediana_rota(python=None):
    """Si el filtro de mediana de este scipy falla, el aviso (por qué y cómo actualizarlo); si no, None. SciPy 1.15.1
    (12-12-2026, el Python del sistema del usuario) daba un resultado distinto en cada llamada, y en float32 ni siquiera
    la mediana: el programa la usa al leer la imagen y al limpiar el ruido de la cinta. Se comprueba el resultado, no la
    versión: un vector fijo, varias veces, frente a la mediana exacta (unos 20 ms)."""
    rng = np.random.default_rng(0)
    for tipo in (np.float32, np.float64):
        v = rng.standard_normal(16385).astype(tipo)
        exacta = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(v, 20, mode="edge"), 41), axis=1)
        for _ in range(8):
            if not np.allclose(median_filter(v, size=41, mode="nearest"), exacta, rtol=0, atol=1e-6):
                import scipy
                return (f"scipy {scipy.__version__} tiene un fallo en el filtro de mediana: da un resultado distinto "
                        "cada vez, y a veces equivocado. El programa lo usa al leer la imagen y al limpiar el ruido de "
                        "la cinta, así que los resultados no serían fiables. Para actualizarlo, en una consola:\n"
                        f"  \"{python or sys.executable}\" -m pip install --upgrade scipy")
    return None


def linea_version(que="hecho"):
    """«Sync Master versión X · hecho el D a las H». Si la ventana que lo lanzó es de otra versión (se actualizó la
    carpeta con ella abierta: su código sigue siendo el de antes), también se dice."""
    ventana = os.environ.get("SYNC_MASTER_VENTANA", "")
    otra = f" (la ventana es de la {ventana}: ciérrala y vuelve a abrirla)" if ventana and ventana != VERSION else ""
    return f"Sync Master versión {VERSION_PROGRAMA}{otra} · {que} el {time.strftime('%d-%m-%Y a las %H:%M')}"


# Una copia de cada informe en la carpeta «Informes» del programa (pedido del usuario, 1.4.39): el que se deja junto al
# audio se borra con él, y el de un montaje que falla no llegaba a escribirse; sin ellos no se puede comparar un episodio con
# otro ni saber qué pasó. Con la fecha y la hora en el nombre (rehacer un episodio no pisa el de antes), línea a línea (si se
# cancela o se cuelga, queda lo que llevaba) y solo en este equipo: no se envía a ningún sitio y el actualizador no la toca.
# Que no se pueda escribir (carpeta protegida, disco lleno) no estropea el montaje. SYNC_MASTER_INFORMES: otra carpeta, o
# vacía para no guardarlas (las pruebas)
_COPIA_INFORME = [None]


def empezar_copia_informe(es_path):
    """Empieza la copia del informe de este doblaje; lo que se diga después se añade con anotar_copia_informe."""
    _COPIA_INFORME[0] = None
    carpeta = os.environ.get("SYNC_MASTER_INFORMES")
    if carpeta == "":
        return
    try:
        carpeta = carpeta or os.path.join(os.path.dirname(os.path.abspath(__file__)), "Informes")
        os.makedirs(carpeta, exist_ok=True)
        nombre = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", os.path.splitext(os.path.basename(es_path))[0])[:100].strip(" .")
        base = os.path.join(carpeta, f"{time.strftime('%Y-%m-%d %H.%M.%S')} {nombre}")
        for n in range(1, 20):
            ruta = base + (f" ({n})" if n > 1 else "") + ".txt"
            try:
                open(ruta, "x", encoding="utf-8").close()
            except FileExistsError:
                continue
            _COPIA_INFORME[0] = ruta
            return
    except OSError:
        pass


def anotar_copia_informe(linea):
    if _COPIA_INFORME[0] is None:
        return
    try:
        with open(_COPIA_INFORME[0], "a", encoding="utf-8") as f:
            f.write(f"{linea}\n")
    except OSError:
        _COPIA_INFORME[0] = None


AR = 8000            # frecuencia de análisis
MIN_JUMP = 0.060     # saltos menores se ignoran (~1,5 frames PAL)
# Las tareas independientes (los dos vídeos, las velocidades candidatas, las dos señales del seguimiento, los tramos
# de Viterbi) van en hilos: las correlaciones de numpy/scipy y los ffmpeg sueltan el GIL. Pedido del usuario
# (13-10-2026: usaba un 30-40 % de un i5 de 4 núcleos); medido en su equipo: 1,7-3 veces más rápido cada tarea y
# los mismos resultados.
HILOS = max(1, min(4, os.cpu_count() or 1))


def en_paralelo(funcion, elementos, hilos=HILOS):
    """[funcion(x) for x in elementos], repartido en hilos y en el mismo orden."""
    elementos = list(elementos)
    if hilos <= 1 or len(elementos) <= 1:
        return [funcion(x) for x in elementos]
    with ThreadPoolExecutor(min(hilos, len(elementos))) as ex:
        return list(ex.map(funcion, elementos))
MIN_SEG = 5.0        # segmentos más cortos se consideran ruido del detector
PEN = 3.0            # penalización Viterbi por cambiar de nivel
MAX_EXC = 60.0       # un desfase que se aparta más de MIN_EXC y vuelve al de antes en menos de
MIN_EXC = 0.5        # MAX_EXC segundos es música recolocada en la mezcla del doblaje, no montaje
FADE_S = 0.008
AUDIO_EXT = (".ac3", ".eac3", ".dts", ".flac", ".wav", ".mka", ".aac", ".m4a", ".mp3", ".thd")
# las lecturas con ffprobe/ffmpeg no abren ventana de consola cuando se lanza desde la GUI
SIN_VENTANA = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
# ffmpeg descargado por la GUI en la primera ejecución (carpeta "ffmpeg" junto a este script)
FFMPEG_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ffmpeg")
if os.path.isfile(os.path.join(FFMPEG_LOCAL, "ffmpeg.exe")) and FFMPEG_LOCAL not in os.environ.get("PATH", ""):
    os.environ["PATH"] = FFMPEG_LOCAL + os.pathsep + os.environ.get("PATH", "")

if sys.stdout is not None:          # con pythonw (la GUI) no hay consola
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------- E/S

def pistas_audio(path):
    """Pistas de audio del archivo; '_n' es su número entre las pistas de audio (1, 2...)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=index,codec_type,codec_name,profile,start_time,channels,channel_layout,bit_rate,"
                        "sample_rate,sample_fmt,bits_per_sample,bits_per_raw_sample:stream_side_data"
                        ":stream_tags=language,title", "-of", "json", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, **SIN_VENTANA)
    st = [s for s in json.loads(r.stdout)["streams"] if s["codec_type"] == "audio"]
    for n, s in enumerate(st, 1):
        s["_n"] = n
    return st


def probe_audio(path, n=0):
    st = pistas_audio(path)
    if not st:
        raise RuntimeError(f"no hay audio en {path}")
    if n >= len(st):
        raise RuntimeError(f"{os.path.basename(path)} solo tiene {len(st)} pista(s) de audio")
    return st[n]


def titulo_pista(s):
    return ((s.get("tags") or {}).get("title") or "").strip()


def describir_pista(s):
    idioma, titulo = (s.get("tags") or {}).get("language"), titulo_pista(s)
    return (f"{s['_n']}: {s['codec_name']} {s.get('channels')}ch" + (f" [{idioma}]" if idioma else "")
            + (f" «{titulo}»" if titulo else ""))


# el título de una pista que dice que es la versión original, o que no lo es (doblaje, voces superpuestas —MVO, DVO,
# AVO, las de las ediciones rusas y ucranianas—, comentarios)
TITULO_ORIGINAL = re.compile(r"\boriginal\b|\bv\.?\s?o\b\.?|\bversi[oó]n original|\bo\.?v\b\.?", re.I)
TITULO_DOBLADA = re.compile(r"\b[mdapl]vo\b|voice.?over|\bdub|doblaj|\bcomment|comentari|multi.?voice|закадров|"
                            r"дубляж|дубльован|многоголос|багатоголос", re.I)


ISO_2 = {"es": "spa", "en": "eng", "ca": "cat", "gl": "glg", "eu": "baq", "fr": "fre", "de": "ger", "it": "ita",
         "pt": "por", "ja": "jpn", "da": "dan", "sv": "swe", "no": "nor", "nb": "nor", "nn": "nor", "fi": "fin",
         "nl": "dut", "pl": "pol", "ru": "rus", "zh": "chi", "ko": "kor", "cs": "cze", "hu": "hun", "el": "gre",
         "tr": "tur", "ar": "ara", "he": "heb", "hi": "hin", "ro": "rum", "uk": "ukr"}
ISO_B = {"fra": "fre", "deu": "ger", "nld": "dut", "zho": "chi", "ces": "cze", "ell": "gre", "fas": "per",
         "ron": "rum", "slk": "slo", "sqi": "alb", "hye": "arm", "eus": "baq", "mya": "bur", "kat": "geo",
         "isl": "ice", "mkd": "mac", "mri": "mao", "msa": "may", "bod": "tib", "cym": "wel", "nob": "nor", "nno": "nor"}


def idioma_valido(codigo):
    """La etiqueta de idioma tal cual si es un código de idioma («spa», «es-ES»); '' si no lo es: vacía, «und» o
    basura como «???» (así sale en ffprobe la de algunos MKV; La pelu del señor Pan 3x14: la versión original con
    «???» se tomaba por un doblaje en otro idioma, sin guía, y se intentaba sincronizar como otra pista doblada)."""
    c = (codigo or "").strip()
    return c if re.fullmatch(r"[A-Za-z]{2,3}([-_][A-Za-z0-9]{1,8})*", c) and c.lower() != "und" else ""


def idioma_iso(codigo):
    """Idioma normalizado a ISO 639-2/B ('' si no se sabe): es-ES -> spa, fra -> fre. «qaa» es la versión original
    en las emisiones de TDT."""
    c = idioma_valido(codigo).lower().replace("_", "-").split("-")[0]
    c = ISO_B.get(ISO_2.get(c, c), ISO_2.get(c, c))
    return c if len(c) == 3 and c not in ("und", "mul", "zxx", "mis") else ""


def elegir_original(en_path, es_path, objetivo, p=print):
    """La pista del original con la que se mide: si trae varias (una edición nórdica: danés, inglés, noruego,
    sueco), la del idioma que también está en el doblaje sin ser el del doblaje (su versión original); si no se
    puede saber, la primera. El danés de Barbie compartía la música y los efectos 5.1 con el castellano y el
    portugués del DVD: parecían la versión original y se sincronizó el inglés como si fuera el castellano."""
    st = pistas_audio(en_path)
    if not st:
        raise RuntimeError(f"no hay audio en {en_path}")
    if len(st) == 1:
        return st[0]
    del_doblaje = {idioma_iso(idioma_pista(s)) for s in pistas_audio(es_path)} - {""}
    doblada = lambda s: bool(TITULO_DOBLADA.search(titulo_pista(s)))
    for s in st:
        l = idioma_iso(idioma_pista(s))
        if l and l != objetivo and (l in del_doblaje or l == "qaa") and not doblada(s):
            p(f"Pista del original: {describir_pista(s)} (el doblaje también la trae en ese idioma: es la versión "
              f"original)")
            return s
    # sin idioma que lo decida, el título. El DVDRemux de Becker (23-10-2026) traía primero el ucraniano «MVO | Comedy
    # Central» y después el inglés «Original», y el .avi del doblaje sin idioma: se medía, y se rellenaba lo que le
    # faltara al castellano, con el ucraniano
    originales = [s for s in st if TITULO_ORIGINAL.search(titulo_pista(s)) and not doblada(s)]
    if len(originales) == 1:
        p(f"Pista del original: {describir_pista(originales[0])} (su título dice que es la versión original)")
        return originales[0]
    resto = [s for s in st if not doblada(s)]
    if resto and len(resto) < len(st):
        p(f"Pista del original: {describir_pista(resto[0])} (la primera que no dice ser un doblaje, voces "
          f"superpuestas o comentarios)")
        return resto[0]
    p(f"Pista del original: {describir_pista(st[0])} (la primera: ni por el idioma ni por el título se sabe cuál es la "
      f"versión original)")
    return st[0]


# los huecos en las marcas de tiempo del audio (paquetes perdidos en una grabación de TV) se leen como silencio, igual
# que al reproducir; sin esto el audio de después del hueco se adelantaba lo que durase el hueco
HUECOS = "aresample=async=1:min_hard_comp=0.01"


def cargar(path, st, sr, ch, voz16=None):
    """La pista st de path a sr con ch canales. voz16: archivo donde dejar de paso, de la misma lectura, la pista en mono
    a 16 kHz (f32), para el detector de voz (comprobar_voces); lo de sr sale igual, bit a bit."""
    if voz16 is None:
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", f"0:{st['index']}", "-af", HUECOS,
               "-ac", str(ch), "-ar", str(sr), "-f", "f32le", "-"]
    else:
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-filter_complex", f"[0:{st['index']}]{HUECOS},asplit=2[a][b]",
               "-map", "[a]", "-ac", str(ch), "-ar", str(sr), "-f", "f32le", "-",
               "-map", "[b]", "-ac", "1", "-ar", "16000", "-f", "f32le", "-y", voz16]
    raw = subprocess.run(cmd, capture_output=True, check=True, **SIN_VENTANA).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, ch)


def cargar_sin_tono(path, st, sr, vel):
    """El original en mono a sr llevado a la velocidad vel sin cambiar el tono (atempo), o None si ffmpeg falla."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-map", f"0:{st['index']}", "-af", f"{HUECOS},atempo={float(vel):.10f}",
           "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True, **SIN_VENTANA)
    return np.frombuffer(r.stdout, np.float32).copy() if r.returncode == 0 and len(r.stdout) else None


def cargar_pista(path, st, sr, ch, carpeta=None, desplazar=0):
    """Como cargar(), con `desplazar` muestras de silencio añadidas al principio (negativo: quitadas). Con carpeta,
    a un archivo temporal que se lee según hace falta (np.memmap), sin tenerlo entero en la RAM: Barbie (84 min,
    5.1) son 5,8 GB, el doble con el montaje, y con 7,4 GB de RAM Windows tiraba del disco y tardaba más de 30 min."""
    if carpeta is None:
        x = cargar(path, st, sr, ch)
        if desplazar > 0:
            return np.concatenate([np.zeros((desplazar, ch), np.float32), x])
        return x[-desplazar:] if desplazar < 0 else x
    ruta = tempfile.mktemp(suffix=".f32", dir=carpeta)
    proceso = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-map", f"0:{st['index']}", "-af", HUECOS,
                                "-ac", str(ch), "-ar", str(sr), "-f", "f32le", "-"], stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, **SIN_VENTANA)
    quitar = max(-desplazar, 0) * ch * 4
    with open(ruta, "wb") as f:
        f.write(bytes(max(desplazar, 0) * ch * 4))
        while raw := proceso.stdout.read(1 << 22):
            if quitar:
                q = min(quitar, len(raw))
                raw, quitar = raw[q:], quitar - q
            f.write(raw)
    if proceso.wait() != 0:
        raise RuntimeError(f"ffmpeg no ha podido leer el audio de {os.path.basename(path)}")
    n = os.path.getsize(ruta) // (4 * ch)
    return np.memmap(ruta, np.float32, "r", shape=(n, ch)) if n else np.zeros((0, ch), np.float32)


def lienzo(carpeta):
    """Dónde se monta el audio: en la RAM o, con carpeta, en un archivo temporal (np.memmap, empieza a ceros)."""
    if carpeta is None:
        return None
    return lambda forma: np.memmap(tempfile.mktemp(suffix=".f32", dir=carpeta), np.float32, "w+", shape=forma)


EN_DISCO = 1 << 30      # el audio a calidad completa que ocupe más que esto (1 GB) se trabaja en disco


def carpeta_temporal(bytes_):
    """Carpeta temporal para el audio que no conviene tener en la RAM (None si cabe). Se borra al acabar el proceso;
    las de un proceso cortado (Cancelar en la GUI), en la siguiente ejecución."""
    if bytes_ <= EN_DISCO:
        return None
    for vieja in glob.glob(os.path.join(tempfile.gettempdir(), "sincronizar_*")):
        try:                            # las de un proceso en marcha tienen archivos abiertos y no se dejan borrar
            if time.time() - os.path.getmtime(vieja) > 600:
                shutil.rmtree(vieja, ignore_errors=True)
        except OSError:
            pass
    carpeta = tempfile.mkdtemp(prefix="sincronizar_")
    atexit.register(shutil.rmtree, carpeta, True)
    return carpeta


# Las miniaturas de la imagen (cortes_video) se leen sin cargarlas (np.memmap), y en Windows un archivo abierto no se
# borra: su carpeta temporal se quedaba en cada análisis con la imagen, sin avisar (369 carpetas y 11 GB en el equipo
# del usuario, 30-11-2026: unos 850 MB por película). Lo que no se puede borrar en el momento se vuelve a intentar al
# acabar el análisis, cuando ya nada lo tiene abierto; y lo que dejaran las versiones de antes o un proceso cortado, al
# empezar (lo de más de TEMPORAL_VIEJO_H horas: lo de un análisis en marcha, no)
TEMPORALES_VIEJOS = ("miniaturas_", "voz16_")
TEMPORAL_VIEJO_H = 6.0
_TEMPORALES = []                # las que no se han podido borrar todavía


def borrar_temporal(carpeta):
    """Borra una carpeta temporal; si algo la tiene abierta, la apunta para borrar_pendientes."""
    shutil.rmtree(carpeta, ignore_errors=True)
    if os.path.exists(carpeta):
        _TEMPORALES.append(carpeta)


def borrar_pendientes():
    """Vuelve a intentar borrar las carpetas de borrar_temporal que se quedaron (lo que las tenía abiertas ya no está)."""
    if not _TEMPORALES:
        return
    gc.collect()
    for carpeta in list(_TEMPORALES):
        shutil.rmtree(carpeta, ignore_errors=True)
        if not os.path.exists(carpeta):
            _TEMPORALES.remove(carpeta)


def limpiar_temporales_viejos():
    """Borra las carpetas temporales del programa (TEMPORALES_VIEJOS) de más de TEMPORAL_VIEJO_H horas. Devuelve
    (cuántas, MB)."""
    n, mb, limite = 0, 0.0, time.time() - TEMPORAL_VIEJO_H * 3600
    for prefijo in TEMPORALES_VIEJOS:
        for vieja in glob.glob(os.path.join(tempfile.gettempdir(), prefijo + "*")):
            try:
                if not os.path.isdir(vieja) or os.path.getmtime(vieja) > limite:
                    continue
                tam = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(vieja) for f in fs)
            except OSError:
                continue
            shutil.rmtree(vieja, ignore_errors=True)
            if not os.path.exists(vieja):
                n, mb = n + 1, mb + tam / 2 ** 20
    return n, mb


atexit.register(borrar_pendientes)


def niveles_db(x, fs):
    """Nivel en dB de cada trama de 10 ms (la media de los canales), por bloques de 60 s (x puede estar en disco)."""
    F = fs // 100
    n = len(x) // F
    db = np.empty(n, np.float32)
    for i in range(0, n, 6000):
        j = min(i + 6000, n)
        m = np.asarray(x[i * F:j * F], np.float32).mean(1)
        db[i:j] = 20 * np.log10(np.sqrt((m.reshape(-1, F) ** 2).mean(1)) + 1e-7)
    return db


# Formato del audio doblado cuando hay que recodificarlo (cortes o rellenos; o sin ellos, si se pide): FLAC de serie
# (el usuario no quiere perder calidad); la GUI deja elegir. formato: (codificador de ffmpeg, nombre en el informe)
FORMATOS = {"flac": ("flac", "FLAC"), "aac": ("aac", "AAC"), "ac3": ("ac3", "AC3"), "opus": ("libopus", "Opus"),
            "eac3": ("eac3", "E-AC3")}
# kb/s automáticos si el doblaje no venía ya en ese formato (si venía, los suyos), según los canales
KBPS = {"ac3": {1: 96, 2: 224, 6: 320}, "eac3": {1: 96, 2: 224, 6: 640}, "aac": {1: 96, 2: 192, 6: 320},
        "opus": {1: 64, 2: 160, 6: 320}}
KBPS_MAX = {"ac3": 640, "eac3": 1536, "aac": 576, "opus": 510}
# Canales del audio doblado de salida (1.4.3; lo pidió un compañero del usuario): "igual" (los del doblaje, como
# siempre) o "2.0": un mono va igual a los dos lados y un 5.1 (o cualquier otro) se mezcla a estéreo (matriz_estereo)
CANALES_SALIDA = ("igual", "2.0")
# kb/s que se pueden pedir a mano en cada formato (la GUI ofrece estos; lo pedido se lleva al admitido más cercano)
KBPS_ELEGIBLES = {"aac": (96, 128, 160, 192, 224, 256, 320, 384, 448, 512),
                  "ac3": (96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640),
                  "eac3": (96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640, 768, 1024, 1536),
                  "opus": (64, 96, 128, 160, 192, 256, 320, 384, 448, 510)}
# disposiciones de canales por si «ffmpeg -layouts» no responde, y la de serie para cada número de canales
DISPOSICIONES_BASE = {"mono": ["FC"], "stereo": ["FL", "FR"], "2.1": ["FL", "FR", "LFE"], "3.0": ["FL", "FR", "FC"],
                      "4.0": ["FL", "FR", "FC", "BC"], "quad": ["FL", "FR", "BL", "BR"],
                      "5.0": ["FL", "FR", "FC", "BL", "BR"], "5.0(side)": ["FL", "FR", "FC", "SL", "SR"],
                      "5.1": ["FL", "FR", "FC", "LFE", "BL", "BR"], "5.1(side)": ["FL", "FR", "FC", "LFE", "SL", "SR"],
                      "6.1": ["FL", "FR", "FC", "LFE", "BC", "SL", "SR"],
                      "7.1": ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"]}
DISPOSICION_DE_SERIE = {1: "mono", 2: "stereo", 3: "2.1", 4: "4.0", 5: "5.0", 6: "5.1", 7: "6.1", 8: "7.1"}
_DISPOSICIONES = None


def kbps_elegido(formato, kbps, ch, fs):
    """b/s para unos kb/s pedidos a mano (None si el formato no lleva kb/s): el valor de KBPS_ELEGIBLES más cercano sin
    pasar de lo que admite el codificador con esos canales (AAC: 6144 bits por canal y trama de 1024 muestras; Opus:
    256 kb/s por canal; y el tope de KBPS_MAX)."""
    opciones = KBPS_ELEGIBLES.get(formato)
    if not opciones or not kbps:
        return None
    tope = min({"aac": 6144 * fs / 1024 / 1000 * ch, "opus": 256 * ch}.get(formato, KBPS_MAX[formato]),
               KBPS_MAX[formato])
    validas = [k for k in opciones if k <= tope] or [opciones[0]]
    return 1000 * min(validas, key=lambda k: (abs(k - kbps), -k))


def nombres_canales(layout, ch):
    """Los canales de una disposición de ffmpeg («5.1(side)» -> FL FR FC LFE SL SR), leídas una vez de «ffmpeg
    -layouts». Si no se conoce o no cuadra con ch, la de serie para ese número de canales; None si tampoco."""
    global _DISPOSICIONES
    if _DISPOSICIONES is None:
        _DISPOSICIONES = dict(DISPOSICIONES_BASE)
        try:
            r = subprocess.run(["ffmpeg", "-hide_banner", "-layouts"], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", **SIN_VENTANA)
            estandar = False
            for linea in r.stdout.splitlines():
                if linea.startswith("Standard channel layouts"):
                    estandar = True
                elif estandar and (m := re.match(r"^(\S+)\s+([A-Z0-9]+(?:\+[A-Z0-9]+)*)\s*$", linea)):
                    _DISPOSICIONES[m[1]] = m[2].split("+")
        except OSError:
            pass
    for nombre in (layout, DISPOSICION_DE_SERIE.get(ch)):
        n = _DISPOSICIONES.get(nombre)
        if n and len(n) == ch:
            return n
    return None


def matriz_estereo(nombres):
    """Matriz (canales x 2) para pasar a estéreo, como la mezcla habitual de un 5.1 a 2.0: los delanteros enteros a
    su lado; el central a -3 dB (0,707) en los dos; los de los lados, detrás o arriba a -3 dB en el suyo; los
    centrales de detrás o de arriba a -6 dB en los dos; el subgrave fuera. Un mono va entero a los dos lados."""
    if nombres == ["FC"]:
        return np.array([[1.0, 1.0]], np.float32)
    M = np.zeros((len(nombres), 2), np.float32)
    for i, n in enumerate(nombres):
        if n in ("LFE", "LFE2"):
            continue
        if n in ("FL", "DL", "BIL"):
            M[i, 0] = 1.0
        elif n in ("FR", "DR", "BIR"):
            M[i, 1] = 1.0
        elif n == "FC":
            M[i] = 0.7071
        elif n == "FLC":
            M[i, 0] = 0.7071
        elif n == "FRC":
            M[i, 1] = 0.7071
        elif n.endswith("C"):           # BC, TC, TFC, TBC, BFC
            M[i] = 0.5
        elif n.endswith("L"):
            M[i, 0] = 0.7071
        elif n.endswith("R"):
            M[i, 1] = 0.7071
    return M


def nombre_disposicion(layout, ch):
    """«1.0», «2.0», «5.1»... para el informe."""
    return {"mono": "1.0", "stereo": "2.0"}.get(layout, (layout or f"{ch} canales").replace("(side)", "")
                                                 .replace("(back)", ""))


def bitrate_salida(formato, st, path, canales="igual", kbps=None):
    """b/s con que se codifica el audio doblado (None en FLAC): los pedidos (kbps_elegido) o los automáticos
    (kbps_auto: los del doblaje si ya iba en ese formato y con los mismos canales; si no, los de la tabla para los
    canales de salida)."""
    ch, fs = int(st.get("channels") or 2), int(st.get("sample_rate") or 48000)
    ch_out = 2 if canales == "2.0" else ch
    if kbps and formato in KBPS_ELEGIBLES:
        return kbps_elegido(formato, kbps, ch_out, fs)
    mismo = st.get("codec_name") == formato and ch_out == ch
    br = bitrate_stream(path, st) if formato in KBPS and mismo else None
    return kbps_auto(formato, ch_out, st if mismo else None, br)


def motivo_recodificar(canales, kbps, formato, st, path):
    """Sin cortes el doblaje puede ir intacto, pero no si se han pedido canales o kb/s que no son los suyos: entonces
    se recodifica sin preguntar. El motivo, para el informe, o None."""
    ch = int(st.get("channels") or 2)
    if canales == "2.0" and ch != 2:
        return "pasado a 2.0 como se ha pedido"
    if kbps and formato in KBPS_ELEGIBLES:
        quiere = kbps_elegido(formato, kbps, ch, int(st.get("sample_rate") or 48000))
        tiene = bitrate_stream(path, st) if st.get("codec_name") == formato else None
        if not tiene or abs(tiene - quiere) > 0.05 * quiere:
            return f"en {texto_formato(formato, quiere)} como se ha pedido"
    return None


def kbps_auto(formato, ch, st=None, bitrate=None):
    """Bitrate (b/s) para recodificar en `formato` (None en FLAC): el del audio del doblaje si ya iba en ese
    formato (el que traiga ffprobe o el medido en `bitrate`, bitrate_stream); si no, uno alto para esos canales
    (KBPS; con otros canales, en proporción)."""
    if formato not in KBPS:
        return None
    if st and st.get("codec_name") == formato and (bitrate or st.get("bit_rate")):
        return int(bitrate or st["bit_rate"])
    t = KBPS[formato]
    return 1000 * (t[ch] if ch in t else min(round(t[2] / 2 * ch), KBPS_MAX[formato]))


def bitrate_stream(path, st, segundos=60.0):
    """b/s de una pista de audio: los que traiga ffprobe o, si el contenedor no los apunta (lo normal en MKV), los
    medidos copiando un minuto de la pista sin decodificarla (desde el segundo 30), entre lo que dure de verdad la
    copia. None si no se puede (archivo más corto): quien llame usa entonces la tabla por canales. Idea de Lowitle
    (su versión 1.0.1); ffmpeg 8 escribe «audio:472KiB» y no «kB», y con solo «kB» no se medía nunca."""
    if st.get("bit_rate"):
        return int(st["bit_rate"])
    r = subprocess.run(["ffmpeg", "-v", "info", "-ss", "30", "-t", str(segundos), "-i", path, "-map", f"0:{st['index']}",
                        "-c", "copy", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
    err = r.stderr or ""
    m = re.search(r"audio:\s*(\d+)\s*(?:KiB|kB)", err)
    t = re.findall(r"time=(\d+):(\d\d):(\d\d(?:\.\d+)?)", err)    # el último es el de la copia entera
    seg = int(t[-1][0]) * 3600 + int(t[-1][1]) * 60 + float(t[-1][2]) if t else 0.0
    return round(int(m.group(1)) * 1024 * 8 / seg) if m and seg > 1 else None


def texto_formato(formato, bitrate=None):
    """«FLAC», «AC3 224 kb/s»..."""
    return FORMATOS.get(formato, (formato, formato.upper()))[1] + (f" {round(bitrate / 1000)} kb/s" if bitrate else "")


_MKA_APUNTA_AC3 = None


def mka_apunta_retardo_ac3():
    """¿El ffmpeg de este equipo apunta en el .mka las 256 muestras de relleno del codificador AC3 (CodecDelay), que
    se descuentan al reproducir, también tras mkvmerge? FFmpeg 8 sí (medido 08-10-2026: el AC3 compensado a mano salía
    5,3 ms adelantado); los de antes no. Se mira una vez codificando 0,2 s de silencio."""
    global _MKA_APUNTA_AC3
    if _MKA_APUNTA_AC3 is None:
        _MKA_APUNTA_AC3 = False
        with tempfile.TemporaryDirectory(prefix="ac3_") as d:
            ruta = os.path.join(d, "p.mka")
            r = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "0.2",
                                "-c:a", "ac3", ruta], capture_output=True, **SIN_VENTANA)
            if r.returncode == 0:
                r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=initial_padding", "-of",
                                    "csv=p=0", ruta], capture_output=True, text=True, **SIN_VENTANA)
                _MKA_APUNTA_AC3 = r.stdout.strip() not in ("", "0", "N/A")
    return _MKA_APUNTA_AC3


def codificar(out, fs, layout, codec, bitrate, path, canales="igual", original=None):
    """out (muestras float32) a `path` en el formato `codec` (clave de FORMATOS) y `bitrate` b/s.
    canales: "2.0" pasa a estéreo lo que no lo sea (matriz_estereo); si la mezcla saturaría, se baja todo lo justo
    (como la limpieza). Devuelve el cambio de canales para el informe («5.1 → 2.0», con los dB si se ha bajado) o "".
    original: el plan de preparar_original (formato «Original»): se codifica con los parámetros de la pista."""
    if original is not None:
        _codificar_con_plan(out, fs, layout, codec, bitrate, path, original)
        return ""
    M, g, cambio = None, 1.0, ""
    if canales == "2.0" and out.shape[1] != 2:
        nombres = nombres_canales(layout, out.shape[1])
        if nombres is None:
            raise RuntimeError(f"no se sabe pasar a 2.0 un audio de {out.shape[1]} canales ({layout})")
        M = matriz_estereo(nombres)
        pico = 0.0
        for i in range(0, len(out), fs * 60):
            blk = np.asarray(out[i:i + fs * 60], np.float32) @ M
            pico = max(pico, float(np.abs(blk).max(initial=0.0)))
        if pico > 0.999:
            g = 0.989 / pico
        cambio = (f"{nombre_disposicion(layout, out.shape[1])} → 2.0"
                  + (f", bajado {-20 * np.log10(g):.1f} dB para que no sature".replace(".", ",") if g < 1 else ""))
        layout = "stereo"
    ch = 2 if M is not None else out.shape[1]
    # el codificador AC3 de ffmpeg adelanta 256 muestras de relleno (5,3 ms a 48 kHz): si el .mka no lo apunta para
    # descontarlo al reproducir (ffmpeg antiguo, o un .ac3 suelto), se compensan quitándolas del principio y
    # manteniendo la duración. El AAC (1024) y el Opus (312) sí lo apuntan, también tras mkvmerge (medido: 0,00 ms)
    quitar = min(256, len(out)) if codec in ("ac3", "eac3") and not (
        path.lower().endswith(".mka") and mka_apunta_retardo_ac3()) else 0
    cmd = ["ffmpeg", "-v", "error", "-n", "-f", "f32le", "-ar", str(fs), "-ch_layout", layout,
           "-i", "-", "-c:a", FORMATOS.get(codec, (codec,))[0]]
    if codec == "flac":
        # siempre a 16 bits con tramado (decisión del usuario, como sus FLAC de Vegas): a 24 los 8 bits de más solo
        # guardaban el ruido de redondeo del decodificador y el archivo pesaba más del doble (1284 frente a 563 kb/s)
        cmd += ["-af", "aresample=osf=s16:dither_method=triangular"]
    elif codec in ("aac", "opus") and "(side)" in layout:
        # el 5.1 de un AC3 de DVD sale como «5.1(side)»: libopus no lo admite (no escribe nada) y el AAC lo deja sin
        # disposición; es el mismo 5.1 con los traseros con otro nombre
        cmd += ["-af", "channelmap=channel_layout=" + layout.replace("(side)", "")]
    if bitrate and codec != "flac":
        cmd += ["-b:a", str(bitrate)]
    cmd.append(path)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    step = fs * 10
    try:
        for i in range(quitar, len(out), step):
            blk = np.asarray(out[i:i + step], np.float32)
            if M is not None:
                blk = (blk @ M) * np.float32(g)
            p.stdin.write(np.ascontiguousarray(blk, np.float32).tobytes())
        p.stdin.write(bytes(quitar * ch * 4))
        p.stdin.close()
    except OSError:
        # ffmpeg se cerró antes de tiempo (no pudo crear el archivo: un nombre con «?» salía como «Broken pipe»)
        p.wait()
        raise RuntimeError(f"ffmpeg se ha cerrado al codificar {os.path.basename(path)} (código {p.returncode}): "
                           "¿se puede crear ese archivo ahí?")
    if p.wait() != 0:
        raise RuntimeError("ffmpeg falló al codificar")
    return cambio


# ---------------------------------------------------------------- formato «Original» (--formato original)
# Conserva los parámetros técnicos de cada pista del doblaje (códec, frecuencia, canales, distribución, perfil, bits y
# bitrate). Lo que el codificador de ffmpeg no puede reproducir se rechaza: nunca se sustituye por otro perfil. Recodificar
# un formato con pérdida no es una copia de la señal; se conservan los parámetros, no los datos comprimidos.

ENCODERS_ORIGINALES = {"aac": "aac", "ac3": "ac3", "eac3": "eac3", "opus": "libopus", "mp3": "libmp3lame",
                       "mp2": "mp2", "flac": "flac", "alac": "alac", "dts": "dca", "truehd": "truehd", "mlp": "mlp"}
SIN_PERDIDA = {"flac", "alac", "truehd", "mlp"}


def bits_audio(st):
    return int(st.get("bits_per_raw_sample") or 0) or int(st.get("bits_per_sample") or 0)


def bitrate_paquetes(path, st):
    """Bytes comprimidos / muestras reales: las duraciones de Matroska pueden estar redondeadas a ms.
    Descartar los extremos evita contar el priming/padding como audio útil. No usa etiquetas BPS antiguas."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(st["index"]), "-read_intervals", "%+60",
                        "-show_frames", "-show_entries", "frame=pkt_size,nb_samples", "-of", "json", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, **SIN_VENTANA)
    frames = json.loads(r.stdout).get("frames", [])
    frames = frames[1:-1] if len(frames) > 2 else frames
    validos = [(int(x["pkt_size"]), int(x["nb_samples"])) for x in frames
               if x.get("pkt_size") and int(x.get("nb_samples") or 0) > 0]
    if not validos:
        return None
    return round(sum(n for n, t in validos) * 8 * int(st["sample_rate"]) / sum(t for n, t in validos))


def validar_original(ruta, plan, comprobar_bitrate=True):
    """Releer lo codificado: nunca aceptar un cambio automático de perfil, canales, frecuencia o bits."""
    real, st = probe_audio(ruta), plan["stream"]
    for campo in ("codec_name", "sample_rate", "channels"):
        if str(real.get(campo)) != str(st.get(campo)):
            raise RuntimeError(f"Formato Original: {campo} cambió de {st.get(campo)} a {real.get(campo)}")
    layout_real = real.get("channel_layout") or {1: "mono", 2: "stereo"}.get(int(real["channels"]))
    if layout_real != plan["layout"]:
        raise RuntimeError(f"Formato Original: la distribución {plan['layout']} no se conserva "
                           f"(sale {real.get('channel_layout') or 'desconocida'})")
    perfil = st.get("profile")
    if perfil and perfil.lower() != "unknown" and real.get("profile") != perfil:
        raise RuntimeError(f"Formato Original: no se conserva el perfil {perfil} (sale {real.get('profile')})")
    if plan["bits"] and bits_audio(real) != plan["bits"]:
        raise RuntimeError(f"Formato Original: no se conservan los {plan['bits']} bits de la fuente")
    if comprobar_bitrate and plan["bitrate"] and st["codec_name"] in ("ac3", "eac3", "mp2", "dts"):
        br = bitrate_paquetes(ruta, real)
        if br is None or abs(br - plan["bitrate"]) > max(1000, plan["bitrate"] * 0.005):
            raise RuntimeError(f"Formato Original: bitrate de salida {br}, esperado {plan['bitrate']} b/s")
    return real


def preparar_original(path, st, ruta, p=print):
    """Parámetros de ESTA pista del doblaje y prueba del codificador/contenedor antes de montar el audio."""
    codec = st["codec_name"]
    encoder = ENCODERS_ORIGINALES.get(codec) or (codec if codec.startswith("pcm_") else None)
    if not encoder:
        raise RuntimeError(f"Formato Original: no se admite recodificar {codec}; elige otro formato explícitamente")
    perfil = st.get("profile", "")
    especiales = json.dumps(st.get("side_data_list", []), ensure_ascii=False).lower() + perfil.lower()
    if any(x in especiales for x in ("atmos", "joc", "dts-hd", "dts:x", "dts express")):
        raise RuntimeError(f"Formato Original: FFmpeg no puede reconstruir {perfil or 'los metadatos de objetos'} "
                           "tras editar el audio; no se sustituirá por un perfil inferior")
    fs, ch = int(st["sample_rate"]), int(st["channels"])
    layout = st.get("channel_layout") or {1: "mono", 2: "stereo"}.get(ch)
    if not layout:
        raise RuntimeError("Formato Original: se desconoce la distribución de canales; no se puede garantizar")
    pcm = codec.startswith("pcm_")
    bits = bits_audio(st) if codec in SIN_PERDIDA or pcm else 0
    if codec in SIN_PERDIDA and not bits:
        raise RuntimeError("Formato Original: no se ha podido determinar la profundidad de bits de la fuente")
    bitrate = None if codec in SIN_PERDIDA or pcm else bitrate_paquetes(path, st)
    if bitrate is None and codec not in SIN_PERDIDA and not pcm:
        bitrate = int(st.get("bit_rate") or 0) or None
        if bitrate is None:
            raise RuntimeError("Formato Original: no se ha podido medir el bitrate de esta pista")
    if bitrate and codec in ("ac3", "eac3", "mp2", "mp3", "dts"):
        nominal = round(bitrate / 1000) * 1000
        if abs(bitrate - nominal) <= 100:
            bitrate = nominal
    opciones = []
    if codec == "aac":
        perfiles = {"LC": "aac_low", "Main": "aac_main", "LTP": "aac_ltp"}
        if perfil not in perfiles:
            raise RuntimeError(f"Formato Original: el codificador AAC disponible no puede garantizar el perfil {perfil}")
        opciones += ["-profile:a", perfiles[perfil]]
        if perfil == "LTP":
            opciones += ["-strict", "-2"]
    if codec in ("dts", "truehd", "mlp"):
        opciones += ["-strict", "-2"]
    if codec in SIN_PERDIDA:
        sf = ("s16" if bits <= 16 else "s32") + ("p" if codec in ("truehd", "mlp", "alac") else "")
        opciones += ["-sample_fmt", sf, "-bits_per_raw_sample", str(bits)]
    for clave in ("language", "title"):
        if (st.get("tags") or {}).get(clave):
            opciones += ["-metadata:s:a:0", f"{clave}={st['tags'][clave]}"]
    plan = dict(stream=st, encoder=encoder, bitrate=bitrate, layout=layout, bits=bits, opciones=opciones)
    with tempfile.TemporaryDirectory(prefix="original_prueba_") as tmp:
        prueba = os.path.join(tmp, "prueba" + os.path.splitext(ruta)[1])
        try:
            senal = np.random.default_rng(0).uniform(-0.1, 0.1, (fs // 2, ch)).astype(np.float32)
            codificar(senal, fs, layout, codec, bitrate, prueba, original=plan)
            validar_original(prueba, plan, comprobar_bitrate=False)
            if codec == "dts":
                # el codificador DTS de ffmpeg adelanta su propio relleno: se mide y se compensa
                def retardo(r):
                    dec = cargar(r, probe_audio(r), fs, ch)
                    inicio, largo, radio = fs // 8, fs // 8, min(2048, fs // 16)
                    cc = ncc_curve(senal[inicio:inicio + largo, 0], dec[inicio - radio:inicio + largo + radio, 0])
                    if cc is None or float(np.max(cc)) < 0.2:
                        raise RuntimeError("no se ha podido verificar el retardo del codificador DTS")
                    return int(np.argmax(cc)) - radio
                demora = retardo(prueba)
                if demora > 2:
                    plan["quitar"] = demora
                    compensado = os.path.join(tmp, "compensado" + os.path.splitext(ruta)[1])
                    codificar(senal, fs, layout, codec, bitrate, compensado, original=plan)
                    demora = retardo(compensado)
                if abs(demora) > 2:
                    raise RuntimeError("el codificador DTS no permite conservar la sincronización")
        except RuntimeError as e:
            raise RuntimeError(f"Formato Original: no se pueden conservar los parámetros de la pista {st['_n']}: "
                               f"{e}") from e
    p(f"Formato Original, pista {st['_n']}: {texto_formato(codec, bitrate)}, {fs} Hz, {layout}"
      + (f", {bits} bits" if bits else "") + (f", perfil {perfil}" if perfil else ""))
    if codec in SIN_PERDIDA:
        p("  Compresión sin pérdida: el bitrate resultante depende del contenido editado.")
    elif codec in ("aac", "opus", "mp3"):
        p("  Bitrate medio de origen como objetivo; el bitrate efectivo puede variar con el contenido.")
    if plan.get("quitar"):
        p(f"  Retardo del codificador medido y compensado: {plan['quitar']} muestras.")
    return plan


def codificar_original(out, plan, ruta, p=print):
    """Una única codificación final, desde las muestras montadas; se publica solo después de verificarla."""
    st = plan["stream"]
    if os.path.exists(ruta):
        raise RuntimeError(f"Ya existe el audio de salida: {ruta}")
    with tempfile.TemporaryDirectory(prefix="original_salida_", dir=os.path.dirname(os.path.abspath(ruta))) as tmp:
        temporal = os.path.join(tmp, "audio" + os.path.splitext(ruta)[1])
        codificar(out, int(st["sample_rate"]), plan["layout"], st["codec_name"], plan["bitrate"], temporal,
                  original=plan)
        real = validar_original(temporal, plan)
        os.rename(temporal, ruta)
    p(f"Parámetros originales verificados: {st['codec_name']}, {real['sample_rate']} Hz, {real['channels']} canales, "
      f"{plan['layout']}" + (f", {plan['bits']} bits" if plan["bits"] else ""))
    return plan["bitrate"]


def _codificar_con_plan(out, fs, layout, codec, bitrate, path, original):
    """out (muestras float32) a `path` con el plan de preparar_original."""
    quitar = min(256, len(out)) if codec in ("ac3", "eac3") and not (
        path.lower().endswith(".mka") and mka_apunta_retardo_ac3()) else 0
    quitar = min(len(out), quitar + original.get("quitar", 0))
    cmd = ["ffmpeg", "-v", "error", "-n", "-f", "f32le", "-ar", str(fs), "-ch_layout", layout, "-i", "-",
           "-c:a", original["encoder"], "-ar", str(fs), "-ac", str(out.shape[1]), "-ch_layout", layout]
    cmd += original["opciones"]
    if bitrate:
        cmd += ["-b:a", str(bitrate)]
    cmd.append(path)
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err, **SIN_VENTANA)
        try:
            step = fs * 10
            for i in range(quitar, len(out), step):
                p.stdin.write(np.ascontiguousarray(out[i:i + step], np.float32).tobytes())
            p.stdin.write(bytes(quitar * out.shape[1] * 4))
        except BrokenPipeError:
            pass
        finally:
            try:
                p.stdin.close()
            except BrokenPipeError:
                pass
            codigo = p.wait()
        if codigo != 0:
            err.seek(0)
            detalle = err.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError("ffmpeg falló al codificar: " + " ".join(detalle.splitlines()[-4:]))


# ---------------------------------------------------------------- referencia fija (--mantener-original)
# En vez de adaptar la RAW al doblaje, el vídeo original y sus pistas se quedan como están (sus fps) y el doblaje y sus
# subtítulos se llevan a su reloj. La medida y el montaje no cambian: las muestras ya montadas cambian de reloj justo
# antes de su única codificación final (sin una recodificación intermedia con pérdida); el mapa y los subtítulos
# reciben la misma transformación. Al corregir PAL, velocidad y tono cambian juntos.
# Para reunir doblajes de varios archivos: se procesa el primero sobre la RAW con esta opción; el MKV resultante es
# el «original» del segundo.

MANTENER_ORIGINAL = False     # --mantener-original
_REFERENCIA = ContextVar("referencia_fija", default=None)
MARCA_REFERENCIA = "Referencia fija: "
MARCA_TIEMPOS = "Tiempos del resultado: "


def _ruta_normal(ruta):
    return os.path.normcase(os.path.abspath(ruta))


def referencia_fijar_velocidad(vel):
    """La llama sincronizar con la velocidad medida: es la que se deshace en el doblaje."""
    contexto = _REFERENCIA.get()
    if contexto is not None:
        contexto["factor"] = Fraction(vel)
        if contexto["factor"] != 1 and contexto["subs_existentes"]:
            raise RuntimeError("Referencia fija: hay subtítulos auxiliares de una ejecución anterior. Retíralos de "
                               "la carpeta de salida o elige otra carpeta antes de rehacer el audio.")


def referencia_requiere_cambio():
    contexto = _REFERENCIA.get()
    return contexto is not None and contexto["factor"] != 1


def escala_final():
    """Con la referencia fija y otra velocidad (PAL con la RAW NTSC), cuánto más largo es el vídeo final que el montaje:
    un tiempo «del resultado» del montaje, por esto, es el del vídeo que se reproduce; si no, 1. Las correcciones a mano
    se escriben con los minutos del vídeo final, y la lista de avisos y la de VLC los dan en él (El increíble Hulk 3x11,
    15-12-2026: una corrección para 45:28 caía casi 2 minutos antes, y los avisos no eran los minutos del vídeo)."""
    return float(_REFERENCIA.get()["factor"]) if referencia_requiere_cambio() else 1.0


def _referencia_para(ruta):
    """El contexto si el audio de `ruta` hay que llevarlo al reloj del original; si no, None."""
    contexto = _REFERENCIA.get()
    return contexto if referencia_requiere_cambio() and _ruta_normal(ruta) in contexto["audios"] else None


def mapa_al_original(mapa, factor):
    factor = float(factor)
    nuevo = dict(mapa, pre=mapa["pre"] * factor, k=(1 + mapa["k"]) * factor - 1, L=[x * factor for x in mapa["L"]],
                 vel=[1, 1], referencia_fija=True, velocidad_doblaje=list(mapa.get("vel") or [1, 1]))
    if mapa.get("curva"):
        nuevo["curva"] = [[t, d * factor + (factor - 1) * t] for t, d in mapa["curva"]]
    return nuevo


@contextmanager
def muestras_al_original(out, fs, factor):
    """Cambio de reloj por bloques a disco, sin cargar otra película completa en memoria."""
    factor = Fraction(factor)
    ch = out.shape[1]
    with tempfile.TemporaryDirectory(prefix="referencia_fija_") as tmp:
        ruta = os.path.join(tmp, "muestras.f32")
        with open(ruta, "wb") as destino:
            proceso = subprocess.Popen(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(fs), "-ac", str(ch),
                                        "-i", "-", "-af", filtro_velocidad(fs, 1 / factor, fs), "-f", "f32le",
                                        "-c:a", "pcm_f32le", "-"],
                                       stdin=subprocess.PIPE, stdout=destino, stderr=subprocess.PIPE, **SIN_VENTANA)
            try:
                for inicio in range(0, len(out), 1 << 17):
                    proceso.stdin.write(np.asarray(out[inicio:inicio + (1 << 17)], dtype=np.float32).tobytes())
                proceso.stdin.close()
                proceso.stdin = None
                _, error = proceso.communicate(timeout=180)
                if proceso.returncode:
                    raise RuntimeError("No se ha podido adaptar el doblaje: "
                                       + error.decode("utf-8", "replace")[-1200:])
            except BaseException:
                if proceso.poll() is None:
                    proceso.kill()
                proceso.communicate()
                raise
        n, resto = divmod(os.path.getsize(ruta), 4 * ch)
        if resto or abs(n - round(len(out) * float(factor))) > 4:
            raise RuntimeError("La adaptación no tiene el número de muestras esperado.")
        datos = np.memmap(ruta, dtype=np.float32, mode="r", shape=(n, ch))
        try:
            yield datos
        finally:
            datos._mmap.close()


def escalar_subtitulo(ruta, factor):
    if not os.path.isfile(ruta):
        return
    if os.path.islink(ruta):
        raise RuntimeError("Referencia fija: no se modifica un subtítulo que sea un enlace.")
    escala = dict(pre=0, k=float(factor) - 1, L=[0], inicios=[0], fines=[float("inf")], vel=[1, 1])
    convertir = _ass_mapeado if ruta.lower().endswith((".ass", ".ssa")) else _srt_mapeado
    with open(ruta, "rb") as f:
        datos, _ = convertir(f.read(), escala)
    with open(ruta, "wb") as f:
        f.write(datos)


def _al_reloj_original(funcion):
    """codificar / codificar_original: con la referencia fija, las muestras pasan antes al reloj del original."""
    firma = inspect.signature(funcion)

    @functools.wraps(funcion)
    def envoltorio(*args, **kwargs):
        v = firma.bind(*args, **kwargs).arguments
        ruta = v.get("path") or v.get("ruta")
        contexto = _referencia_para(ruta)
        if contexto is None:
            return funcion(*args, **kwargs)
        fs = v["fs"] if "fs" in v else int(v["plan"]["stream"]["sample_rate"])
        with muestras_al_original(v["out"], fs, contexto["factor"]) as muestras:
            v["out"] = muestras
            resultado = funcion(**v)
        contexto["convertidos"].add(_ruta_normal(ruta))
        return resultado
    return envoltorio


codificar = _al_reloj_original(codificar)
codificar_original = _al_reloj_original(codificar_original)


# ---------------------------------------------------------------- medida

def ncc_curve(a, b):
    """Correlación normalizada de a (corto) a lo largo de b (largo), o None. (Si a es más largo que b, None: antes
    fftconvolve los intercambiaba y fallaba con «operands could not be broadcast», con un vídeo de un minuto.)"""
    if len(a) > len(b) or not len(a):
        return None
    a = a - a.mean()
    na = np.linalg.norm(a)
    if na < 1e-6:
        return None
    c = fftconvolve(b, a[::-1], mode="valid")
    b2 = np.concatenate([[0.0], np.cumsum(b.astype(np.float64) ** 2)])
    nb = np.sqrt(np.maximum(b2[len(a):] - b2[:-len(a)], 1e-12))
    return c / (na * nb)


def ncc_varias(a, bs):
    """[ncc_curve(a, b) for b in bs] con todas las b de la misma longitud, haciendo la FFT de a una sola vez: lo mismo
    que fftconvolve por dentro (rfft de las dos al mismo tamaño, producto, irfft y el tramo «valid»), y sale igual bit
    a bit. La medida por tramos (viterbi) compara cada ventana del doblaje con cada desfase candidato, y desde la 1.4.6
    también con la mezcla: repetir la FFT de la ventana en cada uno la hacía el doble de lenta (3:41 de audio: 4,3 s
    frente a 2,1 s de la 1.4.5; así, 2,7 s)."""
    if not bs:
        return []
    m = len(bs[0])
    if len(a) > m or not len(a):
        return [None] * len(bs)
    a = a - a.mean()
    na = np.linalg.norm(a)
    if na < 1e-6:
        return [None] * len(bs)
    tam = m + len(a) - 1
    nf = sp_fft.next_fast_len(tam, True)
    A = sp_fft.rfftn(a[::-1], [nf], axes=[0])
    out = []
    for b in bs:
        c = sp_fft.irfftn(sp_fft.rfftn(b, [nf], axes=[0]) * A, [nf], axes=[0])[len(a) - 1:m]
        b2 = np.concatenate([[0.0], np.cumsum(b.astype(np.float64) ** 2)])
        nb = np.sqrt(np.maximum(b2[len(a):] - b2[:-len(a)], 1e-12))
        out.append(c / (na * nb))
    return out


def desfase_inicial(a, b, primero=False):
    """Se busca en ±30 s; si ahí no hay nada claro (p. ej. al doblaje le falta una intro de un minuto), en
    ±150 s; y si tampoco, en todo el original, aceptando solo una coincidencia clara (una película con
    minutos de más o de menos al principio: Indomables, +188 s).
    primero: en ±30 s, el de la primera ventana que encaje con claridad, no el de la mejor (para empezar el
    seguimiento, que va desde el principio: con trozos que faltan el desfase cambia a lo largo del episodio; La pelu
    del señor Pan 3x18: +1,01 s en el minuto 1 y +28,4 s en el 10, y empezando en +28,4 los primeros 78 s se quedaban
    con coincidencias casuales de la música). Sin él, la mejor (para saber cuánto se parece una pista)."""
    best = desfase_inicial_en(a, b, 30, primero)
    if best[1] >= 0.4:
        return best
    best = max(best, desfase_inicial_en(a, b, 150, True), key=lambda x: x[1])
    if best[1] >= 0.4:
        return best
    lejos = desfase_lejos(a, b)
    return lejos if lejos[1] >= 0.5 else best


# ---------------------------------------------------------------- velocidad (fps distintos)
# Si el doblaje va a otra velocidad (PAL: 25 fps frente a 23,976, un 4,3 % más rápido y más agudo), no se toca
# el castellano: se adapta el original a él (el vídeo sin recodificar, sus audios recodificados, sus subtítulos
# y capítulos reescalados). vel = velocidad del doblaje / la del original.
VELOCIDADES = [Fraction(1001, 960), Fraction(25, 24), Fraction(1001, 1000),        # 25/23,976 25/24 24/23,976
               Fraction(960, 1001), Fraction(24, 25), Fraction(1000, 1001)]
NOMBRES_FPS = {Fraction(1001, 960): ("25", "23,976"), Fraction(25, 24): ("25", "24"),
               Fraction(1001, 1000): ("24", "23,976")}


def texto_velocidad(vel, es_path=None, en_path=None):
    """«el doblaje va un 4,3 % más rápido (25 fps frente a 23,976)»: los fps de los vídeos si se conocen;
    si no, la conversión habitual a la que corresponde."""
    lado = "rápido" if vel > 1 else "lento"
    nombres = NOMBRES_FPS.get(vel) or tuple(reversed(NOMBRES_FPS.get(1 / vel, ())))
    if not nombres:         # no es un cambio de fps: el reloj de una grabación, una deriva medida, una cinta
        d = abs(float(vel) - 1)
        if d >= 0.001:
            return f"el doblaje va un {d * 100:.2f} % más {lado} que el original".replace(".", ",")
        return (f"el doblaje va {d * 1e6:.0f} ppm más {lado} que el original "
                f"({d * 3600:.2f} s por hora)".replace(".", ","))
    a, b = nombres
    fa, fb = (fps_video(es_path), fps_video(en_path)) if es_path and en_path else (None, None)
    num = lambda f: f"{float(f):.3f}".rstrip("0").rstrip(".").replace(".", ",")
    fps = f"{num(fa)} fps frente a {num(fb)}" if fa and fb and fa != fb else f"como {a} fps frente a {b}"
    pct = f"{abs(float(vel) - 1) * 100:.1f}".replace(".", ",")
    return f"el doblaje va un {pct} % más {lado} que el original ({fps})"


def velocidad_final(medida, en_len):
    """La proporción con la que se adapta el original a una velocidad medida (Fraction): una conversión habitual
    (o la misma velocidad) si encaja; si no, la fracción más sencilla que deje menos de DERIVA_REPARTIR_MS / 2 en
    todo el episodio. Con denominador <= 192000 el audio del original se acelera sin redondeos (filtro_velocidad)."""
    tol = DERIVA_REPARTIR_MS / 2000 / en_len
    for v in [Fraction(1)] + VELOCIDADES:
        if abs(float(medida / v) - 1) <= tol:
            return v
    for n in (1000, 3000, 10000, 30000, 100000, 192000):
        v = medida.limit_denominator(n)
        if abs(float(medida / v) - 1) <= tol:
            break
    return v


def filtro_velocidad(sr, vel, salida):
    """Filtro de ffmpeg que acelera una pista de sr Hz en la proporción vel (más rápida y más aguda, como una
    emisión PAL) y la deja a `salida` Hz. asetrate solo admite frecuencias enteras (con una expresión redondea: con
    1000/1001 se desvía 1,35 ms en 18 min): se pasa antes por un múltiplo del denominador y la proporción es exacta."""
    v = Fraction(vel)
    m = -(-sr // v.denominator)
    r1, r2 = v.denominator * m, v.numerator * m
    return (f"asetrate={r2}" if r1 == sr else f"aresample={r1},asetrate={r2}") + f",aresample={salida}"


def acelerar(x, vel):
    """El original a la velocidad del doblaje (vel > 1: el doblaje va más rápido y el original se acorta)."""
    if vel == 1:
        return x
    if max(vel.numerator, vel.denominator) <= 50000:
        return resample_poly(x, vel.denominator, vel.numerator, axis=0).astype(np.float32)
    # números grandes (una velocidad afinada): el filtro de resample_poly sería enorme; interpolación lineal por
    # bloques, que para medir y verificar basta
    v, n = float(vel), int(len(x) / float(vel))
    out = np.empty((n,) + x.shape[1:], np.float32)
    for i in range(0, n, 1 << 20):
        t = np.arange(i, min(i + (1 << 20), n)) * v
        j = np.minimum(t.astype(np.int64), len(x) - 2)
        w = (t - j).astype(np.float32).reshape((-1,) + (1,) * (x.ndim - 1))
        out[i:i + len(t)] = x[j] * (1 - w) + x[j + 1] * w
    return out


# lo medido con las marcas de tiempo se lleva al fps habitual que tenga a menos de un 0,2 %
FPS_HABITUALES = [Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30),
                  Fraction(48), Fraction(50), Fraction(60000, 1001), Fraction(60)]
_FPS_VIDEO = {}


def _fps_medidos(path, idx, que="packet"):
    """Fotogramas por segundo según las marcas de tiempo de tres trozos de 20 s del vídeo (al 10, 50 y 90 %): de sus
    paquetes («packet», sin decodificar) o de sus fotogramas («frame», decodificando). None si no se puede medir o si
    los trozos no van igual (fps variable: ahí se queda la etiqueta)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
    try:
        dur = float(r.stdout.strip())
    except ValueError:
        return None
    campo = "pts_time" if que == "packet" else "best_effort_timestamp_time"
    medidas = []
    for f in (0.1, 0.5, 0.9):
        ini = max(0.0, min(dur * f, dur - 20))
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(idx), "-read_intervals", f"{ini:.1f}%+20",
                            "-show_entries", f"{que}={campo}", "-of", "csv=p=0", path],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
        # (los fotogramas salen con una coma detrás: «0.040000,»)
        valores = (x.split(",")[0] for x in r.stdout.split())
        pts = sorted({float(x) for x in valores if x.replace(".", "", 1).replace("-", "", 1).isdigit()})
        if len(pts) >= 20 and pts[-1] - pts[0] >= 1:
            medidas.append((len(pts) - 1) / (pts[-1] - pts[0]))
    if not medidas or max(medidas) / min(medidas) - 1 > 0.01:
        return None
    return float(np.median(medidas))


def fps_video(path):
    """Fotogramas por segundo del vídeo (Fraction) o None. (1.4.34, la RAW de Roswell 1x01) La etiqueta del contenedor
    se comprueba con las marcas de tiempo: un MKV de DVD hecho con un mkvmerge viejo lleva la duración de un campo
    (20 ms) y ffprobe da 50 fps con 25 de verdad; al adaptar la velocidad del original, su vídeo salía al doble de
    rápido. Si los paquetes no van con la etiqueta, deciden los fotogramas decodificados (un entrelazado con un
    paquete por campo tiene el doble de paquetes que de fotogramas, y ahí la etiqueta acierta)."""
    idx = pista_video(path)
    if idx is None:
        return None
    try:
        st = os.stat(path)
        clave = (os.path.normcase(os.path.abspath(path)), st.st_size, st.st_mtime_ns)
    except OSError:
        clave = None
    if clave in _FPS_VIDEO:
        return _FPS_VIDEO[clave]
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(idx), "-show_entries",
                        "stream=r_frame_rate,avg_frame_rate", "-of", "json", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
    s = (json.loads(r.stdout or "{}").get("streams") or [{}])[0]
    fps = None
    for campo in ("avg_frame_rate", "r_frame_rate"):
        try:
            f = Fraction(s.get(campo) or "0")
            if 5 < f < 200:
                fps = f
                break
        except (ValueError, ZeroDivisionError):
            pass
    if fps:
        medido = _fps_medidos(path, idx, "packet")
        if medido and abs(float(fps) / medido - 1) > 0.01:
            medido = _fps_medidos(path, idx, "frame")
            if medido and abs(float(fps) / medido - 1) > 0.01:
                fps = next((f for f in FPS_HABITUALES if abs(float(f) / medido - 1) < 0.002),
                           Fraction(round(medido * 1000), 1000))
    if clave:
        _FPS_VIDEO[clave] = fps
    return fps


def fps_variable(path):
    """¿El vídeo va a fotogramas por segundo variables? Se mira cuánto dura cada fotograma en tres trozos de 20 s
    (al 10, 50 y 90 %): con fps constante todos duran lo mismo (±1,5 ms: las marcas de un MKV van en ms)."""
    idx = pista_video(path)
    if idx is None:
        return False
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
    try:
        dur = float(r.stdout.strip())
    except ValueError:
        return False
    d = []
    for f in (0.1, 0.5, 0.9):
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(idx), "-read_intervals",
                            f"{dur * f:.1f}%+20", "-show_entries", "packet=pts_time", "-of", "csv=p=0", path],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
        pts = sorted(float(x) for x in r.stdout.split() if x.replace(".", "", 1).replace("-", "", 1).isdigit())
        d += [b - a for a, b in zip(pts, pts[1:]) if b > a]
    if len(d) < 20:
        return False
    d = np.array(d)
    return bool(np.mean(np.abs(d - np.median(d)) > 0.0015) > 0.02)


def velocidad_por_fps(es_path, en_path):
    """La conversión habitual que corresponde a los fps de los dos vídeos (una pista, no una certeza: con
    telecine el fps cambia y la velocidad no), o None."""
    a, b = fps_video(es_path), fps_video(en_path)
    if not a or not b:
        return None
    return next((v for v in VELOCIDADES if abs(float(a / b) / float(v) - 1) < 0.0005), None)


def detectar_velocidad(es_path, en_path, en8, pistas, p, audios=None):
    """Velocidad del doblaje frente al original (Fraction; 1 = la misma), probada con el audio: con la
    velocidad buena alguna pista del doblaje (la versión original si la trae, o la música) encaja con
    claridad. Devuelve (vel, audio a 8 kHz de cada pista del doblaje, que se reutiliza, si solo encaja con la
    envolvente: el doblaje tiene el tono corregido y se mide con envolvente_ar).
    audios: esas pistas ya leídas (se leen a la vez que el original), o None para leerlas aquí."""
    if audios is None:
        audios = [cargar(es_path, s, AR, 2) for s in pistas]
    # se prueba con la mezcla (L+R) y con el lateral (L-R): el diálogo va en el centro y en el lateral queda la música
    # y los efectos comunes; con voces distintas la mezcla puede no parecerse nada (Buzz Lightyear 1x48: mezcla
    # 0,04-0,38, lateral 0,44-0,78 a 25/23,976; solo con la mezcla no se encontraba la velocidad, se medía todo con la
    # imagen y salía peor: cabecera mal y escalones de 80 ms). En una pista mono el lateral es cero y no cuenta.
    senales = (lambda x: x[:, 0] + x[:, 1], lambda x: x[:, 0] - x[:, 1])
    pares = [(f(en8), [f(a) for a in audios]) for f in senales]        # (original, pistas del doblaje)
    v = buscar_velocidad(es_path, en_path, en8, audios, pares, p)
    if v is None:
        # nada encaja: quizá uno de los dos archivos tiene los canales izquierdo y derecho cambiados, y su lateral
        # va con el signo al revés (la correlación sale negativa y no se ve). Se prueba la lateral invertida
        # (solo la misma velocidad y las conversiones habituales: con las dos rarezas a la vez no merece la pena el
        # barrido, que es lo lento cuando el audio no se parece nada y se acaba midiendo con la imagen)
        # (y la mezcla invertida: un doblaje entero con la onda al revés, sin otra señal que lo diga; 1.4.39)
        v = buscar_velocidad(es_path, en_path, en8, audios, [(e, [-m for m in ds]) for e, ds in reversed(pares)], p, True)
    v, con_envolvente = v or (Fraction(1), False)
    # las pistas con la onda al revés, del derecho: de aquí en adelante todo lo que compara ondas las ve bien (se oyen igual;
    # lo que se monta no se toca)
    ref = acelerar(pares[0][0][:int(800 * AR * float(v))], v)
    for i, m in enumerate(pares[0][1]):
        r = onda_al_reves(m, ref)
        if r is None:
            continue
        audios[i] = -audios[i]
        p(f"Pista {i + 1} del doblaje: tiene la onda al revés (polaridad invertida; no se oye); se mide dándole la vuelta "
          f"(parecido {r[1]:.2f} en vez de {max(r[0], 0.0):.2f})")
        if con_envolvente and r[1] >= 0.5:
            con_envolvente = False
            p("Con la onda del derecho ya encaja: se mide con ella y no con la envolvente")
    return v, audios, con_envolvente


def encaja_velocidad(med, base, env=False):
    """med: (mejor parecido de una ventana que confirma otra en el mismo desfase, ventanas en el mismo desfase, su
    parecido medio, ventanas que hay, mejor ventana suelta), de buscar_velocidad. Encaja con claridad (una ventana >=
    0,5, confirmada por otra) o, aunque el parecido sea flojo, varias ventanas separadas por minutos caen en el mismo
    desfase (una casualidad no se repite así) muy por encima de la velocidad descartada (base). Con la envolvente,
    ENV_CONFIRMADA y ENV_MEDIA (sin relación ya da 0,2-0,3)."""
    c, n, media, total, _ = med
    uno, varias, margen = (ENV_CONFIRMADA, ENV_MEDIA, 0.15) if env else (0.5, 0.2, 0.1)
    return (c >= uno and c >= base + 0.2) or (n >= min(3, max(2, total)) and media >= varias
                                              and media >= base + margen)


def base_envolvente(m1e):
    """Lo que encaja con la envolvente a la misma velocidad, para que otra velocidad tenga que superarlo: lo que
    confirman al menos dos ventanas (nunca menos que dos audios sin relación). Una ventana suelta no: la envolvente
    tolera un 4 % de velocidad de más en un trozo de música lenta (La pelu del señor Pan 3x21: una ventana a 0,80 a la
    misma velocidad, sin otra que la confirmara, impedía la PAL, con 0,94-0,98 confirmadas)."""
    c, n, media, _, _ = m1e
    return max(c, media if n >= 2 else 0.0, ENV_RUIDO)


def buscar_velocidad(es_path, en_path, en8, audios, pares, p, invertida=False):
    """La velocidad con la que alguna señal del doblaje encaja con la del original (pares: [(original, [pistas del
    doblaje])]) y si solo encaja con la envolvente: (vel, con_envolvente), o None. invertida: con las
    señales invertidas (el informe lo dice y no se hace el barrido)."""
    nota = " con la onda invertida (canales cambiados o polaridad al revés en uno de los archivos)" if invertida else ""
    tono = ("; la onda del doblaje no coincide con la del original (tono corregido u otra mezcla): se mide con la "
            "envolvente del sonido")
    env_doblaje = {}

    def medida(v, env=False):
        """(mejor parecido de una ventana que confirma otra en el mismo desfase, ventanas que dan el mismo desfase, su
        parecido medio, ventanas que hay, mejor parecido de una ventana suelta). env: con las envolventes (solo hacen
        falta los primeros minutos: las ventanas van hasta el minuto 10, ±150 s)."""
        if env:
            if not env_doblaje:
                env_doblaje.update({(i, j): envolvente_ar(m[:800 * AR]) for i, (_, ds) in enumerate(pares)
                                    for j, m in enumerate(ds)})
            vs = []
            for i, (e, ds) in enumerate(pares):
                eo = envolvente_ar(acelerar(e[:int(950 * AR * float(v))], v))
                vs += [ventanas_desfase(env_doblaje[(i, j)], eo, 150) for j in range(len(ds))]
        else:
            # (del original solo hace falta hasta el minuto 13: las ventanas van del 1 al 10, ±150 s; acelerarlo
            # entero, por cada velocidad, era lo mismo pero mucho más lento y con más memoria en una película)
            vs = [ventanas_desfase(m, acelerar(e[:int(800 * AR * float(v))], v), 150) for e, ds in pares for m in ds]
        suelta = max((c for w in vs for _, c in w), default=-1.0)
        # una ventana sola no basta si hay más con las que comprobarla: otra en el mismo desfase (±50 ms), aunque sea
        # floja (>= 0,2); con dos ventanas o menos (un archivo corto), como antes
        confirmada = max((c for w in vs for j, (L, c) in enumerate(w)
                          if len(w) < 3 or any(i != j and abs(L2 - L) <= 0.05 and c2 >= 0.2
                                               for i, (L2, c2) in enumerate(w))), default=-1.0)
        n, media, _ = max((coherencia(w) for w in vs), default=(0, 0.0, 0.0))
        return confirmada, n, media, max((len(w) for w in vs), default=0), suelta

    vale = encaja_velocidad
    m1 = medida(Fraction(1))
    base = m1[4]
    if vale(m1, -1.0):
        if invertida:
            p(f"Velocidad: la misma que el original{nota}")
        return Fraction(1), False
    pista = velocidad_por_fps(es_path, en_path) or Fraction(len(en8), max(1, max(len(a) for a in audios)))
    mejor = None
    candidatas = sorted(VELOCIDADES, key=lambda v: abs(v - pista))
    for v, med in zip(candidatas, en_paralelo(medida, candidatas)):       # todas a la vez; se elige igual que antes
        if vale(med, base) and (mejor is None or (med[1], med[2]) > (mejor[1][1], mejor[1][2])):
            mejor = (v, med, False)
    if mejor is None and not invertida:
        # ¿la onda no puede coincidir? Con la envolvente: a la misma velocidad (un audio estirado y vuelto a encoger sin
        # cambiar el tono: «Voy a brillar», DVD-Rip a 23,976 de un DVD PAL, 0,02-0,06 con la onda y 0,89/0,43/0,63 con
        # la envolvente en el mismo desfase; antes se buscaba cualquier velocidad, lo más lento, para nada) y en las dos
        # conversiones más cercanas a la de los fps. También 24/23,976 (repaso de puntos débiles, 17-11-2026): se daba
        # por hecho que con un 0,1 % la onda ya encajaría, pero con otra mezcla no encaja a ninguna velocidad, y con la
        # envolvente a la misma velocidad las ventanas de los minutos 1 a 10 se separan 120 ms cada dos minutos (la guía
        # de otra mezcla de Top Dog, B, no se reconocía; 15 min fabricados con otra mezcla a 24/23,976: «¿es el mismo
        # episodio?»)
        m1e = medida(Fraction(1), True)
        if vale(m1e, ENV_RUIDO, True):
            mejor = (Fraction(1), m1e, True)
        for v in candidatas[:2]:
            if v != 1:
                med = medida(v, True)
                if vale(med, base_envolvente(m1e), True) and (mejor is None or (med[1], med[2]) >
                                                               (mejor[1][1], mejor[1][2])):
                    mejor = (v, med, True)
    if mejor:
        v, (c, n, media, _, _), con_envolvente = mejor
        if v == 1:
            p(f"Velocidad: la misma que el original; el audio del doblaje está procesado (su onda no coincide con la "
              f"del original: estirado sin cambiar el tono): se mide con la envolvente del sonido (confianza "
              f"{max(c, media):.2f}, {n} ventanas en el mismo desfase){nota}")
            return v, True
        p(f"Velocidad: {texto_velocidad(v, es_path, en_path)}; se adapta el original al doblaje "
          f"(confianza {max(c, media):.2f}, {n} ventanas en el mismo desfase; a la misma velocidad {base:.2f}){nota}"
          + (tono if con_envolvente else ""))
        return v, con_envolvente
    if invertida:
        return None
    # ninguna conversión de fps habitual: cualquier velocidad entre -10 % y +10 % (una captura de VHS lenta, una
    # transferencia de cinta, un audio de 44,1 kHz tomado por 48: +8,8 %), con los golpes de sonido; solo si alguna
    # pista encaja con claridad
    p("Velocidad: no encaja a la misma velocidad ni con ninguna conversión habitual; se busca cualquier otra...")
    candidatos = sorted(((e, m) for e, ds in pares for m in ds), key=lambda x: -desfase_inicial_en(x[1], x[0], 30)[1])
    for e, m in candidatos:
        e_en = envolvente(e)
        t_en = np.arange(len(e_en), dtype=np.float64)
        y_de_v = lambda v: np.interp(np.arange(int(len(e_en) / v)) * v, t_en, e_en).astype(np.float32)
        v, conf = barrido_velocidad(envolvente(m), y_de_v)
        if conf < 0.5:
            continue
        v = Fraction(v).limit_denominator(20000)
        med = medida(v)
        c = max(med[0], med[2])
        if vale(med, base):
            p(f"Velocidad: {texto_velocidad(v, es_path, en_path)} (no es una conversión de fps habitual); se adapta "
              f"el original al doblaje (confianza {c:.2f}, a la misma velocidad {base:.2f}){nota}")
            return v, False
    return None


FR_ENV = 100            # tramas por segundo de las señales de golpes (envolvente del audio, cambios de plano)


def envolvente(x, fs=AR):
    """Los golpes del sonido (subidas de energía en tramas de 10 ms), para medir la velocidad sin que importe el tono
    ni el desfase: con una velocidad distinta el audio cambia de tono y la correlación directa ya no encaja."""
    F = fs // FR_ENV
    e = np.log10(np.sqrt((x[:len(x) // F * F].astype(np.float64).reshape(-1, F) ** 2).mean(1)) + 1e-4)
    d = gaussian_filter1d(np.maximum(np.diff(e, prepend=e[:1]), 0), 1.0)
    return (d - d.mean()).astype(np.float32)


# Doblajes con el tono corregido (muchos DVD PAL: acelerados al 4 % sin que suba el tono). Su onda no coincide nunca con
# la del original, ni remuestreado (el tono, un 4 % más alto) ni acelerado sin cambiar el tono (dos aceleraciones
# hechas por separado no dan la misma onda): un doblaje fabricado así a partir del propio original daba 0,02-0,29, y el
# latino del Kojak 4x24, 0,02-0,06, así que la velocidad no salía y se medía con la imagen. La envolvente de amplitud no
# depende de la fase ni del tono: el fabricado, 0,98-0,99 (al ±10 ms); el 4x24, 0,63/0,92/0,34 en el mismo desfase;
# dos audios sin relación, 0,2-0,3 (por eso sus umbrales son más altos)
ENV_CONFIRMADA, ENV_MEDIA = 0.6, 0.45
ENV_MISMO_SONIDO = 0.9     # parecido mediano de la envolvente para medir con ella si también hay imagen
ENV_RUIDO = 0.25           # lo que da la envolvente de dos audios sin relación (para la misma velocidad)


ENV_ESTABLE = 0.010        # s: p90 de lo que cambia el desfase de una ventana de seguir() a la siguiente


def envolvente_precisa(pts):
    """¿La medida con la envolvente (pts de seguir) es de fiar sin la imagen? Si el parecido mediano es el del mismo
    sonido o, aunque sea algo menor, casi todo encaja (GUIA_SIN_IMAGEN) y el desfase apenas se mueve de una ventana a
    la siguiente (con otra mezcla el diálogo lo hace saltar: Kojak 4x24 latino, saltos de ida y vuelta de 0,18 s)."""
    if not len(pts):
        return False
    s = pts[:, 2]
    if float(np.median(s)) >= ENV_MISMO_SONIDO:
        return True
    buenos = pts[s > 0.4]
    if float((s > 0.4).mean()) < GUIA_SIN_IMAGEN or len(buenos) < 30:
        return False
    return float(np.percentile(np.abs(np.diff(buenos[:, 1])), 90)) <= ENV_ESTABLE


def envolvente_ar(x, trozo=60 * AR, margen=4 * AR):
    """La envolvente de amplitud del sonido (300-3000 Hz, suavizada a 25 Hz, sin su media de ±1 s), a AR, por trozos
    (la memoria de un episodio en float64 no hace falta)."""
    banda = butter(4, (300, 3000), btype="band", fs=AR, output="sos")
    suave = butter(2, 25, fs=AR, output="sos")
    x = np.asarray(x)
    out = np.empty(len(x), np.float32)
    for i in range(0, len(x), trozo):
        a, b = max(0, i - margen), min(len(x), i + trozo + margen)
        e = sosfiltfilt(suave, np.abs(sosfiltfilt(banda, np.asarray(x[a:b], np.float64))))
        n = min(trozo, len(x) - i)
        out[i:i + n] = e[i - a:i - a + n]
    return out - uniform_filter1d(out, 2 * AR)


def barrido_velocidad(x, y_de_v, lo=0.90, hi=1.10):
    """Velocidad v (doblaje / original) entre lo y hi con la que las señales de golpes encajan mejor: x la del
    doblaje; y_de_v(v) la del original acelerada v. Tres trozos del doblaje (al 15, 45 y 75 %) se buscan en todo el
    original: de 60 s cada 400 ppm y luego de 240 s cada 40 ppm alrededor de la mejor. Devuelve (v, confianza).
    Con la guía de Crash Canyon a 0,3 %, 1 %, -1,7 %, 2,5 %, PAL, 6 % y -7 %: error de 0 a 27 ppm, confianza 0,96."""
    n = len(x)

    def puntua(v, seg):
        y = y_de_v(v)
        cs = []
        for f in (0.15, 0.45, 0.75):
            t = x[int(f * n):int(f * n) + seg]
            c = ncc_curve(t, y) if len(t) == seg and len(y) > seg else None
            cs.append(float(c.max()) if c is not None and len(c) else 0.0)
        return float(np.mean(cs))

    seg = min(60 * FR_ENV, n // 4)
    vs = np.arange(lo, hi, 4e-4)
    v0 = float(vs[int(np.argmax([puntua(v, seg) for v in vs]))])
    seg = min(240 * FR_ENV, n // 4)
    vs = np.arange(v0 - 6e-4, v0 + 6e-4, 4e-5)
    sc = [puntua(v, seg) for v in vs]
    return float(vs[int(np.argmax(sc))]), max(sc)


def desfase_lejos(a, b, bloque=600):
    """El desfase de la primera ventana del doblaje que encaje con claridad en cualquier punto del original.
    Se recorre el original por bloques de `bloque` s para no gastar memoria con películas enteras."""
    W, B = 20 * AR, bloque * AR
    for t0 in (60, 180, 300, 420, 600):
        s = t0 * AR
        if s + W > len(a):
            break
        mejor = (0.0, -1.0)
        for lo in range(0, max(1, len(b) - W), B):
            trozo = b[lo:lo + B + W]
            if len(trozo) <= W:
                continue
            c = ncc_curve(a[s:s + W], trozo)
            if c is None or not len(c):
                continue
            i = int(np.argmax(c))
            if c[i] > mejor[1]:
                mejor = ((lo + i - s) / AR, float(c[i]))
        if mejor[1] >= 0.5:
            return mejor
    return (0.0, -1.0)


def ventanas_desfase(a, b, rango):
    """(desfase, parecido) de ventanas de 20 s del doblaje al minuto 1, 3, 5, 7 y 10, buscadas en ±rango s. Si no caben
    al menos tres (un doblaje de menos de 5:20), cinco repartidas por todo él, de hasta 20 s: en uno de un minuto no
    cabía ninguna y no se encontraba otra velocidad («apenas hay coincidencias»)."""
    dur = len(a) / AR
    fijas = [(t0, 20.0) for t0 in (60, 180, 300, 420, 600) if t0 + 20 <= dur]
    if len(fijas) < 3:
        w = min(20.0, dur / 6)
        fijas = [(dur * f - w / 2, w) for f in (0.15, 0.32, 0.5, 0.68, 0.85)] if w >= 2 else []
    out = []
    for t0, w in fijas:
        s, W, S = int(t0 * AR), int(w * AR), rango * AR
        lo, hi = max(0, s - S), min(len(b), s + W + S)
        c = ncc_curve(a[s:s + W], b[lo:hi])
        if c is None:
            continue
        i = int(np.argmax(c))
        out.append(((lo + i - s) / AR, float(c[i])))
    return out


# La onda de una pista puede ir al revés (la polaridad invertida: cada subida, una bajada): se oye exactamente igual, pero
# su correlación con el original sale negativa, y mirando solo la positiva parecía otro sonido. El inglés de El increíble
# Hulk 2x07 (1.4.39) daba 0,27 tal cual y 0,92 del revés: se quedaba sin guía y se medía con la imagen, 13 minutos más y
# peor. Se mira con las mismas ventanas: lo más alto y lo más bajo de cada curva
POLARIDAD_MIN = 0.3         # parecido medio de las ventanas que, del revés, caen en el mismo desfase...
POLARIDAD_GANA = 0.15       # ...y lo que tiene que ganar al del derecho


def onda_al_reves(a, b, rango=150):
    """¿Es a (mono a AR) la onda de b con la polaridad invertida? (parecido del derecho, parecido del revés) si lo es;
    None si no. Lo dicen al menos dos ventanas de 20 s en el mismo desfase (las de ventanas_desfase)."""
    bien, mal = [], []
    for t0 in (60, 180, 300, 420, 600):
        s, W, S = t0 * AR, 20 * AR, rango * AR
        if s + W > len(a):
            break
        lo, hi = max(0, s - S), min(len(b), s + W + S)
        c = ncc_curve(a[s:s + W], b[lo:hi])
        if c is None:
            continue
        for lista, q in ((bien, c), (mal, -c)):
            i = int(np.argmax(q))
            lista.append(((lo + i - s) / AR, float(q[i])))
        if bien[-1][1] >= 0.6 and bien[-1][1] >= mal[-1][1]:     # (va del derecho: no hace falta mirar más)
            return None
    (_, derecho, _), (n, reves, _) = coherencia(bien), coherencia(mal)
    return (derecho, reves) if n >= 2 and reves >= POLARIDAD_MIN and reves >= derecho + POLARIDAD_GANA else None


def coherencia(ventanas):
    """(cuántas ventanas dan el mismo desfase, ±50 ms, su parecido medio, ese desfase)."""
    mejor = (0, 0.0, 0.0)
    for L, _ in ventanas:
        g = [(x, c) for x, c in ventanas if abs(x - L) <= 0.05]
        mejor = max(mejor, (len(g), float(np.mean([c for _, c in g])), float(np.median([x for x, _ in g]))))
    return mejor


def desfase_inicial_en(a, b, rango, primero=False):
    """primero: el de la primera ventana que encaje con claridad (en ±150 s puede haber más de un
    desfase en el episodio, y el seguimiento empieza por el principio)."""
    best = (0.0, -1.0)
    for t0 in (60, 180, 300, 420, 600):
        s, W, S = t0 * AR, 20 * AR, rango * AR
        if s + W > len(a):
            break
        lo, hi = max(0, s - S), min(len(b), s + W + S)
        c = ncc_curve(a[s:s + W], b[lo:hi])
        if c is None:
            continue
        i = int(np.argmax(c))
        if primero and c[i] >= 0.5:
            return (lo + i - s) / AR, float(c[i])
        if c[i] > best[1]:
            best = ((lo + i - s) / AR, float(c[i]))
    return best


def seguir(a, b, lag0):
    """Desfase (t_orig - t_doblaje) en ventanas de 6 s cada segundo. Si lleva 30 s sin coincidencias
    (p. ej. al doblaje le falta un trozo grande), cada 5 s se busca también en ±150 s."""
    WIN, STEP, SEARCH = 6 * AR, AR, 8 * AR

    def medir(t, lag, sr):
        lo, hi = int(max(0, t + lag - sr)), int(min(len(b), t + lag + WIN + sr))
        if hi - lo < WIN:
            return None
        c = ncc_curve(a[t:t + WIN], b[lo:hi])
        if c is None:
            return None
        i = int(np.argmax(c))
        return lo + i - t, float(c[i])

    pts, lag, ult = [], lag0 * AR, 0
    for t in range(0, len(a) - WIN, STEP):
        m = None
        if t - ult >= 30 * AR and (t // STEP) % 5 == 0:
            m = medir(t, lag, 150 * AR)
            if m and m[1] < 0.6:        # lejos solo vale una coincidencia clara
                m = None
        if m is None:
            m = medir(t, lag, SEARCH if t - ult < 90 * AR else 3 * SEARCH)
        if m is None:
            continue
        L, s = m
        if s > 0.4:
            lag, ult = L, t
        pts.append(((t + WIN / 2) / AR, L / AR, s))
    return np.array(pts)


def buscar_niveles(pts, k, tol=0.020, min_n=5, span=60.0):
    """Desfases que aparecen de forma coherente (>= min_n puntos en menos de `span` s)."""
    g = pts[pts[:, 2] > 0.25]
    t, v, s = g[:, 0], g[:, 1] - k * g[:, 0], g[:, 2]
    niveles = []
    for j in np.argsort(-s):
        c = float(np.median(v[np.abs(v - v[j]) < tol]))
        if any(abs(c - L) < MIN_JUMP for L in niveles):
            continue
        tt = np.sort(t[np.abs(v - c) < tol])
        if len(tt) and (np.searchsorted(tt, tt + span) - np.arange(len(tt))).max() >= min_n:
            niveles.append(c)
    return sorted(niveles)


def viterbi(a, b, niveles, k, fs=AR, win=2.0, mezcla=None):
    """Asigna cada tramo de 0,25 s del doblaje a un nivel de desfase (a, b muestreadas a fs).
    mezcla: (a, b) de la mezcla cuando a y b son la lateral; cada tramo vale lo que encaje con la que mejor encaje. Donde
    la lateral calla (una escena en mono) no dice nada y el tramo seguía en el desfase de antes hasta que la lateral
    volvía a sonar: el cambio caía tarde, más allá de lo que mira afinar_salto (One Piece 1x01 de Netflix, 1 s; con 6 s
    en mono, 5 s)."""
    HOP, WIN, FINE = fs // 4, int(win * fs), int(0.045 * fs)
    n = (len(a) - WIN) // HOP
    S = len(niveles)
    E = np.zeros((n, S))
    E2 = np.full((n, S), -np.inf)       # con la mezcla (sin ella, E queda como siempre)

    def bloque(f0):             # filas f0..f0+255 (cada fila es independiente: van por bloques en hilos)
        for f in range(f0, min(f0 + 256, n)):
            t = f * HOP
            for x_, y_, D in [(a, b, E)] + ([(mezcla[0], mezcla[1], E2)] if mezcla is not None else []):
                x = x_[t:t + WIN]
                if len(x) < WIN or np.linalg.norm(x) < 1e-3:
                    continue
                js, ys = [], []
                for j, L in enumerate(niveles):
                    c = int(round(t + (L + k * t / fs) * fs))
                    lo, hi = c - FINE, c + FINE + WIN
                    if lo < 0 or hi > len(y_):
                        continue
                    js.append(j)
                    ys.append(y_[lo:hi])
                for j, cc in zip(js, ncc_varias(x, ys)):     # (la FFT de la ventana, una vez para todos los niveles)
                    if cc is not None:
                        D[f, j] = cc.max()

    en_paralelo(bloque, range(0, n, 256))
    if mezcla is not None:
        E = np.maximum(E, E2)
    dp, bp = E[0].copy(), np.zeros((n, S), np.int32)
    idx = np.arange(S)
    for f in range(1, n):
        j = int(np.argmax(dp)); sw = dp[j] - PEN > dp
        bp[f] = np.where(sw, j, idx)
        dp = np.where(sw, dp[j] - PEN, dp) + E[f]
    path = np.zeros(n, int); path[-1] = int(np.argmax(dp))
    for f in range(n - 1, 0, -1):
        path[f - 1] = bp[f, path[f]]
    # segmentos: [inicio, fin, nivel] en tiempo del doblaje
    tc = (np.arange(n) * HOP + WIN / 2) / fs
    segs, s0 = [], 0
    for f in range(1, n + 1):
        if f == n or path[f] != path[f - 1]:
            segs.append([tc[s0] - HOP / fs / 2, tc[f - 1] + HOP / fs / 2, niveles[path[s0]]])
            s0 = f
    # absorber segmentos diminutos en el vecino de nivel más parecido
    while len(segs) > 1:
        dur = [s[1] - s[0] for s in segs]
        i = int(np.argmin(dur))
        if dur[i] >= MIN_SEG:
            break
        cand = [j for j in (i - 1, i + 1) if 0 <= j < len(segs)]
        j = min(cand, key=lambda j: abs(segs[j][2] - segs[i][2]))
        segs[j][0], segs[j][1] = min(segs[j][0], segs[i][0]), max(segs[j][1], segs[i][1])
        del segs[i]
        segs = fusionar_iguales(segs)
    return segs


def fusionar_iguales(segs):
    """Une tramos seguidos con casi el mismo desfase. Se compara cada tramo con su vecino, no con
    el primero de la cadena: -298, -259, -354 ms es un salto real de 95 ms, no un único nivel."""
    out = [segs[0]]
    for prev, s in zip(segs, segs[1:]):
        if abs(s[2] - prev[2]) < MIN_JUMP:
            out[-1][1] = s[1]
        else:
            out.append(s)
    return out


def excursiones(segs):
    """Tramos cortos cuyo desfase se aparta mucho y luego vuelve al de antes. Un cambio de montaje
    deja el desfase cambiado; esto es música o efectos colocados en otro sitio en la mezcla del
    doblaje, con el diálogo en su sitio, así que no hay que cortar."""
    return [(s[0], s[1], s[2] - p[2], s[2]) for p, s, n in zip(segs, segs[1:], segs[2:])
            if s[1] - s[0] < MAX_EXC and abs(p[2] - n[2]) < MIN_EXC / 2
            and min(abs(s[2] - p[2]), abs(s[2] - n[2])) > MIN_EXC]


def ajustar(pts, segs, k0, margen=3.5):
    """Deriva común k y desfase de cada segmento (mediana ponderada de puntos fiables). Se descartan
    los puntos a menos de `margen` s de un cambio: su ventana de medida lo abarca."""
    fronteras = np.array([s[1] for s in segs[:-1]])
    t, l, s = pts[:, 0], pts[:, 1], pts[:, 2]
    sid = np.searchsorted(fronteras, t)
    lejos = np.ones(len(t), bool) if not len(fronteras) else \
        np.min(np.abs(t[:, None] - fronteras[None, :]), 1) > margen
    nivel = np.array([segs[i][2] for i in sid])
    ok = lejos & (s > 0.2) & (np.abs(l - k0 * t - nivel) < 0.06)
    # deriva: regresión robusta con una ordenada por segmento
    fit = ok & (s > 0.35)
    k = k0
    if fit.sum() >= 30:
        cols = sorted(set(sid[fit]))
        X = np.zeros((fit.sum(), len(cols) + 1))
        X[np.arange(fit.sum()), [cols.index(i) for i in sid[fit]]] = 1
        X[:, -1] = t[fit]; y = l[fit]
        keep = np.ones(len(y), bool)
        for _ in range(4):
            coef, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
            r = np.abs(y - X @ coef)
            keep = r < max(3 * np.median(r[keep]), 0.004)
        k = float(coef[-1])
    L = []
    for i, sg in enumerate(segs):
        m = ok & (sid == i)
        if m.sum() < 3:
            L.append(sg[2]); continue
        v, w = l[m] - k * t[m], s[m]
        o = np.argsort(v); cw = np.cumsum(w[o])
        L.append(float(v[o][np.searchsorted(cw, cw[-1] / 2)]))
    return k, L, [int((ok & (sid == i)).sum()) for i in range(len(segs))]


def afinar_salto(a, b, t, La, Lb, k, mezcla=None):
    """Instante exacto (s del doblaje) en que el desfase pasa de La a Lb cerca de t: primero con
    ventanas de 0,25 s en ±3 s y luego con ventanas de 0,1 s cada 5 ms en ±0,3 s.
    mezcla: (doblaje, original, ana), los dos a AR en estéreo, cuando a y b son la lateral: se mide también con la
    mezcla (ana(L+R)) alrededor de t. Donde la lateral calla (una escena en mono) no dice nada del salto y lo decidía
    el ruido de los códecs: One Piece 1x01 de Netflix (04-11-2026, un compañero del usuario), la escena de después de
    la cortinilla en mono y el corte 1 s tarde; ese segundo de ambiente sonaba antes de la cortinilla y otra vez al
    final, y la música de la cortinilla entraba a medias. Con la mezcla, 0,97-0,99 a cada lado del empalme."""
    pares = [(a, b, 0, 0)]
    if mezcla is not None:
        pares.append(mezcla_local(*mezcla, t, La, Lb, k))
    t = salto_en(pares, t, La, Lb, k, 3.0, 0.25, 0.02)
    return salto_fino(pares, t, La, Lb, k)


def mezcla_local(es, en, ana, t, La, Lb, k, margen=10.0):
    """La mezcla (ana(L+R)) del doblaje y del original solo alrededor de t (entera, en una película, serían cientos de
    MB), con la muestra de cada pista en que empieza: (x, y, i0, j0), como los pares de salto_en y salto_fino. El margen
    deja fuera de lo que se mide los bordes de los filtros de ana (envolvente_ar: 4 s y la media de ±1 s)."""
    i0, i1 = max(0, int((t - margen) * AR)), min(len(es), int((t + margen) * AR))
    j0 = max(0, int(((t - margen) * (1 + k) + min(La, Lb)) * AR))
    j1 = min(len(en), int(((t + margen) * (1 + k) + max(La, Lb)) * AR))
    mono = lambda z: np.asarray(z[:, 0], np.float32) + np.asarray(z[:, 1], np.float32)
    x = ana(mono(es[i0:i1])) if i1 > i0 else np.zeros(0, np.float32)
    y = ana(mono(en[j0:j1])) if j1 > j0 else np.zeros(0, np.float32)
    return x, y, i0, j0


def salto_fino(pares, t, La, Lb, k, span=0.3):
    """Ajuste fino: tramas de 2,5 ms con el error normalizado frente a las dos predicciones, para que
    cada trama pese lo mismo suene fuerte o flojo (la correlación de ventanas largas se va hacia la
    parte fuerte). El desfase exacto de cada lado se mide con 1 s justo antes y justo después.
    pares: [(doblaje, original, muestra en que empieza cada uno)], la lateral y la mezcla: se suman sus errores (donde
    una calla, sus tramas valen lo mismo con los dos desfases y no inclinan nada)."""
    N, i0, i1 = int(0.0025 * AR), int((t - span) * AR), int((t + span) * AR)
    n = (i1 - i0) // N
    coste, alguno = np.zeros(n + 1), False
    for a, b, ia, jb in pares:
        if i0 - AR - ia < 0 or i1 + AR - ia > len(a):
            continue

        def desfase(L, x0):             # desfase entero (muestras) que mejor encaja en el doblaje desde x0, 1 s
            c = int(round((L + k * t) * AR))
            if x0 + c - 10 - jb < 0 or x0 + c + AR + 10 - jb > len(b):
                return c
            cc = ncc_curve(a[x0 - ia:x0 - ia + AR], b[x0 + c - 10 - jb:x0 + c + AR + 10 - jb])
            return c - 10 + int(np.argmax(cc)) if cc is not None else c

        cA, cB = desfase(La, i0 - AR), desfase(Lb, i1)
        if min(i0 + cA, i0 + cB) - jb < 0 or max(i1 + cA, i1 + cB) - jb > len(b):
            continue
        x = a[i0 - ia:i0 - ia + n * N].reshape(n, N)

        def error(c):
            p_ = b[i0 + c - jb:i0 + c - jb + n * N].reshape(n, N)
            return ((x - p_) ** 2).sum(1) / ((x ** 2).sum(1) + (p_ ** 2).sum(1) + 1e-9)

        eA, eB = error(cA), error(cB)
        coste += np.concatenate([[0.0], np.cumsum(eA)]) + eB.sum() - np.concatenate([[0.0], np.cumsum(eB)])
        alguno = True
    return (i0 + int(np.argmin(coste)) * N) / AR if alguno else t


def salto_en(pares, t, La, Lb, k, span, win, hop):
    """Ventanas de `win` s cada `hop` s en t±span, comparadas con el original en los dos desfases;
    el salto es el punto que deja más coincidencias con La antes y con Lb después.
    pares: como en salto_fino; cada ventana vale lo que encaje con la señal que mejor encaje (la lateral calla en una
    escena en mono, y con otro diálogo la mezcla encaja poco donde se habla)."""
    W, H, F = int(win * AR), int(hop * AR), int(0.01 * AR)
    fin = max(ia + len(a) for a, _, ia, _ in pares)
    x0s = list(range(max(0, int((t - span) * AR)), min(fin - W, int((t + span) * AR)), H))
    if len(x0s) < 3:
        return t
    E = np.zeros((len(x0s), 2))
    for a, b, ia, jb in pares:
        for n, x0 in enumerate(x0s):
            if x0 - ia < 0 or x0 - ia + W > len(a):
                continue
            x = a[x0 - ia:x0 - ia + W]
            if np.linalg.norm(x) < 1e-3:
                continue
            for j, L in enumerate((La, Lb)):
                c0 = int(round(x0 + (L + k * x0 / AR) * AR)) - jb
                if c0 - F >= 0 and c0 + W + F <= len(b):
                    cc = ncc_curve(x, b[c0 - F:c0 + W + F])
                    E[n, j] = max(E[n, j], cc.max() if cc is not None else 0.0)
    antes = np.concatenate([[0.0], np.cumsum(E[:, 0])])
    despues = E[:, 1].sum() - np.concatenate([[0.0], np.cumsum(E[:, 1])])
    s = int(np.argmax(antes + despues))
    return (x0s[min(s, len(x0s) - 1)] + W / 2) / AR if 0 < s < len(x0s) else t


def empalme_video(cambios, k, La, Lb, lo, hi):
    """El cambio de plano del doblaje donde empalma lo que tenía con lo que falta: encaja en el
    original con los dos desfases. None si no lo hay."""
    tm, sm, te, se = cambios
    ref = te[se > 0.15]
    for t in (lo, hi):
        p_ = np.array([t * (1 + k) + La, t * (1 + k) + Lb])
        i = np.clip(np.searchsorted(ref, p_), 1, len(ref) - 1)
        if (np.minimum(np.abs(ref[i] - p_), np.abs(ref[i - 1] - p_)) < 2.5 * SIGMA).all():
            return t
    return None


def corte_exacto(db, t):
    """Un corte justo en t (sin buscar silencio), para empalmar con el audio original."""
    i = int(t * 100)
    return dict(c=t, q0=t, q1=t, suelo=float(db[max(i - 5, 0):i + 5].min()) if len(db) else -120.0, exacto=True)


def punto_silencio(db, t, span=2.5):
    """Centro del tramo silencioso más largo cerca de t (db: frames de 10 ms)."""
    a0, b0 = max(0, int((t - span) * 100)), min(len(db), int((t + span) * 100))
    w = np.convolve(db[a0:b0], np.ones(5) / 5, mode="same")
    q = w < w.min() + 6
    best, cur, bs = (0, 0), 0, 0
    for i, v in enumerate(q):
        cur = cur + 1 if v else 0
        if cur == 1:
            bs = i
        if cur > best[1] - best[0]:
            best = (bs, i + 1)
    return dict(c=(a0 + (best[0] + best[1]) / 2) / 100, q0=(a0 + best[0]) / 100,
                q1=(a0 + best[1]) / 100, suelo=float(w.min()))


# ---------------------------------------------------------------- montaje

def relleno(es, fs, n, q0, q1, fade, ramp):
    """n muestras del ruido de fondo del propio doblaje (o silencio si allí hay silencio digital)."""
    src = es[int(q0 * fs):int(q1 * fs)]
    out = np.zeros((n, es.shape[1]), np.float32)
    if len(src) < 4 * fade or np.abs(src).max() < 1e-4:
        return out
    pos = 0
    while pos < n:
        piece = src[:min(len(src), n - pos + fade)].copy()
        piece[:fade] *= ramp; piece[-fade:] *= ramp[::-1]
        e = min(n, pos + len(piece)); out[pos:e] += piece[:e - pos]
        pos += len(piece) - fade
    return out


def es_reordenado(cortes, L, dur, i):
    """El tramo de después del corte i va en el original entero antes que el de antes (cada uno de corte a corte), sin
    pisarse: es un bloque en otro orden, no castellano que sobra (Top Dog, 15-11-2026: el doblaje pone 3 min que el
    original tiene 7 min después y luego vuelve atrás; se quitaba la bajada entera, 401 s de castellano bueno)."""
    if "reordenado" in cortes[i]:       # (lo ha decidido la medida, con lo que encaja de cada tramo: salto_a_cortar)
        return cortes[i]["reordenado"]
    if L[i + 1] >= L[i] - MAX_RETROCESO:
        return False
    a = cortes[i - 1]["c"] if i > 0 else 0.0
    b = cortes[i + 1]["c"] if i + 1 < len(cortes) else dur
    return b + L[i + 1] <= a + L[i] + 1e-6


def salto_a_cortar(segs, L, dur, i):
    """El salto entre los tramos i e i+1 para buscarle sitio al corte (punto_entre): el de los desfases, o None si es un
    bloque en otro orden, donde no se quita nada: el tramo de después va en el original entero antes que el de antes,
    cada uno de su primer cambio de plano (o encaje) al último. (De corte a corte, como en es_reordenado, lo que no se
    coloca del doblaje también contaba: un bloque movido al principio, detrás de 12 s que el original no tiene, se tomaba
    por 45 s que sobran.) Con lo que hay entre medias del doblaje que sobra, no puede salir: eso queda entre los dos."""
    if L[i + 1] >= L[i] - MAX_RETROCESO:
        return L[i + 1] - L[i]
    return None if segs[i + 1][1] + L[i + 1] <= segs[i][0] + L[i] + 1e-6 else L[i + 1] - L[i]


def sobra_en_corte(cortes, L, dur, i):
    """Lo que sobra del doblaje en el corte i: lo que baja el desfase (lo de siempre), o nada si es un bloque en otro
    orden (es_reordenado)."""
    return 0.0 if es_reordenado(cortes, L, dur, i) else max(0.0, L[i] - L[i + 1])


def limites(cortes, L, dur):
    """Inicio y fin (tiempo del doblaje) de cada tramo que se conserva. Lo que sobra del doblaje en un corte
    (sobra_en_corte) se quita centrado en el silencio; si no cabe (el tramo de antes es más corto que medio recorte), se
    quita desde el principio de ese tramo, sin salirse del doblaje. (Antes un tramo podía quedar vacío o con el final
    negativo: película de 2 h con recortes de minutos -> «operands could not be broadcast».)"""
    starts, ends = [0.0], []
    for i, c in enumerate(cortes):
        quitar = sobra_en_corte(cortes, L, dur, i)
        e = min(max(c["c"] - quitar / 2, starts[-1]), dur)
        ends.append(e); starts.append(min(e + quitar, dur))
    ends.append(max(dur, starts[-1]))
    return starts, ends


CASI_SILENCIO = -45.0       # dB (en tramas de 100 ms): lo que no pasa de aquí no se oye; un recorte que solo quita eso
                            # además del silencio no se avisa (El increíble Hulk 3x01, 47:48: 0,33 s de silencio digital
                            # y 0,54 s de ruido de fondo a -46/-66 dB antes de la cabecera final; «se nota» era del AVI)


def recorte_se_oye(corte, db, desde, hasta):
    """¿Quita algo que se oye el recorte de desde a hasta (s del doblaje)? Lo que queda fuera del silencio del corte
    (q0-q1) y pasa de CASI_SILENCIO en alguna trama de 100 ms (db: niveles del doblaje cada 10 ms, niveles_db)."""
    for a, b in ((desde, min(hasta, corte["q0"])), (max(desde, corte["q1"]), hasta)):
        i0, i1 = max(0, int(a * 100)), min(len(db), int(np.ceil(b * 100)))
        if i1 - i0 < 1:
            continue
        e = 10 ** (np.asarray(db[i0:i1], np.float64) / 10)
        n = min(10, len(e))
        if 10 * np.log10(np.convolve(e, np.ones(n) / n, mode="valid").max() + 1e-14) > CASI_SILENCIO:
            return True
    return False


def recorte_desplazado(cortes, L, dur, i, ends):
    """El recorte del corte i no ha podido ir centrado en él."""
    return abs(ends[i] - (cortes[i]["c"] - sobra_en_corte(cortes, L, dur, i) / 2)) > 1e-6


def fuera_de_orden(L, starts):
    """Los cortes entre tramos que en el resultado no van uno detrás del otro (bloques en otro orden): {corte: dónde
    va en el resultado lo que sigue, en s}."""
    orden = sorted(range(len(L)), key=lambda i: (starts[i] + L[i], i))
    pos = {t: n for n, t in enumerate(orden)}
    return {i: starts[i + 1] + L[i + 1] for i in range(len(L) - 1) if pos[i + 1] != pos[i] + 1}


def fundido(x, ramp, entrada=True, salida=True):
    """Fundidos de entrada y salida; en un trozo más corto que dos fundidos, se acortan (y en uno vacío, nada)."""
    n = min(len(ramp), len(x) // 2)
    if n:
        r = ramp if n == len(ramp) else np.linspace(0, 1, n, dtype=np.float32)[:, None]
        if entrada:
            x[:n] *= r
        if salida:
            x[-n:] *= r[::-1]
    return x


MIN_ORIGINAL = 1.0     # huecos de al menos esto se rellenan con el audio original (si se pide)
RELLENO_HUECO_MIN = 0.5    # s: un hueco más corto entre dos trozos del doblaje se tapa alargando el de antes (montar)
# ...con un margen, el mismo en todas las decisiones: un hueco de 0,99999 s (1 s que falta, medido) no llegaba a
# MIN_ORIGINAL al buscar el empalme exacto, pero en muestras redondeadas sí al montar; se rellenaba con el original en
# el corte de un silencio y 1 s sonaba dos veces (la prueba falta_1s lo hacía desde siempre; lo vio la comprobación de
# los empalmes, 1.4.6)
UMBRAL_ORIGINAL = MIN_ORIGINAL - 0.005
REF_NIVEL = 10.0       # segundos a cada lado de un hueco para igualar el volumen del original
# Hasta cuánto se sube el original para igualarlo al doblaje: con un tope fijo de x2 (+6 dB), en Top Dog (un doblaje de
# TV unos 14 dB más fuerte que el original) los rellenos sonaban de 1 a 5 dB más bajos que el castellano de alrededor y
# el final, 8,5 dB; con lo que hacía falta, ninguno pasaba de -1,2 dBFS. Ahora se iguala de verdad (hasta +12 dB) sin
# que su pico pase de RELLENO_PICO
RELLENO_MAX = 4.0      # x (+12 dB)
RELLENO_PICO = 0.89    # -1 dBFS
# Con la velocidad variable (VHS) los cortes que insertan caen donde no hay silencio de verdad (el soplido de la cinta
# y música debajo) y relleno() repetía el principio de lo más flojo de alrededor: la cola de la palabra anterior o un
# golpe de música, que se oía repetido (Ninja Sasuke 2: 16 de los 20 puntos que anotó el compañero del usuario; los
# cortes que recortan, ni uno). Ahí el hueco se tapa alargando el doblaje de alrededor (alargar), sin repetir nada
MEDIO_PUENTE = 2.5     # s del doblaje a cada lado del corte que se alargan para tapar el hueco


def alargar(x, fs, extra):
    """x (muestras, canales) con `extra` muestras más (o menos, si es negativo), sin repetir ni cortar nada ni cambiar
    el tono (WSOLA: marcos de 40 ms con ventana de Hann a media superposición; cada uno se toma del sitio que mejor
    continúa el anterior, ±10 ms). El tiempo de más (o de menos) va sobre todo a las pausas: los tramos de 10 ms a menos
    de 6 dB del más flojo pesan 100 veces más que el resto, y ninguno pasa del cuádruple ni se queda en menos de un
    cuarto. Empieza y acaba como x."""
    n_in, ch = len(x), x.shape[1]
    n_out = n_in + extra
    N = int(0.04 * fs) // 2 * 2
    Hs, T, H = N // 2, int(0.01 * fs), int(0.01 * fs)
    if extra == 0 or n_in < 4 * N or n_out < 4 * N:
        return np.asarray(x[:n_out], np.float32)
    m = np.asarray(x, np.float32).mean(1)
    nb = n_in // H
    lv = 10 * np.log10((m[:nb * H].reshape(nb, H) ** 2).mean(1) + 1e-12)
    w = np.where(lv < lv.min() + 6, 1.0, 0.01)
    ex = extra * w / w.sum()
    s = 1 if extra > 0 else -1           # más (alargar) o menos (acortar)
    tope = 3 * H if extra > 0 else -0.75 * H        # nadie pasa del cuádruple ni se queda en menos de un cuarto
    for _ in range(8):                   # lo que pase del tope, a los demás
        sobra = (s * np.clip(s * (ex - tope), 0, None)).sum()
        libres = s * (ex - tope) < 0
        if abs(sobra) <= 1e-6 or not libres.any():
            break
        ex = tope + s * np.minimum(s * (ex - tope), 0)
        ex[libres] += sobra * w[libres] / w[libres].sum()
    t_in = np.append(np.arange(nb + 1) * H, n_in).astype(float)
    t_out = t_in + np.append(np.concatenate([[0.0], np.cumsum(ex)]), extra)
    if (np.diff(t_out) <= 0).any():      # no cabía: por igual en todo
        t_out = t_in * (n_out / n_in)
    ventana = np.hanning(N + 1)[:-1].astype(np.float32)
    y = np.zeros((n_out + N, ch), np.float32)
    norma = np.zeros(n_out + N, np.float32)
    m4 = m[::4]                          # la búsqueda, a un cuarto de muestras (sobra para alinear marcos)
    previo = 0
    for o in range(0, n_out - N, Hs):
        nominal = int(round(np.interp(o + N / 2, t_out, t_in) - N / 2))
        p_ = min(max(nominal, 0), n_in - N)
        if o and previo + Hs + N <= n_in:
            lo, hi = max(0, nominal - T) // 4, min(n_in - N, nominal + T) // 4
            ref = m4[(previo + Hs) // 4:(previo + Hs + N) // 4]
            if hi > lo and len(ref):
                c = np.correlate(m4[lo:hi + len(ref)], ref, mode="valid")
                p_ = min(max(4 * (lo + int(np.argmax(c))), 0), n_in - N)
                a0, a1 = max(p_ - 4, 0), min(p_ + 4, n_in - N)     # y a muestra entera, ±4 alrededor
                c = np.correlate(m[a0:a1 + N], m[previo + Hs:previo + Hs + N], mode="valid")
                p_ = a0 + int(np.argmax(c))
        y[o:o + N] += x[p_:p_ + N] * ventana[:, None]
        norma[o:o + N] += ventana
        previo = p_
    y[n_out - N:n_out] += x[n_in - N:] * ventana[:, None]       # el último marco, justo al final
    norma[n_out - N:n_out] += ventana
    return y[:n_out] / np.maximum(norma[:n_out], 1e-3)[:, None]


SILENCIO_DB = -50.0     # por debajo, un trozo cuenta como vacío aunque no sea plano (audio ya limpio de ruido)


def sin_contenido(es, fs, limite=20.0):
    """(s del principio, s del final) del doblaje sin contenido: ruido de la cinta o silencio, plano (Ninja Sasuke 2:
    2,8 s de soplido a -25 dB antes del episodio y 1,8 s después, que tapaban el final de la cabecera y el principio del
    ending del original). Plano: en trozos de 100 ms, a menos de 2 dB de su nivel (la mediana del 2.º al 6.º: el primero
    puede ser más flojo, como el -30 dB con que empieza el de Ninja Sasuke) o por debajo de SILENCIO_DB (ese soplido,
    limpio de ruido y continua, queda a -55/-63 dB y ya no es plano), y luego, en medio segundo, una subida de 6 dB
    o más. Se dejan 0,1 s antes de lo que suena. Como mucho `limite` s; 0 si no hay nada."""
    n = int(limite * fs)

    def plano(x):
        if len(x) < fs:
            return 0.0
        db = niveles_db(x, fs)
        db = np.maximum(db[:len(db) // 10 * 10].reshape(-1, 10).mean(1), -60.0)       # trozos de 100 ms
        base = float(np.median(db[1:6]))
        k = 1 if db[0] <= base + 2.0 or db[0] <= SILENCIO_DB else 0
        while k and k < len(db) and (abs(db[k] - base) <= 2.0 or db[k] <= SILENCIO_DB):
            k += 1
        if k < 5 or k >= len(db) - 1 or max(db[k:k + 5]) < base + 6:     # (puede subir poco a poco: medio segundo)
            return 0.0
        return max(0.0, k / 10 - 0.1)
    return plano(np.asarray(es[:n], np.float32)), plano(np.asarray(es[max(0, len(es) - n):], np.float32)[::-1])


# Y al revés: el original puede empezar (o acabar) en silencio digital, antes (o después) del episodio, y el doblaje tener
# sonido ahí, que no es del episodio: el final de un resumen del episodio anterior, una cortinilla de la cadena (El
# increíble Hulk 1x02, dos episodios unidos: el original empieza con 1 s a -180 dB y ahí sonaba el final del resumen
# del doblaje, «nada más iniciar el vídeo ya está metiendo parte del sonido que debería haber eliminado»). Lo de antes
# de la pausa del castellano más cercana a donde empieza a sonar el original no va, si es una pausa de verdad (baja
# BORDE_SILENCIO_CAIDA dB o más respecto a lo que suena antes): si no, es una frase que sigue y se deja
SILENCIO_DIGITAL_DB = -90.0     # por debajo, el original no tiene nada (una escena callada no baja tanto)
BORDE_SILENCIO_MIN = 0.2        # s de silencio digital para mirarlo
BORDE_SILENCIO_BUSCA = 1.0      # s antes de donde empieza a sonar el original (o después de donde acaba) en que se busca
BORDE_SILENCIO_CAIDA = 15.0     # dB


def silencio_digital(x, fs, limite=20.0):
    """s del principio de x (muestras, una o varias columnas) en silencio digital (SILENCIO_DIGITAL_DB, en tramas de
    10 ms), como mucho `limite`."""
    x = np.asarray(x[:int(limite * fs)], np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    H = max(fs // 100, 1)
    n = len(x) // H
    if not n:
        return 0.0
    e = 10 * np.log10(np.mean(x[:n * H].reshape(n, H).astype(np.float64) ** 2, axis=1) + 1e-30)
    sonido = np.nonzero(e > SILENCIO_DIGITAL_DB)[0]
    return (sonido[0] if len(sonido) else n) * H / fs


def pausa_antes_de(x, fs, hasta):
    """La pausa de x (muestras, del principio hasta `hasta` s y algo más) donde cortar lo de antes: el instante (s) de la
    trama de 50 ms más floja en los BORDE_SILENCIO_BUSCA s de antes de `hasta` (y 50 ms después), si baja
    BORDE_SILENCIO_CAIDA dB o más respecto a lo más fuerte de antes de ella; si no, None."""
    x = np.asarray(x, np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    H = max(fs // 20, 1)
    n = len(x) // H
    if n < 2:
        return None
    e = 10 * np.log10(np.mean(x[:n * H].reshape(n, H).astype(np.float64) ** 2, axis=1) + 1e-30)
    q0, q1 = max(int((hasta - BORDE_SILENCIO_BUSCA) * 20), 1), min(int(hasta * 20) + 1, n - 1)
    if q1 <= q0:
        return None
    q = q0 + int(np.argmin(e[q0:q1 + 1]))
    if e[:q].max() - e[q] < BORDE_SILENCIO_CAIDA:
        return None
    return (q + 0.5) * H / fs


# Las costuras con el original, que no se noten (pedido del usuario, 19-11-2026): con el fundido de FADE_S el paso era
# casi un corte, y la misma música no suena igual en las dos mezclas (El último superviviente 1x02, 9:31: la de la
# televisión, 13 dB más fuerte que la del original; el relleno, igualado con la voz, +3,7 dB, y al acabar la voz inglesa
# la música subía de golpe). Donde a los dos lados de la costura no se habla (COSTURA_MIN s o más), el original se iguala
# con el castellano midiendo los dos en ese mismo trozo (la misma música), en rampa desde donde acaba (o empieza) su voz
# (hasta COSTURA_RAMPA s, sin pasar de COSTURA_TOPE veces), y se funden en COSTURA_FUNDIDO s como mucho. No mueve nada de
# sitio: solo cambia cómo se juntan
COSTURA_MIN = 0.3            # s sin voz a los dos lados
COSTURA_MEDIR = 1.5          # s que se miran (y se miden) del lado del castellano
COSTURA_FUNDIDO = 0.5        # s
COSTURA_RAMPA = 3.0          # s
COSTURA_TOPE = 4.0           # veces (±12 dB) sobre lo de todo el relleno
# Y no siempre suena lo mismo a los dos lados (otra música en la mezcla de la tele, otro montaje: allí, en tres costuras,
# parecido 0,03-0,16): con COSTURA_MISMO o más se iguala en el mismo trozo; si no, lo que se oye a cada lado (el
# castellano junto a la costura y el original de dentro del relleno, sin voz), que es el escalón que se nota
COSTURA_MISMO = 0.4
# La lateral, solo donde lleva de verdad el fondo de la escena (1.4.21; en la escucha del usuario: «noto el sonido muy
# distorsionado»). La voz de una frase del original se quitaba con su lateral (la música y los efectos sin el diálogo
# del centro) si el episodio entero la tenía; en los trozos de los finales, allí donde se usó, la lateral quedaba de 8 a
# 28 dB por debajo del fondo del propio original (su centro donde no se habla): un hueco de 4 s con los restos de la
# codificación (Xena 6x10, -24 dB). Ahora solo si queda a LATERAL_FONDO dB del fondo o menos; si no, la frase va con su
# voz (como en los episodios sin lateral) y la que se oiría dos veces se avisa
LATERAL_FONDO = 6.0          # dB que puede quedar la lateral por debajo del fondo
LATERAL_ALREDEDOR = 5.0      # s a cada lado donde se mide el fondo


def lateral_frente_al_fondo(x, fs, j0, j1, hablan=None):
    """dB de la lateral de x (estéreo) en sus muestras [j0, j1) frente al fondo del original ahí: su centro donde no se
    habla (Silero, voz_silero_en; sin él, hablan: 100 por segundo, como x) a ±LATERAL_ALREDEDOR s. None si no hay un
    segundo de fondo con que comparar."""
    H = fs // 100
    z = np.asarray(x[j0:j1], np.float64)
    if z.ndim != 2 or z.shape[1] != 2 or len(z) < H:
        return None
    k0 = max(0, j0 // H - int(LATERAL_ALREDEDOR * 100))
    k1 = min(len(x) // H, -(-j1 // H) + int(LATERAL_ALREDEDOR * 100))
    w = np.asarray(x[k0 * H:k1 * H], np.float64)
    e = ((((w[:, 0] + w[:, 1]) / 2) ** 2).reshape(-1, H)).mean(1)
    v = np.zeros(len(e), bool)
    sv = voz_silero_en(x, fs, k0 / 100, k1 / 100)
    if sv is not None:
        for s, f_ in sv:
            v[max(0, int(s * 100) - k0):max(0, int(np.ceil(f_ * 100)) - k0)] = True
    elif hablan is not None:
        hv = np.asarray(hablan[k0:k1], bool)[:len(e)]
        v[:len(hv)] = hv
    fondo = e[~v]
    if len(fondo) < 100:
        return None
    lat = float(np.mean(((z[:, 0] - z[:, 1]) / 2) ** 2))
    return 10 * np.log10(lat + 1e-20) - 10 * np.log10(float(fondo.mean()) + 1e-20)


def montar(es, fs, k, L, cortes, en_len, pre, original=None, lienzo=None, sin_doblaje=(), curva=None, puentes=(),
           p=None, voz_original=None, voz_doblaje=None, sin_voz=None, piezas=None, voz_dob=None, voz_ori=None,
           traducir=None, repetidas=None, registro=None):
    """original: función que recibe tramos [(a, b)] en muestras de la pista original y devuelve esos
    trozos al formato del doblaje. Con ella, lo que le falta al doblaje (huecos de MIN_ORIGINAL s o
    más, y el principio y el final) se rellena con el audio original en vez de con silencio o ruido
    de fondo. lienzo: función que da el audio de salida vacío (en disco, si es grande); None = en la RAM.
    sin_doblaje: [(desde, hasta, t del doblaje para el informe)] en s del doblaje con otro montaje: eso no se coloca, y
    su sitio en el resultado va con el audio original (o en silencio, sin él).
    curva: velocidad variable con el castellano estirado ([(t del doblaje, desfase continuo)], estirado_deriva): en
    vez de la deriva k, cada tramo se remuestrea siguiendo la curva, con su nivel L[i].
    puentes: cortes cuyo hueco se tapa alargando el doblaje de alrededor (alargar) en vez de relleno(), o que en vez de
    quitar un trozo de golpe lo acortan.
    Con original, el ruido o silencio sin contenido del principio o del final del doblaje (sin_contenido) no tapa el
    original que va al lado; p: dónde se dice. voz_original, voz_doblaje: cómo se sabe dónde se habla en cada uno
    («centro»: voz_en_centro, estéreo con la lateral sin diálogo; «banda»: la banda de la voz; None: no se mira). Con
    los dos, la frase del original que cruce un borde de un relleno junto al castellano va entera si al otro lado el
    castellano calla y, si no, sin voz (su lateral, solo con «centro»); y las costuras sin voz a los lados se igualan y
    se funden (COSTURA_*). sin_voz: lista a la que se añaden los trozos [(desde, hasta)] (s del resultado, con pre)
    de los rellenos que van sin voz (para los forzados de la VO). piezas: lista a la que se añade dónde va cada trozo
    del doblaje [(desde, hasta)] (s del resultado, con pre; para revisar_uniones). voz_dob: función (desde, hasta en s
    del doblaje, tramas) -> dónde se habla en el doblaje (100 por segundo) según Whisper (voz_por_palabras), en vez de
    voz_doblaje: con la banda de la voz, la música y los quejidos cuentan como voz y ni se funden las costuras ni se
    alarga el relleno. voz_ori: función (audio del original a fs) -> dónde se habla en él (100 por segundo) según Whisper
    (voz_por_palabras_audio), en vez de voz_original: con su voz por el centro, una frase que cruza el borde de un relleno
    se veía más corta de lo que es (1x01, 11:05: se alargaba 0,53 s y quedaba «...if I'm really alone»).
    repetidas: lista a la que se añaden los avisos de las frases del original que se oyen dos veces (las dice también el
    castellano al lado) y no se les puede quitar la voz (repetida).
    registro: lista a la que se añade, por cada borde de un relleno junto al castellano (con Whisper), lo que necesita
    autocomprobar_uniones (medida_union).
    p: dónde se dice lo que se hace (una función de un argumento).
    Devuelve (audio, colocación de cada tramo, rellenos [(t doblaje, desde, hasta, dB)])."""
    ch = es.shape[1]
    fade = int(FADE_S * fs)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)[:, None]
    total = pre + int(round(en_len * fs))
    out = lienzo((total, ch)) if lienzo else np.zeros((total, ch), np.float32)
    fr = Fraction(1 + k).limit_denominator(200000)
    starts, ends = limites(cortes, L, len(es) / fs)
    minimo = int(round(UMBRAL_ORIGINAL * fs))

    def sumar(buf, pos):
        a0 = max(pos, 0); off = a0 - pos
        n = min(len(buf) - off, total - a0)
        if n > 0:
            out[a0:a0 + n] += buf[off:off + n]

    def poner(a_, n, dst, entrada, salida):
        """es[a_:a_ + n] en out[dst:], con sus fundidos (los de fundido()), por bloques de 60 s: el doblaje y el
        montaje pueden estar en disco."""
        nf = min(fade, n // 2)
        r = ramp if nf == fade else np.linspace(0, 1, nf, dtype=np.float32)[:, None]
        for o in range(0, n, max(60 * fs, 2 * fade)):
            blk = np.array(es[a_ + o:a_ + min(o + 60 * fs, n)], np.float32)
            e = o + len(blk)
            if nf and entrada and o < nf:
                blk[:min(nf, e) - o] *= r[o:min(nf, e)]
            if nf and salida and e > n - nf:
                s0 = max(n - nf, o)
                blk[s0 - o:] *= r[::-1][s0 - (n - nf):e - (n - nf)]
            sumar(blk, dst + o)

    def estirar(i, n, dst, entrada, salida):
        """El tramo i estirado siguiendo la curva en out[dst:dst + n], con sus fundidos, por bloques."""
        nf = min(fade, n // 2)
        r = ramp if nf == fade else np.linspace(0, 1, nf, dtype=np.float32)[:, None]
        for o, blk in estirar_bloques(es, fs, curva, L[i], dst, dst + n, pre):
            o -= dst
            e = o + len(blk)
            if nf and entrada and o < nf:
                blk[:min(nf, e) - o] *= r[o:min(nf, e)]
            if nf and salida and e > n - nf:
                s0 = max(n - nf, o)
                blk[s0 - o:] *= r[::-1][s0 - (n - nf):e - (n - nf)]
            sumar(blk, dst + o)

    # dónde cae en el resultado (s, sin pre) el instante t del doblaje dentro del tramo i
    en_res = ((lambda t, i: t * (1 + k) + L[i]) if curva is None else
              (lambda t, i: t + float(deriva_en(t, curva)) + L[i]))
    if original:
        # el doblaje puede empezar o acabar con ruido de la cinta o silencio: si al lado va el original, sigue hasta
        # donde el doblaje tiene algo (sin_contenido)
        # (lo que cuenta es dónde empieza lo que suena del doblaje: 0,96 s añadidos y 1,1 s sin nada no llegaban al
        # segundo por separado y quedaban 2 s de silencio con el original sonando al lado; Aquellos maravillosos 70 3x04)
        ini, fin_ = sin_contenido(es, fs)
        if ini and en_res(starts[0] + ini, 0) * fs >= minimo and ini < ends[0] - starts[0] - 1.0:
            starts[0] += ini
            if p:
                p(f"Principio del doblaje: {ini:.1f} s sin contenido (ruido o silencio); sigue el audio original"
                  .replace(".", ","))
        if (fin_ and total - pre - en_res(ends[-1] - fin_, len(L) - 1) * fs >= minimo
                and fin_ < ends[-1] - starts[-1] - 1.0):
            ends[-1] -= fin_
            if p:
                p(f"Final del doblaje: {fin_:.1f} s sin contenido (ruido o silencio); va el audio original"
                  .replace(".", ","))
        # y donde el original empieza o acaba en silencio digital (silencio_digital), lo que el doblaje tenga ahí hasta
        # su pausa (pausa_antes_de) no va
        if curva is None:
            nm = int(20 * fs)
            o_ini = silencio_digital(original([(0, nm)])[0], fs)
            d0, t_o = max(starts[0], -L[0] / (1 + k)), (o_ini - L[0]) / (1 + k)
            if o_ini >= BORDE_SILENCIO_MIN and t_o - d0 >= 0.05 and t_o < ends[0]:
                x_ = es[int(d0 * fs):int((t_o + 0.05) * fs) + 1]
                c_ = pausa_antes_de(x_, fs, t_o - d0) if silencio_digital(x_, fs) < t_o - d0 else None
                if c_ is not None:
                    starts[0] = d0 + c_
                    if p:
                        p(f"Principio: el original empieza con {o_ini:.2f} s de silencio digital y el doblaje suena ahí "
                          f"(no es del episodio): el castellano empieza en su pausa, en {mmss(starts[0])} del doblaje"
                          .replace(".", ",", 1))
            o_fin = silencio_digital(original([(max(total - pre - nm, 0), total - pre)])[0][::-1], fs)
            d1, t_o = min(ends[-1], (en_len - L[-1]) / (1 + k)), (en_len - o_fin - L[-1]) / (1 + k)
            if o_fin >= BORDE_SILENCIO_MIN and d1 - t_o >= 0.05 and t_o > starts[-1]:
                x_ = es[max(int((t_o - 0.05) * fs), 0):int(d1 * fs)][::-1]
                c_ = pausa_antes_de(x_, fs, d1 - t_o) if silencio_digital(x_, fs) < d1 - t_o else None
                if c_ is not None:
                    ends[-1] = d1 - c_
                    if p:
                        p(f"Final: el original acaba con {o_fin:.2f} s de silencio digital y el doblaje suena ahí (no es "
                          f"del episodio): el castellano acaba en su pausa, en {mmss(ends[-1])} del doblaje"
                          .replace(".", ",", 1))
    huecos = []                         # (desde, hasta, t del doblaje) en muestras de out
    # Lo que va del doblaje: cada tramo sin lo que tenga de otro montaje (sin_doblaje: eso no se coloca), en trozos.
    # Dónde va cada trozo; los huecos entre ellos y los fundidos, en el orden en que quedan en el resultado (el del
    # original): con bloques en otro orden no es el del doblaje, y el hueco del tramo de antes al siguiente del doblaje
    # tapaba con el original minutos que ya iban en castellano (Top Dog, 15-11-2026). Lo que el original no tiene en
    # castellano (huecos, el principio, el final, el sitio de lo de otro montaje) va con el original
    fuera = sorted((float(d0), float(d1), t_dob) for d0, d1, t_dob in sin_doblaje if d1 > d0)
    # (tramo, primera muestra del doblaje, muestras, dónde va, trozo, zona de otro montaje que viene después (su t del
    # doblaje para el informe) o None, la que viene antes o None)
    sitios = []
    for i in range(len(L)):
        trozos = [(starts[i], ends[i], None, None)]
        for d0, d1, t_dob in fuera:
            nuevos = []
            for s0, s1, t_fin, t_ini in trozos:
                if d1 <= s0 or d0 >= s1:
                    nuevos.append((s0, s1, t_fin, t_ini))
                    continue
                if d0 > s0:
                    nuevos.append((s0, d0, t_dob, t_ini))
                if s1 > d1:
                    nuevos.append((d1, s1, t_fin, t_dob))
            trozos = nuevos
        a_i, dst_i = int(round(starts[i] * fs)), pre + int(round(en_res(starts[i], i) * fs))
        for s0, s1, t_fin, t_ini in trozos:
            a_, b_ = int(round(s0 * fs)), int(round(s1 * fs))
            # (a la misma muestra que si fuera entero: redondeando cada trozo por su cuenta podía ir una muestra movido)
            dst = dst_i + (a_ - a_i) if curva is None and fr == 1 else pre + int(round(en_res(s0, i) * fs))
            if curva is not None:
                n = pre + int(round(en_res(s1, i) * fs)) - dst
            else:
                n = b_ - a_ if fr == 1 else None
            chunk = None
            if curva is None and fr != 1:   # la deriva ya no se aplica al doblaje (k = 0); queda por si acaso
                chunk = resample_poly(np.asarray(es[a_:b_]), fr.numerator, fr.denominator, axis=0).astype(np.float32)
                n = len(chunk)
            sitios.append([i, a_, n, dst, chunk, t_fin, t_ini])
    # dos trozos que se pisan en el resultado (solo con bloques en otro orden mal acotados, o metraje que el doblaje
    # repite): lo pisado va con el del tramo más largo, y al otro se le quita solo eso (antes se acababa donde empezaba
    # el otro: con un trozo de 1,8 s mal medido dentro de un bloque de 27 s, se perdían los 14 s que quedaban de bloque)
    largo = lambda s: ends[s[0]] - starts[s[0]]
    ocupado_, quedan = [], []
    for s in sorted(sitios, key=lambda s: (-largo(s), s[3])):
        partes = [(s[3], s[3] + s[2])]
        for o0, o1 in ocupado_:
            partes = [x for a, b in partes for x in ((a, min(b, o0)), (max(a, o1), b)) if x[1] - x[0] > 0] \
                if any(min(b, o1) - max(a, o0) > fade for a, b in partes) else partes
        if partes != [(s[3], s[3] + s[2])] and p:
            if s[2] - sum(b - a for a, b in partes) >= 0.05 * fs:
                p(f"Montaje: el tramo {s[0] + 1} se pisaba en el resultado con otro más largo "
                  f"({(s[2] - sum(b - a for a, b in partes)) / fs:.1f} s); ahí va el otro".replace(".", ","))
        for q, (a, b) in enumerate(partes):
            off = a - s[3]
            quedan.append([s[0], s[1] + off, b - a, a, None if s[4] is None else s[4][off:off + b - a],
                           s[5] if q == len(partes) - 1 and b == s[3] + s[2] else None,
                           s[6] if q == 0 and a == s[3] else None])
        ocupado_ += partes
    sitios = sorted(quedan, key=lambda s: (s[3], s[0], s[1]))
    # (un trozo de nada, de un tramo que los cortes dejan vacío, no se pone: en medio de otro trozo, el hueco de después
    # se contaba desde él y el original sonaba encima del castellano; El increíble Hulk 1x02, dos episodios unidos,
    # 62:31-63:19: un tramo de 0,6 s entre dos escenas colocadas que se quedó en nada)
    sitios = [s_ for s_ in sitios if s_[2] > 0]
    # un hueco de menos de RELLENO_HUECO_MIN s entre dos trozos que no van seguidos en el doblaje (el sitio de lo que no se
    # coloca, casi nada): el de antes se alarga hasta el siguiente y se funde con él (1x01, 35:26: 0,14 s del original
    # entre dos trozos de castellano sonaban a golpe)
    if curva is None and fr == 1:
        for q in range(len(sitios) - 1):
            s, s2 = sitios[q], sitios[q + 1]
            gap = s2[3] - (s[3] + s[2])
            if 0 < gap <= RELLENO_HUECO_MIN * fs and s[1] + s[2] + gap <= len(es) and s2[1] != s[1] + s[2]:
                s[2] += gap

    H = fs // 100

    def mascara(z, modo):
        """Dónde se habla en z, 100 veces por segundo: «centro», voz_en_centro (estéreo con la lateral sin diálogo); si no,
        la banda de la voz por encima de lo normal ahí (su percentil 90 menos PAUSA_VOZ): ahí la música también cuenta
        como voz, que es lo prudente (nada se alarga ni se funde encima de una frase que no se ve)."""
        z = np.asarray(z, np.float32)
        if modo == "centro" and z.ndim == 2 and z.shape[1] == 2:
            return voz_en_centro(z, fs)
        lv, _ = voz_db(z, fs, 0.0, len(z) / fs)
        return lv > np.percentile(lv, 90) - PAUSA_VOZ if len(lv) else np.zeros(0, bool)

    def voz_doblaje_en(d0, d1):
        """Las tramas (100 por segundo) del doblaje entre sus muestras d0 y d1: True donde se habla (medido en ±10 s; con
        voz_dob, por las palabras de Whisper)."""
        if voz_dob is not None:
            return voz_dob(d0 / fs, d1 / fs, max(0, (d1 - d0) // H))
        i0 = max(0, d0 - 10 * fs)
        v = mascara(es[i0:max(d1, d0) + 10 * fs], voz_doblaje)
        return v[max(0, (d0 - i0) // H):max(0, (d1 - i0) // H)]

    def voz_castellano(d0, d1):
        """Como voz_doblaje_en, pero sin las pausas de la banda de la voz (pausas_voz) de EMPALME_PAUSA s o más: Whisper
        alarga la última palabra hasta la siguiente y una pausa de 1 s parecía voz (para decidir los empalmes por lo que se
        dice: empalme_con_frases)."""
        v = np.array(voz_doblaje_en(d0, d1), bool)
        if voz_dob is not None and len(v):
            for q0, q1 in pausas_voz(es, fs, d0 / fs, d1 / fs):
                if q1 - q0 >= EMPALME_PAUSA:
                    i0, i1 = int(round((q0 - d0 / fs) * 100)) + 3, int(round((q1 - d0 / fs) * 100)) - 3
                    v[max(i0, 0):max(min(i1, len(v)), 0)] = False
        return v

    def castellano_habla(d0, d1):
        """¿Se habla en el doblaje entre sus muestras d0 y d1 (y 0,1 s más a cada lado)?"""
        return bool(voz_doblaje_en(max(0, d0 - fs // 10), d1 + fs // 10).any())

    def libre(v, k, hacia, tope):
        """Cuántas tramas seguidas sin voz hay en v desde la k hacia `hacia` (+1/-1), hasta tope."""
        n = 0
        while n < tope and 0 <= k + hacia * n < len(v) and not v[k + hacia * n]:
            n += 1
        return n

    # un trozo corto del doblaje sin voz entre dos huecos que van con el original (PUENTE_CALLA s o menos, con Whisper):
    # va con el original, que así sigue de corrido (Invasion, 1997, Parte 2, 5:13,25: 0,25 s de castellano sin voz entre
    # dos rellenos cortaban «...we're at this house» y la frase inglesa siguiente iba sin voz). Antes solo lo hacía la
    # comprobación del montaje (PUENTE_CALLA), con medium, que alargaba las palabras de al lado y no lo veía
    if EMPALME_POR_FRASES and original and voz_dob is not None and curva is None and fr == 1 and len(sitios) >= 3:
        islas = []
        for q in range(1, len(sitios) - 1):
            s_, ant, sig = sitios[q], sitios[q - 1], sitios[q + 1]
            if s_[2] <= PUENTE_CALLA * fs and s_[3] - (ant[3] + ant[2]) >= minimo and \
                    sig[3] - (s_[3] + s_[2]) >= minimo and \
                    not voz_castellano(max(0, s_[1] - fs // 10), s_[1] + s_[2] + fs // 10).any():
                islas.append(q)
                if p:
                    p(f"Trozo del doblaje {mmss(s_[1] / fs)}-{mmss((s_[1] + s_[2]) / fs)} "
                      f"({format(s_[2] / fs, '.2f').replace('.', ',')} s) sin voz entre dos rellenos ("
                      f"{mmss((s_[3] - pre) / fs)} del resultado): va con el audio original, seguido")
        if islas:
            sitios = [s_ for q, s_ in enumerate(sitios) if q not in islas]
    if piezas is not None:          # (y de qué segundo del doblaje sale cada uno, si va a la misma velocidad)
        piezas += [(s[3] / fs, (s[3] + s[2]) / fs, s[1] / fs if curva is None and fr == 1 else None) for s in sitios]
    dst0 = sitios[0][3] if sitios else total
    if original and dst0 - pre >= minimo:
        huecos.append((pre, dst0, 0.0))
    colocacion = [None] * len(L)
    hasta = pre                             # hasta dónde llega lo ya puesto
    for pos, (i, a_, n, dst, chunk, t_fin, _) in enumerate(sitios):
        # (el hueco de después, desde lo más lejos que llega lo ya puesto: si un trozo acabara antes que otro de antes,
        # el original iría encima del castellano de ese otro)
        fin_puesto = dst + n
        fin = hasta = max(hasta, fin_puesto)
        # el hueco de después es el sitio de lo de otro montaje si este trozo acaba donde empieza o el siguiente empieza
        # donde acaba
        t_ = t_fin if t_fin is not None or pos == len(sitios) - 1 else sitios[pos + 1][6]
        final = original and pos == len(sitios) - 1 and total - fin >= minimo
        entrada, salida = bool(pos > 0 or huecos), bool(pos < len(sitios) - 1 or final)
        if curva is not None:
            estirar(i, n, dst, entrada, salida)
        elif fr != 1:
            fundido(chunk, ramp, entrada=entrada, salida=salida)
            sumar(chunk, dst)
        else:
            poner(a_, n, dst, entrada, salida)
        a0, a1 = (dst - pre) / fs, (fin_puesto - pre) / fs
        colocacion[i] = (a0, a1) if colocacion[i] is None else (min(colocacion[i][0], a0), max(colocacion[i][1], a1))
        if final:
            huecos.append((fin, total, ends[i] if t_ is None else t_))
        if pos < len(sitios) - 1:
            gap = sitios[pos + 1][3] - fin
            c_ = cortes[min(i, len(cortes) - 1)] if cortes else dict(c=ends[i], q0=ends[i], q1=ends[i])
            j = sitios[pos + 1][0]
            # (el sitio de lo de otro montaje, o entre dos bloques en otro orden: con el original aunque sea corto; el
            # fondo del doblaje que tapa los huecos pequeños de un corte en orden se toma de alrededor del corte y, entre
            # bloques en otro orden, era un trozo de canción repetido: Top Dog, 41:55)
            sin_orden = j != i + 1 or (i < len(cortes) and es_reordenado(cortes, L, len(es) / fs, i))
            if original and gap > 2 * fade and (t_ is not None or (sin_orden and j != i)):
                huecos.append((max(fin, pre), min(fin + gap, total), c_["c"] if t_ is None else t_))
            elif original and gap >= minimo:
                h0, h1 = fin, fin + gap
                if t_ is not None:          # (el sitio de lo de otro montaje, dentro del resultado)
                    h0, h1 = max(h0, pre), min(h1, total)
                if h1 - h0 > fade:
                    huecos.append((h0, h1, c_["c"] if t_ is None else t_))
            elif gap > 0 and t_ is None:        # (el sitio de lo de otro montaje, sin el original: en silencio)
                f = relleno(es, fs, gap + 2 * fade, c_["q0"], c_["q1"], fade, ramp)
                f[:fade] *= ramp; f[-fade:] *= ramp[::-1]
                sumar(f, fin - fade)
    for i in range(len(L)):                 # (un tramo entero de otro montaje: donde iría, sin nada)
        if colocacion[i] is None:
            colocacion[i] = (en_res(starts[i], i), en_res(starts[i], i))

    for i in puentes:
        # el corte i sin repetir ni cortar nada: lo que hay ahí (el final de un tramo, el relleno o el trozo que se
        # quita, y el principio del siguiente) se cambia por el doblaje de alrededor alargado o acortado (alargar),
        # fundido con lo de los lados: ±MEDIO_PUENTE s, o el triple del salto si es grande (así no pasa de un 15 %)
        if curva is not None or fr != 1 or i + 1 >= len(L) or starts[i + 1] < ends[i] - 1e-6:
            continue
        c0, c1 = ends[i], starts[i + 1]             # (en uno que recorta, entre los dos va lo que se quita)
        medio = max(MEDIO_PUENTE, 3 * abs(L[i + 1] - L[i]))
        izq, der = min(medio, c0 - starts[i] - 0.3), min(medio, ends[i + 1] - c1 - 0.3)
        a_, b_ = int(round((c0 - izq) * fs)), int(round((c1 + der) * fs))
        A = pre + int(round(colocacion[i][0] * fs)) + int(round((c0 - izq - starts[i]) * fs))
        B = pre + int(round(colocacion[i + 1][0] * fs)) + int(round(der * fs))
        if izq < 0.3 or der < 0.3 or A < 0 or B > total or B - A < 0.5 * (b_ - a_):
            continue
        y = alargar(np.asarray(es[a_:b_], np.float32), fs, (B - A) - (b_ - a_))
        F = min(int(0.05 * fs), len(y) // 4)        # fundidos de 50 ms: tapan entero el último marco de alargar
        r = np.linspace(0, 1, F, dtype=np.float32)[:, None]
        y[:F] = np.asarray(out[A:A + F], np.float32) * (1 - r) + y[:F] * r
        y[-F:] = y[-F:] * (1 - r) + np.asarray(out[B - F:B], np.float32) * r
        out[A:B] = y

    if huecos:                              # los que se tocan, en uno
        unidos = []
        for a, b, t_dob in sorted(huecos):
            if unidos and a <= unidos[-1][1] + fade:
                unidos[-1] = (unidos[-1][0], max(unidos[-1][1], b), unidos[-1][2])
            else:
                unidos.append((a, b, t_dob))
        huecos = unidos

    def trozo_en(n_out, empieza):
        """El trozo del doblaje colocado que empieza (o acaba) en la muestra n_out del resultado, o None."""
        return next((s for s in sitios if abs((s[3] if empieza else s[3] + s[2]) - n_out) <= 2), None)

    # entre dos trozos del doblaje que no van seguidos en él (otra escena) y sin voz a ningún lado según Whisper, un
    # fundido cruzado de COSTURA_FUNDIDO s con lo que sigue a cada uno en el doblaje, en vez del de FADE_S: el cambio de
    # música o de fondo se oía de golpe (1x01, 35:26: 10 dB más de graves de una escena a la otra)
    if curva is None and fr == 1 and voz_dob is not None:
        xf2, n_fund = int(COSTURA_FUNDIDO * fs) // 2, 0
        for q in range(len(sitios) - 1):
            s, s2 = sitios[q], sitios[q + 1]
            J, fa, ib = s[3] + s[2], s[1] + s[2], s2[1]     # (la unión; el fin de A y el principio de B en el doblaje)
            if s2[3] != J or ib == fa or min(s[2], s2[2]) < 4 * xf2 or s[0] in puentes or s2[0] in puentes or \
                    fa + xf2 > len(es) or ib - xf2 < 0 or J - xf2 < pre or J + xf2 > total:
                continue
            if voz_doblaje_en(fa - xf2 - fs // 10, fa + xf2 + fs // 10).any() or \
                    voz_doblaje_en(ib - xf2 - fs // 10, ib + xf2 + fs // 10).any():
                continue
            r_ = np.linspace(0, 1, 2 * xf2, dtype=np.float32)[:, None]
            out[J - xf2:J + xf2] = (np.asarray(es[fa - xf2:fa + xf2], np.float32) * np.cos(r_ * np.pi / 2)
                                    + np.asarray(es[ib - xf2:ib + xf2], np.float32) * np.sin(r_ * np.pi / 2))
            n_fund += 1
        if n_fund and p:
            p(f"Fundidos de {COSTURA_FUNDIDO:.1f} s entre escenas del doblaje sin voz: {n_fund}".replace(".", ","))
    usado = {}                              # (lo que se ha alargado un relleno sobre cada trozo del doblaje)
    coma = lambda v: format(v, ".2f").replace(".", ",")

    def empalme_con_frases(borde, hacia, t, frases_x, pal_x=None, voz_x=None, x_=None):
        """El empalme de un borde de relleno con el castellano de al lado, por lo que se dice a cada lado (con Whisper;
        desde la 1.4.16, sin segundos fijos de silencio): la frase del original que cruza el borde, y las que siguen hacia
        el castellano mientras este calla, van enteras (el relleno se alarga sobre él) si acaban antes de que hable, o
        poco después (SOLAPE_MAX s: el final del inglés va por debajo del castellano, bajando; el castellano no se mueve
        y la película sigue a la par); y no si el castellano dice ahí lo mismo (el doblaje de esa frase, que se oiría dos
        veces: traducir). Lo que de la frase que cruza no tenga sitio va sin voz, como antes. borde: muestra del
        resultado; hacia: +1 el principio del relleno (el castellano antes), -1 el final; t: el borde en s de x;
        frases_x: frases_de_palabras del original; pal_x: sus palabras; voz_x: dónde habla (mascara); x_: el original
        (para volver a escuchar la frase que cruza, si junta dos: pausas_de_frase). Devuelve (muestras que se alarga, de ellas las que van por debajo
        del castellano, el trozo sin voz (z0, z1, hacia) en s de x o None, qué se ha hecho para el informe o None), o
        None si no hay frase cerca."""
        cruza = next((f for f in frases_x if f[0] < t - 0.05 and f[1] > t + 0.05), None)
        if hacia < 0:
            cand = ([cruza] if cruza else []) + sorted((f for f in frases_x if f[0] >= t - 0.05), key=lambda f: f[0])
        else:
            cand = ([cruza] if cruza else []) + sorted((f for f in frases_x if f[1] <= t + 0.05), key=lambda f: -f[1])
        if not cand:
            return None
        sin_voz_c = None
        if cruza is not None:
            fuera, dentro = (t - cruza[0], cruza[1] - t) if hacia > 0 else (cruza[1] - t, t - cruza[0])
            if fuera > FRASE_COLA and dentro <= RELLENO_FRASE and voz_original == "centro" and ch == 2:
                sin_voz_c = (cruza[0] - VOZ_MARGEN, t, hacia) if hacia < 0 else (t, cruza[1] + VOZ_MARGEN, hacia)
        tr = trozo_en(borde, hacia < 0)     # (el castellano de al lado)
        cabe = (tr[2] - usado.get(id(tr), 0) - 2 * fade) if tr is not None else 0
        horiz = min(cabe, int(REF_NIVEL * fs))
        if horiz <= fs // 10:
            return 0, 0, sin_voz_c, None
        d_b = tr[1] if hacia < 0 else tr[1] + tr[2]         # (la muestra del doblaje en el borde)
        v = voz_castellano(d_b, d_b + horiz) if hacia < 0 else voz_castellano(d_b - horiz, d_b)[::-1]
        habla_ = np.flatnonzero(v)                          # (tramas con voz castellana, desde el borde hacia él)
        hay_voz = bool(len(habla_))
        libre_s = habla_[0] / 100 if hay_voz else horiz / fs
        dicho = []

        def duplica(f):
            # ¿lo primero que dice el castellano pasado el borde (lo último antes, en un principio) es el doblaje de f?
            # Desde el borde mismo, no desde su primera voz: una palabra suelta dicha bajo no la ve (Invasion, 1997,
            # Parte 2, 3:02,4 del doblaje, «John.», y el relleno se alargaba encima con el «John.» del original)
            if traducir is None:
                return False
            if not dicho:
                largo = min(max(3.0, f[1] - f[0] + 1.0) + (libre_s if hay_voz else 0.0), max(3.0, DUPLICA_HASTA))
                q = d_b / fs
                dicho.append(traducir(q - 0.1, q + largo) if hacia < 0 else traducir(max(0.0, q - largo), q + 0.1))
            return mismo_dicho(f[2], dicho[0])

        m_s, ov_s, metidas, porque = 0.0, 0.0, [], None
        for f in cand:
            need = ((f[1] - t) if hacia < 0 else (t - f[0])) + VOZ_MARGEN
            if need <= m_s:
                continue
            if f is not cruza:
                # (las que siguen: solo de seguido, a EMPALME_SEGUIDA s o menos de la anterior o del borde; una suelta más
                # lejos ya no sigue la conversación: alargaba 10 s sobre el castellano callado por un «Go!»)
                hueco = (f[0] - (metidas[-1][1] if metidas else t)) if hacia < 0 else \
                    ((metidas[-1][0] if metidas else t) - f[1])
                if hueco > EMPALME_SEGUIDA:
                    break
            sobra = libre_s - EMPALME_HOLGURA - need         # (> 0: acaba antes de que hable el castellano)
            # (por debajo del castellano solo la que cruza el borde: una de las que siguen que acaba ya con el castellano
            # hablando es casi siempre la que este dobla a la vez, y se oían las dos: «Yeah.» bajo «Sí.», «Let's go!»
            # bajo «¡Vamos!»; Invasion, 1997, Parte 2)
            if need > cabe / fs or (sobra < 0 and (f is not cruza or not hay_voz or -sobra > SOLAPE_MAX)):
                if f is cruza:
                    porque = (f"el castellano habla {coma(libre_s)} s {'después' if hacia < 0 else 'antes'} del borde y "
                              f"la frase sigue {coma(need - VOZ_MARGEN)} s" if hay_voz and need <= cabe / fs
                              else "no cabe en el trozo de castellano de al lado")
                break
            if duplica(f):
                porque = (f"el castellano dice lo mismo justo {'después' if hacia < 0 else 'antes'} (lo traduce Whisper: "
                          f"«{dicho[0][:60]}»)")
                break
            m_s, ov_s = need, min(need, max(0.0, -sobra))
            metidas.append(f)
            if ov_s > 0:
                break                           # (ya pasa por debajo del castellano: ninguna más)
        lado = "final" if hacia < 0 else "principio"
        if not metidas and cruza is not None and porque is not None and pal_x:
            # (la que cruza no va entera: si en ella acaba una frase y empieza otra —Whisper puntúa distinto según lo que
            # oye y las juntaba: Invasion, 1997, Parte 2, 18:45, «...six of us left if we can't trust each other...», sin
            # voz entera, y la RAW entera, «left. If»; si no lo puntúa ahí, se vuelve a escuchar la frase sola—, va la
            # frase entera del lado del relleno si cabe y no es el doblaje de lo que dice el castellano al lado, y lo
            # demás que cae en el relleno, sin voz. Nunca un trozo de frase)
            pausas_f = pausas_de_frase(cruza, pal_x, voz_x)
            if not pausas_f and x_ is not None and hasattr(voz_ori, "palabras"):
                # (con dos márgenes: Whisper se salta más puntos de los que pone, y no siempre los mismos)
                for lado_s in REESCUCHA_MARGENES:
                    i0_, i1_ = max(int((cruza[0] - lado_s) * fs), 0), min(int((cruza[1] + lado_s) * fs), len(x_))
                    for q in pausas_de_frase(cruza, [(w, i0_ / fs + s, i0_ / fs + e) for w, s, e in
                                                     voz_ori.palabras(x_[i0_:i1_])], voz_x):
                        if all(abs(q[1] - q2[1]) > 0.3 for q2 in pausas_f):
                            pausas_f.append(q)
                pausas_f.sort(key=lambda q: q[1])
            frase_ = lambda s_: f"«{s_[:40]}{'...' if len(s_) > 40 else ''}»"
            ya = (f"la frase del original que cruza su {lado} («{cruza[2][:50]}») no va entera ({porque}), pero son "
                  f"dos")
            if hacia > 0:
                for _, ini_, _, despues_ in pausas_f:       # (entra donde empieza una frase: la primera que cabe)
                    if ini_ >= t - 0.05:
                        break
                    need = t - ini_ + VOZ_MARGEN
                    sobra = libre_s - EMPALME_HOLGURA - need
                    if need > cabe / fs or (sobra < 0 and (not hay_voz or -sobra > SOLAPE_MAX)) or \
                            duplica((ini_, cruza[1], despues_)):
                        continue
                    m_s, ov_s = need, min(need, max(0.0, -sobra))
                    usado[id(tr)] = usado.get(id(tr), 0) + int(round(m_s * fs))
                    return int(round(m_s * fs)), int(round(ov_s * fs)), None, (
                        f"{ya}: la de {frase_(despues_)} se oye entera (se alarga {coma(m_s)} s sobre el castellano"
                        + (f"; sus primeros {coma(ov_s)} s, por debajo del castellano, que acaba de hablar)" if ov_s
                           else ", que ahí no habla)"))
                dentro_ = next((q for q in pausas_f if q[1] >= t + 0.05), None)
                if dentro_ is not None and sin_voz_c is not None and not duplica((dentro_[1], cruza[1], dentro_[3])):
                    return 0, 0, (t, dentro_[1], hacia), (
                        f"{ya}: sin voz solo la primera; la de {frase_(dentro_[3])}, entera dentro del relleno, se oye")
            else:
                for fin_, _, antes_, _ in reversed(pausas_f):   # (sale donde acaba una frase: la última que cabe)
                    if fin_ <= t + 0.05:
                        break
                    need = fin_ - t + VOZ_MARGEN
                    sobra = libre_s - EMPALME_HOLGURA - need
                    if need > cabe / fs or (sobra < 0 and (not hay_voz or -sobra > SOLAPE_MAX)) or \
                            duplica((cruza[0], fin_, antes_)):
                        continue
                    m_s, ov_s = need, min(need, max(0.0, -sobra))
                    usado[id(tr)] = usado.get(id(tr), 0) + int(round(m_s * fs))
                    return int(round(m_s * fs)), int(round(ov_s * fs)), None, (
                        f"{ya}: la de {frase_(antes_)} se oye entera (se alarga {coma(m_s)} s sobre el castellano"
                        + (f"; sus últimos {coma(ov_s)} s van por debajo del castellano, que entra a hablar ahí, "
                           "bajando)" if ov_s else ", que ahí no habla)"))
                dentro_ = [q for q in pausas_f if q[0] <= t - 0.05]
                if dentro_ and sin_voz_c is not None and not duplica((cruza[0], dentro_[-1][0], dentro_[-1][2])):
                    return 0, 0, (dentro_[-1][0], t, hacia), (
                        f"{ya}: la de {frase_(dentro_[-1][2])}, entera dentro del relleno, se oye; sin voz solo la otra")
        if not metidas:
            if cruza is None or porque is None:
                return 0, 0, sin_voz_c, None
            return 0, 0, sin_voz_c, (f"la frase del original que cruza su {lado} («{cruza[2][:50]}») no va entera: "
                                     f"{porque}")
        usado[id(tr)] = usado.get(id(tr), 0) + int(round(m_s * fs))
        otras = [f for f in metidas if f is not cruza]
        que = (f"la frase del original que cruza su {lado} se oye entera" if cruza is not None and metidas[0] is cruza
               else "el original sigue hablando mientras el castellano calla")
        if otras:
            que += (f"{', y ' if cruza is not None and metidas[0] is cruza else ': '}{len(otras)} "
                    f"frase{'s' if len(otras) > 1 else ''} más ({'«' + otras[-1][2][:50] + '»'})")
        que += f" (se alarga {coma(m_s)} s sobre el castellano"
        que += (f"; sus últimos {coma(ov_s)} s van por debajo del castellano, que entra a hablar ahí, bajando)" if ov_s and
                hacia < 0 else f"; sus primeros {coma(ov_s)} s, por debajo del castellano, que acaba de hablar)" if ov_s
                else ", que ahí no habla)")
        if porque and cruza is not None and metidas[0] is cruza:
            que += f"; no sigue más: {porque}"
        return int(round(m_s * fs)), int(round(ov_s * fs)), None, que

    def repetida(borde, hacia, t, frases_x, pal_x, voz_x, x_):
        """La frase del original que va con voz dentro del relleno junto al castellano de al lado (la que cruza el borde,
        o la primera o la última de dentro a REPETIDA_CERCA s o menos; si junta varias, cada una, como en
        empalme_con_frases), si dice lo mismo que el castellano junto a ella (mismo_dicho_seguro con lo que este dice,
        traducido): [(z0, z1, hacia del trozo sin voz: el del borde si llega a él, 0 si va dentro; en s de x, su texto,
        lo del castellano)]. borde, hacia, t: como en empalme_con_frases."""
        if traducir is None or not frases_x:
            return []
        if hacia > 0:
            f = next((f for f in frases_x if f[1] > t + 0.05 and f[0] - t <= REPETIDA_CERCA), None)
        else:
            f = next((f for f in reversed(frases_x) if f[0] < t - 0.05 and t - f[1] <= REPETIDA_CERCA), None)
        tr = trozo_en(borde, hacia < 0)
        if f is None or tr is None:
            return []
        d_b = tr[1] if hacia < 0 else tr[1] + tr[2]             # (la muestra del doblaje en el borde)
        n_ = int(REPETIDA_CERCA * fs)
        if not np.any(voz_castellano(d_b, d_b + n_) if hacia < 0 else voz_castellano(max(0, d_b - n_), d_b)):
            return []                                           # (el castellano no habla junto al borde)
        q = d_b / fs
        dicho = traducir(q - 0.1, q + REPETIDA_LADO) if hacia < 0 else traducir(max(0.0, q - REPETIDA_LADO), q + 0.1)
        if not dicho:
            return []
        # (si junta dos frases, cada una por su lado: Whisper puntúa según lo que oye; se vuelve a escuchar si hace falta)
        pausas_f = pausas_de_frase(f, pal_x, voz_x) if pal_x else []
        if not pausas_f and x_ is not None and hasattr(voz_ori, "palabras"):
            for lado_s in REESCUCHA_MARGENES:
                i0_, i1_ = max(int((f[0] - lado_s) * fs), 0), min(int((f[1] + lado_s) * fs), len(x_))
                for q_ in pausas_de_frase(f, [(w, i0_ / fs + s, i0_ / fs + e) for w, s, e in
                                              voz_ori.palabras(x_[i0_:i1_])], voz_x):
                    if all(abs(q_[1] - q2[1]) > 0.3 for q2 in pausas_f):
                        pausas_f.append(q_)
            pausas_f.sort(key=lambda q_: q_[1])
        pts = [f[0]] + [v_ for q_ in pausas_f for v_ in (q_[0], q_[1])] + [f[1]]
        out_ = []
        for s_, e_ in zip(pts[0::2], pts[1::2]):
            if (hacia > 0 and e_ <= t + 0.05) or (hacia < 0 and s_ >= t - 0.05):
                continue                                        # (lo que cae fuera del relleno no suena)
            txt = " ".join(w for w, ws_, we_ in (pal_x or []) if s_ - 0.05 <= (ws_ + we_) / 2 <= e_ + 0.05) or f[2]
            if not mismo_dicho_seguro(txt, dicho, "ultima" if hacia > 0 else "primera"):
                continue
            if hacia > 0:
                z = (t, e_ + VOZ_MARGEN, 1) if s_ <= t + 0.05 else (s_ - VOZ_MARGEN, e_ + VOZ_MARGEN, 0)
            else:
                z = (s_ - VOZ_MARGEN, t, -1) if e_ >= t - 0.05 else (s_ - VOZ_MARGEN, e_ + VOZ_MARGEN, 0)
            out_.append(z + (txt, dicho))
        return out_

    rellenos = []
    if huecos:
        R = int(REF_NIVEL * fs)
        tramos = [(max(a - pre - R, 0), max(b - pre + R, 0)) for a, b, _ in sorted(huecos)]
        for (a, b, t_dob), (o0, _), x in zip(sorted(huecos), tramos, original(tramos)):
            en_x = lambda n: n - pre - o0                   # muestra de out -> índice en x
            if a <= pre or b >= total:
                # al principio o al final, solo si el original suena ahí de verdad (1 s o más por encima de -45 dB):
                # en Kojak 4x10 eran 1 s de silencio digital y 0,3 s del sonido que se adelanta a la imagen, que el
                # castellano también tiene y luego repetía
                tr = np.asarray(x[max(en_x(a), 0):max(en_x(b), 0)], np.float32)
                F, suena = fs // 100, 0.0
                nt = len(tr) // F
                if nt:
                    nivel = 20 * np.log10(np.sqrt((tr[:nt * F].reshape(nt, F, -1) ** 2).mean((1, 2))) + 1e-9)
                    suena = int((nivel > -45).sum()) * 0.01
                if suena < MIN_ORIGINAL:
                    if p:
                        p(f"{'Principio' if a <= pre else 'Final'}: el original apenas suena en esos "
                          f"{(b - a) / fs:.1f} s ({suena:.1f} s con sonido); no se rellena con él".replace(".", ","))
                    continue
            # la frase del original que cruce un borde junto al castellano (empalmes_en_frases): entera si al otro lado el
            # castellano calla (el relleno se alarga sobre él, hasta RELLENO_ALARGA s), y si no, lo de ella que cae en
            # el relleno, sin voz (con su lateral: solo si es la voz de verdad, voz_en_centro, con la lateral sin diálogo)
            alarga, sin_voz_z = {}, []
            hablan = ((voz_ori(x) if voz_ori is not None else mascara(x, voz_original))
                      if voz_original and voz_doblaje and len(x) > fs and curva is None and fr == 1 else None)
            # (con Whisper, la frase por sus palabras y su puntuación, como el castellano: frase_de_palabras)
            pal_x = voz_ori.palabras(x) if hablan is not None and hasattr(voz_ori, "palabras") else None
            # (con Whisper, desde la 1.4.16, el empalme por lo que se dice a cada lado: empalme_con_frases)
            frases_x = frases_de_palabras(pal_x) if pal_x is not None and EMPALME_POR_FRASES else None
            voz_x = mascara(x, voz_original) if frases_x is not None else None
            solape = {}                     # (borde: muestras del inglés que van por debajo del castellano)
            planes = {}                     # (borde: lo que se ha hecho en él, para autocomprobar_uniones)
            for borde, hacia in ((a, 1), (b, -1)) if hablan is not None else ():
                if not (pre < borde < total):
                    continue
                t = en_x(borde) / fs
                if frases_x is not None:
                    plan = empalme_con_frases(borde, hacia, t, frases_x, pal_x, voz_x, x)
                    m_, ov_, z_, que_ = plan if plan is not None else (0, 0, None, None)
                    planes[borde] = que_ or ""
                    if m_:
                        alarga[borde] = m_
                        if ov_:
                            solape[borde] = ov_
                    elif z_ is not None:
                        sin_voz_z.append(z_)
                    if que_ and p:
                        p(f"Relleno {mmss(t_dob)}: {que_}")
                    # (lo que suena con voz junto al castellano, que no diga lo mismo que él: repetida)
                    for z0r, z1r, hz, txt, dicho_ in (repetida(borde, hacia, t, frases_x, pal_x, voz_x, x)
                                                      if not m_ and z_ is None else ()):
                        puede = voz_original == "centro" and ch == 2
                        if puede:
                            sin_voz_z.append((z0r, z1r, hz, "una frase que repite lo que dice el castellano al lado"))
                        que_r = (f"la frase del original «{txt[:50]}» se oiría dos veces: el castellano dice lo mismo "
                                 f"justo {'antes' if hacia > 0 else 'después'} (lo traduce Whisper: «{dicho_[:60]}»)")
                        if p:
                            p(f"Relleno {mmss(t_dob)}: {que_r}" + ("; va sin voz" if puede else
                              "; no se le puede quitar la voz (el original no la lleva aparte)"))
                        if not puede and repetidas is not None:
                            repetidas.append(f"relleno {mmss((borde - pre) / fs)}: {que_r}; se oye dos veces, conviene "
                                             "escucharlo")
                    continue
                frase = frase_de_palabras(pal_x, t) if pal_x is not None else frase_que_cruza(hablan, t)
                if frase is None:
                    continue
                fuera, dentro = (t - frase[0], frase[1] - t) if hacia > 0 else (frase[1] - t, t - frase[0])
                if fuera <= 0.05 or dentro <= 0.05:
                    continue                        # (empieza o acaba justo en el borde)
                tr = trozo_en(borde, hacia < 0)     # (el castellano de al lado)
                m = int(round((fuera + VOZ_MARGEN) * fs))
                if tr is not None and fuera <= RELLENO_ALARGA and tr[2] - usado.get(id(tr), 0) > m + 2 * fade:
                    d0 = tr[1] if hacia < 0 else tr[1] + tr[2] - m
                    mas = int(CALLA_ADEMAS * fs)
                    # (el margen de 0,1 s, solo hacia el castellano que se queda: al otro lado del trozo hay otra cosa
                    # en el resultado; 1x02, 9:29: «...cómo bajar.», 0,11 s antes de donde empieza el trozo, que va en
                    # otro sitio, impedía que «...and back to civilization» se oyera entera)
                    lo_, hi_ = (d0 - mas - fs // 10, d0 + m) if hacia > 0 else (d0, d0 + m + mas + fs // 10)
                    if not voz_doblaje_en(max(0, lo_), hi_).any():
                        alarga[borde] = m
                        usado[id(tr)] = usado.get(id(tr), 0) + m
                        continue
                if fuera > FRASE_COLA and dentro <= RELLENO_FRASE and voz_original == "centro" and ch == 2:
                    sin_voz_z.append((frase[0] - VOZ_MARGEN, t, hacia) if hacia < 0 else (t, frase[1] + VOZ_MARGEN, hacia))
            # volumen: el doblaje y el original en los REF_NIVEL s de alrededor (donde hay doblaje)
            ref = [(max(a - R, pre), a - fade), (b + fade, min(b + R, total))]
            ref_out = np.concatenate([out[p:q] for p, q in ref if q > p] or [np.zeros((0, ch))])
            ref_ori = np.concatenate([x[max(en_x(p), 0):max(en_x(q), 0)] for p, q in ref if q > p]
                                     or [np.zeros((0, ch))])
            r_out, r_ori = (float(np.sqrt(np.mean(z ** 2))) if len(z) else 0.0 for z in (ref_out, ref_ori))
            g = float(np.clip(r_out / r_ori, 0.5, RELLENO_MAX)) if r_out > 1e-4 and r_ori > 1e-4 else 1.0
            # (lo que se alarga: el castellano de ahí, fuera, y su fundido, donde ahora empieza o acaba)
            for borde, m in alarga.items():
                ov = solape.get(borde, 0)
                mc = m - ov                 # (lo que se quita del castellano; lo demás del inglés va por debajo de él)
                if piezas is not None:      # (el trozo del doblaje de al lado acaba, o empieza, donde ahora el relleno)
                    piezas[:] = [((b + mc) / fs, p1_, None if s_ is None else s_ + mc / fs)
                                 if borde == b and abs(p0_ * fs - b) <= 2 else
                                 (p0_, (a - mc) / fs, s_) if borde == a and abs(p1_ * fs - a) <= 2 else (p0_, p1_, s_)
                                 for p0_, p1_, s_ in piezas]
                if ov:
                    # (con solape: el castellano sigue donde estaba, con un fundido al volver, o al irse)
                    nf = min(int(EMPALME_FUNDIDO * fs), mc)
                    if borde == b:
                        out[b:b + mc - nf] = 0
                        q = np.asarray(out[b + mc - nf:b + mc], np.float32)
                        out[b + mc - nf:b + mc] = q * np.linspace(0, 1, len(q), dtype=np.float32)[:, None]
                    else:
                        out[a - mc + nf:a] = 0
                        q = np.asarray(out[a - mc:a - mc + nf], np.float32)
                        out[a - mc:a - mc + nf] = q * np.linspace(1, 0, len(q), dtype=np.float32)[:, None]
                elif borde == b:
                    out[b:b + m] = 0
                    q = np.asarray(out[b + m:b + m + fade], np.float32)
                    out[b + m:b + m + len(q)] = q * ramp[:len(q)]
                else:
                    out[a - m:a] = 0
                    q = np.asarray(out[max(a - m - fade, 0):a - m], np.float32)
                    out[a - m - len(q):a - m] = q * ramp[::-1][fade - len(q):]
                if p and frases_x is None:
                    p(f"Relleno {mmss(t_dob)}: la frase del original que cruza su {'final' if borde == b else 'principio'} "
                      f"se oye entera (se alarga {m / fs:.2f} s sobre el castellano, que ahí no habla)")
            ov_a, ov_b = solape.get(a, 0), solape.get(b, 0)
            viejos = {a - alarga.get(a, 0): a, b + alarga.get(b, 0): b}
            a, b = a - alarga.get(a, 0), b + alarga.get(b, 0)
            # las costuras con el castellano, que no se noten (COSTURA_*): donde a los dos lados no se habla, el nivel de
            # la misma música en los dos, en el mismo instante, y un fundido largo
            costura = {}
            cap = int(COSTURA_MEDIR * 100)
            for borde, hacia in ((a, 1), (b, -1)) if hablan is not None else ():
                tr = trozo_en(viejos[borde], hacia < 0) if pre < borde < total else None
                if tr is None or (ov_a if hacia > 0 else ov_b):
                    continue                    # (con solape, el empalme es el suyo: empalme_con_frases)
                d_b = tr[1] + (borde - tr[3])                   # (la muestra del doblaje en el borde)
                fuera = -hacia                                  # (hacia el castellano)
                vd = voz_doblaje_en(d_b, d_b + cap * H) if fuera > 0 else voz_doblaje_en(d_b - cap * H, d_b)
                libre_c = libre(vd, 0 if fuera > 0 else len(vd) - 1, fuera, cap)
                ko = int(round(en_x(borde) / fs * 100))
                libre_o = libre(hablan, ko if fuera > 0 else ko - 1, fuera, cap)
                libre_in = libre(hablan, ko - 1 if hacia < 0 else ko, hacia, int(COSTURA_RAMPA * 100))
                span = min(libre_c, libre_o)
                if span < int(COSTURA_MIN * 100):
                    continue                                    # (se habla junto a la costura: corta, como siempre)
                n0, n1 = (borde + fs // 20, borde + span * H) if fuera > 0 else (borde - span * H, borde - fs // 20)
                rms_ = lambda z: float(np.sqrt(np.mean(np.asarray(z, np.float64) ** 2))) if len(z) else 0.0
                zo_, zx_ = np.asarray(out[n0:n1], np.float32), np.asarray(x[max(en_x(n0), 0):max(en_x(n1), 0)], np.float32)
                ro, rx = rms_(zo_), rms_(zx_)
                # ¿suena lo mismo a los dos lados? (la misma música, a la par): entonces se iguala en ese mismo trozo; si
                # no, lo que se oye a cada lado de la costura (el castellano, y el original de dentro del relleno, sin voz)
                m_ = min(len(zo_), len(zx_))
                c_ = ncc_curve(zo_[fs // 100:m_ - fs // 100].mean(1), zx_[:m_].mean(1)) if m_ > fs // 5 else []
                mismo = len(c_) and float(np.max(c_)) >= COSTURA_MISMO
                if not mismo:
                    w_ = min(libre_in * H, fs)
                    rx = rms_(x[max(en_x(borde - w_), 0):max(en_x(borde), 0)] if hacia < 0
                              else x[max(en_x(borde), 0):max(en_x(borde + w_), 0)]) if w_ >= fs // 5 else 0.0
                xf = min(span * H - fs // 20, int(COSTURA_FUNDIDO * fs))
                queda = tr[2] - (borde - tr[3]) if fuera > 0 else borde - tr[3]
                if queda < xf + 2 * fade:
                    continue
                gt = float(np.clip(ro / rx, g / COSTURA_TOPE, g * COSTURA_TOPE)) if ro > 1e-4 and rx > 1e-4 else g
                costura[borde] = (xf, gt, libre_in * H, bool(mismo))
            if a in costura and b in costura:               # (las dos rampas, sin pisarse)
                for borde in (a, b):
                    xf, gt, rin, mismo = costura[borde]
                    costura[borde] = (xf, gt, min(rin, (b - a) // 2), mismo)
            # el trozo del original, con fundidos que se cruzan con los del doblaje
            na, nb = (costura[a][0] if a in costura else 0), (costura[b][0] if b in costura else 0)
            p0, p1 = max(a - max(fade, na), pre), min(b + max(fade, nb), total)
            f = np.asarray(x[max(en_x(p0), 0):max(en_x(p1), 0)], np.float32)
            pico = float(np.abs(f).max()) if len(f) else 0.0
            if g > 1 and pico * g > RELLENO_PICO:
                g = max(1.0, RELLENO_PICO / pico)
            f = f * g
            f = np.concatenate([f, np.zeros((max(p1 - p0 - len(f), 0), ch), np.float32)])
            if costura:
                # el nivel junto a cada costura: en rampa desde donde acaba (o empieza) la voz hasta el borde, y en el
                # fundido, el del castellano
                env = np.ones(len(f), np.float32)
                for borde, (xf, gt, rin, _) in costura.items():
                    r_, ib = gt / g, borde - p0
                    if borde == b:
                        r0 = max(ib - rin, a - p0)
                        env[r0:ib], env[ib:] = np.linspace(1, r_, ib - r0), r_
                    else:
                        r1 = min(ib + rin, b - p0)
                        env[:ib], env[ib:r1] = r_, np.linspace(r_, 1, r1 - ib)
                f *= env[:, None]
                pico = float(np.abs(f).max()) if len(f) else 0.0
                if pico > RELLENO_PICO:
                    f *= RELLENO_PICO / pico
                for borde, (xf, gt, rin, mismo) in costura.items():
                    if borde == b:
                        q = np.asarray(out[b:b + xf], np.float32)
                        out[b:b + len(q)] = q * np.linspace(0, 1, len(q), dtype=np.float32)[:, None]
                    else:
                        q = np.asarray(out[a - xf:a], np.float32)
                        out[a - len(q):a] = q * np.linspace(1, 0, len(q), dtype=np.float32)[:, None]
                    if p:
                        p(f"Costura del relleno {mmss(t_dob)} en {mmss((borde - pre) / fs)}: fundido de {xf / fs:.2f} s, y el "
                          f"original al nivel del castellano ahí ({20 * np.log10(gt / g):+.1f} dB; "
                          + ("suena lo mismo en los dos" if mismo else "suena distinto: lo de cada lado") + ")")
            # lo de una frase que cruza un borde y no cabe entera, sin voz (su lateral, sin diálogo); la vuelta a la voz,
            # fundida en la pausa de después (o de antes). (hacia 0: un trozo de dentro, una frase repetida; fundido a los
            # dos lados)
            f0, quitados = f.copy(), []
            for z0, z1, hacia, *por in sin_voz_z:
                i0 = 0 if hacia > 0 else max(int(round(z0 * fs)) - en_x(p0), 0)
                i1 = len(f) if hacia < 0 else min(int(round(z1 * fs)) - en_x(p0), len(f))
                if i1 - i0 <= 0:
                    continue
                # (la lateral, solo si lleva el fondo: LATERAL_FONDO)
                d_lat = lateral_frente_al_fondo(x, fs, max(en_x(p0), 0) + i0, max(en_x(p0), 0) + i1, hablan)
                if d_lat is None or d_lat < -LATERAL_FONDO:
                    t_z = (p0 + i0 - pre) / fs
                    if p:
                        p(f"Relleno {mmss(t_dob)}: {mmss(t_z)}-{mmss((p0 + i1 - pre) / fs)} del original con su voz: "
                          f"la lateral apenas suena ahí ("
                          + (f"{d_lat:+.0f} dB del fondo" if d_lat is not None else "sin fondo con que compararla")
                          + ")")
                    if por and "repite" in str(por[0]) and repetidas is not None:
                        repetidas.append(f"relleno {mmss(t_z)}: la frase del original dice lo mismo que el castellano "
                                         "de al lado y no se le puede quitar la voz (su lateral apenas suena); se oye "
                                         "dos veces, conviene escucharlo")
                    continue
                trozo = f0[i0:i1]
                sv = np.repeat(((trozo[:, 0] - trozo[:, 1]) / 2)[:, None], ch, 1)
                nf = min(fade, len(sv) // (2 if hacia == 0 else 1))
                if nf:
                    r = np.linspace(0, 1, nf, dtype=np.float32)[:, None]
                    if hacia >= 0:
                        sv[-nf:] = sv[-nf:] * (1 - r) + trozo[-nf:] * r
                    if hacia <= 0:
                        sv[:nf] = trozo[:nf] * (1 - r) + sv[:nf] * r
                f[i0:i1] = sv
                quitados.append(((p0 + i0 - pre) / fs, (p0 + i1 - pre) / fs, hacia, por[0] if por else None))
            if sin_voz is not None:
                sin_voz += [(max(q0_ * fs + pre, a) / fs, min(q1_ * fs + pre, b) / fs) for q0_, q1_, *_ in quitados]
            if quitados and p:
                for q0_, q1_, hacia, por in quitados:
                    p(f"Relleno {mmss(t_dob)}: {mmss(max(q0_, (a - pre) / fs))}-{mmss(min(q1_, (b - pre) / fs))} del "
                      f"original sin voz ({por or 'la frase que cruza el ' + ('principio' if hacia > 0 else 'final') + ' del relleno, contra el castellano'}: "
                      "va su lateral, sin diálogo)")
            # el inglés que va por debajo del castellano (solape, empalme_con_frases): al final del relleno, baja a
            # SOLAPE_NIVEL mientras vuelve el castellano y luego hasta nada; al principio, empieza en SOLAPE_NIVEL y sube
            # mientras el castellano se va
            nfz = int(EMPALME_FUNDIDO * fs)
            if ov_b:
                c_ = b - ov_b - p0
                nf_ = max(min(nfz, b - ov_b - viejos[b]), 0)
                e_ = np.ones(len(f), np.float32)
                e_[c_ - nf_:c_] = np.linspace(1, SOLAPE_NIVEL, nf_, dtype=np.float32)
                e_[c_:b - p0] = np.linspace(SOLAPE_NIVEL, 0, b - p0 - c_, dtype=np.float32)
                e_[b - p0:] = 0
                f *= e_[:, None]
            if ov_a:
                c_ = a + ov_a - p0
                nf_ = max(min(nfz, viejos[a] - (a + ov_a)), 0)
                e_ = np.ones(len(f), np.float32)
                e_[:a - p0] = 0
                e_[a - p0:c_] = SOLAPE_NIVEL
                e_[c_:c_ + nf_] = np.linspace(SOLAPE_NIVEL, 1, nf_, dtype=np.float32)
                f *= e_[:, None]
            if sin_voz is not None:     # (lo que va por debajo del castellano, sin forzado: Whisper oiría a los dos)
                sin_voz += ([((b - ov_b) / fs, b / fs)] if ov_b else []) + ([(a / fs, (a + ov_a) / fs)] if ov_a else [])
            fundido(f, ramp, entrada=p0 > pre and not na, salida=p1 < total and not nb)
            if na:
                f[:a - p0] *= np.linspace(0, 1, a - p0, dtype=np.float32)[:, None]
            if nb:
                f[len(f) - (p1 - b):] *= np.linspace(1, 0, p1 - b, dtype=np.float32)[:, None]
            sumar(f, p0)
            if registro is not None and frases_x is not None:
                # (ya montado este relleno: lo de cada borde con el castellano, para autocomprobar_uniones)
                q_res = [(q0_ + pre / fs, q1_ + pre / fs) for q0_, q1_, *_ in quitados]
                for borde, hacia in ((a, 1), (b, -1)):
                    tr = trozo_en(viejos[borde], hacia < 0) if pre < borde < total else None
                    if tr is None:
                        continue
                    d_b = tr[1] + (borde - tr[3])                # (la muestra del doblaje en el borde)
                    cabe_ = ((tr[3] + tr[2] - borde) if hacia < 0 else (borde - tr[3])) / fs
                    registro.append(medida_union(
                        borde, hacia, t_dob, fs, out, x, pre + o0, frases_x, voz_x, q_res,
                        (ov_a if hacia > 0 else ov_b) / fs, d_b / fs if 0 <= d_b <= len(es) else None,
                        lambda q0, q1: pausas_voz(es, fs, q0, q1), planes.get(viejos[borde], ""), cabe_,
                        hablan, lambda q0, q1: voz_castellano(int(round(q0 * fs)), int(round(q1 * fs)))))
            rellenos.append((t_dob, a, b, 20 * np.log10(g)))
    return out, colocacion, rellenos


def cargar_tramos(path, st, fs, ch, tramos, vel=Fraction(1)):
    """Trozos [(a, b)] (muestras desde el principio de la pista) de una pista al formato del doblaje,
    leyéndola de un tirón sin guardar el resto en memoria. vel: la pista acelerada en esa proporción
    (como el original adaptado a un doblaje PAL: más rápido y más agudo)."""
    fin = max(b for _, b in tramos)
    trozos = [np.zeros((b - a, ch), np.float32) for a, b in tramos]
    formato = (["-af", HUECOS, "-ar", str(fs)] if vel == 1 else
               ["-af", HUECOS + "," + filtro_velocidad(int(st["sample_rate"]), vel, fs)])
    proceso = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-map", f"0:{st['index']}", "-ac", str(ch)]
                               + formato + ["-f", "f32le", "-"], stdout=subprocess.PIPE, **SIN_VENTANA)
    pos, bloque = 0, fs * 10 * ch * 4
    try:
        while pos < fin:
            raw = proceso.stdout.read(bloque)
            if not raw:
                break
            x = np.frombuffer(raw[:len(raw) // (4 * ch) * 4 * ch], np.float32).reshape(-1, ch)
            for (a, b), t in zip(tramos, trozos):
                i0, i1 = max(a, pos), min(b, pos + len(x))
                if i0 < i1:
                    t[i0 - a:i1 - a] = x[i0 - pos:i1 - pos]
            pos += len(x)
    finally:
        proceso.kill()
        proceso.wait()
    return trozos


# ---------------------------------------------------------------- medida con el vídeo
# Si el doblaje se mezcló con otra música u otras risas, su audio apenas se parece al original,
# pero los cambios de plano son los mismos en las dos versiones: se mide con ellos.

VR = 100             # muestras por segundo de la señal de cambios de plano
SIGMA = 0.020        # tolerancia al emparejar cambios de plano (medio fotograma PAL)
PEN_V = 2.5          # coste de cambiar de desfase, en cambios de plano que encajan
MAX_RETROCESO = 2.0  # s que puede volver atrás el original entre dos tramos seguidos (más: el doblaje repetiría metraje)
MIN_CORTES_REPETICION, MIN_S_REPETICION = 15, 60.0   # dos tramos así de firmes: el doblaje repite de verdad
# (entre el tiempo y el corte puede haber otras líneas del mismo fotograma: «timecode=00:00:00:00» si el vídeo lleva
# código de tiempo, como el WEB de «Voy a brillar»; sin admitirlas no se leía ni un fotograma: «no se ha podido leer el
# vídeo», tras media hora)
RE_FOTOGRAMA = re.compile(r"pts_time:(-?[\d.]+)[^\n]*\n(?:(?!frame:)[^\n]*\n)*?lavfi\.scd\.mafd=([\d.]+)")


def pista_video(path):
    """Índice de la pista de vídeo (sin contar carátulas) o None."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                        "stream=index:stream_disposition=attached_pic", "-of", "json", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, **SIN_VENTANA)
    v = [s for s in json.loads(r.stdout).get("streams", []) if not (s.get("disposition") or {}).get("attached_pic")]
    return v[0]["index"] if v else None


# El vídeo solo se decodifica al medir con los cambios de plano y al leer los forzados. Con GPU, ffmpeg
# decodifica en la tarjeta; lo caro es devolver cada fotograma entero a la memoria, así que primero se prueba
# a reducirlo allí mismo y devolver solo la miniatura. Si la GPU falla, se prueba sin reducir y, al final,
# con la CPU. (Intel HD 530 con driver de 2018, original 1080p: CPU 68 s, dxva2 88 s, d3d11va sin reducir 265 s;
# Quick Sync y scale_d3d11 no funcionan con ese driver: ahí conviene la CPU.)
DECODIFICADORES = {
    # clave: (nombre, -hwaccel, formato de los fotogramas en la GPU, filtro que los reduce allí)
    "cpu": ("CPU", None, None, None),
    "auto": ("GPU (la que haya)", "auto", None, None),
    "nvidia": ("NVIDIA (CUDA)", "cuda", "cuda", "scale_cuda=w={w}:h={h}:format=nv12"),
    "intel": ("Intel (Quick Sync)", "qsv", "qsv", "vpp_qsv=w={w}:h={h}:format=nv12"),
    "amd": ("AMD (AMF)", "amf", "amf", "vpp_amf=w={w}:h={h}:format=nv12"),
    "d3d11": ("DirectX 11", "d3d11va", "d3d11", "scale_d3d11=width={w}:height={h}:format=nv12"),
    "d3d12": ("DirectX 12", "d3d12va", "d3d12", "scale_d3d12=w={w}:h={h}:format=nv12"),
    "dxva2": ("DXVA2", "dxva2", None, None),
}


def intentos_decodificar(deco, w=None, h=None):
    """Formas de decodificar, en orden de preferencia: (nombre, opciones de entrada, principio del filtro).
    Con w y h, la primera reduce el fotograma en la GPU. La última es siempre la CPU."""
    nombre, acel, fmt, reducir = DECODIFICADORES.get(deco or "cpu", DECODIFICADORES["cpu"])
    out = []
    if acel:
        if fmt and reducir and w:
            out.append((f"{nombre}, reduciendo en la GPU", ["-hwaccel", acel, "-hwaccel_output_format", fmt],
                        reducir.format(w=w, h=h) + ",hwdownload,format=nv12,"))
        out.append((nombre, ["-hwaccel", acel], ""))
    out.append(("CPU", [], ""))
    return out


def fotogramas_esperados(path, idx):
    """Duración x fotogramas por segundo (para notar si la GPU se salta fotogramas), o None. Con los fps de verdad
    (fps_video, 1.4.34): con los de la etiqueta, un MKV de DVD a 25 fps que dice 50 parecía perder la mitad."""
    fps = fps_video(path)
    if not fps:
        return None
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, **SIN_VENTANA)
        return float(fps) * float(r.stdout.strip())
    except (subprocess.CalledProcessError, ValueError):
        return None


# Los datos de color se dejan como «desconocidos» antes de reducir la imagen: un vídeo con alguno mal puesto
# («trc:reserved») hacía que el ffmpeg actual se negara a pasarlo a gris («Unsupported input», sin un solo fotograma:
# «no se ha podido leer el vídeo»). Para el gris o el OCR solo cuenta el brillo: con un vídeo normal sale lo mismo
SIN_COLOR = "setparams=color_trc=unknown:color_primaries=unknown:colorspace=unknown,"


def cortes_y_quemados(path, idx, miniaturas, lectura=None, p=print):
    """La decodificación de cortes_video (el detector de cambios de plano y las miniaturas) y la de escanear_quemados
    (la franja de los forzados quemados), con la CPU, en un solo ffmpeg: la imagen repartida en dos, cada mitad con
    sus mismos filtros. Devuelve los fotogramas del detector (como RE_FOTOGRAMA en cortes_video) y deja los forzados
    en _QUEMADOS. lectura: la LecturaPrevia (prioridad baja, cancelable), o None."""
    vf = franja_quemados(path, idx)[4]
    with tempfile.TemporaryDirectory(prefix="cortes_ocr_") as carpeta:
        grafo = (f"[0:{idx}]split=2[v1][v2];[v1]{SIN_COLOR}scale=64:48:flags=area,format=gray,split=2[a][b];"
                 f"[a]scdet=threshold=100,metadata=mode=print:file=detector.txt[c];[v2]{vf}[f]")
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-v", "info", "-copyts", "-i", path, "-filter_complex", grafo,
               "-map", "[c]", "-fps_mode", "passthrough", "-f", "null", "-",
               "-map", "[b]", "-fps_mode", "passthrough", "-f", "rawvideo", "-y", os.path.abspath(miniaturas),
               "-map", "[f]", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"]
        extra = dict(SIN_VENTANA)
        if lectura is not None:
            if os.name == "nt":
                extra["creationflags"] = extra.get("creationflags", 0) | PRIORIDAD_BAJA
            else:
                extra["preexec_fn"] = lambda: os.nice(10)
            if lectura.cancelada.is_set():
                raise LecturaCancelada()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=carpeta, **extra)
        if lectura is not None:
            lectura.procesos.add(proc)
        try:
            if lectura is not None and lectura.cancelada.is_set():
                proc.kill()
            tramos, W, H = escanear_quemados(path, idx, "cpu", p, proc=proc)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if lectura is not None:
                lectura.procesos.discard(proc)
        if lectura is not None and lectura.cancelada.is_set():
            raise LecturaCancelada()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg terminó con el código {proc.returncode}")
        with open(os.path.join(carpeta, "detector.txt"), encoding="utf-8", errors="replace") as f:
            texto = f.read()
    _QUEMADOS[(os.path.abspath(path), idx)] = (tramos, W, H)
    return np.array(RE_FOTOGRAMA.findall(texto), float)


def cortes_video(path, idx, t0, deco="cpu", p=print, desde=None, hasta=None, miniaturas=None, lectura=None,
                 trozos=None):
    """Cambios de plano: señal a VR Hz, tiempos e intensidades, en el tiempo de la pista de audio
    (t0 = inicio de esa pista en el contenedor). ffmpeg da la diferencia media entre fotogramas.
    deco: con qué se decodifica (clave de DECODIFICADORES); si la GPU falla, se usa la CPU.
    desde/hasta (s del contenedor): solo ese trozo del vídeo (los tiempos siguen siendo los del archivo).
    miniaturas: archivo donde guardar también, de paso, cada fotograma en gris de 64x48 (lo que ve el detector) y, en
    miniaturas + ".t.npy", sus tiempos (los de la pista de audio): para comparar el contenido (contenido_deriva).
    lectura: la LecturaPrevia que lo lee en segundo plano (ffmpeg con prioridad baja y cancelable), o None.
    trozos: [(desde, hasta)] en s de la pista de audio: solo esos trozos (--imagen-parcial; fotogramas_en_trozos),
    normalizados todos juntos, como si fueran uno."""
    if trozos is not None:
        return _normalizar_cortes(fotogramas_en_trozos(path, idx, deco, p, [(a + t0, b + t0) for a, b in trozos],
                                                       lectura, miniaturas, t0), t0)
    fin = SIN_COLOR + "scale=64:48:flags=area,format=gray,scdet=threshold=100,metadata=mode=print:file=-"
    trozo = desde is not None
    esperados = fotogramas_esperados(path, idx) if deco not in (None, "cpu") and not trozo else None
    rango = ["-ss", f"{max(0.0, desde):.3f}", "-t", f"{hasta - max(0.0, desde):.3f}"] if trozo else []
    fr = None
    if (miniaturas and not trozo and deco in (None, "cpu") and os.path.abspath(path) in _PEDIR_QUEMADOS
            and (os.path.abspath(path), idx) not in _QUEMADOS):
        t_ini = time.time()
        try:
            fr = cortes_y_quemados(path, idx, miniaturas, lectura, p)
        except LecturaCancelada:
            raise
        except Exception as e:
            fr = None
            p(f"  {os.path.basename(path)}: no se han podido buscar los forzados quemados a la vez ({str(e)[:150]}); "
              "se buscarán aparte")
        if fr is not None and len(fr) < 100:
            fr = None
        nombre = "CPU"
    for nombre, entrada, inicio in (intentos_decodificar(deco, 256, 192) if fr is None else ()):
        t_ini = time.time()
        if miniaturas:          # la misma decodificación, partida en dos: el detector y las miniaturas
            grafo = (f"[0:{idx}]{inicio}{SIN_COLOR}scale=64:48:flags=area,format=gray,split=2[a][b];"
                     f"[a]scdet=threshold=100,metadata=mode=print:file=-[c]")
            salidas = ["-filter_complex", grafo, "-map", "[c]", "-fps_mode", "passthrough", "-f", "null", "-",
                       "-map", "[b]", "-fps_mode", "passthrough", "-f", "rawvideo", "-y", miniaturas]
        else:
            salidas = ["-map", f"0:{idx}", "-an", "-sn", "-dn", "-fps_mode", "passthrough", "-vf", inicio + fin,
                       "-f", "null", "-"]
        r = ffmpeg_de_lectura(["ffmpeg", "-hide_banner", "-v", "error", "-nostats"] + entrada + rango
                              + ["-copyts", "-i", path] + salidas, lectura)
        fr = np.array(RE_FOTOGRAMA.findall(r.stdout), float)
        if nombre == "CPU" or (r.returncode == 0 and len(fr) >= 100 and
                               (not esperados or len(fr) >= 0.97 * esperados)):
            break
        motivo = (" ".join(r.stderr.strip().splitlines()[-1:])[:150] if r.returncode
                  else f"solo {len(fr)} de ~{esperados:.0f} fotogramas" if esperados else "sin fotogramas")
        p(f"  {os.path.basename(path)}: no se ha podido decodificar con {nombre} ({motivo}); se prueba de otra forma")
    if deco not in (None, "cpu"):
        p(f"  {os.path.basename(path)}: vídeo decodificado con {nombre} en {time.time() - t_ini:.0f} s")
    if len(fr) < 100:
        raise RuntimeError(f"no se ha podido leer el vídeo de {os.path.basename(path)}")
    if miniaturas:              # un fotograma de miniatura por línea del detector, en el mismo orden
        np.save(miniaturas + ".t.npy", fr[:, 0] - t0)
    return _normalizar_cortes(fr, t0)


def _normalizar_cortes(fr, t0):
    """De las líneas del detector [[tiempo del contenedor, diferencia]] a (señal, tiempos, intensidades) de cortes_video:
    los picos sobre el movimiento normal, a la escala de su percentil 99,5."""
    fr = fr[np.argsort(fr[:, 0], kind="stable")]
    t, d = fr[:, 0] - t0, fr[:, 1]
    s = np.maximum(d - median_filter(d, 9), 0)          # picos sobre el movimiento normal
    s = np.minimum(s / (np.percentile(s, 99.5) + 1e-9), 3.0)
    t, s = t[t >= 0], s[t >= 0]
    return senal_cortes(t, s), t, s


def fotogramas_en_trozos(path, idx, deco, p, trozos, lectura=None, miniaturas=None, t0=0.0):
    """(1.4.36, --imagen-parcial) Las líneas del detector de cortes_video de varios trozos del vídeo (desde, hasta en s
    del contenedor), cada uno con su -ss, juntas: [[tiempo, diferencia]]. En cada trozo, si la GPU falla, la CPU.
    miniaturas: como en cortes_video, las de todos los trozos seguidas en ese archivo (y sus tiempos, los de la pista
    de audio: t0 es su inicio en el contenedor), en el mismo orden que las líneas."""
    fin = SIN_COLOR + "scale=64:48:flags=area,format=gray,scdet=threshold=100,metadata=mode=print:file=-"
    t_ini, partes, total = time.time(), [], 0.0
    trozo_mini = miniaturas + ".trozo" if miniaturas else None
    if miniaturas:
        open(miniaturas, "wb").close()
    for a, b in trozos:
        a = max(0.0, a)
        if b - a < 1.0:
            continue
        total += b - a
        rango = ["-ss", f"{a:.3f}", "-t", f"{b - a:.3f}"]
        fr = np.zeros((0, 2))
        for nombre, entrada, inicio in intentos_decodificar(deco, 256, 192):
            if miniaturas:          # (la misma decodificación, partida en dos: el detector y las miniaturas)
                grafo = (f"[0:{idx}]{inicio}{SIN_COLOR}scale=64:48:flags=area,format=gray,split=2[a][b];"
                         f"[a]scdet=threshold=100,metadata=mode=print:file=-[c]")
                salidas = ["-filter_complex", grafo, "-map", "[c]", "-fps_mode", "passthrough", "-f", "null", "-",
                           "-map", "[b]", "-fps_mode", "passthrough", "-f", "rawvideo", "-y", trozo_mini]
            else:
                salidas = ["-map", f"0:{idx}", "-an", "-sn", "-dn", "-fps_mode", "passthrough", "-vf", inicio + fin,
                           "-f", "null", "-"]
            r = ffmpeg_de_lectura(["ffmpeg", "-hide_banner", "-v", "error", "-nostats"] + entrada + rango
                                  + ["-copyts", "-i", path] + salidas, lectura)
            fr = np.array(RE_FOTOGRAMA.findall(r.stdout), float).reshape(-1, 2)
            # (al menos 15 fotogramas por segundo: si la GPU da menos, se ha saltado alguno)
            if nombre == "CPU" or (r.returncode == 0 and len(fr) >= 15 * (b - a)):
                break
        if len(fr):
            if miniaturas:          # (una miniatura por línea del detector: las que sobren o falten, fuera)
                n = min(len(fr), os.path.getsize(trozo_mini) // (48 * 64)) if os.path.exists(trozo_mini) else 0
                fr = fr[:n]
                with open(trozo_mini, "rb") as f_in, open(miniaturas, "ab") as f_out:
                    f_out.write(f_in.read(n * 48 * 64))
            partes.append(fr)
    if trozo_mini:
        borrar_si_existe(trozo_mini)
    fr = np.concatenate(partes) if partes else np.zeros((0, 2))
    if miniaturas:
        np.save(miniaturas + ".t.npy", fr[:, 0] - t0)
    p(f"  {os.path.basename(path)}: {len(partes)} trozo(s), {duracion(total)} de vídeo, leídos en "
      f"{time.time() - t_ini:.0f} s")
    if len(fr) < 20:
        raise RuntimeError(f"no se ha podido leer el vídeo de {os.path.basename(path)}")
    return fr


def senal_cortes(t, s):
    """Señal de cambios de plano a VR Hz (para correlar) a partir de sus tiempos e intensidades."""
    g = np.zeros(int(t.max() * VR) + 2, np.float32)
    np.maximum.at(g, np.round(t * VR).astype(int), s)
    return gaussian_filter1d(g, 2)


def pico(c, i):
    """Posición del máximo entre muestras (parábola)."""
    if 0 < i < len(c) - 1:
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        if den < 0:
            return 0.5 * (c[i - 1] - c[i + 1]) / den
    return 0.0


# Un trozo con dos o tres cambios de plano encaja por casualidad en cualquier sitio del original con la misma
# separación (Kojak 2x24, doblaje PAL frente a un original a 30 fps: un minuto con 2 cortes daba 0,84 a la misma
# velocidad y ya no se probaba 25/23,976, que era la buena con 0,93). Para fiarse de un trozo, al menos estos cortes:
MIN_CORTES_MINUTO = 6        # en un minuto (desfase_video)
MIN_CORTES_BUSQUEDA = 4      # en 20 s, para buscarlo en todo el original (seguir_video)
PICO_SENAL = 0.1995          # altura de un corte de intensidad 1 en senal_cortes (gaussiana de sigma 2)


def n_cortes(g):
    """Cambios de plano en un trozo de la señal: sus picos, de los que se emparejan (intensidad > 0,3)."""
    c = g[1:-1]
    return int(((c > 0.3 * PICO_SENAL) & (c >= g[:-2]) & (c > g[2:])).sum())


def desfase_video(gm, ge):
    """Desfase del primer minuto que encaja con claridad (> 0,8) y que confirma, en el mismo desfase (±0,3 s), alguno
    de los tres siguientes que no se solapan con él, entre los que tienen al menos MIN_CORTES_MINUTO cambios de plano
    (si ninguno los tiene, entre todos). Un minuto suelto encaja por casualidad en cualquier sitio (Kojak 1x16: 0,85
    con un desfase de 38 minutos, y el seguimiento arrancaba allí). Si ninguno se confirma, como antes: el primero que
    encaje con claridad, o el mejor que haya."""
    W, best, primero = 60 * VR, (0.0, -1.0), None
    ventanas = list(range(0, len(gm) - W, 30 * VR))
    ventanas = [t0 for t0 in ventanas if n_cortes(gm[t0:t0 + W]) >= MIN_CORTES_MINUTO] or ventanas
    medidas = {}

    def medida(t0):
        if t0 not in medidas:
            c = ncc_curve(gm[t0:t0 + W], ge)
            medidas[t0] = None if c is None or not len(c) else ((int(np.argmax(c)) - t0) / VR, float(c.max()))
        return medidas[t0]

    for i, t0 in enumerate(ventanas):
        m = medida(t0)
        if m is None:
            continue
        if m[1] > best[1]:
            best = m
        if m[1] <= 0.8:
            continue
        primero = primero or m
        siguientes = [t1 for t1 in ventanas[i + 1:] if t1 >= t0 + W][:3]
        if any((m1 := medida(t1)) is not None and m1[1] >= 0.5 and abs(m1[0] - m[0]) <= 0.3 for t1 in siguientes):
            return m
    return primero or best


def ventanas_video(gm, ge, n=24):
    """(desfase, parecido) de hasta n minutos del doblaje repartidos por todo él (de los que tienen al menos
    MIN_CORTES_MINUTO cambios de plano; si no hay ninguno así, de todos), cada uno buscado en todo el original."""
    W = 60 * VR
    todas = list(range(0, len(gm) - W, 30 * VR))
    buenas = [t0 for t0 in todas if n_cortes(gm[t0:t0 + W]) >= MIN_CORTES_MINUTO] or todas
    if not buenas:
        return []
    out = []
    for t0 in sorted({buenas[int(round(i))] for i in np.linspace(0, len(buenas) - 1, min(n, len(buenas)))}):
        c = ncc_curve(gm[t0:t0 + W], ge)
        if c is None or not len(c):
            continue
        i = int(np.argmax(c))
        out.append(((i - t0) / VR, float(c[i])))
    return out


def coherencia_video(ventanas, tol=0.3):
    """(minutos que caen casi en el mismo desfase que el de al lado, la suma de sus parecidos). Una casualidad no se
    repite en el minuto siguiente; el desfase de verdad sí puede moverse despacio (una velocidad un poco distinta, que
    luego se mide como deriva) o de golpe en una cortinilla, y por eso cada minuto se compara solo con sus vecinos."""
    ok = [False] * len(ventanas)
    for i in range(len(ventanas) - 1):
        if abs(ventanas[i][0] - ventanas[i + 1][0]) <= tol:
            ok[i] = ok[i + 1] = True
    cs = [c for (_, c), o in zip(ventanas, ok) if o]
    return len(cs), float(sum(cs))


def seguir_video(gm, ge, lag0):
    """Desfase en ventanas de 20 s cada segundo (como seguir(), con la señal de cambios de plano).
    Si lleva 20 s sin encajar (falta o sobra un trozo grande), cada 5 s se busca en todo el original."""
    WIN, SEARCH = 20 * VR, 15 * VR

    def confirmado(t, L):
        """Lo que encaja lejos solo vale si los 20 s siguientes del doblaje encajan en el mismo desfase (±0,3 s): un
        trozo suelto con pocos cortes encaja por casualidad en cualquier sitio y se llevaba el seguimiento allí (Kojak
        1x16: 13 minutos con desfases disparatados). Si no se puede confirmar, se vuelve a buscar 5 s después."""
        t2 = t + WIN
        if t2 + WIN > len(gm) or n_cortes(gm[t2:t2 + WIN]) < 2:
            return False
        lo, hi = max(0, t2 + L - 30), min(len(ge), t2 + L + WIN + 30)
        c = ncc_curve(gm[t2:t2 + WIN], ge[lo:hi]) if hi - lo >= WIN else None
        return c is not None and len(c) > 0 and float(c.max()) >= 0.6

    pts, lag, ult = [], int(round(lag0 * VR)), 0
    for t in range(0, len(gm) - WIN, VR):
        c = None
        if t - ult >= 20 * VR and (t // VR) % 5 == 0 and n_cortes(gm[t:t + WIN]) >= MIN_CORTES_BUSQUEDA:
            c = ncc_curve(gm[t:t + WIN], ge)
            lo = 0
            if c is not None and (c.max() < 0.8 or not confirmado(t, int(np.argmax(c)) - t)):
                c = None
        if c is None:
            lo, hi = max(0, t + lag - SEARCH), min(len(ge), t + lag + WIN + SEARCH)
            if hi - lo < WIN:
                continue
            c = ncc_curve(gm[t:t + WIN], ge[lo:hi])
        if c is None:
            continue
        i = int(np.argmax(c)); s = float(c[i])
        L = lo + i + pico(c, i) - t
        if s > 0.6:
            lag, ult = int(round(L)), t
        pts.append(((t + WIN / 2) / VR, L / VR, s))
    return np.array(pts).reshape(-1, 3)


def niveles_video(pts, ev, ref, k, min_cortes=4):
    """buscar_niveles() para la imagen. Cada punto de seguir_video es una ventana de 20 s y van cada segundo, así que un
    solo trozo que encaja por casualidad da una veintena de puntos seguidos y pasaba por un desfase que se repite: cada
    nivel tiene que tener además al menos min_cortes cambios de plano DISTINTOS del doblaje que encajen con él donde
    aparece. Si ninguno llega (cortes muy escasos), los de siempre."""
    todos, out = buscar_niveles(pts, k), []
    for L in todos:
        g = pts[(pts[:, 2] > 0.25) & (np.abs(pts[:, 1] - k * pts[:, 0] - L) < 0.020)]
        if not len(g):
            continue
        cand = ev[(ev >= g[:, 0].min() - 10) & (ev <= g[:, 0].max() + 10)]     # cada ventana abarca ±10 s
        p_ = cand * (1 + k) + L
        i = np.clip(np.searchsorted(ref, p_), 1, len(ref) - 1)
        d = np.minimum(np.abs(ref[i] - p_), np.abs(ref[i - 1] - p_))
        if int((d < 2.5 * SIGMA).sum()) >= min_cortes:
            out.append(L)
    return out or todos


def votos(ev, ref, k, niveles):
    """Para cada cambio de plano del doblaje y cada nivel: +1 si en el original hay uno donde lo
    pone ese desfase, -1 si no (con transición suave según la distancia)."""
    E = np.empty((len(ev), len(niveles)))
    for j, L in enumerate(niveles):
        p_ = ev * (1 + k) + L
        i = np.clip(np.searchsorted(ref, p_), 1, len(ref) - 1)
        d = np.minimum(np.abs(ref[i] - p_), np.abs(ref[i - 1] - p_))
        E[:, j] = 2 * np.exp(-0.5 * (d / SIGMA) ** 2) - 1
    return E


def tramos_video(ev, ref, k, niveles, min_ev=3):
    """Viterbi sobre los cambios de plano del doblaje: tramos [primer cambio, último cambio, nivel].
    Un salto de desfase queda entre el último cambio de un tramo y el primero del siguiente."""
    E = votos(ev, ref, k, niveles)
    n, S = E.shape
    dp, bp, idx = E[0].copy(), np.zeros((n, S), np.int32), np.arange(S)
    for f in range(1, n):
        j = int(np.argmax(dp)); sw = dp[j] - PEN_V > dp
        bp[f] = np.where(sw, j, idx)
        dp = np.where(sw, dp[j] - PEN_V, dp) + E[f]
    path = np.zeros(n, int); path[-1] = int(np.argmax(dp))
    for f in range(n - 1, 0, -1):
        path[f - 1] = bp[f, path[f]]
    runs, s0 = [], 0
    for f in range(1, n + 1):
        if f == n or path[f] != path[f - 1]:
            runs.append([s0, f - 1, path[s0], int((E[s0:f, path[s0]] > 0).sum())])
            s0 = f

    def unir(runs, i, j):
        """El tramo i pasa al vecino j; luego se juntan los vecinos que hayan quedado con el mismo nivel."""
        runs[j][0], runs[j][1] = min(runs[j][0], runs[i][0]), max(runs[j][1], runs[i][1])
        del runs[i]
        fus = [runs[0]]
        for r in runs[1:]:
            if r[2] == fus[-1][2]:
                fus[-1][1] = r[1]; fus[-1][3] += r[3]
            else:
                fus.append(r)
        return fus

    # tramos con muy pocos cambios de plano que encajen (créditos distintos, casualidades): al vecino
    while len(runs) > 1:
        i = min(range(len(runs)), key=lambda i: runs[i][3])
        if runs[i][3] >= min_ev:
            break
        runs = unir(runs, i, max([j for j in (i - 1, i + 1) if 0 <= j < len(runs)], key=lambda j: runs[j][3]))
    # dos tramos seguidos que harían volver atrás el original (el doblaje repetiría metraje): si uno de los dos es corto
    # o encaja poco, es un encaje casual: una cabecera con decenas de cortes seguidos (destellos) admite casi cualquier
    # desfase (Kojak 2x24: 20 s del doblaje a +19,5 s entre tramos a +1,1 y +2,9 s: insertaba 18,5 s y recortaba 16,6),
    # y el que menos cortes encaja pasa al otro. Si los dos son largos y encajan de sobra, el doblaje repite de verdad
    # (Kojak 2x06 latino, emisión de TV: al volver de la publicidad repite dos minutos, dos veces): la repetición se
    # quita, es decir, el segundo tramo empieza donde el original sigue a partir del primero
    orig = lambda r, extremo: ev[r[extremo]] * (1 + k) + niveles[r[2]]
    firme = lambda r: r[3] >= MIN_CORTES_REPETICION and ev[r[1]] - ev[r[0]] >= MIN_S_REPETICION
    while True:
        i = next((i for i in range(len(runs) - 1)
                  if orig(runs[i + 1], 0) < orig(runs[i], 1) - MAX_RETROCESO), None)
        if i is None:
            break
        a_, b_ = runs[i], runs[i + 1]
        if firme(a_) and firme(b_):
            fin_a = orig(a_, 1)
            sigue = next((f for f in range(b_[0], b_[1] + 1) if ev[f] * (1 + k) + niveles[b_[2]] > fin_a + 0.5), None)
            if sigue is not None:
                resto = [sigue, b_[1], b_[2],
                         int((votos(ev[sigue:b_[1] + 1], ref, k, [niveles[b_[2]]])[:, 0] > 0).sum())]
                if firme(resto):
                    runs[i + 1] = resto
                    continue
        runs = unir(runs, i, i + 1) if runs[i][3] <= runs[i + 1][3] else unir(runs, i + 1, i)
    return [[float(ev[a]), float(ev[b]), niveles[l]] for a, b, l, _ in runs]


def puntos_video(ev, ref, k, segs):
    """(t, desfase, 1) de cada cambio de plano del doblaje que encaja con el de su tramo."""
    lim = [s[1] for s in segs[:-1]]
    out = []
    for t in ev:
        p_ = t * (1 + k) + segs[int(np.searchsorted(lim, t))][2]
        i = int(np.clip(np.searchsorted(ref, p_), 1, len(ref) - 1))
        r = min(ref[i], ref[i - 1], key=lambda x: abs(x - p_))
        if abs(r - p_) < 2.5 * SIGMA:
            out.append((t, r - t, 1.0))
    return np.array(out).reshape(-1, 3)


# Dos clases de avisos: los que dicen que algo puede estar mal (van delante y con «[revisar]») y los que solo piden
# escuchar algo que lo normal es que esté bien (un corte sin silencio, un relleno con el original). Pedido del usuario
# (21-10-2026): que el informe sea más claro y no avise igual de todo
REVISAR = ("la imagen va ahí a", "otro desfase", "en otro orden", "colocado solo con la imagen", "no se usa", "no coinciden", "no se ha podido comprobar para qué versión",
           "caracteres raros", "etiquetas de idioma", "parece la versión original", "no va igual de desfasado",
           "otro montaje", "no deja comprobar", "música desplazada", "desfase residual", "no encajan con el original",
           "el empalme del relleno", "va donde lo pone la imagen", "no está en el original (un avance",
           "va con la imagen y la voz", "se oye dos veces", "frase junto a un salto", "puede ir descolocado",
           "¿falta castellano?", "¿algo que el original no tiene?")


def para_revisar(aviso):
    return any(x in aviso for x in REVISAR)


# La lista «Avisos:» del final, en palabras sencillas y con los minutos del vídeo final (pedido del usuario, 03-12-2026:
# «los avisos son demasiado técnicos, para dummies»; los minutos, los del vídeo que reproduce). Los de siempre, con sus
# datos, van justo antes en «Detalle de los avisos:», que es lo que leen la lista de saltos para VLC y las pruebas
_T = r"(\d+:\d\d(?::\d\d)?(?:\.\d+)?)"


def minuto(s, arriba=False):
    """«12:05» (o «1:02:03»): el minuto de un aviso, sin centésimas; hacia abajo (para escuchar desde un poco antes) o,
    con arriba, hacia arriba (el final de un trozo)."""
    s = max(0.0, s)
    s = int(np.ceil(s - 1e-6)) if arriba else int(np.floor(s + 1e-6))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _s(x):
    """«1:02:03.45» o «2:03.45» -> segundos."""
    partes = [float(p) for p in x.split(":")]
    return sum(p * 60 ** i for i, p in enumerate(reversed(partes)))


def _coma(x):
    return x.replace(".", ",")


AVISOS_CLAROS = [
    (r"^corte {T}: sin silencio claro", lambda m: f"{m[1]}: hay un corte en el castellano donde no hay silencio; "
                                                  "escúchalo por si se nota"),
    (r"^(\d+) cortes sin silencio claro \(de {T} a {T}",
     lambda m: f"{m[1]} cortes en el castellano donde no hay silencio (de {m[2]} a {m[3]}); escucha alguno por si se "
               "nota"),
    (r"^corte {T}: el recorte de ([\d.]+) s no cabe", lambda m: f"{m[1]}: se han quitado {_coma(m[2])} s de castellano "
                                                                 "que no cabían en el silencio; escúchalo"),
    (r"^corte {T}: recorte fuera del silencio", lambda m: f"{m[1]}: se ha quitado castellano fuera del silencio; "
                                                          "escúchalo"),
    (r"^corte {T}: el cambio de desfase .* entre {T} y {T}",
     lambda m: f"{m[1]}: el castellano cambia de sitio en algún punto entre {m[2]} y {m[3]}; escucha ese trozo"),
    (r"^relleno {T}-{T}: ([\d.]+) s con el audio original",
     lambda m: f"{m[1]}-{m[2]}: al castellano le faltaba este trozo y suena el audio original; escucha que las "
               "uniones no se noten"),
    (r"^relleno {T}-{T}: .*puede ir (tarde|pronto)",
     lambda m: f"{m[1]}-{m[2]}: puede que se oiga algo repetido al empezar o acabar el audio original; escúchalo"),
    (r"^relleno {T}: .*se oye dos veces", lambda m: f"{m[1]}: junto al audio original puede oírse una frase dos veces; "
                                                    "escúchalo"),
    (r"^(?:\[revisar\] )?unión {T}: (.*?)(?:; se queda en castellano)?(?:; conviene escucharlo)?$",
     lambda m: f"{m[1]}: unión con el audio original: {m[2]}; escúchala"),
    (r"^{T}-{T}: el castellano habla donde el original calla, y en {T}-{T} .*descolocado ([+-][\d.]+) s",
     lambda m: f"{m[1]}-{m[2]}: una frase en castellano parece estar fuera de su sitio (unos "
               f"{_coma(m[5].lstrip('+-'))} s {'antes' if m[5].startswith('+') else 'después'} de donde se dice en el "
               "original); comprueba que cuadra con la imagen"),
    (r"^{T}-{T}: el original habla y el castellano calla", lambda m: f"{m[1]}-{m[2]}: aquí habla el original y no se "
                                                                     "oye castellano; comprueba si falta algo"),
    (r"^{T}-{T}: el castellano habla donde el original calla", lambda m: f"{m[1]}-{m[2]}: aquí se oye castellano donde "
                                                                         "el original no habla; comprueba que no sobre "
                                                                         "nada"),
    (r"^{T}-{T}: (?:bloque|escena) en otro orden", lambda m: f"{m[1]}-{m[2]}: esta escena iba en otro orden en el "
                                                             "doblaje y se ha puesto en su sitio; compruébalo"),
    (r"^{T}-{T}: (?:colocado solo con la imagen|entre dos saltos seguidos|va donde lo pone la imagen)",
     lambda m: f"{m[1]}-{m[2]}: este trozo se ha colocado mirando solo la imagen; comprueba que el castellano cuadra"),
    (r"^{T}-{T}: la imagen va ahí a", lambda m: f"{m[1]}-{m[2]}: la imagen y el sonido no dicen lo mismo y se ha "
                                                "seguido al sonido; compruébalo"),
    (r"^{T}-{T}: va con la imagen y la voz", lambda m: f"{m[1]}-{m[2]}: se ha seguido a las voces y no a la música; "
                                                       "comprueba que cuadra"),
    (r"^{T}-{T}: (?:la imagen parece ir ahí con otro desfase|la imagen y el audio no coinciden|.*puede estar "
     r"descolocado)", lambda m: f"{m[1]}-{m[2]}: puede que aquí el castellano no vaya a la par; compruébalo"),
    (r"^{T}-{T}: \d+ cambios de plano seguidos .*siguiendo las voces",
     lambda m: f"{m[1]}-{m[2]}: aquí el doblaje está montado distinto y se ha colocado por las voces; compruébalo"),
    (r"^{T}-{T}: frase junto a un salto", lambda m: f"{m[1]}-{m[2]}: una frase se ha colocado por la voz de la guía; "
                                                    "compruébalo"),
    (r"^(?:{T}-{T}|{T} hasta el final): no está en el original",
     lambda m: f"{m[1] or m[3]}: se ha quitado un trozo del doblaje que la RAW no tiene (un resumen o un avance); "
               "compruébalo"),
    (r"^{T}-{T}: (?:entre dos bloques en otro orden|ni sus cambios de plano|tiene otro montaje.*no se usa)",
     lambda m: f"{m[1]}: un trozo del doblaje no cuadra con la imagen de la RAW y se ha quitado; compruébalo"),
    (r"^{T}-{T}: el doblaje tiene ahí otro montaje.*; va con (.*?), conviene",
     lambda m: f"{m[1]}-{m[2]}: aquí el doblaje está montado de otra forma y va con {m[3]}; compruébalo"),
    (r"^{T}-{T}: la imagen no deja comprobar", lambda m: f"{m[1]}-{m[2]}: aquí la imagen no deja comprobar que vaya "
                                                         "a la par; escúchalo"),
    (r"^{T}-{T}: corregido con el contenido de la imagen", lambda m: f"{m[1]}-{m[2]}: corregido mirando la imagen; "
                                                                     "escúchalo"),
    (r"^{T}-{T}: rodeo de desfase", lambda m: f"{m[1]}-{m[2]}: aquí el castellano no se ha cortado para no partir "
                                              "frases, y puede ir algo desplazado; míralo"),
    (r"^{T}-{T}: música desplazada ([+-][\d.]+) s", lambda m: f"{m[1]}-{m[2]}: la música del castellano va desplazada "
                                                              f"({_coma(m[3].lstrip('+-'))} s), aunque las voces van "
                                                              "bien; escúchalo"),
    (r"^{T}-{T}: el castellano queda (\d+) ms (adelantado|tarde)",
     lambda m: f"{m[1]}-{m[2]}: el castellano puede ir {m[3]} ms {'adelantado' if m[4] == 'adelantado' else 'atrasado'}"
               "; compruébalo"),
    (r"^tramo \d+ \({T}-{T}\): desfase residual ([+-]\d+) ms",
     lambda m: f"{m[1]}-{m[2]}: el castellano puede ir un poco desplazado ({m[3].lstrip('+-')} ms); compruébalo"),
    (r"^(principio|final) del doblaje \({T}-{T}\) colocado con su sonido, ([\d,]+) s",
     lambda m: f"{m[2]}-{m[3]}: el {m[1]} se ha colocado por el sonido ({m[4]} s distinto de la imagen); escúchalo"),
    (r"^el sonido del doblaje no iba a la par de su imagen.*\(hasta (\d+) ms\)",
     lambda m: f"En algunos trozos el castellano iba desplazado de su imagen (hasta {m[1]} ms) y se ha corregido; "
               "comprueba que las voces cuadran con los labios"),
    (r"^el sonido del doblaje iba descolocado en algunos trozos.*\(hasta (\d+) ms\)",
     lambda m: f"En algunos trozos el castellano iba desplazado (hasta {m[1]} ms) y se ha corregido; comprueba que las "
               "voces cuadran con los labios"),
    (r"^el sonido del doblaje no va igual de desfasado", lambda m: "El castellano no va igual de desplazado de su "
                                                                   "imagen en todo el episodio y se ha corregido por "
                                                                   "trozos; compruébalo"),
    (r"^subtítulo (.*?): no se ha podido comprobar", lambda m: f"Subtítulo {m[1]}: no se ha podido comprobar si va a "
                                                               "la par; échale un vistazo"),
    (r"^subtítulo (.*?): no estaba hecho", lambda m: f"Subtítulo {m[1]}: era de otra versión del episodio y se ha "
                                                     "ajustado; échale un vistazo"),
    (r"^subtítulo (.*?): una parte iba desplazada \((.*)\); se ha corregido",
     lambda m: f"Subtítulo {m[1]}: una parte iba desplazada ({m[2]}) y se ha corregido"),
    (r"^subtítulo (.*?): {T}-{T} devueltos", lambda m: f"Subtítulo {m[1]}: unas líneas ({m[2]}-{m[3]}) se han vuelto a "
                                                       "colocar; échales un vistazo"),
    (r"^forzados: el OCR de Windows no tiene el idioma (.*?); se han leído con (.*)",
     lambda m: f"Forzados: Windows no sabe leer el idioma {m[1]}; se han leído con {m[2]}"),
    (r"^forzados: (\d+) con caracteres raros", lambda m: f"Forzados: {m[1]} tienen letras raras; revísalos en el .srt"),
    (r"^las etiquetas de idioma del doblaje están mal.*se ha usado la pista (\d+)",
     lambda m: f"Las etiquetas de idioma del doblaje están mal: se ha usado la pista {m[1]}, que es la que suena "
               "doblada; compruébalo"),
    (r"^la pista (\d+) parece la versión original", lambda m: f"La pista {m[1]} parece la versión original, no la "
                                                              "doblada; compruébalo"),
    (r"^no se ha podido comprobar que el castellano vaya a la par de la guía",
     lambda m: "No se ha podido comprobar que el castellano vaya a la par de la versión original que trae el doblaje; "
               "se ha dado por bueno"),
    # (1.4.31: no es que el castellano vaya mal con su imagen, sino que el castellano y la versión original que trae el
    # archivo no van a la par entre ellos; el usuario lo leía como lo primero, y veía el doblaje bien)
    (r"^el castellano no iba a la par de la guía dentro del doblaje \(hasta (\d+) ms",
     lambda m: f"Dentro del doblaje, el castellano y la versión original que trae no iban a la par (hasta {m[1]} ms): el "
               "castellano se ha colocado con su propio sonido; comprueba que las voces cuadran con los labios"),
    (r"^{T}-{T}: corregido con la imagen \(", lambda m: f"{m[1]}-{m[2]}: el castellano se ha colocado con la imagen (la "
                                                         "medida del sonido era poco fiable); escúchalo"),
    (r"^{T}-{T}: el castellano se ha movido con poca medida",
     lambda m: f"{m[1]}-{m[2]}: aquí el castellano se ha movido con poca medida y sin imagen que lo confirme; escúchalo"),
    (r"^limpieza: (\d+) tramos? de ruido bajan? menos de ([\d.,]+) dB",
     lambda m: f"Limpieza del ruido: en {m[1]} trozos apenas ha bajado (menos de {_coma(m[2])} dB); escúchalos si "
               "molesta"),
]
AVISOS_CLAROS = [(re.compile(r.replace("{T}", _T)), f) for r, f in AVISOS_CLAROS]
# Los minutos de un aviso que van en tiempo del doblaje (los demás ya son del resultado). Los usan la lista «Avisos:»
# (aviso_claro) y la lista para VLC (puntos_a_revisar), para que las dos lleven cada minuto al mismo sitio. (1.4.35: el
# resumen de muchos cortes sin silencio da los de sus cortes, del doblaje, y se tomaba por del resultado)
DEL_DOBLAJE = [re.compile(r) for r in (rf"{_T}-{_T} del doblaje", rf"del doblaje \({_T}-{_T}\)",
                                       rf"entre {_T} y {_T} del doblaje", rf"{_T} hasta el final del doblaje",
                                       rf"^corte {_T}", rf"cortes sin silencio claro \(de {_T} a {_T}")]


def aviso_claro(aviso, mapa=None, escala=1.0):
    """Un aviso (de los de siempre) en palabras sencillas y con los minutos del vídeo final: los «del doblaje» y los de
    los cortes se llevan a él con mapa (mapear); los demás ya son del resultado. escala (escala_final): con la referencia
    fija y otra velocidad, del resultado al vídeo final. Uno que no se reconoce queda igual, con los minutos así."""
    # (aquí, al resultado del montaje; al vídeo final, con escala, en la pasada de abajo, que los vuelve a leer todos)
    fin = ((lambda x, arriba=False: minuto(mapear(_s(x), mapa), arriba)) if mapa else
           (lambda x, arriba=False: minuto(_s(x), arriba)))
    # (los de DEL_DOBLAJE, en su orden)
    a = re.sub(DEL_DOBLAJE[0], lambda m: f"{fin(m[1])}-{fin(m[2], True)}", aviso)
    a = re.sub(DEL_DOBLAJE[1], lambda m: f"del doblaje ({fin(m[1])}-{fin(m[2], True)})", a)
    a = re.sub(DEL_DOBLAJE[2], lambda m: f"entre {fin(m[1])} y {fin(m[2], True)}", a)
    a = re.sub(DEL_DOBLAJE[3], lambda m: f"{fin(m[1])} hasta el final", a)
    a = re.sub(DEL_DOBLAJE[4], lambda m: f"corte {fin(m[1])}", a)
    a = re.sub(DEL_DOBLAJE[5], lambda m: f"cortes sin silencio claro (de {fin(m[1])} a {fin(m[2], True)}", a)
    # (todos, ya del resultado: al vídeo final con escala y sin centésimas, los trozos hacia fuera; en una sola pasada,
    # que con escala leer dos veces el mismo minuto lo llevaba dos veces)
    a = re.sub(rf"{_T}-{_T}|(?<![\d:.]){_T}(?!\d)",
               lambda m: (f"{minuto(_s(m[1]) * escala)}-{minuto(_s(m[2]) * escala, True)}" if m[1] is not None
                          else minuto(_s(m[3]) * escala)), a)
    for patron, claro in AVISOS_CLAROS:
        m = patron.search(a)
        if m:
            return claro(m)
    return a


def duracion(s):
    """«12 min 5 s» (o «40 s»)."""
    s = int(round(s))
    return f"{s // 60} min {s % 60} s" if s >= 60 else f"{s} s"


# Cuánto tarda cada parte del análisis (pedido del usuario: para ver dónde se va el tiempo, también si falla; «Voy a
# brillar» tardó 26 min y falló sin decir en qué): «audio» lo apunta sincronizar al acabar con el audio, «imagen» lo
# suma cortes_de_ambos cada vez que lee los cambios de plano
CRONO = {}


def texto_tiempo(total):
    """«14 min 5 s (leer y medir el audio: 2 min 10 s; leer los cambios de plano: 10 min 2 s; el resto: 1 min 53 s)»."""
    partes = [(nombre, CRONO[clave]) for clave, nombre in (("audio", "leer y medir el audio"),
                                                          ("imagen", "leer los cambios de plano"),
                                                          ("contraste", "contrastar el doblaje con el original"))
              if CRONO.get(clave)]
    resto = total - sum(t for _, t in partes)
    if not partes:
        return duracion(total)
    return (f"{duracion(total)} (" + "; ".join(f"{n}: {duracion(t)}" for n, t in partes)
            + (f"; el resto: {duracion(resto)}" if resto >= 1 else "") + ")")


def cortes_de_ambos(es_path, en_path, st_es, st_en, deco="cpu", p=print, miniaturas=(None, None), lectura=None,
                    trozos=None):
    """cortes_video() del doblaje y del original, los dos a la vez (dos ffmpeg en paralelo). miniaturas: dónde
    guardar las de cada uno (cortes_video), o None. Dice cuánto ha tardado: con un original 1080p es lo más lento.
    Si ya se están leyendo en segundo plano (LecturaPrevia, mientras se mide el audio), recoge esa lectura.
    lectura: la LecturaPrevia que llama aquí para leerlos ella, o None.
    trozos: (los del doblaje, los del original), en s de su pista de audio: solo esos (--imagen-parcial), o None."""
    previa = _LECTURA_PREVIA[0]
    if trozos is None and lectura is None and previa is not None and \
            previa.clave == clave_lectura(es_path, en_path, st_es, st_en, deco):
        return previa.recoger(miniaturas, p)
    t0 = time.time()
    r = en_paralelo(lambda x: cortes_video(x[0], pista_video(x[0]), float(x[1].get("start_time") or 0), deco, p,
                                           miniaturas=x[2], lectura=lectura, trozos=x[3]),
                    [(es_path, st_es, miniaturas[0], trozos[0] if trozos else None),
                     (en_path, st_en, miniaturas[1], trozos[1] if trozos else None)])
    if lectura is None:
        CRONO["imagen"] = CRONO.get("imagen", 0.0) + time.time() - t0
        p(f"Cambios de plano leídos en {duracion(time.time() - t0)}")
    return r


# Leer los cambios de plano mientras se mide el audio (pedido del usuario, 27-11-2026: en el servidor, sin AVX2, el
# Hulk 1x02 tardaba 5 min 25 s en el audio y después 17 min 37 s en los cambios de plano, uno detrás de otro, con el
# audio en casi un solo núcleo). La lectura no depende del audio: en cuanto se sabe qué pista es el castellano, empieza
# en segundo plano, con ffmpeg en prioridad baja (solo usa lo que el audio deja libre: no lo frena), y lo que la pide
# después (cortes_de_ambos) la recoge. Los mismos ffmpeg con las mismas opciones: sale idéntico. Si al final la imagen
# no hace falta (con una guía que encaja en todo el episodio: GUIA_SIN_IMAGEN), se para ahí mismo
PRIORIDAD_BAJA = 0x00004000             # BELOW_NORMAL_PRIORITY_CLASS (Windows); en los demás, nice 10
_LECTURA_PREVIA = [None]                # la LecturaPrevia en marcha (una por ejecución de sincronizar)


class LecturaCancelada(Exception):
    """La lectura en segundo plano se ha parado porque ya no hace falta."""


def clave_lectura(es_path, en_path, st_es, st_en, deco):
    return (os.path.abspath(es_path), os.path.abspath(en_path), st_es.get("index"), st_en.get("index"),
            float(st_es.get("start_time") or 0), float(st_en.get("start_time") or 0), deco)


# Un ffmpeg que decodifica con la GPU puede quedarse colgado al arrancar: El increíble Hulk 2x14 (1.4.38), «-hwaccel
# auto» con una RAW HEVC de 10 bits que la gráfica no descodifica, 67 min sin gastar CPU ni sacar nada y el programa
# esperándolo sin fin (el usuario tuvo que pararlo). Si en GPU_SIN_AVANCE s no saca nada, se cierra y se sigue con la
# CPU, como cuando la GPU falla
GPU_SIN_AVANCE = 120.0       # s


class VigiaGPU:
    """Cierra proc si pasan GPU_SIN_AVANCE s sin latido() (sin que saque nada); colgado dice si lo ha cerrado."""

    def __init__(self, proc, limite=None):
        self.proc, self.limite = proc, GPU_SIN_AVANCE if limite is None else limite
        self.ultimo, self.colgado = time.time(), False
        self._fin = threading.Event()
        threading.Thread(target=self._vigilar, daemon=True).start()

    def latido(self):
        self.ultimo = time.time()

    def _vigilar(self):
        while not self._fin.wait(0.5):
            if self.proc.poll() is not None:
                return
            if time.time() - self.ultimo > self.limite:
                self.colgado = True
                try:
                    self.proc.kill()
                except OSError:
                    pass
                return

    def parar(self):
        self._fin.set()


def _comunicar(proc, gpu):
    """proc.communicate(); con gpu, vigilado (VigiaGPU): (salida, errores) en texto."""
    if not gpu:
        return proc.communicate()
    vigia, partes = VigiaGPU(proc), {"out": [], "err": []}

    def leer(flujo, clave):
        for trozo in iter(lambda: flujo.read(4096), ""):
            partes[clave].append(trozo)
            vigia.latido()
    hilos = [threading.Thread(target=leer, args=(proc.stdout, "out"), daemon=True),
             threading.Thread(target=leer, args=(proc.stderr, "err"), daemon=True)]
    for h in hilos:
        h.start()
    proc.wait()
    for h in hilos:
        h.join(10)
    vigia.parar()
    err = "".join(partes["err"])
    if vigia.colgado:
        err += f"\nse ha quedado {vigia.limite:.0f} s sin avanzar con la GPU; se cierra"
    return "".join(partes["out"]), err


def ffmpeg_de_lectura(cmd, lectura=None):
    """subprocess.run(cmd) con la salida en texto; con lectura (LecturaPrevia), con prioridad baja y cancelable. Si
    decodifica con la GPU (-hwaccel), vigilado: colgado, se cierra (VigiaGPU) y el código de salida no es 0."""
    gpu = "-hwaccel" in cmd
    if lectura is not None and lectura.cancelada.is_set():
        raise LecturaCancelada()
    extra = dict(SIN_VENTANA)
    if lectura is not None:
        if os.name == "nt":
            extra["creationflags"] = extra.get("creationflags", 0) | PRIORIDAD_BAJA
        else:
            extra["preexec_fn"] = lambda: os.nice(10)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace", **extra)
    if lectura is None:
        out, err = _comunicar(proc, gpu)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)
    lectura.procesos.add(proc)
    try:
        if lectura.cancelada.is_set():          # (si se ha parado justo mientras arrancaba)
            proc.kill()
        out, err = _comunicar(proc, gpu)
    finally:
        lectura.procesos.discard(proc)
    if lectura.cancelada.is_set():
        raise LecturaCancelada()
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


class LecturaPrevia:
    """Los cambios de plano y las miniaturas de los dos vídeos (cortes_de_ambos), leídos en segundo plano mientras se
    mide el audio. recoger() espera a que acaben y los da como cortes_de_ambos; cancelar() la para y lo borra."""

    def __init__(self, es_path, en_path, st_es, st_en, deco):
        self.clave = clave_lectura(es_path, en_path, st_es, st_en, deco)
        self.tmp = tempfile.mkdtemp(prefix="miniaturas_previa_")
        self.mini = (os.path.join(self.tmp, "doblaje.gris"), os.path.join(self.tmp, "original.gris"))
        self.mensajes, self.procesos, self.cancelada = [], set(), threading.Event()
        self.r = self.error = None
        self.duracion = 0.0

        def leer():
            t = time.time()
            try:
                self.r = cortes_de_ambos(es_path, en_path, st_es, st_en, deco, self.mensajes.append, self.mini, self)
            except BaseException as e:      # (se dice al recogerla, como si se hubiera leído entonces)
                self.error = e
            self.duracion = time.time() - t
        self.hilo = threading.Thread(target=leer, daemon=True)
        self.hilo.start()

    def recoger(self, miniaturas, p):
        t = time.time()
        self.hilo.join()
        espera = time.time() - t
        _LECTURA_PREVIA[0] = None
        try:
            for m in self.mensajes:
                p(m)
            if self.error is not None:
                raise self.error
            for de, a in zip(self.mini, miniaturas):
                if a:
                    shutil.move(de, a)
                    shutil.move(de + ".t.npy", a + ".t.npy")
            CRONO["imagen"] = CRONO.get("imagen", 0.0) + espera
            p(f"Cambios de plano leídos en {duracion(self.duracion)}, mientras se medía el audio (ha hecho falta esperar "
              f"{duracion(espera)})")
            return self.r
        finally:
            borrar_temporal(self.tmp)

    def cancelar(self):
        self.cancelada.set()
        for proc in list(self.procesos):
            try:
                proc.kill()
            except OSError:
                pass
        self.hilo.join(60)
        borrar_temporal(self.tmp)


def empezar_lectura_previa(es_path, en_path, st_es, st_en, deco, p=print):
    """Empieza a leer en segundo plano los cambios de plano de los dos vídeos (LecturaPrevia)."""
    terminar_lectura_previa()
    _LECTURA_PREVIA[0] = LecturaPrevia(es_path, en_path, st_es, st_en, deco)
    p("Leyendo los cambios de plano de los dos vídeos en segundo plano, mientras se mide el audio...")


def terminar_lectura_previa(p=None):
    """Para la lectura en segundo plano si nadie la ha recogido (la imagen no hacía falta, o algo ha fallado)."""
    previa, _LECTURA_PREVIA[0] = _LECTURA_PREVIA[0], None
    if previa is not None:
        previa.cancelar()
        if p:
            p("  (la lectura de los cambios de plano en segundo plano se para: la imagen no hace falta)")


# Doblajes de VHS o de emisiones comprimidas en tiempo: la velocidad no es fija (Ninja Sasuke 2, frente a la versión
# árabe: de media un 0,92 % más rápido, a ratos igual que el original y a ratos un 1,4 % más; 11 s al final). Dentro de
# una ventana de 20 s esa deriva descoloca ±100 ms los cambios de plano de sus extremos, nada encaja de sobra y salía
# «los vídeos tampoco coinciden». Se sigue cambio de plano a cambio de plano: el original se adapta a la velocidad
# media y lo que varía se reparte en tramos (cortes pequeños en el castellano, que no se estira: decisión del usuario).
DERIVA_MAX = 0.03          # lo que puede ir el doblaje más rápido o más lento que su media, a ratos
TOL_DERIVA = 0.05          # ± s que puede desviarse un tramo antes de cortar (como MIN_SALTO_VIDEO: < 0,1 s no se toca)
SUAVIZADO_DERIVA = 3.0     # ± s de la mediana de desfases antes de trocear (los cortes van en fotogramas de 33-42 ms)


# Destellos: en un trozo con cambios de plano cada pocos fotogramas cualquier desfase encuentra uno cerca por
# casualidad, y el seguimiento sacaba desfases inventados (Becker 1x02: la cabecera, unos 6 por segundo durante 17 s,
# dio -2,54, -0,08, -1,37 y -0,09 s, con 5 s de inglés metidos, cuando la imagen va a +1,48 s todo el rato; Kojak 2x24).
# Sus cambios de plano no cuentan para medir: el trozo va con el desfase de al lado (y la imagen lo comprueba)
DENSO_CORTES = 6        # cambios de plano distintos en 2 s (±1 s alrededor de cada uno) para que sea un destello


def sin_destellos(ev):
    """Los cambios de plano ev sin los de los destellos (al menos 1 s seguido con DENSO_CORTES en cada 2 s). Si los
    destellos ocupan más de la mitad del tiempo (un vídeo así entero), todos: no habría con qué medir. (Por tiempo, no
    por cortes: un destello acumula casi todos; en una copia de 2,5 min de Becker eran 115 de 149 en 17 s.)
    Devuelve (cambios de plano, [(desde, hasta)] de los destellos)."""
    if len(ev) < 10:
        return ev, []
    u = ev[np.concatenate([[True], np.diff(ev) > 0.06])]        # (sin los dobles de un fundido)
    denso = (np.searchsorted(u, u + 1.0, side="right") - np.searchsorted(u, u - 1.0)) >= DENSO_CORTES
    zonas = []
    for t, d in zip(u, denso):
        if d:
            if zonas and t - zonas[-1][1] <= 1.0:
                zonas[-1][1] = t
            else:
                zonas.append([t, t])
    zonas = [(max(0.0, a - 0.5), b + 0.5) for a, b in zonas if b - a >= 1.0]
    if sum(b - a for a, b in zonas) > 0.5 * max(ev[-1] - ev[0], 1.0):
        return ev, []
    fuera = np.ones(len(ev), bool)
    for a, b in zonas:
        fuera &= (ev < a) | (ev > b)
    return ev[fuera], zonas


def cortes_unicos(t, s, umbral=0.3):
    """Tiempos de los cambios de plano (intensidad > umbral) sin los dobles: un telecine con campos mezclados da el
    corte en dos fotogramas seguidos (428 de los 1252 del doblaje de Ninja Sasuke 2); se queda el más fuerte."""
    out = []
    for ti, si in zip(t[s > umbral], s[s > umbral]):
        if out and ti - out[-1][0] < 0.05:
            if si > out[-1][1]:
                out[-1] = (ti, si)
        else:
            out.append((ti, si))
    return np.array([x[0] for x in out])


def cadena_deriva(gm, ge, salto=2.0):
    """Curva gruesa del desfase: ventanas de 20 s cada 5 s buscadas en todo el original, y de sus mejores encajes la
    cadena de más parecido en la que el desfase cambia como mucho DERIVA_MAX (+0,3 s) de una a otra; saltarse esa
    condición (falta o sobra un trozo) cuesta `salto`. Un encaje casual queda suelto, lejos de los de al lado.
    Devuelve (ventanas medidas, cadena [(t, desfase, parecido)])."""
    W, H = 20 * VR, 5 * VR
    pts = []
    for t0 in range(0, len(gm) - W, H):
        if n_cortes(gm[t0:t0 + W]) < MIN_CORTES_BUSQUEDA:
            continue
        c = ncc_curve(gm[t0:t0 + W], ge)
        if c is not None and len(c):
            i = int(np.argmax(c))
            pts.append(((t0 + W / 2) / VR, (i - t0) / VR, float(c[i])))
    if len(pts) < 3:
        return len(pts), np.zeros((0, 3))
    pts = np.array(pts)
    best, prev = pts[:, 2].copy(), np.full(len(pts), -1)
    for j in range(len(pts)):
        for i in range(j):
            suave = abs(pts[j, 1] - pts[i, 1]) <= 0.3 + DERIVA_MAX * (pts[j, 0] - pts[i, 0])
            v = best[i] + pts[j, 2] - (0.0 if suave else salto)
            if v > best[j]:
                best[j], prev[j] = v, i
    j, cadena = int(np.argmax(best)), []
    while j >= 0:
        cadena.append(j)
        j = prev[j]
    return len(pts), pts[cadena[::-1]]


def seguir_cortes(e, ref, cadena, banda=1.0, paso=0.005, coste=0.08):
    """Viterbi sobre los cambios de plano del doblaje (e) con desfases en ±banda s de la curva gruesa, cada `paso` s:
    cada corte vota como en votos() y mover el desfase cuesta `coste` por paso (seguir una deriva del 1,4 % cuesta
    poco; saltar a por un corte casual 0,1 s más allá, ida y vuelta, más de lo que gana). Devuelve (desfase de cada
    corte, si encaja con un corte del original, ese corte del original)."""
    C = np.interp(e, cadena[:, 0], cadena[:, 1])
    d = np.arange(-banda, banda + paso / 2, paso)
    S, idx = len(d), np.arange(len(d))

    def emision(j):
        x = e[j] + C[j] + d
        i = np.clip(np.searchsorted(ref, x), 1, len(ref) - 1)
        dd = np.minimum(np.abs(ref[i] - x), np.abs(ref[i - 1] - x))
        return 2 * np.exp(-0.5 * (dd / SIGMA) ** 2) - 1

    dp, bp = emision(0), np.zeros((len(e), S), np.int32)
    for j in range(1, len(e)):
        # el mismo desfase de verdad cae en otro estado si la curva gruesa ha cambiado
        src = idx + int(round((C[j] - C[j - 1]) / paso))
        ok = (src >= 0) & (src < S)
        a = np.full(S, -1e9)
        a[ok] = dp[src[ok]]
        # máximo de a[s'] - coste·|s - s'| para cada s, con sus orígenes (transformada de distancia L1)
        up, down = a + coste * idx, a - coste * idx
        f = np.maximum.accumulate(up)
        fi = np.maximum.accumulate(np.where(up == f, idx, 0))
        g = np.maximum.accumulate(down[::-1])[::-1]
        gi = np.minimum.accumulate(np.where(down == g, idx, S - 1)[::-1])[::-1]
        fv, gv = f - coste * idx, g + coste * idx
        de_f = fv >= gv
        dp = np.where(de_f, fv, gv) + emision(j)
        bp[j] = np.where(ok, src, 0)[np.where(de_f, fi, gi)]
    camino = np.zeros(len(e), int)
    camino[-1] = int(np.argmax(dp))
    for j in range(len(e) - 1, 0, -1):
        camino[j - 1] = bp[j, camino[j]]
    Lc = C + d[camino]
    x = e + Lc
    i = np.clip(np.searchsorted(ref, x), 1, len(ref) - 1)
    r = np.where(np.abs(ref[i] - x) < np.abs(ref[i - 1] - x), ref[i], ref[i - 1])
    return Lc, np.abs(r - x) < 2.5 * SIGMA, r


def tramos_deriva(t, o, min_s=2.0, min_n=3):
    """Tramos de desfase constante que siguen una deriva: desfases suavizados (mediana de ±SUAVIZADO_DERIVA s) y un
    tramo nuevo cada vez que se salen de ±TOL_DERIVA; los de menos de min_s s o min_n cortes, con el vecino de nivel
    más parecido. Devuelve los tramos como [primer, último] índice de t."""
    s = np.array([np.median(o[np.abs(t - x) <= SUAVIZADO_DERIVA]) for x in t])
    idx, a, lo, hi = [], 0, s[0], s[0]
    for j in range(1, len(t)):
        if max(hi, s[j]) - min(lo, s[j]) > 2 * TOL_DERIVA:
            idx.append([a, j - 1])
            a, lo, hi = j, s[j], s[j]
        else:
            lo, hi = min(lo, s[j]), max(hi, s[j])
    idx.append([a, len(t) - 1])
    nivel = lambda r: np.median(s[r[0]:r[1] + 1])
    while len(idx) > 1:
        i = next((i for i, (a_, b_) in enumerate(idx) if t[b_] - t[a_] < min_s or b_ - a_ + 1 < min_n), None)
        if i is None:
            break
        j = min((x for x in (i - 1, i + 1) if 0 <= x < len(idx)), key=lambda x: abs(nivel(idx[x]) - nivel(idx[i])))
        idx[min(i, j)] = [min(idx[i][0], idx[j][0]), max(idx[i][1], idx[j][1])]
        del idx[max(i, j)]
    return idx


# Opción del usuario para la velocidad variable: estirar el castellano en vez de cortarlo. Lo que se estira es la deriva
# continua; los saltos de verdad (fotogramas que faltan o sobran en el VHS: en Ninja Sasuke 2, 0,25 s de golpe a los
# 3:23) obligarían a acelerones de casi un 5 % (un «guau» en el tono), y esos se cortan como en la opción de cortes
MARGEN_ESTIRAR = 0.02      # lo que puede variar la velocidad del castellano estirado alrededor de su media
SALTO_ESTIRAR = 0.10       # s de desfase que no caben en ese margen: a partir de aquí, un corte en vez de estirar


def estirado_deriva(t, o, dur):
    """Curva continua para estirar el castellano y los saltos que se cortan. De los desfases de los cambios de plano
    que encajan (t, o), sin los sueltos (a más de 60 ms de la mediana de ±SUAVIZADO_DERIVA s), su mediana de
    ±SUAVIZADO_DERIVA s (que deja los saltos de golpe) en nudos cada segundo: la curva la sigue con la velocidad dentro de
    la media ±MARGEN_ESTIRAR; lo que no cabe se recupera en los nudos siguientes o, si son SALTO_ESTIRAR s o más, es un
    salto y abre un tramo nuevo. Luego se suaviza (media de ±5 s: el desfase se mueve a saltitos de fotograma, y cada
    uno cambiaría el tono un instante) y el nivel de cada tramo es la mediana de lo que le falta a la curva.
    Devuelve (curva [(t del doblaje, desfase continuo)], tramos [[inicio, fin, nivel]], t y o sin los sueltos)."""
    med = lambda tt, oo, x: np.median(oo[np.abs(tt - x) <= SUAVIZADO_DERIVA])
    bien = np.abs(o - np.array([med(t, o, x) for x in t])) <= 0.06
    t, o = t[bien], o[bien]
    s = np.array([med(t, o, x) for x in t])
    k = float(np.polyfit(t, s, 1)[0])
    nudos = np.arange(0.0, dur, 1.0)
    if dur - nudos[-1] < 0.5:       # sin un último tramo de milésimas: su pendiente se dispararía
        nudos[-1] = dur
    else:
        nudos = np.append(nudos, dur)
    y = np.interp(nudos, t, s)
    c, nivel, saltos = np.empty(len(nudos)), 0.0, []
    c[0] = y[0]
    for j in range(1, len(nudos)):
        h = nudos[j] - nudos[j - 1]
        quiere = y[j] - c[j - 1] - nivel
        paso = min(max(quiere, (k - MARGEN_ESTIRAR) * h), (k + MARGEN_ESTIRAR) * h)
        if abs(quiere - paso) >= SALTO_ESTIRAR:
            nivel += quiere - paso
            saltos.append((nudos[j - 1] + nudos[j]) / 2)
        c[j] = c[j - 1] + paso
    c = np.convolve(np.pad(c, 5, mode="edge"), np.ones(11) / 11, mode="valid")
    tramo = np.searchsorted(saltos, t)
    tramos = []
    for i in range(len(saltos) + 1):
        m = tramo == i
        if m.any():
            tramos.append([float(t[m][0]), float(t[m][-1]),
                           float(np.median(o[m] - np.interp(t[m], nudos, c)))])
    return np.column_stack([nudos, c]), tramos, t, o


def deriva_en(t, curva):
    """El desfase continuo de la curva [(t del doblaje, desfase)] en t (fuera de ella, el de su extremo)."""
    c = np.asarray(curva, float)
    return np.interp(t, c[:, 0], c[:, 1])


# remuestreo con la velocidad variable: sinc con ventana de Kaiser, 16 coeficientes y 512 fases (la del cambio de
# velocidad, de hasta un 3 %, cabe de sobra en el corte al 92 %)
TAPS_ESTIRAR, FASES_ESTIRAR = 16, 512


def tabla_estirar():
    k = np.arange(1 - TAPS_ESTIRAR // 2, TAPS_ESTIRAR // 2 + 1)
    x = k[None, :] - (np.arange(FASES_ESTIRAR + 1) / FASES_ESTIRAR)[:, None]
    R = TAPS_ESTIRAR / 2
    h = 0.92 * np.sinc(0.92 * x) * np.i0(8.0 * np.sqrt(np.clip(1 - (x / R) ** 2, 0, None))) / np.i0(8.0)
    return (h / h.sum(1, keepdims=True)).astype(np.float32), k


def estirar_bloques(es, fs, curva, nivel, a, b, pre, bloque=1 << 17):
    """El doblaje estirado siguiendo la curva [(t del doblaje, desfase continuo)] con el nivel de su tramo (en el
    resultado, sin pre: t + desfase + nivel), para las muestras a..b del resultado (contando pre), por bloques: (primera
    muestra, audio). Cada muestra del resultado se busca en el doblaje con la curva al revés y se interpola; fuera de la
    curva, a la velocidad del original; lo que caiga fuera del doblaje, silencio."""
    h, k = tabla_estirar()
    tau, d = np.asarray(curva, float).T
    T = tau + d + nivel
    a_doblaje = lambda x: np.where(x < T[0], x - d[0] - nivel, np.where(x > T[-1], x - d[-1] - nivel,
                                                                        np.interp(x, T, tau)))
    for o in range(a, b, bloque):
        pos = np.clip(a_doblaje((np.arange(o, min(o + bloque, b)) - pre) / fs) * fs,
                      -TAPS_ESTIRAR, len(es) + TAPS_ESTIRAR)
        i0 = np.floor(pos).astype(np.int64)
        fase = np.rint((pos - i0) * FASES_ESTIRAR).astype(np.int64)
        lo, hi = max(int(i0.min()) + k[0], 0), min(int(i0.max()) + k[-1] + 1, len(es))
        # con ceros a los lados (fuera del doblaje, silencio), ningún coeficiente se sale
        ceros = np.zeros((2 * TAPS_ESTIRAR, es.shape[1]), np.float32)
        x = np.concatenate([ceros, np.asarray(es[lo:max(hi, lo)], np.float32), ceros])
        base = i0 - lo + 2 * TAPS_ESTIRAR
        y = np.zeros((len(pos), es.shape[1]), np.float32)
        for j, kk in enumerate(k):
            y += x[base + kk] * h[fase, j][:, None]
        yield o, y


# Con la velocidad variable los cambios de plano no lo ven todo: en un destello (cortes cada 0,125 s) cualquier desfase
# encaja, y con pocos cortes el seguimiento sigue con lo de antes aunque el doblaje cambie (Ninja Sasuke 2, 15:44: se le
# acumulaba +0,7 s en 23 s y luego volvía de golpe; el compañero del usuario lo oyó, y los cortes que solo tienen uno
# del original cerca le daban la razón, 4 a 0). El contenido de la imagen sí lo ve: secuencias de VENTANA_IMAGEN s de
# miniaturas (la imagen y su movimiento) comparadas con el original. Donde lo contradice claramente, manda la imagen
VENTANA_IMAGEN = 3.0       # s de cada secuencia que se compara (una cada segundo)
MARGEN_IMAGEN = 0.05       # parecido del mejor desfase sobre el del mejor a más de 0,25 s: por debajo, no se fía
DESVIO_IMAGEN = 0.15       # s de diferencia con lo de los cambios de plano para corregir...
MIN_VENTANAS_IMAGEN = 5    # ...en al menos tantas ventanas fiables (casi) seguidas


def leer_miniaturas(ruta):
    """(tiempos, fotogramas n x 48 x 64 en gris) que guardó cortes_video (en disco, sin cargarlos), o None."""
    try:
        t = np.load(ruta + ".t.npy")
        x = np.memmap(ruta, np.uint8, "r")
    except (OSError, ValueError):
        return None
    n = min(len(t), len(x) // (48 * 64))
    if n < 100:
        return None
    t, x = t[:n], x[:n * 48 * 64].reshape(n, 48, 64)
    if (np.diff(t) < 0).any():          # (en el orden en que salen; casi siempre ya es el de los tiempos)
        orden = np.argsort(t, kind="stable")
        t, x = t[orden], np.asarray(x)[orden]
    return t, x


def zona_imagen(x):
    """(filas, columnas) de la zona con imagen de las miniaturas x: los píxeles que cambian a lo largo del vídeo (fuera
    los bordes fijos, como los decorados a los lados del doblaje de Ninja Sasuke, o negros)."""
    s = np.asarray(x[::10], np.float32).std(0)
    mk = s > 0.25 * np.percentile(s, 95)
    f, c = np.where(mk.mean(1) > 0.3)[0], np.where(mk.mean(0) > 0.3)[0]
    return (f, c) if len(f) >= 8 and len(c) >= 8 else (np.arange(48), np.arange(64))


# El doblaje puede ser un recorte del original, más allá de las bandas negras que ya quita zona_imagen: una emisión de TV
# que corta arriba y abajo (El último superviviente 1x01: el original, 4:3 dentro de un 1080p con bandas a los lados; el
# doblaje, el 86 % de su alto). Dentro de la zona con imagen, la misma escena se parecía 0,83 y, recortado el original
# igual, 0,91. Se prueba con fotogramas de tramos ya medidos (recorte_original) y, si un recorte del centro se parece
# claramente más, todo lo que compara contenidos lo usa (rasgos_de: la zona con imagen del original es ese recorte). Por
# episodio: lo pone y lo quita sincronizar
RECORTES = [(w, h) for w in (1.0, 0.9, 0.8, 0.75, 0.7) for h in (1.0, 0.93, 0.86, 0.8)]
RECORTE_MEJORA = 0.02        # de parecido medio sobre la imagen entera para usar un recorte (allí, dentro de la zona con
                             # imagen, sin las bandas del original 4:3 en 16:9: 0,85 entera y 0,89 recortada de alto)...
RECORTE_GANA = 0.02          # ...que gane por esto en muchas más muestras de las que pierde
RECORTE_BUSCA = 5            # ...con el mejor fotograma del original a ±esto (la imagen puede ir 0,1-0,2 s de su sonido)
RECORTE_ENCAJA = 0.6         # parecido con el mejor recorte para que una muestra cuente
RECORTE_MIN = 0.5            # ...que se parezca al menos esto
RECORTE_ORIGINAL = None      # (filas, columnas) de las miniaturas del original que se comparan; None: su zona con imagen


def recorte_original(imagen, pares):
    """La zona de las miniaturas del original que se ve en el doblaje, si es un recorte de su centro (RECORTES): la que
    hace que los fotogramas de pares [(t del doblaje, t del original)] se parezcan más, si mejora RECORTE_MEJORA a la
    imagen entera; si no, None. Devuelve (zona o None, (ancho, alto), parecido con ella, parecido con la imagen entera)."""
    (td, xd), (to, xo) = imagen
    zd, zo = zona_imagen(xd[::2]), zona_imagen(xo[::2])
    f32 = lambda a: np.asarray(a, np.float32)

    def norma(y):
        y = zoom(y, (24 / y.shape[0], 32 / y.shape[1]), order=1).ravel()
        y = y - y.mean()
        return y / (np.linalg.norm(y) + 1e-6)
    muestras = []
    for t_d, t_o in pares:
        i = int(np.clip(np.searchsorted(td, t_d), 0, len(td) - 1))
        j = int(np.clip(np.searchsorted(to, t_o), RECORTE_BUSCA, len(to) - RECORTE_BUSCA - 1))
        d = f32(xd[i, zd[0][0]:zd[0][-1] + 1, zd[1][0]:zd[1][-1] + 1])
        if d.std() < PIEZA_CONTRASTE:
            continue                    # (negros y fundidos se parecen a todo)
        muestras.append((norma(d), [f32(xo[j + dj, zo[0][0]:zo[0][-1] + 1, zo[1][0]:zo[1][-1] + 1])
                                    for dj in range(-RECORTE_BUSCA, RECORTE_BUSCA + 1)]))
    if len(muestras) < 8:
        return None, (1.0, 1.0), float("nan"), float("nan")
    S = np.zeros((len(muestras), len(RECORTES)))
    for c, (w, h) in enumerate(RECORTES):
        for i, (d, cand) in enumerate(muestras):
            H_, W_ = cand[0].shape
            r0, c0 = int(round(H_ * (1 - h) / 2)), int(round(W_ * (1 - w) / 2))
            S[i, c] = max(float(d @ norma(o[r0:H_ - r0 or H_, c0:W_ - c0 or W_])) for o in cand)
    # (solo las muestras que encajan con algún recorte: en un montaje distinto, las de un tramo mal medido o un plano que
    # no es se parecen poco con todos y diluían la diferencia: allí, 0,07 en un tramo bueno y menos de 0,05 con todas)
    buenas = S.max(1) >= RECORTE_ENCAJA
    if buenas.sum() < 8:
        return None, (1.0, 1.0), float("nan"), float("nan")
    # el recorte que gana claramente (RECORTE_GANA) en más muestras a la imagen entera, si gana en al menos el doble de
    # las que pierde y su media mejora: por la media sola, unas pocas muestras de planos mal alineados (que pierden
    # mucho) tapaban un recorte que ganaba en 35 de 60 (allí, 9 en contra; de media, solo +0,04)
    Sb, c_entera = S[buenas], RECORTES.index((1.0, 1.0))
    res = {wh: float(Sb[:, c].mean()) for c, wh in enumerate(RECORTES)}
    entera = res[(1.0, 1.0)]
    cuenta = {wh: (int((Sb[:, c] - Sb[:, c_entera] > RECORTE_GANA).sum()), int((Sb[:, c_entera] - Sb[:, c] > RECORTE_GANA).sum()))
              for c, wh in enumerate(RECORTES) if wh != (1.0, 1.0)}
    (w, h), (gana, pierde) = max(cuenta.items(), key=lambda x: (x[1][0] - x[1][1], res[x[0]]))
    mejor = res[(w, h)]
    if gana < 8 or gana < 2 * pierde or mejor < RECORTE_MIN or mejor < entera + RECORTE_MEJORA:
        return None, (1.0, 1.0), entera, entera
    filas, cols = zo
    nf, nc = len(filas), len(cols)
    r0, c0 = int(round(nf * (1 - h) / 2)), int(round(nc * (1 - w) / 2))
    return (filas[r0:nf - r0 or nf], cols[c0:nc - c0 or nc]), (w, h), mejor, entera


def poner_recorte(imagen, tramos, k, p):
    """Decide si el doblaje es un recorte del original (recorte_original) con fotogramas de los tramos [(desde, hasta,
    desfase de la imagen)] ya medidos (uno cada 15 s, sin el primer y el último segundo de cada uno, hasta 60), y deja
    RECORTE_ORIGINAL puesto para todo lo que compara contenidos."""
    global RECORTE_ORIGINAL
    RECORTE_ORIGINAL = None
    # (cada 15 s; en un vídeo corto, más seguido, para tener unas 40: con 3,7 min salían 14 y no llegaban a decidir)
    paso = float(np.clip(sum(b - a for a, b, _ in tramos) / 40, 3.0, 15.0))
    pares = [(t, t * (1 + k) + Lg) for a, b, Lg in tramos for t in np.arange(a + 1.0, b - 1.0, paso)]
    if len(pares) > 60:
        pares = [pares[i] for i in np.linspace(0, len(pares) - 1, 60).astype(int)]
    zona, (w, h), con, sin = recorte_original(imagen, pares)
    if zona is not None:
        RECORTE_ORIGINAL = zona
        p(f"Imagen: el doblaje es un recorte del centro del original ({w * 100:.0f} % del ancho y {h * 100:.0f} % del alto: "
          f"una emisión en 4:3, por ejemplo); se compara así (la misma imagen se parece {con:.2f}, y entera {sin:.2f})")


# Una imagen quieta (un cartel, un fotograma congelado) no tiene movimiento que comparar: su «movimiento» es el ruido de
# la compresión, y con la media de imagen y movimiento se quedaba en la mitad de lo que se parece la imagen. El aviso
# del principio de Celebrity Deathmatch (el mismo cartel en los dos, con la marca de cada cadena: imagen 0,40-0,49) daba
# 0,25 y salía como «no se parece a nada»: 7 s de castellano leído en voz alta, cambiados por el audio original. Entre
# dos fotogramas quietos cuenta la imagen sola (rasgos_imagen deja su movimiento a cero; parecido_par)
QUIETO_CAMBIO = 0.5          # gris (0-255, en 32x24): cambio medio con el fotograma anterior por debajo del cual no se
                             # mueve (el cartel: 0,1-0,3; planos normales de las series de prueba: mediana 2-19)...
QUIETO_S = 1.0               # s: ...en la mediana de esto alrededor (no un fotograma repetido de una animación)


def rasgos_imagen(x, zona=None, t=None):
    """Para comparar contenidos, de cada fotograma: la imagen y su cambio respecto al anterior, en 32x24 normalizados
    (media precisión: unos 200 MB por episodio), solo de la zona con imagen (zona_imagen; la de x si no se da). El
    cambio de un fotograma quieto (QUIETO_CAMBIO durante QUIETO_S, con contraste), a cero: no hay movimiento que
    comparar (parecido_par). t: los tiempos de x (para QUIETO_S; si no, 25 fotogramas por segundo)."""
    f, c = zona_imagen(x) if zona is None else zona
    img, mov = np.empty((len(x), 24 * 32), np.float16), np.empty((len(x), 24 * 32), np.float16)
    cambio, contraste = np.empty(len(x), np.float32), np.empty(len(x), np.float32)
    previo = None
    for i in range(0, len(x), 4000):
        y = np.asarray(x[i:i + 4000, f[0]:f[-1] + 1, c[0]:c[-1] + 1], np.float32)
        y = zoom(y, (1, 24 / y.shape[1], 32 / y.shape[2]), order=1).reshape(len(y), -1)
        d = np.diff(y, axis=0, prepend=y[:1] if previo is None else previo[None])
        previo = y[-1]
        for dst, v in ((img, y), (mov, d)):
            v = v - v.mean(1, keepdims=True)
            if dst is mov:
                cambio[i:i + len(v)] = np.sqrt((v * v).mean(1))
            else:
                contraste[i:i + len(v)] = np.sqrt((v * v).mean(1))
            dst[i:i + len(v)] = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)
    if len(x) >= 2:
        paso = float(np.median(np.diff(t))) if t is not None and len(t) >= 2 else 0.04
        n = max(3, int(round(QUIETO_S / max(paso, 1e-3))) | 1)
        quieto = (median_filter(cambio, n, mode="nearest") < QUIETO_CAMBIO) & (contraste >= PIEZA_CONTRASTE)
        mov[quieto] = 0
    return img, mov


def quietos(M):
    """Los fotogramas quietos de unos cambios de rasgos_imagen (los que tiene a cero)."""
    return ~np.asarray(M).any(axis=-1)


def parecido_par(img, mov, qd, qo):
    """El parecido de pares de fotogramas, de sus correlaciones de imagen y de movimiento: la media de las dos, o la
    imagen sola si los dos están quietos (qd, qo: quietos de cada lado, que se combinan como img)."""
    return np.where(qd & qo, img, (img + mov) / 2)


def contenido_deriva(td, xd, to, xo, desfase):
    """Desfase del contenido de la imagen cada segundo: cada VENTANA_IMAGEN s del doblaje (td, xd) frente al original
    (to, xo, en el tiempo con el que se mide), buscado en ±1,5 s de desfase(t) fotograma a fotograma. Parecido: la media
    de las correlaciones de imagen y de movimiento. Devuelve [(t, desfase, el de desfase(t), parecido, margen)]."""
    Id, Md = rasgos_imagen(xd, t=td)
    Io, Mo = rasgos_imagen(xo, RECORTE_ORIGINAL, t=to)
    qd_, qo_ = quietos(Md), quietos(Mo)
    paso = float(np.median(np.diff(to)))
    out = []
    for w0 in np.arange(max(td[0], 0.0), td[-1] - VENTANA_IMAGEN, 1.0):
        i0, i1 = np.searchsorted(td, [w0, w0 + VENTANA_IMAGEN])
        if i1 - i0 < 10:
            continue
        La = float(desfase(w0 + VENTANA_IMAGEN / 2))
        Ls = La + np.arange(-1.5, 1.5 + paso / 2, paso)
        j0, j1 = np.searchsorted(to, [td[i0] + Ls[0] - paso, td[i1 - 1] + Ls[-1] + paso])
        if j1 - j0 < 10:
            continue
        f32 = lambda a: np.asarray(a, np.float32)
        G = parecido_par(f32(Id[i0:i1]) @ f32(Io[j0:j1]).T, f32(Md[i0:i1]) @ f32(Mo[j0:j1]).T,
                         qd_[i0:i1, None], qo_[None, j0:j1])
        j = np.clip(np.searchsorted(to, td[i0:i1, None] + Ls[None, :]), j0 + 1, j1 - 1)
        j = np.where(np.abs(to[j - 1] - (td[i0:i1, None] + Ls)) < np.abs(to[j] - (td[i0:i1, None] + Ls)), j - 1, j)
        S = G[np.arange(i1 - i0)[:, None], j - j0].mean(0)
        b = int(np.argmax(S))
        lejos = S[np.abs(Ls - Ls[b]) > 0.25]
        out.append((w0 + VENTANA_IMAGEN / 2, Ls[b], La, S[b], S[b] - (lejos.max() if len(lejos) else 0.0)))
    return np.array(out).reshape(-1, 5)


def corregir_con_imagen(t, o, e, ref, cont):
    """Los desfases de los cambios de plano que encajan (t, o) con lo que dice la imagen (contenido_deriva, medida
    alrededor de ellos): donde discrepa más de DESVIO_IMAGEN en MIN_VENTANAS_IMAGEN ventanas fiables casi seguidas y
    los cambios de plano del doblaje que solo tienen uno del original cerca no le quitan la razón (e, ref), sus medidas
    sustituyen a las de los cortes en ese trozo. Devuelve (t, o, [(desde, hasta, desvío mínimo, máximo)])."""
    if not len(cont):
        return t, o, []
    dev = cont[:, 1] - cont[:, 2]
    mala = (cont[:, 4] >= MARGEN_IMAGEN) & (np.abs(dev) > DESVIO_IMAGEN)
    trozos, i = [], 0
    while i < len(cont):
        if not mala[i]:
            i += 1
            continue
        j = ult = i
        while j + 1 < len(cont) and mala[j + 1:j + 4].any():
            j += 1
            ult = j if mala[j] else ult
        if mala[i:ult + 1].sum() >= MIN_VENTANAS_IMAGEN:
            if trozos and cont[i, 0] - cont[trozos[-1][1], 0] < 6:      # con un hueco corto, uno solo (en el hueco
                trozos[-1] = (trozos[-1][0], ult)                         # quedaban encajes falsos de un destello)
            else:
                trozos.append((i, ult))
        i = ult + 1
    hechos = []
    for i, j in trozos:
        a, b = cont[i, 0], cont[j, 0]
        dz = np.interp(e, cont[i:j + 1, 0], dev[i:j + 1])
        a_favor = en_contra = 0
        for tc, d in zip(e[(e >= a - 1.5) & (e <= b + 1.5)], dz[(e >= a - 1.5) & (e <= b + 1.5)]):
            La = float(np.interp(tc, cont[:, 0], cont[:, 2]))
            cerca = ref[np.abs(ref - (tc + La)) < 1.2] - tc
            if not (len(cerca) == 1 or (len(cerca) == 2 and np.ptp(cerca) > 0.6)):
                continue            # más cortes del original cerca: un encaje así no dice nada
            con_cortes, con_imagen = np.abs(cerca - La).min() < 0.05, np.abs(cerca - La - d).min() < 0.05
            en_contra += con_cortes and not con_imagen
            a_favor += con_imagen and not con_cortes
        if en_contra > a_favor:
            continue
        fuera = (t < a - 1.5) | (t > b + 1.5)
        nuevos = cont[i:j + 1][cont[i:j + 1, 4] >= MARGEN_IMAGEN]
        t = np.concatenate([t[fuera], nuevos[:, 0]])
        o = np.concatenate([o[fuera], nuevos[:, 1]])
        orden = np.argsort(t, kind="stable")
        t, o = t[orden], o[orden]
        hechos.append((float(a), float(b), float(dev[i:j + 1][mala[i:j + 1]].min()),
                       float(dev[i:j + 1][mala[i:j + 1]].max())))
    return t, o, hechos


def medir_deriva(tm, sm, te, se, p, estirar=False, imagen=None):
    """Medida con los cambios de plano cuando la velocidad del doblaje varía (VHS): curva gruesa (cadena_deriva), cada
    cambio de plano (seguir_cortes), la velocidad media para el original y tramos para lo que varía (tramos_deriva).
    Solo vale si la cadena reúne al menos el 25 % de las ventanas y cubre el 70 % del doblaje y encaja la mitad de sus
    cambios de plano (Ninja Sasuke 2: 45 %, 99 % y 79 %; el mismo doblaje frente al original al revés: 5 %, 52 % y 26 %).
    estirar: en vez de tramos, una curva para estirar el castellano (curva_deriva); el original no se toca.
    imagen: ((tiempos, miniaturas) del doblaje, (tiempos, miniaturas) del original): lo de los cambios de plano se
    corrige con el contenido de la imagen donde lo contradice (corregir_con_imagen).
    Devuelve (tramos [inicio, fin, desfase], desfases, velocidad para el original, puntos, trechos del doblaje
    [(desde, hasta, desvío)]: sin poder comprobar (desvío None) o corregidos con la imagen, curva o None) o None."""
    e, ref = cortes_unicos(tm, sm), te[se > 0.15]
    if len(e) < 30 or len(ref) < 30:
        return None
    n_v, cadena = cadena_deriva(senal_cortes(tm, sm), senal_cortes(te, se))
    if len(cadena) < 3:
        return None
    cubre = (cadena[-1, 0] - cadena[0, 0]) / max(e[-1] - e[0], 1.0)
    Lc, encaja, r = seguir_cortes(e, ref, cadena)
    if len(cadena) < 0.25 * n_v or cubre < 0.7 or encaja.mean() < 0.5:
        return None
    # trechos de 10 s o más en los que casi nada encaja (de cada 10 cambios de plano, menos de 3): sus encajes casuales
    # no cuentan y siguen con el desfase de al lado. No se cambian por el audio original como hace sin_encaje: en un
    # doblaje así no se distingue otro montaje de una escena ilegible (Ninja Sasuke 2: una pelea con destellos y
    # fotogramas fundidos encajaba un 31 %, unas transiciones de mirilla un 0 %, y eran el mismo montaje; un minuto de
    # otra escena metido a propósito encajaba un 50 %, porque el seguimiento se mueve un poco a por cortes casuales).
    # Se avisa de ellos
    dudoso = np.convolve(encaja.astype(float), np.ones(10) / 10, mode="same") < 0.3
    huecos, i = [], 0
    while i < len(e):
        j = i
        while dudoso[i] and j + 1 < len(e) and dudoso[j + 1]:
            j += 1
        if dudoso[i] and e[j] - e[i] >= 10:
            huecos.append((float(e[i]), float(e[j])))
        i = j + 1
    vale = encaja.copy()
    for a, b in huecos:
        vale &= (e < a) | (e > b)
    t, o, r = e[vale], r[vale] - e[vale], r[vale]
    corregidos = []
    if imagen is not None:
        (td, xd), (to, xo) = imagen
        suave = np.array([np.median(o[np.abs(t - x) <= SUAVIZADO_DERIVA]) for x in t])
        cont = contenido_deriva(td, xd, to, xo, lambda x: np.interp(x, t, suave))
        t, o, corregidos = corregir_con_imagen(t, o, e, ref, cont)
        r = t + o
        for a, b, d0, d1 in corregidos:
            p(f"Corregido con la imagen: doblaje {mmss(a)}-{mmss(b)}, de {d0 * 1000:+.0f} a {d1 * 1000:+.0f} ms "
              "(ahí los cambios de plano no bastaban: destellos o pocos cortes)")
        # lo que la imagen ha medido ya no queda sin comprobar
        huecos = [(a, b) for a, b in huecos if not any(c0 - 2 <= a and b <= c1 + 2 for c0, c1, _, _ in corregidos)]
    k = float(np.polyfit(t, o, 1)[0])
    if abs(k) > 0.10:
        return None
    # la velocidad de verdad, a ratos: la pendiente de cada minuto con cambios de plano de sobra
    ritmos = [np.polyfit(t[m], r[m], 1)[0] - 1 for x in np.arange(t[0], t[-1] - 60, 30)
              if (m := (t >= x) & (t < x + 60)).sum() >= 10]
    if estirar:
        # opción del usuario para este caso: el castellano se estira siguiendo la curva y el original no se toca
        curva, segs, t, o = estirado_deriva(t, o, float(tm.max()))
        L, vel, n = [sg[2] for sg in segs], Fraction(1), len(segs) - 1
        como = (f"el castellano se estira siguiendo la del original (su velocidad, dentro de la media "
                f"±{MARGEN_ESTIRAR * 100:.0f} %)"
                + (f" y {n} salto{'s' if n > 1 else ''} de verdad (fotogramas que faltan o sobran) se corta"
                   f"{'n' if n > 1 else ''}" if n else ", sin cortes") + "; el original no se toca")
    else:
        curva, vel = None, Fraction(1 + k).limit_denominator(200000)
        o = (t + o) / float(vel) - t                   # ya con el original a la velocidad media
        idx = tramos_deriva(t, o)
        L = [float(np.median(o[a:b + 1])) for a, b in idx]
        segs = [[float(t[a]), float(t[b]), Li] for (a, b), Li in zip(idx, L)]
        como = (f"el original se adapta a esa media y lo que varía se reparte en {len(segs)} tramos de "
                f"±{TOL_DERIVA * 1000:.0f} ms (cortes pequeños en el castellano)")
    pct = lambda x, f: format(x * 100, f).replace(".", ",")
    p(f"La velocidad del doblaje no es fija (VHS o emisión comprimida en tiempo): se sigue cambio de plano a cambio "
      f"de plano. Encajan {encaja.sum()} de sus {len(e)} cambios de plano; va de media un {pct(abs(k), '.2f')} % más "
      f"{'rápido' if k > 0 else 'lento'} que el original"
      + (f" (casi siempre entre {pct(np.percentile(ritmos, 10), '+.1f')} % y {pct(np.percentile(ritmos, 90), '+.1f')}"
         " %)" if len(ritmos) >= 5 else "")
      + f"; {como}"
      + (f". {len(huecos)} trecho{'s' if len(huecos) > 1 else ''} sin poder comprobar con la imagen "
         f"(va{'n' if len(huecos) > 1 else ''} con el desfase de al lado)" if huecos else ""))
    zonas = [(a, b, None) for a, b in huecos] + [(a, b, (d0, d1)) for a, b, d0, d1 in corregidos]
    return segs, L, vel, np.column_stack([t, o, np.ones(len(t))]), sorted(zonas), curva


def medir_video(es_path, en_path, st_es, st_en, p, deco="cpu", vel=None, estirar=False):
    """Tramos, deriva y desfases medidos con los cambios de plano de los dos vídeos.
    vel: velocidad del doblaje frente al original (Fraction) o None para averiguarla aquí.
    estirar: si la velocidad del doblaje resulta variable, el castellano se estira siguiendo una curva (medir_deriva).
    Al leer los cambios de plano se guardan de paso miniaturas de los dos vídeos en una carpeta temporal, por si la
    velocidad resulta variable (contenido_deriva); se borran al terminar.
    Devuelve (tramos, k, L, cambios, vel, puntos, zonas con otro montaje, trechos del doblaje sin comprobar o
    corregidos con la imagen, curva, avisos de la comprobación con la imagen, empalmes que la imagen pone en un
    fotograma [empalmes_con_imagen]); los tiempos del original, ya a la velocidad del doblaje."""
    tmp = tempfile.mkdtemp(prefix="miniaturas_")
    try:
        return _medir_video(es_path, en_path, st_es, st_en, p, deco, vel, estirar,
                            (os.path.join(tmp, "doblaje.gris"), os.path.join(tmp, "original.gris")))
    finally:
        borrar_temporal(tmp)


def _medir_video(es_path, en_path, st_es, st_en, p, deco, vel, estirar, miniaturas):
    p("Leyendo los cambios de plano de los dos vídeos...")
    (gm, tm, sm), (ge, te, se) = cortes_de_ambos(es_path, en_path, st_es, st_en, deco, p, miniaturas)
    if vel is None:
        # la misma velocidad o una de las conversiones habituales: con la que más minutos repartidos por todo el
        # episodio caen en el mismo desfase que el de al lado (y mejor encajan). El parecido de un minuto suelto no
        # sirve: con pocos cortes encaja por casualidad en cualquier sitio (Kojak 1x16, doblaje PAL frente a 23,976:
        # 0,72-0,85 a la misma velocidad con desfases disparatados, y a 25/23,976 el primer minuto daba 0,81, que no
        # llegaba, aunque los demás daban 0,94-0,99 todos en el mismo desfase)
        pista = velocidad_por_fps(es_path, en_path) or Fraction(1)
        medida = lambda v: coherencia_video(ventanas_video(gm, senal_cortes(te / float(v), se)))
        candidatas = [Fraction(1)] + sorted(VELOCIDADES, key=lambda v: abs(v - pista))
        med = dict(zip(candidatas, en_paralelo(medida, candidatas)))
        n1, s1 = med[Fraction(1)]
        # vale si al menos 3 minutos coinciden con sus vecinos, encajan bien (parecido medio >= 0,6) y supera de
        # lejos a la misma velocidad
        claro = lambda m: m[0] >= 3 and m[1] >= 0.6 * m[0] and m[1] >= s1 + 1.0
        mejor = max(med, key=lambda v: med[v][1])
        vel = mejor if mejor != 1 and claro(med[mejor]) else Fraction(1)
        rara = ""
        if vel == 1 and n1 < 3:
            # ni la misma velocidad ni una conversión habitual: cualquier otra entre -10 % y +10 %, y se afina con
            # toda la película (la señal entera no admite ni 10 ppm de error)
            p("Velocidad: los cambios de plano no encajan a la misma velocidad ni con ninguna conversión habitual; "
              "se busca cualquier otra...")
            v, c_env = barrido_velocidad(gm, lambda v: senal_cortes(te / v, se))
            if c_env >= 0.3:
                ws = list(np.arange(v - 6e-5, v + 6e-5, 4e-6))
                finos = dict(zip(ws, en_paralelo(medida, ws)))
                w = max(finos, key=lambda w: finos[w][1])
                if claro(finos[w]):
                    vel = Fraction(float(w)).limit_denominator(200000)
                    med[vel] = finos[w]
                    rara = " (no es una conversión de fps habitual)"
        if vel != 1:
            n, s = med[vel]
            p(f"Velocidad (por los cambios de plano): {texto_velocidad(vel, es_path, en_path)}{rara}; se adapta el "
              f"original al doblaje (confianza {s / n:.2f}, {n} minutos en el mismo desfase; a la misma velocidad {n1})")
    if vel != 1:
        te = te / float(vel)
        ge = senal_cortes(te, se)
    ev, ref = tm[sm > 0.3], te[se > 0.15]
    lag0, c0 = desfase_video(gm, ge)
    p(f"Desfase inicial aprox. (vídeo): {lag0 * 1000:+.0f} ms (confianza {c0:.2f}); "
      f"cambios de plano: {len(ev)} en el doblaje, {int((se > 0.3).sum())} en el original")
    ev, destellos = sin_destellos(ev)
    if destellos:
        p("Destellos (cambios de plano cada pocos fotogramas) en " + ", ".join(f"{mmss(a)}-{mmss(b)}" for a, b in destellos)
          + " del doblaje: sus cambios de plano no cuentan para medir (encajan con cualquier desfase); va con el "
            "desfase de al lado")
    pts = seguir_video(gm, ge, lag0)
    if len(ev) < 10 or len(ref) < 10 or (pts[:, 2] > 0.6).mean() < 0.2:
        # casi ninguna ventana encaja de sobra: quizá la velocidad del doblaje no es fija (VHS). Con las miniaturas,
        # también se compara el contenido de la imagen (las del original, en el tiempo con el que se mide)
        md, mo = leer_miniaturas(miniaturas[0]), leer_miniaturas(miniaturas[1])
        imagen = (md, (mo[0] / float(vel), mo[1])) if md and mo else None
        deriva = medir_deriva(tm, sm, te, se, p, estirar, imagen)
        md = mo = imagen = None         # (sueltan los archivos para poder borrarlos)
        if deriva is None:
            raise RuntimeError("los vídeos tampoco coinciden: ¿es el mismo episodio?")
        segs, L, v_media, pts, dudosas, curva = deriva
        return segs, 0.0, L, (tm, sm, te / float(v_media), se), vel * v_media, pts, [], dudosas, curva, [], []
    k = 0.0
    for _ in range(3):
        segs = tramos_video(ev, ref, k, niveles_video(pts, ev, ref, k))
        k, L, _n = ajustar(puntos_video(ev, ref, k, segs), segs, k, margen=0.0)
        for sg, Li in zip(segs, L):
            sg[2] = Li
    antes = [sg[:2] for sg in segs]
    segs, L, nuevos = repasar_huecos(segs, L, ev, ref, k)
    segs, L, quitados = sin_idas_y_vueltas(segs, L, ev, ref, k)
    if [sg[:2] for sg in segs] != antes:
        k, L, _n = ajustar(puntos_video(ev, ref, k, segs), segs, k, margen=0.0)
        for sg, Li in zip(segs, L):
            sg[2] = Li
    for a, b, Lg in nuevos:
        p(f"Repaso: entre {mmss(a)} y {mmss(b)} del doblaje no encajaba ninguno de los tramos de al lado; sus "
          f"cambios de plano van a {Lg:+.2f} s y ahí va un tramo con ese desfase")
    for a, b, Lg in quitados:
        p(f"Repaso: {mmss(a)}-{mmss(b)} del doblaje iba a {Lg:+.2f} s, pero sus cambios de plano encajan igual con el "
          f"desfase de los tramos de al lado; va con ellos")
    # comprobación con el contenido de la imagen (revisar_con_imagen), y lo que el doblaje tiene en otro orden que el
    # original (bloques_lejanos, piezas_por_imagen, bordes_con_imagen)
    confirmados, avisos, zonas_orden, empalmes = [], [], [], []
    md, mo = leer_miniaturas(miniaturas[0]), leer_miniaturas(miniaturas[1])
    md_ok = bool(md and mo)
    if md_ok:
        poner_recorte((md, (mo[0] / float(vel), mo[1])), [sg[:2] + [Li] for sg, Li in zip(segs, L)], k, p)
        R = rasgos_de((md, (mo[0] / float(vel), mo[1])))

        def reajustar(segs):
            k_, L_, _n = ajustar(puntos_video(ev, ref, k, segs), segs, k, margen=0.0)
            for sg, Li in zip(segs, L_):
                sg[2] = Li
            return k_, L_
        segs, L, bloques, restos = bloques_lejanos(segs, L, ev, ref, k, R, p)
        if bloques:
            k, L = reajustar(segs)
        segs, L, intermedios = intermedios_con_imagen(segs, L, k, ev, ref, R, p)
        if intermedios:
            k, L = reajustar(segs)
        antes = [list(sg) for sg in segs]
        segs, L, confirmados, avisos = revisar_con_imagen(segs, L, k, ev, ref, (md, (mo[0] / float(vel), mo[1])), p,
                                                          niveles_video(pts, ev, ref, k), rasgos=R)
        if [sg[:2] for sg in segs] != [sg[:2] for sg in antes]:
            k, L = reajustar(segs)
        antes = [list(sg) for sg in segs]
        segs, L, piezas, zonas_piezas = piezas_por_imagen(segs, L, ev, ref, k, R, p, restos)
        if [sg[:2] for sg in segs] != [sg[:2] for sg in antes]:
            k, L = reajustar(segs)
        # (lo que tras colocar con la imagen se va a otro desfase y vuelve: sin_idas_y_vueltas, ahora también con ella)
        segs, L, quitados = sin_idas_y_vueltas(segs, L, ev, ref, k, R)
        if quitados:
            k, L = reajustar(segs)
        for a, b, Lg in quitados:
            p(f"Repaso: {mmss(a)}-{mmss(b)} del doblaje iba a {Lg:+.2f} s, entre dos tramos que van a otro, y sus cambios "
              f"de plano o su imagen van con ellos; va con ellos")
        segs, L, zonas_orden = bordes_con_imagen(segs, L, ev, ref, k, R, p)
        zonas_orden = zonas_piezas + zonas_orden
        empalmes = empalmes_con_imagen(segs, L, k, R, p)
        R = None
        avisos += [f"{mmss(t0)}-{mmss(t1)} del doblaje: bloque en otro orden que en el original (va en "
                   f"{mmss(t0 * (1 + k) + Lg)}); conviene comprobarlo" for t0, t1, Lg, *r in bloques
                   if not (r and r[-1] is True)]
        avisos += [f"{mmss(t0)}-{mmss(t1)} del doblaje: colocado solo con la imagen en {mmss(t0 * (1 + k) + Lg)} del "
                   "original (sin cambios de plano que lo confirmen); conviene comprobarlo" for t0, t1, Lg, *_ in piezas]
        avisos += [f"{mmss(t0)}-{mmss(t1)} del doblaje: entre dos saltos seguidos, colocado con la imagen a {Lg:+.2f} s "
                   f"(entre el {La:+.2f} y el {Lb:+.2f} de al lado; con pocos cambios de plano); conviene comprobarlo"
                   for t0, t1, Lg, _, La, Lb in intermedios]
    md = mo = None                  # (sueltan los archivos para poder borrarlos)
    # (lo colocado con la imagen está confirmado por ella: no es otro montaje)
    colocados = [(t0, t1, Lg) for t0, t1, Lg, *_ in bloques + piezas + intermedios] if md_ok else []
    segs, L, zonas = sin_encaje(segs, L, ev, ref, k, confirmados, p, colocados)
    return segs, k, L, (tm, sm, te, se), vel, pts, zonas + zonas_orden, None, None, avisos, empalmes


def repasar_huecos(segs, L, ev, ref, k, min_s=10.0):
    """Entre el último cambio de plano que encaja con un tramo y el primero que encaja con el siguiente puede quedar un
    trozo largo donde no encaja ninguno de los dos (Kojak 4x10: la cabecera y los 4 minutos siguientes iban a +1,5/+1,7 s
    y otros 30 s a -34,84, entre un tramo a +1,4 y otro a -34,6; esos desfases no estaban entre los candidatos, el
    seguimiento cambió al de después al principio del trozo y los 36 s que sobraban se quitaban 4 minutos antes de donde
    estaban: el castellano iba adelantado). En un trozo así (al menos min_s s y 6 cambios de plano) se prueban los
    desfases que más se repiten entre sus cambios de plano (hasta 5 s más allá de los de al lado): vale el que hace
    encajar la tanda más larga de cambios de plano seguidos (al menos 6, y el 70 % de los de la tanda: los encajes de
    casualidad salen sueltos), que va como tramo, o alarga el de al lado si su desfase es casi el mismo; y se repite con
    lo que quede a cada lado.
    Devuelve (tramos, desfases, [(desde, hasta, desfase) de los tramos nuevos])."""
    def encajan(t, Lg):
        x = t * (1 + k) + Lg
        i = np.clip(np.searchsorted(ref, x), 1, len(ref) - 1)
        return np.minimum(np.abs(ref[i] - x), np.abs(ref[i - 1] - x)) < 2.5 * SIGMA

    def tanda(m):
        """(primero, último, encajes) de la tanda con más encajes y al menos un 70 % de ellos, o None."""
        idx, mejor = np.where(m)[0], None
        for p0 in range(len(idx)):
            for p1 in range(p0, len(idx)):
                n = p1 - p0 + 1
                if n / (idx[p1] - idx[p0] + 1) >= 0.7 and (mejor is None or n > mejor[2]):
                    mejor = (idx[p0], idx[p1], n)
        return mejor

    def firme(e, m, desde_el_final=False):
        """El primer (o el último) cambio de plano que encaja y abre (o cierra) una tanda de al menos 3 encajes en 4
        seguidos: un encaje suelto de casualidad no marca dónde empieza un tramo (Kojak 4x10, 13:25 del doblaje)."""
        orden = range(len(e) - 1, -1, -1) if desde_el_final else range(len(e))
        for j in orden:
            if m[j]:
                tramo = m[max(j - 3, 0):j + 1] if desde_el_final else m[j:j + 4]
                if tramo.sum() >= min(3, len(tramo)):
                    return float(e[j])
        return None

    unicos = ev[np.concatenate([[True], np.diff(ev) > 0.06])] if len(ev) else ev     # sin los dobles de un fundido
    segs, L, nuevos, i = [list(s) for s in segs], list(L), [], 0
    fijo = [[False, False] for _ in segs]     # bordes ya puestos por el repaso: no se vuelven a recortar
    while i < len(segs) - 1:
        e0 = unicos[(unicos >= segs[i][0]) & (unicos <= segs[i][1])]
        e1 = unicos[(unicos >= segs[i + 1][0]) & (unicos <= segs[i + 1][1])]
        a = segs[i][1] if fijo[i][1] else firme(e0, encajan(e0, L[i]), True)
        b = segs[i + 1][0] if fijo[i + 1][0] else firme(e1, encajan(e1, L[i + 1]))
        if a is None or b is None:
            i += 1
            continue
        hueco = unicos[(unicos > a + 0.1) & (unicos < b - 0.1)]
        if b - a < min_s or len(hueco) < 6:
            i += 1
            continue
        lo, hi = min(L[i], L[i + 1]) - 5, max(L[i], L[i + 1]) + 5
        difs = np.concatenate([ref[(ref >= t * (1 + k) + lo) & (ref <= t * (1 + k) + hi)] - t * (1 + k) for t in hueco])
        h, bb = np.histogram(difs, bins=np.arange(lo, hi + 0.04, 0.04))
        mejor = None
        for Lg in bb[np.argsort(h)[::-1][:20]] + 0.02:        # los 20 desfases más repetidos
            r = tanda(encajan(hueco, Lg))
            if r and r[2] >= 6 and (mejor is None or r[2] > mejor[3]):
                mejor = (float(Lg), r[0], r[1], r[2])
        if mejor is None:
            i += 1
            continue
        Lg, p0, p1, _ = mejor
        e, m = hueco[p0:p1 + 1], encajan(hueco[p0:p1 + 1], Lg)
        Lg = float(np.median([min(ref[np.abs(ref - (t * (1 + k) + Lg)) < 0.1] - t * (1 + k), key=lambda d: abs(d - Lg))
                              for t in e[m]]))
        desde, hasta = firme(e, m) or float(e[0]), firme(e, m, True) or float(e[-1])
        segs[i][1], segs[i + 1][0], fijo[i][1], fijo[i + 1][0] = a, b, True, True
        if min(abs(Lg - L[i]), abs(Lg - L[i + 1])) < MIN_SALTO_VIDEO:
            # es el de al lado, que sigue con unos fotogramas más o menos (Kojak 4x10: la cabecera va a +1,52 hasta
            # 5:18 del doblaje y a +1,60 hasta 6:21, donde empiezan los 36 s que sobran): se alarga hasta ahí
            if abs(Lg - L[i]) <= abs(Lg - L[i + 1]):
                segs[i][1] = hasta
            else:
                segs[i + 1][0] = desde
            continue
        segs.insert(i + 1, [desde, hasta, Lg])
        L.insert(i + 1, Lg)
        fijo.insert(i + 1, [True, True])
        nuevos.append(segs[i + 1])          # (la misma lista: si luego se alarga, se informa hasta donde llega)
        # (sin pasar al siguiente: se vuelve a mirar entre el anterior y el nuevo, y luego entre el nuevo y el siguiente)
    return segs, L, sorted(tuple(s) for s in nuevos)


def sin_idas_y_vueltas(segs, L, ev, ref, k, R=None):
    """Un tramo que se va a otro desfase y vuelve al de antes sobra si sus cambios de plano encajan igual de bien con el
    desfase de los de al lado (Kojak 4x10, 33:52 del doblaje: 2 s a -36,5 entre dos a -48,5, con los cambios de plano
    de un fundido, que encajan con los dos; eran 12 s de original metidos y 12 s de castellano quitados). Con los rasgos
    de la imagen (R) manda ella si lo deja claro (BLOQUE_SOBRE_AZAR más con uno que con el otro, y BLOQUE_IMAGEN): si va
    con el de los de al lado, sobra; si va con el suyo, no (lo colocado solo con la imagen no tiene cambios de plano
    que lo digan). Se repasa también tras colocar con la imagen: los tramos de al lado pueden cambiar (Celebrity
    Deathmatch 1x01: 2,4 s a +41 que quedaron entre dos a +79 al corregir el resto de su tramo, y su imagen iba con el
    +79; para ir a +41 se quitaban 38,6 s de castellano y se ponía el original).
    Devuelve (tramos, desfases, [(desde, hasta, desfase) de los quitados])."""
    segs, L, quitados, i = list(segs), list(L), [], 1
    while i < len(segs) - 1:
        sobra = False
        if abs(L[i - 1] - L[i + 1]) < MIN_SALTO_VIDEO and min(abs(L[i] - L[i - 1]), abs(L[i] - L[i + 1])) >= MIN_SALTO_VIDEO:
            imagen = None
            if R is not None:
                a, b = segs[i][:2]
                vecino = max([x for x in (parecido_desfase(R, a, b, L[j], k) for j in (i - 1, i + 1)) if np.isfinite(x)],
                             default=float("nan"))
                suyo = parecido_desfase(R, a, b, L[i], k)
                if np.isfinite(vecino) and np.isfinite(suyo):
                    if vecino >= BLOQUE_IMAGEN and vecino >= suyo + BLOQUE_SOBRE_AZAR:
                        imagen = True
                    elif suyo >= BLOQUE_IMAGEN and suyo >= vecino + BLOQUE_SOBRE_AZAR:
                        imagen = False
            if imagen is not None:
                sobra = imagen
            else:
                suyos = encajan_en_tramo(ev, ref, k, segs[i])[1]
                sobra = (R is None or suyos > 0) and \
                    max(encajan_en_tramo(ev, ref, k, [*segs[i][:2], L[j]])[1] for j in (i - 1, i + 1)) >= suyos
        if sobra:
            quitados.append(tuple(segs[i][:2]) + (L[i],))
            del segs[i], L[i]
        else:
            i += 1
    return segs, L, quitados


# Doblaje de otro montaje de la película (Sissi 3, 13-12-2026: DVD-Rip con el castellano frente a un Blu-ray de otro
# telecinado y otro montaje; las mismas escenas, con planos que duran 1-3 s más o menos en una y otra, en los dos
# sentidos). El desfase sube y baja plano a plano y ningún montaje con cortes en unos pocos sitios lo arregla: salieron
# 155 tramos, 21 min con el audio original y 74 trozos de castellano quitados, y nada lo decía claro. Con el mismo
# montaje, el desfase cambia en pocos sitios y casi siempre hacia el mismo lado (censura, metraje de más o de menos); ahí
# cambiaba de sentido 60 veces con saltos de 2 s o más (Celebrity Deathmatch 1x01, con dos saltos de 79 s: ninguna). Se
# avisa, también con una ventana en la GUI, pero se guarda igual
SALTO_MONTAJE = 2.0         # s: los saltos del desfase que cuentan (los de la velocidad variable, de ~1 s, no)
VUELTAS_MONTAJE = 8         # cambios de sentido de esos saltos para avisar, y al menos...
VUELTAS_MONTAJE_HORA = 12   # ...estos por hora de doblaje


def otro_montaje(L, dur):
    """Si el desfase de los tramos (L, en orden; dur: s del doblaje) va y vuelve como en un doblaje de otro montaje:
    (cambios de sentido, saltos de SALTO_MONTAJE o más); si no, None. Con lo medido, antes de decidir dónde se corta:
    un rodeo que se deja sin cortar para no partir frases (excursiones_con_voz) es igual de otro montaje (con un sonido
    sin pausas, el caso de las pruebas salía con un solo tramo y seis «rodeos», y no se avisaba)."""
    saltos = [b - a for a, b in zip(L, L[1:]) if abs(b - a) >= SALTO_MONTAJE]
    vueltas = sum(1 for a, b in zip(saltos, saltos[1:]) if (a > 0) != (b > 0))
    if vueltas < max(VUELTAS_MONTAJE, VUELTAS_MONTAJE_HORA * dur / 3600):
        return None
    return vueltas, len(saltos)


# Comprobación con el contenido de la imagen (medida con los cambios de plano y velocidad fija). Los cambios de plano
# solo se comparan con el desfase de su tramo, y la verificación solo contaba los que encajaban: en el Kojak 4x10 salía
# «38,9 ms» con 4 minutos de la cabecera a -34,6 s cuando iban a +1,5 (176 de 978 cambios de plano sin encajar, y
# nada lo decía). Las miniaturas, que ya se guardan al leer los cambios de plano, se comparan con el original en todos
# los desfases del episodio: donde otro encaja claramente mejor durante un rato, se corrige; donde entre dos tramos no
# hay cambios de plano que digan dónde va el salto, la imagen lo acota; y un trozo con pocos cambios de plano que
# encajen («montaje distinto») cuya imagen sí va con su desfase no se cambia por el audio original
GRUPO_IMAGEN = 0.6         # s: desfases a menos de esto se buscan juntos (con 0,3 s más a cada lado)
FIABLE_IMAGEN = 0.05       # parecido del mejor grupo sobre el segundo para fiarse de una ventana...
PISO_IMAGEN = 0.7          # ...y al menos esta parte del parecido típico del episodio (la mediana; como poco 0,3): en
                           # el Kojak 4x10, los encajes de verdad, 0,45-0,85 (mediana 0,68); 3 s del trozo que sobra
                           # (un fundido) daban 0,35 con un desfase y nada con el otro, y acotaban mal el salto
MEJORA_IMAGEN = 0.10       # parecido de más de otro grupo sobre el del tramo para que la ventana diga «otro»
MIN_OTRO_IMAGEN = 8        # ventanas (una por segundo) casi seguidas que dicen «otro» para corregir; desde 4, aviso


def grupos_desfase(L):
    """Los desfases del episodio, agrupados los que están a menos de GRUPO_IMAGEN: [desde, hasta] de cada grupo."""
    out = []
    for x in sorted(L):
        if out and x - out[-1][0] <= GRUPO_IMAGEN:
            out[-1][1] = x
        else:
            out.append([x, x])
    return out


def grupo_de(grupos, x):
    return min(range(len(grupos)), key=lambda g: max(grupos[g][0] - x, x - grupos[g][1], 0.0))


def parecidos_imagen(td, Id, Md, to, Io, Mo, k, grupos):
    """Cada segundo, VENTANA_IMAGEN s del doblaje (td y sus rasgos_imagen) frente al original (to, en el tiempo con
    el que se mide) en cada grupo de desfases (±0,3 s, fotograma a fotograma; el parecido, como en contenido_deriva).
    Devuelve (centros de las ventanas, parecido n x grupos, mejor desfase n x grupos); nan donde el original no llega."""
    paso = float(np.median(np.diff(to)))
    f32 = lambda a: np.asarray(a, np.float32)
    T, S, O = [], [], []
    for w0 in np.arange(max(td[0], 0.0), td[-1] - VENTANA_IMAGEN, 1.0):
        i0, i1 = np.searchsorted(td, [w0, w0 + VENTANA_IMAGEN])
        if i1 - i0 < 6:
            continue
        x = td[i0:i1] * (1 + k)
        Di, Dm = f32(Id[i0:i1]), f32(Md[i0:i1])
        qd_ = quietos(Dm)
        s_, o_ = np.full(len(grupos), np.nan), np.full(len(grupos), np.nan)
        for g, (lo, hi) in enumerate(grupos):
            Ls = np.arange(lo - 0.3, hi + 0.3 + paso / 2, paso)
            Ls = Ls[(x[0] + Ls >= to[0]) & (x[-1] + Ls <= to[-1])]
            if not len(Ls):
                continue
            j0, j1 = np.searchsorted(to, [x[0] + Ls[0] - paso, x[-1] + Ls[-1] + paso])
            j0, j1 = max(j0 - 1, 0), min(j1 + 1, len(to))
            Mo_ = f32(Mo[j0:j1])
            G = parecido_par(Di @ f32(Io[j0:j1]).T, Dm @ Mo_.T, qd_[:, None], quietos(Mo_)[None, :])
            y = x[:, None] + Ls[None, :]
            j = np.clip(np.searchsorted(to, y), j0 + 1, j1 - 1)
            j = np.where(np.abs(to[j - 1] - y) < np.abs(to[j] - y), j - 1, j)
            sg = G[np.arange(i1 - i0)[:, None], j - j0].mean(0)
            b = int(np.argmax(sg))
            s_[g], o_[g] = sg[b], Ls[b]
        if np.isfinite(s_).any():
            T.append(w0 + VENTANA_IMAGEN / 2)
            S.append(s_)
            O.append(o_)
    return np.array(T), np.array(S).reshape(-1, len(grupos)), np.array(O).reshape(-1, len(grupos))


def revisar_con_imagen(segs, L, k, ev, ref, imagen, p, candidatos=(), calibracion=0.0, apoyo=None, rasgos=None):
    """Comprueba los tramos medidos con los cambios de plano contra el contenido de la imagen (parecidos_imagen):
    - dentro de un tramo, MIN_OTRO_IMAGEN ventanas fiables casi seguidas en que otro grupo de desfases encaja
      MEJORA_IMAGEN mejor: ese trozo va a ese desfase (el de sus cambios de plano si encajan, el de un tramo de ese
      grupo, o el de la imagen) y se parte el tramo; con menos (desde 4), aviso;
    - en el hueco entre dos tramos de distinto grupo (donde va el salto), las ventanas que van con uno o con otro lo
      acotan, si están en orden (y, si el doblaje sobra, cabe lo que se quita);
    - los tramos con al menos 5 ventanas fiables y el 60 % con su propio desfase quedan confirmados (sin_encaje).
    imagen: ((tiempos, miniaturas) del doblaje, (tiempos, miniaturas) del original, en el tiempo con el que se mide).
    candidatos: los demás desfases con los que se ha medido (niveles_video), que también se prueban: el seguimiento puede
    haber descartado uno bueno (Kojak 4x10 recortado a 12:20-14:59: el tramo a -36,4 pasó entero al de -49,1, porque
    un encaje casual hacía volver atrás el original y quedó un solo tramo).
    Medido con el audio (la doble medida): calibracion, lo que va la imagen del doblaje desplazada de su sonido en todo
    el episodio (comprobar_con_imagen; los desfases se comparan con la imagen restándoselo); apoyo(desde, hasta,
    desfase, el de la imagen): True si el audio confirma ese desfase ahí, y entonces no se corrige: se avisa (con
    pruebas, el audio es más preciso que la imagen); un texto si lo confirma pero la voz va con la imagen (la música y
    los efectos del doblaje desplazados de su voz y de su imagen): se corrige, con aviso. Lo que no tiene pruebas del
    audio (iba con el desfase de al lado) sí se corrige.
    Devuelve (tramos, desfases, confirmados [(desde, hasta)], avisos)."""
    c0 = float(calibracion)
    segs, L, candidatos = [[s[0], s[1], s[2] - c0] for s in segs], [x - c0 for x in L], [x - c0 for x in candidatos]
    devolver = lambda segs, L, conf, av: ([[s[0], s[1], s[2] + c0] for s in segs], [x + c0 for x in L], conf, av)
    # (uno de cada dos fotogramas: la mitad de memoria y de tiempo; rasgos: los ya calculados con rasgos_de)
    R = rasgos if rasgos is not None else rasgos_de(imagen)
    td, to = R["td"], R["to"]
    grupos = grupos_desfase(list(L) + list(candidatos))
    T, S, O = parecidos_imagen(td, R["Id"], R["Md"], to, R["Io"], R["Mo"], k, grupos)
    R = None
    segs, L, avisos = [list(s) for s in segs], list(L), []
    if len(T) < 30 or len(grupos) < 2:
        return devolver(segs, L, [], avisos)
    Sn = np.where(np.isfinite(S), S, -1.0)
    n_w = np.arange(len(T))
    alto = Sn.max(1)
    # grupos que encuentran el mismo desfase (a menos de 0,25 s del mejor) y casi el mismo parecido son el mismo
    # candidato (dos grupos vecinos se solapan en sus ±0,3 s): cuenta el primero, y el segundo mejor es otro desfase
    igual = (np.abs(O - O[n_w, np.argmax(Sn, 1)][:, None]) <= 0.25) & (Sn >= alto[:, None] - 0.02)
    mejor = np.argmax(igual, 1)
    segundo = np.where(np.abs(O - O[n_w, mejor][:, None]) > 0.25, Sn, -1.0).max(1)
    piso = max(0.3, PISO_IMAGEN * float(np.median(alto)))
    fiable = (alto - segundo >= FIABLE_IMAGEN) & (alto >= piso)
    va_con = lambda w, g: bool(igual[w, g])
    dentro = lambda sg: np.where((T - VENTANA_IMAGEN / 2 >= sg[0]) & (T + VENTANA_IMAGEN / 2 <= sg[1]))[0]

    def etiqueta(w, g):
        """El grupo que dice la ventana w si es otro que g y encaja claramente mejor; g si va con él; -1 si nada."""
        if not fiable[w]:
            return -1
        if va_con(w, g):
            return g
        return int(mejor[w]) if alto[w] - Sn[w, g] >= MEJORA_IMAGEN else -1

    def otros(i):
        """Los trozos del tramo i que la imagen pone en otro grupo: [(ventanas que lo dicen, primera, última, grupo,
        ventana anterior con el del tramo, la siguiente, índices de las que lo dicen)]."""
        g, idx = grupo_de(grupos, L[i]), dentro(segs[i])
        et = [etiqueta(w, g) for w in idx]
        out, n = [], 0
        while n < len(idx):
            b = et[n]
            if b in (g, -1):
                n += 1
                continue
            m = ult = n
            neutras = 0
            while m + 1 < len(idx) and et[m + 1] in (b, -1) and neutras < 3:      # (hasta 3 sin decir nada)
                m += 1
                if et[m] == b:
                    ult, neutras = m, 0
                else:
                    neutras += 1
            previa = next((float(T[idx[x]]) for x in range(n - 1, -1, -1) if et[x] == g), None)
            siguiente = next((float(T[idx[x]]) for x in range(ult + 1, len(idx)) if et[x] == g), None)
            ws = [idx[x] for x in range(n, ult + 1) if et[x] == b]
            out.append((len(ws), float(T[idx[n]]), float(T[idx[ult]]), b, previa, siguiente, ws))
            n = ult + 1
        return out

    # 1) trozos de un tramo que la imagen pone en otro desfase: de uno en uno, y se vuelve a mirar
    rechazados = set()          # (los que el audio confirma: se avisa y no se tocan)
    clave = lambda x: (round(x[1], 1), round(x[2], 1))
    for _ in range(20):
        cambio = next(((i, max(r)) for i in range(len(segs))
                       if (r := [x for x in otros(i) if x[0] >= MIN_OTRO_IMAGEN and clave(x) not in rechazados])), None)
        if cambio is None:
            break
        i, (cuantas, a_, b_, g, previa, siguiente, ws) = cambio
        Li = float(np.median(O[ws, g]))
        # el desfase exacto: el de los cambios de plano del trozo que encajan cerca, o el de un tramo de ese grupo
        e = ev[(ev >= a_ - 1.5) & (ev <= b_ + 1.5)]
        cerca = [min(ref[np.abs(ref - (t * (1 + k) + Li)) < 0.12] - t * (1 + k), key=lambda d: abs(d - Li))
                 for t in e if (np.abs(ref - (t * (1 + k) + Li)) < 0.12).any()]
        hermanos = [x for x in list(L) + list(candidatos) if grupo_de(grupos, x) == g and abs(x - Li) < 0.2]
        nuevo = (float(np.median(cerca)) if len(cerca) >= 3
                 else min(hermanos, key=lambda x: abs(x - Li)) if hermanos else Li)
        sg, Lv = segs[i], L[i]
        # (apoyo: True si el audio lo confirma; un texto si lo confirma pero la voz va con la imagen)
        dice = apoyo(a_ - 1.5, b_ + 1.5, Lv + c0, nuevo + c0) if apoyo is not None else False
        if dice is True:
            rechazados.add(clave(cambio[1]))
            avisos.append(f"{mmss(a_ - 1.5)}-{mmss(b_ + 1.5)} del doblaje: la imagen va ahí a {nuevo + c0:+.2f} s y el "
                          f"audio a {Lv + c0:+.2f} s ({cuantas} ventanas de imagen); se deja el del audio, que lo confirma: "
                          "conviene comprobarlo")
            continue
        if dice:
            p(f"Corregido con la imagen y la voz: {mmss(a_ - 1.5)}-{mmss(b_ + 1.5)} del doblaje, la música y los efectos "
              f"lo ponen a {Lv + c0:+.2f} s y su imagen a {nuevo + c0:+.2f} s ({cuantas} ventanas); {dice}: va con la "
              "imagen")
            avisos.append(f"{mmss(a_ - 1.5)}-{mmss(b_ + 1.5)} del doblaje: va con la imagen y la voz ({nuevo + c0:+.2f} "
                          f"s), no con la música y los efectos ({Lv + c0:+.2f} s), que en el doblaje van ahí desplazados "
                          "de su imagen; conviene comprobarlo")
        else:
            p(f"Corregido con la imagen: {mmss(a_ - 1.5)}-{mmss(b_ + 1.5)} del doblaje iba a {Lv + c0:+.2f} s, pero su "
              f"imagen va a {nuevo + c0:+.2f} s ({cuantas} ventanas lo dicen claramente); va con ese desfase")
        pieza = [a_ if previa is not None else sg[0], b_ if siguiente is not None else sg[1], nuevo]
        piezas = ([[sg[0], previa, Lv]] if previa is not None else []) + [pieza] +                  ([[siguiente, sg[1], Lv]] if siguiente is not None else [])
        segs[i:i + 1], L[i:i + 1] = piezas, [x[2] for x in piezas]
        # si va casi con el de al lado, era su final o su principio: se alarga ese (con su desfase, el medido)
        j = segs.index(pieza)
        for v in (j + 1, j - 1):
            if 0 <= v < len(segs) and pieza in segs and abs(L[v] - nuevo) < MIN_SALTO_VIDEO:
                j = segs.index(pieza)
                segs[v][0 if v > j else 1] = pieza[0 if v > j else 1]
                del segs[j], L[j]
    for i in range(len(segs)):
        for cuantas, a_, b_, *_ in otros(i):
            if cuantas >= 4 and clave((cuantas, a_, b_)) not in rechazados:
                avisos.append(f"{mmss(a_ - 1.5)}-{mmss(b_ + 1.5)} del doblaje: la imagen parece ir ahí con otro "
                              f"desfase ({cuantas} ventanas), conviene comprobarlo")
    # 2) dónde va el salto entre dos tramos de distinto grupo
    for i in range(len(segs) - 1):
        g0, g1 = grupo_de(grupos, L[i]), grupo_de(grupos, L[i + 1])
        if g0 == g1:
            continue
        idx = np.where((T > segs[i][1]) & (T < segs[i + 1][0]))[0]
        uno = [float(T[w]) for w in idx if fiable[w] and va_con(w, g0) and Sn[w, g0] - Sn[w, g1] >= MEJORA_IMAGEN]
        otro = [float(T[w]) for w in idx if fiable[w] and va_con(w, g1) and Sn[w, g1] - Sn[w, g0] >= MEJORA_IMAGEN]
        x0 = max(uno) if uno else segs[i][1]
        x1 = min(otro) if otro else segs[i + 1][0]
        if (not uno and not otro) or (uno and otro and max(uno) > min(otro)) or x1 - x0 < -(L[i + 1] - L[i]) - 1.0:
            continue        # (desordenadas, o no cabría lo que sobra: no se toca)
        if x0 > segs[i][1] + 1.0 or x1 < segs[i + 1][0] - 1.0:
            p(f"Acotado con la imagen: el salto de {L[i + 1] - L[i]:+.2f} s, que podía ir entre {mmss(segs[i][1])} y "
              f"{mmss(segs[i + 1][0])} del doblaje, va entre {mmss(x0)} y {mmss(x1)}")
            segs[i][1], segs[i + 1][0] = x0, x1
    # 3) los tramos que la imagen confirma
    confirmados, n_ok, n_fiables = [], 0, int(fiable.sum())
    for i, sg in enumerate(segs):
        g = grupo_de(grupos, L[i])
        et = [etiqueta(w, g) for w in dentro(sg)]
        ok, total = sum(1 for x in et if x == g), sum(1 for x in et if x != -1)
        n_ok += ok
        if ok >= 5 and ok >= 0.6 * total:
            confirmados.append((sg[0], sg[1]))
    p(f"Comprobación con la imagen: {n_fiables} de {len(T)} ventanas de {VENTANA_IMAGEN:.0f} s se pueden comparar; "
      f"{n_ok} van con el desfase de su tramo")
    return devolver(segs, L, confirmados, avisos)


# Dos huecos seguidos con pocos cambios de plano entre ellos (1.4.19; Becker 1x02 fabricado: al doblaje le faltan 5 s y,
# 17 s después, otros 2,5 en planos largos de una comedia): lo de en medio va a un desfase intermedio que no sale como
# nivel (las ventanas de 20 s del seguimiento lo cruzan, y solo tiene 3 cambios de plano), así que el salto se hacía de
# una vez (+7,3 s en un solo sitio) y esos 17 s iban 5 s adelantados en una parte y 2,5 s tarde en la otra, sin aviso; la
# comprobación con la imagen solo prueba los desfases que ya hay. Junto a cada salto grande se prueba también, con la
# imagen, lo de en medio
INTERMEDIO_SALTO = 1.2       # s: saltos de esto o más (dos grupos de la imagen) entre dos tramos seguidos se miran
INTERMEDIO_ZONA = 40.0       # s a cada lado del salto


def intermedios_con_imagen(segs, L, k, ev, ref, R, p=print):
    """Entre dos tramos seguidos con un salto de INTERMEDIO_SALTO o más, un trozo a un desfase intermedio que no tenían
    los candidatos: cada segundo, VENTANA_IMAGEN s de la imagen (parecidos_imagen) con el desfase de cada tramo y con lo
    de en medio (a más de 0,3 s de los dos), hasta INTERMEDIO_ZONA s a cada lado del salto. Vale con MIN_OTRO_IMAGEN
    ventanas casi seguidas (hasta 3 sin decirlo) en las que lo de en medio encaja MEJORA_IMAGEN mejor que los dos, con el
    mismo desfase (±0,25 s), si además lo confirma la imagen de todo el trozo (confirmado_por_imagen, y mejor que con el
    desfase de los dos tramos) y sus cambios de plano no lo contradicen (no encajan más con el de un tramo). El desfase,
    el de sus cambios de plano si encajan 2 o más, si no el de la imagen. R: rasgos_de.
    Devuelve (tramos, desfases, [(desde, hasta, desfase, ventanas, el de antes, el de después)] de los nuevos)."""
    td, Id, Md, to, Io, Mo = R["td"], R["Id"], R["Md"], R["to"], R["Io"], R["Mo"]
    unicos = ev[np.concatenate([[True], np.diff(ev) > 0.06])] if len(ev) else ev
    segs, L, nuevos, i = [list(s[:2]) + [Li] for s, Li in zip(segs, L)], list(L), [], 0
    medio_v = VENTANA_IMAGEN / 2
    while i < len(segs) - 1:
        La, Lb = L[i], L[i + 1]
        if abs(Lb - La) < INTERMEDIO_SALTO:
            i += 1
            continue
        z0 = max(segs[i][0], segs[i][1] - INTERMEDIO_ZONA)
        z1 = min(segs[i + 1][1], segs[i + 1][0] + INTERMEDIO_ZONA)
        j0, j1 = np.searchsorted(td, [z0, z1])
        m0, m1 = min(La, Lb), max(La, Lb)
        T, S, O = parecidos_imagen(td[j0:j1], Id[j0:j1], Md[j0:j1], to, Io, Mo, k,
                                   [[La, La], [m0 + 0.6, m1 - 0.6], [Lb, Lb]]) if j1 - j0 >= 20 else ([], None, None)
        if len(T) < MIN_OTRO_IMAGEN:
            i += 1
            continue
        Sn = np.where(np.isfinite(S), S, -1.0)
        piso = max(0.3, PISO_IMAGEN * float(np.median(Sn.max(1))))
        dice = (Sn[:, 1] - np.maximum(Sn[:, 0], Sn[:, 2]) >= MEJORA_IMAGEN) & (Sn[:, 1] >= piso)
        mejor, n = None, 0
        while n < len(T):
            if not dice[n]:
                n += 1
                continue
            ws, m, sin = [n], n, 0
            while m + 1 < len(T) and sin < 3:
                m += 1
                if dice[m] and abs(O[m, 1] - float(np.median(O[ws, 1]))) <= 0.25:
                    ws, sin = ws + [m], 0
                else:
                    sin += 1
            if mejor is None or len(ws) > len(mejor):
                mejor = ws
            n = ws[-1] + 1
        if mejor is None or len(mejor) < MIN_OTRO_IMAGEN:
            i += 1
            continue
        Lm = float(np.median(O[mejor, 1]))
        t0, t1 = float(T[mejor[0]]), float(T[mejor[-1]])         # (los centros de la primera y la última ventana)
        conf = confirmado_por_imagen(R, t0, t1, Lm, k)
        otros = [x for x in (parecido_desfase(R, t0, t1, La, k), parecido_desfase(R, t0, t1, Lb, k)) if np.isfinite(x)]
        e = unicos[(unicos >= t0 - medio_v) & (unicos <= t1 + medio_v)]
        # (el desfase exacto antes de mirar si los cambios de plano lo contradicen: la imagen va de dos en dos
        # fotogramas, y a +6,94 no encajaba ninguno de los que encajan a +7,00)
        cerca = [min(ref[np.abs(ref - (t * (1 + k) + Lm)) < 0.12] - t * (1 + k), key=lambda d: abs(d - Lm))
                 for t in e if (np.abs(ref - (t * (1 + k) + Lm)) < 0.12).any()]
        if len(cerca) >= 2:
            Lm = float(np.median(cerca))
        con = lambda Lg: int(encajan_cortes(e, Lg, ref, k).sum()) if len(e) else 0
        if conf is None or conf[0] < max(otros, default=-1.0) + BLOQUE_SOBRE_AZAR or con(Lm) < max(con(La), con(Lb)) \
                or t0 - medio_v <= segs[i][0] + 0.5 or t1 + medio_v >= segs[i + 1][1] - 0.5:
            i += 1
            continue
        segs[i][1] = min(segs[i][1], t0 - medio_v)
        segs[i + 1][0] = max(segs[i + 1][0], t1 + medio_v)
        segs.insert(i + 1, [t0, t1, Lm])
        L.insert(i + 1, Lm)
        nuevos.append((t0, t1, Lm, len(mejor), La, Lb))
        p(f"Con la imagen, entre dos saltos: {mmss(t0)}-{mmss(t1)} del doblaje va a {Lm:+.2f} s, entre el {La:+.2f} y el "
          f"{Lb:+.2f} de los tramos de al lado ({len(mejor)} ventanas lo dicen; {con(Lm)} de sus {len(e)} cambios de "
          "plano encajan)")
        i += 2
    return segs, L, nuevos


def encajan_en_tramo(ev, ref, k, sg):
    """(cambios de plano del doblaje en el tramo [inicio, fin, desfase], cuántos encajan con su desfase)."""
    e = ev[(ev >= sg[0]) & (ev <= sg[1])]
    if not len(e) or len(ref) < 2:
        return len(e), 0
    p_ = e * (1 + k) + sg[2]
    i = np.clip(np.searchsorted(ref, p_), 1, len(ref) - 1)
    return len(e), int((np.minimum(np.abs(ref[i] - p_), np.abs(ref[i - 1] - p_)) < 2.5 * SIGMA).sum())


def sin_encaje(segs, L, ev, ref, k, confirmados=(), p=print, colocados=()):
    """Tramos con otro montaje en el doblaje (Kojak 2x02: el resumen del capítulo anterior, con otras escenas y en otro
    orden): casi ninguno de sus cambios de plano encaja con su desfase (el 7 %, frente al 100 % del resto), que es una
    casualidad, y el castellano quedaba ahí descolocado. Se quitan y su sitio en el resultado va con el audio original.
    Devuelve (tramos, desfases, zonas): cada zona, dict(z0, z1: dónde va en el resultado, en el tiempo del original ya
    a la velocidad del doblaje (si los tramos de al lado van en orden); d0, d1: lo que no se coloca del doblaje; a, b:
    dónde estaba en el doblaje lo que no encaja; n, m: cambios de plano y cuántos encajaban)."""
    calidad = [encajan_en_tramo(ev, ref, k, sg) for sg in segs]
    # lo que encaja un tramo normal: la mediana ponderada por cambios de plano (con la media, el propio tramo malo de
    # 99 cortes la bajaba y el de 26 s al 36 % pasaba por bueno)
    orden = sorted((m / n, n) for n, m in calidad if n)
    acum, medio = 0, 1.0
    for r_, n in orden:
        acum += n
        if acum >= sum(n for _, n in orden) / 2:
            medio = r_
            break
    malos = [i for i, (n, m) in enumerate(calidad) if n >= 8 and m / n < min(0.4, 0.5 * medio)]
    # (los que la imagen confirma no son otro montaje: Kojak 4x10, 33:04, encajaban 8 de 21 cambios de plano por un
    # fundido y la imagen iba con su desfase de principio a fin; eran 68 s de inglés)
    # (confirmado: la mitad o más del tramo, que puede haber cambiado desde que se confirmó; o un trozo colocado con la
    # imagen con su mismo desfase dentro de él: colocados [(desde, hasta, desfase)])
    confirma = lambda sg: (any(min(b, sg[1]) - max(a, sg[0]) >= 0.5 * (sg[1] - sg[0]) for a, b in confirmados) or
                           any(min(b, sg[1]) - max(a, sg[0]) >= 0.8 * (b - a) and abs(Lg - sg[2]) < 0.3
                               for a, b, Lg in colocados))
    for i in [i for i in malos if confirma(segs[i])]:
        p(f"Comprobado con la imagen: {mmss(segs[i][0])}-{mmss(segs[i][1])} del doblaje solo encaja "
          f"{calidad[i][1]} de sus {calidad[i][0]} cambios de plano, pero su imagen va con ese desfase: no es otro montaje")
        malos.remove(i)
    if not malos or len(malos) == len(segs):
        return segs, L, []
    buenos = [i for i in range(len(segs)) if i not in malos]
    zonas, i = [], 0
    while i < len(malos):
        j = i
        while j + 1 < len(malos) and malos[j + 1] == malos[j] + 1:
            j += 1
        a_, b_ = malos[i], malos[j]
        ant = max((x for x in buenos if x < a_), default=None)
        sig = min((x for x in buenos if x > b_), default=None)
        # (d0, d1: lo que no se coloca del doblaje, del último cambio de plano que encaja antes al primero después)
        zonas.append(dict(z0=segs[ant][1] * (1 + k) + L[ant] if ant is not None else 0.0,
                          z1=segs[sig][0] * (1 + k) + L[sig] if sig is not None else float("inf"),
                          d0=segs[ant][1] if ant is not None else 0.0,
                          d1=segs[sig][0] if sig is not None else float("inf"),
                          a=segs[a_][0], b=segs[b_][1], n=sum(calidad[x][0] for x in range(a_, b_ + 1)),
                          m=sum(calidad[x][1] for x in range(a_, b_ + 1))))
        i = j + 1
    return [segs[x] for x in buenos], [L[x] for x in buenos], zonas


# Bloques en otro orden (Top Dog, 15-11-2026: el doblaje tiene escenas en otro orden que el original; una película de
# 93 min con unas pocas escenas movidas acabó con 10 min en inglés y 401 s de castellano bueno quitados). El seguimiento
# solo busca cerca del desfase de al lado: en lo que queda sin tramo, o en un tramo con una tanda de cambios de plano que
# no encajan, se busca en todo el original. Los desfases que más se repiten entre esos cambios de plano y todos los del
# original; vale el que hace encajar la tanda más larga de seguidos, y solo si el contenido de la imagen lo confirma: con
# tan pocos cambios de plano, alguno de los miles de desfases posibles encaja por casualidad (en Top Dog, -1512 s o
# +2442 s con 6-8 cambios de plano, que la imagen dejaba en 0,06-0,16; los de verdad, 0,34-0,80)
BLOQUE_MIN_S = 8.0          # s: lo que queda sin tramo, o lo que no encaja dentro de uno, más corto no se mira
BLOQUE_MIN_CORTES = 3       # cambios de plano que encajan en la tanda (el 70 % de los de la tanda, como mínimo):
                            # con la imagen confirmándolo bastan 3 (Top Dog, 54:55 del doblaje: 10 s a -273,2)
BLOQUE_IMAGEN = 0.25        # parecido de la imagen con ese desfase (parecido_desfase)...
BLOQUE_SOBRE_AZAR = 0.10    # ...y sobre el mejor de unos desfases de control, sin nada que ver con él
BLOQUE_AZAR = (-23.7, -11.3, 7.9, 17.1)     # s: esos desfases de control, respecto al candidato
BLOQUE_SOLAPE = 2.0         # s: un candidato que pondría más que esto encima de un tramo (repetiría metraje) no vale
BORDE_PLANO = 0.35          # parecido de la imagen para que un plano suelto vaya con un desfase (etiqueta_plano)
RESTO_BLOQUE = 30.0         # s de lo que queda de un tramo junto a un bloque que se repasan plano a plano


def encajan_cortes(t, Lg, ref, k):
    """Qué cambios de plano t del doblaje encajan con uno del original (ref) con el desfase Lg."""
    x = np.asarray(t) * (1 + k) + Lg
    i = np.clip(np.searchsorted(ref, x), 1, len(ref) - 1)
    return np.minimum(np.abs(ref[i] - x), np.abs(ref[i - 1] - x)) < 2.5 * SIGMA


def encajes_firmes(m):
    """Los índices de los encajes firmes de m (array de bool): los que tienen otro al lado (uno suelto puede ser
    casualidad: Top Dog, 51:22 del doblaje, 90 s después del último firme de su tramo)."""
    return [j for j in range(len(m)) if m[j] and ((j and m[j - 1]) or (j + 1 < len(m) and m[j + 1]))]


def ocupado(sg, unicos, ref, k, ultimo_plano=False):
    """[(desde, hasta)] del original que ocupa el tramo [inicio, fin, desfase]: sus tandas de encajes firmes (entre dos
    firmes seguidos con BLOQUE_MIN_S s o más sin ninguno, otra tanda: lo de en medio puede ser otra cosa). Sin dos
    firmes, el tramo entero si sus cambios de plano no lo contradicen (la mitad o más encajan, o no tiene: un trozo
    colocado con la imagen), y si no, nada: no está confirmado (Top Dog, la cabecera del doblaje: 3:43 min con casi nada
    que encajara tapaba los bloques de verdad que hay dentro). ultimo_plano: con el plano que sigue al último encaje de
    cada tanda, hasta el siguiente cambio de plano (para ver si cabe algo a su lado: bordes_con_imagen)."""
    e = unicos[(unicos >= sg[0]) & (unicos <= sg[1])]
    m = encajan_cortes(e, sg[2], ref, k) if len(e) else np.zeros(0, bool)
    f = encajes_firmes(m)
    if len(f) < 2:
        return [(sg[0] * (1 + k) + sg[2], sg[1] * (1 + k) + sg[2])] if not len(e) or m.mean() >= 0.5 else []
    out = [[e[f[0]], e[f[0]]]]
    for j in f[1:]:
        if e[j] - out[-1][1] >= BLOQUE_MIN_S:
            out.append([e[j], e[j]])
        else:
            out[-1][1] = e[j]
    for r in out if ultimo_plano else ():
        sig = unicos[np.searchsorted(unicos, r[1], "right"):][:1]
        if len(sig) and sig[0] - r[1] <= BLOQUE_MIN_S:
            r[1] = sig[0]
    return [(float(a) * (1 + k) + sg[2], float(b) * (1 + k) + sg[2]) for a, b in out]


def solapa(o0, o1, tramos, unicos, ref, k, salvo=(), ultimo_plano=False, R=None, Lg=None):
    """Lo más que el trozo [o0, o1] del original pisa lo que ocupa alguno de los tramos (ocupado), salvo los de
    `salvo` (índices). Con R (rasgos_de) y Lg (el desfase del trozo), lo pisado que la imagen da al trozo y no al tramo
    no cuenta: dos cambios de plano que encajan de casualidad en el borde de un tramo (en un trecho del original con
    veinte cortes en 5 s) le hacían «ocupar» lo que era de un bloque en otro orden, y el bloque no se colocaba (prueba
    recorte_tv: 5 s pisados de 28; ahí la imagen da 0,06 al tramo y 0,88 al bloque)."""
    pisa = []
    for j, sg in enumerate(tramos):
        for x, y in (ocupado(sg, unicos, ref, k, ultimo_plano) if j not in salvo else ()):
            a, b = max(o0, x), min(o1, y)
            if b - a > BLOQUE_SOLAPE and R is not None and Lg is not None:
                suyo = parecido_desfase(R, (a - sg[2]) / (1 + k), (b - sg[2]) / (1 + k), sg[2], k)
                mio = parecido_desfase(R, (a - Lg) / (1 + k), (b - Lg) / (1 + k), Lg, k)
                if np.isfinite(suyo) and np.isfinite(mio) and suyo < BLOQUE_IMAGEN <= mio and \
                        mio >= suyo + BLOQUE_SOBRE_AZAR:
                    continue
            pisa.append(b - a)
    return max(pisa, default=0.0)


def tanda_encajes(m, densidad=0.7):
    """La tanda con más encajes (m: array de bool) en la que al menos `densidad` de sus elementos encajan: (primero,
    último, encajes) o None. (Lo mismo que en repasar_huecos, sin el doble bucle: con cientos de cambios de plano.)"""
    idx, mejor = np.where(m)[0], None
    for p0 in range(len(idx)):
        n = np.arange(1, len(idx) - p0 + 1)
        ok = np.where(n / (idx[p0:] - idx[p0] + 1) >= densidad)[0]
        if len(ok) and (mejor is None or ok[-1] + 1 > mejor[2]):
            mejor = (int(idx[p0]), int(idx[p0 + ok[-1]]), int(ok[-1] + 1))
    return mejor


def rasgos_de(imagen):
    """Los rasgos de imagen (rasgos_imagen, uno de cada dos fotogramas, como en revisar_con_imagen) de los dos vídeos:
    dict(td, Id, Md: tiempos, imagen y movimiento del doblaje; to, Io, Mo: los del original; md, mo: (tiempos,
    miniaturas) de todos los fotogramas de cada uno; zd, zo: su zona con imagen (zona_imagen))."""
    (td, xd), (to, xo) = imagen
    zd, zo = zona_imagen(xd[::2]), RECORTE_ORIGINAL or zona_imagen(xo[::2])
    Id, Md = rasgos_imagen(xd[::2], zd, t=td[::2])
    Io, Mo = rasgos_imagen(xo[::2], zo, t=to[::2])
    return dict(td=np.asarray(td[::2]), Id=Id, Md=Md, to=np.asarray(to[::2]), Io=Io, Mo=Mo, md=(np.asarray(td), xd),
                mo=(np.asarray(to), xo), zd=zd, zo=zo)


def parecido_desfase(R, t0, t1, Lg, k=0.0, busca=0.3, con_desfase=False, minimo=6):
    """Parecido medio (la imagen y su movimiento, como en parecidos_imagen) de los fotogramas del doblaje entre t0 y t1
    con los del original en t * (1 + k) + Lg, con el mejor desfase común en ±busca (sin salirse del original); nan si
    no hay con qué comparar (menos de `minimo` fotogramas, o no cabe en el original). R: rasgos_de. con_desfase:
    (parecido, el mejor desfase)."""
    td, Id, Md, to, Io, Mo = R["td"], R["Id"], R["Md"], R["to"], R["Io"], R["Mo"]
    nada = (float("nan"), Lg) if con_desfase else float("nan")
    i0, i1 = np.searchsorted(td, [t0, t1])
    if i1 - i0 < minimo:
        return nada
    x = td[i0:i1] * (1 + k)
    # (el barrido, solo lo que cabe en el original: con ±busca entero, un trozo del principio con desfase ~0 se salía y
    # nada del principio ni del final del episodio se podía confirmar con la imagen; en una versión recortada fabricada
    # con Xena 6x10, sus 8 primeros segundos iban con el audio original, como en El traje nuevo del emperador)
    d0, d1 = max(-busca, float(to[0]) - (x[0] + Lg)), min(busca, float(to[-1]) - (x[-1] + Lg))
    if d0 > d1 + 1e-9:
        return nada
    paso = float(np.median(np.diff(to)))
    Di, Dm = np.asarray(Id[i0:i1], np.float32), np.asarray(Md[i0:i1], np.float32)
    qd_ = quietos(Dm)
    mejor, donde = -1.0, Lg
    for dL in (np.arange(-busca, busca + paso / 2, paso) if (d0, d1) == (-busca, busca) else
               np.arange(d0, d1 + paso / 2, paso)):
        y = x + Lg + dL
        j = np.clip(np.searchsorted(to, y), 1, len(to) - 1)
        j = np.where(np.abs(to[j - 1] - y) < np.abs(to[j] - y), j - 1, j)
        Mo_ = np.asarray(Mo[j], np.float32)
        s = parecido_par((Di * np.asarray(Io[j], np.float32)).sum(1), (Dm * Mo_).sum(1), qd_, quietos(Mo_))
        if float(s.mean()) > mejor:
            mejor, donde = float(s.mean()), Lg + float(dL)
    return (mejor, donde) if con_desfase else mejor


def confirmado_por_imagen(rasgos, t0, t1, Lg, k=0.0):
    """(parecido con el desfase Lg, el mejor de los de control) si la imagen lo confirma (BLOQUE_IMAGEN, sobre el azar
    BLOQUE_SOBRE_AZAR), o None."""
    s = parecido_desfase(rasgos, t0, t1, Lg, k)
    if not np.isfinite(s) or s < BLOQUE_IMAGEN:
        return None
    azar = [parecido_desfase(rasgos, t0, t1, Lg + d, k) for d in BLOQUE_AZAR]
    azar = max([a for a in azar if np.isfinite(a)], default=0.0)
    return (s, azar) if s >= azar + BLOQUE_SOBRE_AZAR else None


def planos_de(a, b, unicos, largo=3.0):
    """Los bordes de los planos del doblaje entre a y b (sus cambios de plano), con los planos de más de `largo` s
    partidos en trozos iguales que no pasen de eso: en una escena oscura la lectura de los cambios de plano se salta
    algunos, y un «plano» de 11 s mezclaba varios y no se parecía a nada (Top Dog en 25 fps, 62:00-62:12)."""
    cs = [a] + [float(c) for c in unicos if a + 0.05 < c < b - 0.05] + [b]
    out = [cs[0]]
    for x, y in zip(cs, cs[1:]):
        n = int(np.ceil((y - x) / largo - 1e-9))
        out += [x + (y - x) * q / n for q in range(1, n)] + [y]
    return out


def etiqueta_plano(R, s0, s1, cands, k=0.0, con_valor=False):
    """Con qué desfase de cands va la imagen del plano [s0, s1] del doblaje: el índice del que la confirma (BORDE_PLANO
    o más, y BLOQUE_SOBRE_AZAR sobre el mejor de los de control y sobre los demás candidatos a más de 0,3 s), None si
    ninguno, u «oscuro» si apenas tiene imagen (sin contraste, PIEZA_CONTRASTE, o demasiado corto para medirlo). Un plano
    suelto se parece por casualidad más que un bloque: en Top Dog, un pasillo oscuro daba 0,25 con unos créditos que
    no tenían nada que ver (0,20 al azar), y los planos de verdad, 0,43-0,70. con_valor: (eso, el mejor parecido, el
    parecido con cada candidato)."""
    tf, xf = R["md"]
    j0, j1 = np.searchsorted(tf, [s0, s1])
    vs = []
    sale = (lambda e, v=float("nan"): (e, v, vs)) if con_valor else (lambda e, v=None: e)
    if j1 - j0 < 3:
        return sale("oscuro")
    con = float(np.mean([np.asarray(xf[j], np.float32).std() for j in range(j0, j1, max(1, (j1 - j0) // 20))]))
    if con < PIEZA_CONTRASTE:
        return sale("oscuro")
    v = [parecido_desfase(R, s0, s1, c, k, busca=0.12, minimo=3) for c in cands]
    vs[:] = [x if np.isfinite(x) else -1.0 for x in v]
    if not any(np.isfinite(x) for x in v):
        return sale("oscuro")
    b = int(np.nanargmax(v))
    otros = [x for c, x in zip(cands, v) if abs(c - cands[b]) > 0.3 and np.isfinite(x)]
    if v[b] < BORDE_PLANO or v[b] < max(otros, default=-1.0) + BLOQUE_SOBRE_AZAR:
        return sale(None, v[b])
    azar = [parecido_desfase(R, s0, s1, cands[b] + d, k, busca=0.12, minimo=3) for d in BLOQUE_AZAR]
    return sale(b if v[b] >= max([x for x in azar if np.isfinite(x)], default=0.0) + BLOQUE_SOBRE_AZAR else None, v[b])


def candidatos_lejos(e, ref, k, n=40):
    """Los n desfases (en todo el original) que más se repiten entre los cambios de plano e del doblaje y los del original
    (de 0,1 s en 0,1 s como poco): [(desfase afinado, primer y último cambio de plano de la tanda, encajes, cambios de
    plano de la tanda)] de los que hacen encajar una tanda de BLOQUE_MIN_CORTES o más (tanda_encajes)."""
    if len(e) < BLOQUE_MIN_CORTES or len(ref) < 2:
        return []
    difs = (ref[None, :] - e[:, None] * (1 + k)).ravel()
    h, bb = np.histogram(difs, bins=np.arange(difs.min(), difs.max() + 0.08, 0.04))
    out, vistos = [], []
    for Lg in bb[np.argsort(h, kind="stable")[::-1][:n]] + 0.02:
        if any(abs(Lg - v) < 0.1 for v in vistos):
            continue
        vistos.append(Lg)
        x = e * (1 + k) + Lg
        i = np.clip(np.searchsorted(ref, x), 1, len(ref) - 1)
        m = np.minimum(np.abs(ref[i] - x), np.abs(ref[i - 1] - x)) < 2.5 * SIGMA
        r = tanda_encajes(m)
        if not r or r[2] < BLOQUE_MIN_CORTES:
            continue
        sel = e[r[0]:r[1] + 1][m[r[0]:r[1] + 1]]
        Lf = float(np.median([min(ref[np.abs(ref - (t * (1 + k) + Lg)) < 0.1] - t * (1 + k), key=lambda d: abs(d - Lg))
                              for t in sel]))
        out.append((Lf, float(e[r[0]]), float(e[r[1]]), int(r[2]), int(r[1] - r[0] + 1)))
    return out


def bloques_lejanos(segs, L, ev, ref, k, rasgos, p=print):
    """Bloques del doblaje que en el original van en otro sitio (lo de arriba). Donde buscar: lo que queda entre dos
    tramos (y antes del primero y después del último) sin los cambios de plano que encajan con los de al lado, y dentro de
    un tramo, lo que hay entre dos encajes firmes (dos seguidos) si son BLOQUE_MIN_S s y 6 cambios de plano o más. De
    lo que haya, el candidato confirmado por la imagen que más cambios de plano encaja; y se vuelve a buscar a cada lado.
    Devuelve (tramos, desfases, [(desde, hasta, desfase, encajes, parecido, azar)] de los bloques nuevos, restos)."""
    if rasgos is None or not len(ev) or len(ref) < 2:
        return segs, L, [], []
    unicos = ev[np.concatenate([[True], np.diff(ev) > 0.06])]     # sin los dobles de un fundido

    encajan = lambda t, Lg: encajan_cortes(t, Lg, ref, k)
    segs, L = [list(s[:2]) + [Li] for s, Li in zip(segs, L)], list(L)

    def buscar(e, nivel=0):
        if len(e) < BLOQUE_MIN_CORTES or nivel > 12:
            return []
        mejor = None
        for Lg, t0, t1, n, tot in candidatos_lejos(e, ref, k):
            o0, o1 = t0 * (1 + k) + Lg, t1 * (1 + k) + Lg
            if solapa(o0, o1, segs + nuevos, unicos, ref, k, R=rasgos, Lg=Lg) > BLOQUE_SOLAPE:
                continue        # (pondría encima de lo que ya va: repetiría metraje)
            if mejor is not None and (n, 1.0) <= (mejor[3], mejor[4]):
                continue        # (no puede ganar: no hace falta mirarlo con la imagen)
            conf = confirmado_por_imagen(rasgos, t0, t1, Lg, k)
            if conf and (mejor is None or (n, conf[0]) > (mejor[3], mejor[4])):
                mejor = (t0, t1, Lg, n, conf[0], conf[1])
        if mejor is None:
            return []
        nuevos.append([mejor[0], mejor[1], mejor[2]])
        return buscar(e[e < mejor[0]], nivel + 1) + [mejor] + buscar(e[e > mejor[1]], nivel + 1)

    hallados, restos = [], []
    for _ in range(3):          # (con tramos nuevos, lo de al lado cambia: otra vuelta, hasta que no salga nada)
        regiones = []           # (desde, hasta, cambios de plano)
        for i in range(len(segs) + 1):
            a = segs[i - 1][1] if i else -np.inf
            b = segs[i][0] if i < len(segs) else np.inf
            e = unicos[(unicos > a + 0.1) & (unicos < b - 0.1)]
            for j in (i - 1, i):
                if 0 <= j < len(segs) and len(e):
                    e = e[~encajan(e, L[j])]
            if len(e) >= BLOQUE_MIN_CORTES and min(b, unicos[-1]) - max(a, unicos[0]) >= BLOQUE_MIN_S:
                regiones.append(e)
        for i, sg in enumerate(segs):
            e = unicos[(unicos >= sg[0]) & (unicos <= sg[1])]
            m = encajan(e, L[i])
            f = encajes_firmes(m)
            for j0, j1 in zip([-1] + f, f + [len(e)]):
                trozo = e[j0 + 1:j1]
                if len(trozo) >= 6 and trozo[-1] - trozo[0] >= BLOQUE_MIN_S:
                    regiones.append(trozo)
        nuevos = []
        vuelta = [b for e in regiones for b in buscar(e)]
        if not vuelta:
            break
        hallados += vuelta
        # los bloques, como tramos: en un hueco, entre los de al lado; dentro de un tramo, partiéndolo (lo de cada lado,
        # hasta su último cambio de plano que encaja)
        for t0, t1, Lg, *_ in sorted(vuelta):
            i = next((i for i, sg in enumerate(segs) if sg[0] <= t0 and t1 <= sg[1]), None)
            if i is None:
                pos = sum(1 for sg in segs if sg[0] < t0)
                segs.insert(pos, [t0, t1, Lg])
                L.insert(pos, Lg)
                continue
            sg, Li = segs[i], L[i]
            e = unicos[(unicos >= sg[0]) & (unicos <= sg[1])]
            m = encajan(e, Li)
            izq, der = e[(e < t0) & m], e[(e > t1) & m]
            piezas = ([[sg[0], float(izq[-1]), Li]] if len(izq) else []) + [[t0, t1, Lg]] + \
                     ([[float(der[0]), sg[1], Li]] if len(der) else [])
            segs[i:i + 1] = piezas
            L[i:i + 1] = [x[2] for x in piezas]
            # lo que queda del tramo junto al bloque (hasta RESTO_BLOQUE s): su desfase puede ser de casualidad (el
            # seguimiento juntaba dos bloques cambiados en un tramo a +0,92 s); piezas_por_imagen lo repasa
            if len(izq):
                restos.append((max(sg[0], float(izq[-1]) - RESTO_BLOQUE), float(izq[-1])))
            if len(der):
                restos.append((float(der[0]), min(sg[1], float(der[0]) + RESTO_BLOQUE)))
    if hallados:
        # lo que queda de un tramo partido por los bloques puede quedarse con un desfase de casualidad y poner en el
        # original metraje que ya ocupa otro tramo mucho más firme (versión recortada fabricada con Xena 6x10: el
        # seguimiento juntó tres trozos en un tramo a -15,44 s; quedaron 3,8 s con 2 cambios de plano que encajaban
        # por casualidad encima del bloque de -44, con 11, y al montar se pisaban: 13,6 s de castellano con el audio
        # original). Fuera: sin tramo, lo deciden lo de al lado y la imagen
        def firmeza(sg, Li):
            e = unicos[(unicos >= sg[0]) & (unicos <= sg[1])]
            return int(encajan(e, Li).sum()) if len(e) else 0
        quitar = set()
        for i, sg in enumerate(segs):
            o0, o1 = sg[0] * (1 + k) + L[i], sg[1] * (1 + k) + L[i]
            for j, sj in enumerate(segs):
                if j == i or j in quitar:
                    continue
                q0, q1 = sj[0] * (1 + k) + L[j], sj[1] * (1 + k) + L[j]
                comun = min(o1, q1) - max(o0, q0)
                if comun > BLOQUE_SOLAPE and comun >= 0.5 * (o1 - o0) and \
                        firmeza(sj, L[j]) >= max(2 * firmeza(sg, L[i]), BLOQUE_MIN_CORTES):
                    quitar.add(i)
                    break
        for i in sorted(quitar):
            p(f"Repaso: {mmss(segs[i][0])}-{mmss(segs[i][1])} del doblaje iba a {L[i]:+.2f} s, pero ese trozo del "
              "original ya lo ocupa otro tramo con muchos más cambios de plano que encajan (repetiría metraje); se queda "
              "sin tramo")
        hallados = [h for h in hallados if not any(abs(h[0] - segs[i][0]) < 1e-6 and abs(h[1] - segs[i][1]) < 1e-6
                                                    for i in quitar)]
        segs, L = [sg for i, sg in enumerate(segs) if i not in quitar], [x for i, x in enumerate(L) if i not in quitar]
    # un bloque que en el original cae entre los tramos de al lado, en orden, es lo que queda tras un recorte (a la RAW
    # le faltan escenas): no es otro orden ni hay que revisarlo (versión recortada: tres «bloques en otro orden» y siete
    # avisos donde todo iba en orden)
    marcados = []
    for t0, t1, Lg, n, s, azar in hallados:
        i = next((i for i, sg in enumerate(segs) if abs(sg[0] - t0) < 1e-6 and abs(sg[1] - t1) < 1e-6), None)
        o0, o1 = t0 * (1 + k) + Lg, t1 * (1 + k) + Lg
        en_orden = i is not None and (i == 0 or segs[i - 1][1] * (1 + k) + L[i - 1] <= o0 + MAX_RETROCESO) and \
            (i == len(segs) - 1 or o1 <= segs[i + 1][0] * (1 + k) + L[i + 1] + MAX_RETROCESO)
        marcados.append((t0, t1, Lg, n, s, azar, en_orden))
        p((f"Tramo tras un recorte: {mmss(t0)}-{mmss(t1)} del doblaje va en {mmss(o0)} del original (lo que hay entre "
           "los tramos de al lado, en orden; " if en_orden else
           f"Bloque en otro orden: {mmss(t0)}-{mmss(t1)} del doblaje va en {mmss(o0)} del original (")
          + f"{Lg:+.2f} s; encajan {n} cambios de plano seguidos y la imagen lo confirma: parecido {s:.2f}, al azar "
            f"{azar:.2f})")
    return segs, L, sorted(marcados), restos


# Trozos sin cambios de plano que encajen (Top Dog: la cabecera del doblaje, reeditada, con planos del original en otro
# orden; los créditos que el doblaje pone 23 min más tarde): cada PIEZA_PASO s, el fotograma del doblaje se busca entre
# todos los del original; donde PIEZA_SEGUIDOS o más casi seguidos encuentran el suyo con el mismo desfase, ahí va un
# trozo, si el contenido de la imagen lo confirma como a los bloques (confirmado_por_imagen)
PIEZA_PASO = 0.5           # s entre fotogramas del doblaje que se buscan
PIEZA_CONTRASTE = 8.0      # desviación típica mínima (gris de 0 a 255) de un fotograma para buscarlo: los negros y los
                           # fundidos se parecen a cualquier cosa
PIEZA_PARECIDO = 0.7       # parecido de la imagen (sin el movimiento) para que un fotograma del original sea candidato
PIEZA_SEGUIDOS = 4         # fotogramas buscados (casi: hasta 2 sin nada en medio) con el mismo desfase (±0,1 s)
PIEZA_UNIR = 3.0           # s: dos tandas seguidas con el mismo desfase y esto o menos entre ellas, en una
BORDE_DUDOSO = 3.0         # s: entre dos bloques en otro orden, lo que la imagen no sabe de cuál es sigue con uno si es
                           # así de corto (la cola de un fundido) o cabe justo en lo que queda libre del original a su
                           # lado; si no, no se coloca (Top Dog, 24:18-24:27 del doblaje: un plano de un edificio que el
                           # original no tiene ahí, donde van unos créditos sobre negro)
PIEZA_MIN_S = 4.0          # s: un trozo más corto solo vale con 3 cambios de plano o más que encajen (en Top Dog, los
                           # créditos del final, que pasan a otra velocidad, daban trozos de 2-3,5 s con el desfase
                           # cambiando poco a poco)


def mas_parecidos(R, ts, k, top=3):
    """Para cada instante ts del doblaje con contraste (PIEZA_CONTRASTE), los `top` fotogramas del original más
    parecidos en imagen (de R, rasgos_de): [(t, [(desfase, parecido)])], en orden, con [] en los que no se buscan. El
    original va en float32 por bloques (multiplicar en float16 es muy lento) y los instantes de 512 en 512."""
    td, Id, to, Io = R["td"], R["Id"], R["to"], R["Io"]
    tf, xf = R["md"]
    out, buscar = [(float(t), []) for t in ts], []
    for n, t in enumerate(ts):
        j = int(np.clip(np.searchsorted(tf, t), 0, len(tf) - 1))
        if float(np.asarray(xf[j], np.float32).std()) >= PIEZA_CONTRASTE:
            buscar.append((n, int(np.clip(np.searchsorted(td, t), 0, len(td) - 1))))
    if not buscar:
        return out
    Q = np.asarray(Id[[i for _, i in buscar]], np.float32)
    mejor_s = np.full((len(Q), top), -2.0, np.float32)
    mejor_j = np.zeros((len(Q), top), np.int64)
    for c0 in range(0, len(Io), 20000):
        C = np.asarray(Io[c0:c0 + 20000], np.float32)
        for q0 in range(0, len(Q), 512):
            S = Q[q0:q0 + 512] @ C.T
            tk = min(top, S.shape[1])
            j = np.argpartition(-S, tk - 1, axis=1)[:, :tk]
            s = np.take_along_axis(S, j, 1)
            ss = np.concatenate([mejor_s[q0:q0 + 512], s], 1)
            jj = np.concatenate([mejor_j[q0:q0 + 512], j + c0], 1)
            o = np.argsort(-ss, 1)[:, :top]
            mejor_s[q0:q0 + 512], mejor_j[q0:q0 + 512] = np.take_along_axis(ss, o, 1), np.take_along_axis(jj, o, 1)
    for (n, i), s_, j_ in zip(buscar, mejor_s, mejor_j):
        out[n] = (out[n][0], [(float(to[j] - td[i] * (1 + k)), float(s)) for s, j in zip(s_, j_)
                              if s >= PIEZA_PARECIDO])
    return out


def piezas_por_imagen(segs, L, ev, ref, k, R, p=print, restos=()):
    """Lo que queda sin colocar (como en bloques_lejanos: entre tramos, y dentro de un tramo lo que hay entre dos
    encajes firmes; aquí desde BLOQUE_MIN_S s aunque no tenga cambios de plano), con mas_parecidos: tandas de
    PIEZA_SEGUIDOS o más con el mismo desfase (las seguidas con el mismo desfase y PIEZA_UNIR s o menos entre ellas, en
    una: en Top Dog, 19:06-19:18 del doblaje salía partido en dos y lo de en medio se quedaba con el desfase de su tramo,
    que no era), confirmadas por la imagen (confirmado_por_imagen, y mejor que con el desfase de los tramos de al lado) y
    sin poner nada encima de lo que ya va (BLOQUE_SOLAPE); el desfase, el de sus cambios de plano si encajan 3 o más, si
    no el de la imagen (y si no tiene, PIEZA_MIN_S s o más). Una tanda con el desfase de su tramo (o del de al lado, en un
    hueco) no es un trozo nuevo: lo confirma (o lo alarga hasta ahí).
    Dentro de un tramo que sus cambios de plano contradicen (6 o más y menos del 40 % encajan), lo que no se ha colocado
    ni confirmado y la imagen tampoco confirma con su desfase sale del tramo y no se coloca (zona, como en sin_encaje: en
    Top Dog, los restos de la cabecera, entre los trozos colocados, se quedaban con el desfase del tramo, que no era).
    restos: [(desde, hasta)] del doblaje de lo que queda de un tramo junto a un bloque (bloques_lejanos): se repasan
    también plano a plano, pero solo para pasar planos al desfase de al lado si su imagen lo confirma (nada sale).
    Devuelve (tramos, desfases, [(desde, hasta, desfase, muestras, parecido, azar)] de los trozos nuevos, zonas)."""
    if R is None or not len(ev) or len(ref) < 2:
        return segs, L, [], []
    unicos = ev[np.concatenate([[True], np.diff(ev) > 0.06])]
    td = R["td"]
    encajan = lambda t, Lg: encajan_cortes(t, Lg, ref, k)
    segs, L = [list(s[:2]) + [Li] for s, Li in zip(segs, L)], list(L)
    regiones = []           # (desde, hasta, desfase del tramo que la contiene o None, sus cambios de plano lo contradicen)
    for i in range(len(segs) + 1):
        a = segs[i - 1][1] if i else float(td[0])
        b = segs[i][0] if i < len(segs) else float(td[-1])
        if b - a >= BLOQUE_MIN_S:
            regiones.append((a, b, None, False))
    for i, sg in enumerate(segs):
        e = unicos[(unicos >= sg[0]) & (unicos <= sg[1])]
        m = encajan(e, L[i])
        f = encajes_firmes(m)
        bordes = [sg[0]] + [float(e[j]) for j in f] + [sg[1]]
        for a, b in zip(bordes, bordes[1:]):
            dentro = (e > a + 0.05) & (e < b - 0.05)
            if b - a >= BLOQUE_MIN_S and dentro.sum() >= 1:
                regiones.append((a, b, L[i], bool(dentro.sum() >= 6 and m[dentro].mean() < 0.4)))
    for a, b in restos:         # (con los tramos de ahora: puede haberse partido otra vez)
        for j, sg in enumerate(segs):
            if min(b, sg[1]) - max(a, sg[0]) > 0.3:
                regiones.append((max(a, sg[0]), min(b, sg[1]), L[j], "mover"))
    # lo de antes del primer tramo (y después del último, si ese va en otro orden que el de antes) iría con él sin
    # nada que lo confirme: lo que tenga imagen y no se parezca nada a la de ahí, no (en Top Dog, los créditos propios
    # del doblaje; con un bloque en otro orden al principio, iban encima de otra escena)
    if segs and segs[0][0] - float(td[0]) >= 1.0:
        regiones.append((float(td[0]), segs[0][0], L[0], "extremo"))
    if len(segs) > 1 and float(td[-1]) - segs[-1][1] >= 1.0 and \
            segs[-1][0] * (1 + k) + L[-1] < segs[-2][1] * (1 + k) + L[-2] - MAX_RETROCESO:
        regiones.append((segs[-1][1], float(td[-1]), L[-1], "extremo"))
    if not regiones:
        return segs, L, [], []
    ts = np.concatenate([np.arange(a + PIEZA_PASO / 2, b, PIEZA_PASO) for a, b, *_ in regiones])
    cand = dict(mas_parecidos(R, ts, k))
    hallados, cubiertos = [], []        # cubiertos: (desde, hasta) del doblaje ya colocados o confirmados
    con_piezas = set()                  # regiones donde se ha colocado algún trozo
    for n_r, (a, b, Li, _) in enumerate(regiones):
        muestras = [(t, cand.get(float(t), [])) for t in np.arange(a + PIEZA_PASO / 2, b, PIEZA_PASO)]
        tandas, j = [], 0
        while j < len(muestras):
            mejor = None
            for d, _ in muestras[j][1]:
                n, fin = 1, j
                for q in range(j + 1, len(muestras)):
                    if any(abs(d2 - d) <= 0.1 for d2, _ in muestras[q][1]):
                        n, fin = n + 1, q
                    elif q - fin > 2:
                        break
                if n >= PIEZA_SEGUIDOS and (mejor is None or n > mejor[3]):
                    mejor = (muestras[j][0] - PIEZA_PASO / 2, muestras[fin][0] + PIEZA_PASO / 2, d, n, fin)
            if mejor:
                tandas.append(mejor[:4])
                j = mejor[4] + 1
            else:
                j += 1
        unidas = []
        for t0, t1, d, n in tandas:
            if unidas and abs(d - unidas[-1][2]) <= 0.1 and t0 - unidas[-1][1] <= PIEZA_UNIR:
                u = unidas[-1]
                unidas[-1] = (u[0], t1, (u[2] * u[3] + d * n) / (u[3] + n), u[3] + n)
            else:
                unidas.append((t0, t1, d, n))
        for t0, t1, d, n in unidas:
            i = next((i for i, sg in enumerate(segs) if sg[0] <= t0 and t1 <= sg[1]), None)
            pos = sum(1 for sg in segs if sg[0] < t0)
            if i is None:           # (en un hueco: sin meterse en los tramos de al lado)
                t0 = max(t0, segs[pos - 1][1]) if pos else t0
                t1 = min(t1, segs[pos][0]) if pos < len(segs) else t1
                if t1 - t0 < 0.5:
                    continue
            vecinos = [i] if i is not None else [j for j in (pos - 1, pos) if 0 <= j < len(segs)]
            igual = next((j for j in vecinos if abs(d - L[j]) <= 0.3), None)
            if igual is not None:
                # con el desfase de su tramo (o del de al lado): lo confirma; en un hueco, el de al lado llega hasta ahí
                if confirmado_por_imagen(R, t0, t1, L[igual], k):
                    cubiertos.append((t0, t1))
                    if i is None:
                        if igual == pos - 1:
                            segs[igual][1] = max(segs[igual][1], t1)
                        else:
                            segs[igual][0] = min(segs[igual][0], t0)
                continue
            o0, o1 = t0 * (1 + k) + d, t1 * (1 + k) + d
            if solapa(o0, o1, segs, unicos, ref, k, R=R, Lg=d) > BLOQUE_SOLAPE:
                continue
            conf = confirmado_por_imagen(R, t0, t1, d, k)
            if not conf:
                continue
            e = unicos[(unicos >= t0) & (unicos <= t1)]
            _, Lg = parecido_desfase(R, t0, t1, d, k, busca=0.2, con_desfase=True)
            cerca = [min(ref[np.abs(ref - (t * (1 + k) + Lg)) < 0.12] - t * (1 + k), key=lambda x: abs(x - Lg))
                     for t in e if (np.abs(ref - (t * (1 + k) + Lg)) < 0.12).any()]
            if len(cerca) >= 3:
                Lg = float(np.median(cerca))
            elif t1 - t0 < PIEZA_MIN_S:
                continue
            # la imagen tiene que ir claramente mejor con su desfase que con el de los tramos de al lado (una escena
            # quieta se parece a sí misma con cualquier desfase cercano)
            otros = [parecido_desfase(R, t0, t1, L[j], k) for j in vecinos]
            if conf[0] < max([x for x in otros if np.isfinite(x)], default=-1.0) + BLOQUE_SOBRE_AZAR:
                continue
            hallados.append((t0, t1, Lg, n, conf[0], conf[1]))
            cubiertos.append((t0, t1))
            con_piezas.add(n_r)
            # como tramo: en un hueco, entre los de al lado; dentro de un tramo, partiéndolo
            if i is None:
                segs.insert(pos, [t0, t1, Lg])
                L.insert(pos, Lg)
            else:
                sg, Lv = segs[i], L[i]
                piezas = ([[sg[0], t0, Lv]] if t0 - sg[0] > 0.05 else []) + [[t0, t1, Lg]] + \
                         ([[t1, sg[1], Lv]] if sg[1] - t1 > 0.05 else [])
                segs[i:i + 1] = piezas
                L[i:i + 1] = [x[2] for x in piezas]
    # lo que queda sin colocar ni confirmar donde sus cambios de plano contradicen al tramo, o junto a un trozo colocado
    # aquí, plano a plano (etiqueta_plano): con el desfase que confirme su imagen (el suyo o el de los tramos de al lado);
    # los oscuros, con los de al lado; los que no van con ninguno, fuera (zona: su sitio va con el original). Si lo de
    # fuera queda antes del primer tramo o después del último, desde el principio o hasta el final del doblaje (no tiene
    # otro sitio, como en sin_encaje: en Top Dog, los créditos del doblaje sobre recortes de periódico, 0:00-0:53, iban si
    # no con el primer trozo colocado, encima de otra escena)
    zonas = []
    for n_r, (a, b, Li, contradice) in enumerate(regiones):
        if not contradice and n_r not in con_piezas:
            continue
        resto = [(a, b)]
        for c0, c1 in cubiertos:
            resto = [x for r0, r1 in resto for x in ((r0, min(r1, c0)), (max(r0, c1), r1)) if x[1] - x[0] > 0.05] \
                if any(c0 < r1 and c1 > r0 for r0, r1 in resto) else resto
        if contradice == "extremo":             # (sin lo que se haya colocado ahí)
            for sg in segs:
                resto = [x for r0, r1 in resto for x in ((r0, min(r1, sg[0])), (max(r0, sg[1]), r1))
                         if x[1] - x[0] > 0.05] if any(sg[0] < r1 and sg[1] > r0 for r0, r1 in resto) else resto
        for r0, r1 in resto:
            if contradice == "extremo":
                if r1 - r0 < 0.5:
                    continue
            else:
                j = next((j for j, sg in enumerate(segs) if L[j] == Li and sg[0] < r1 - 0.05 and sg[1] > r0 + 0.05),
                         None)
                if j is None:
                    continue
                sg = segs[j]
                r0, r1 = max(r0, sg[0]), min(r1, sg[1])
                quedan = ([[sg[0], r0, Li]] if r0 - sg[0] > 0.05 else []) + \
                         ([[r1, sg[1], Li]] if sg[1] - r1 > 0.05 else [])
                segs[j:j + 1] = quedan
                L[j:j + 1] = [x[2] for x in quedan]
            izq = next((q for q in range(len(segs) - 1, -1, -1) if segs[q][1] <= r0 + 0.06), None)
            der = next((q for q in range(len(segs)) if segs[q][0] >= r1 - 0.06), None)
            cands = [Li] + [L[q] for q in (izq, der) if q is not None]
            cs = planos_de(r0, r1, unicos)
            et = [etiqueta_plano(R, s0, s1, cands, k, con_valor=True) for s0, s1 in zip(cs, cs[1:])]
            # lo que la imagen no deja claro: lo ambiguo (una escena oscura o quieta se parece casi igual con desfases
            # cercanos: Top Dog en 25 fps, 25 s seguidos de castellano bueno fuera en 61:27-62:12) va con el que mejor
            # encaja si se parece de verdad (BORDE_PLANO); si no, aquí, donde los cambios de plano ya contradicen al
            # tramo, fuera (pegado flojo a un trozo de al lado, lo alargaba con lo que no era); al principio y al final,
            # solo sale lo que no se parece a nada (menos de BLOQUE_IMAGEN); y en lo que se repasa junto a un bloque,
            # nada
            if contradice == "mover":           # (aquí solo se pasan planos al de al lado: lo dudoso, con el suyo)
                et = [0 if x is None else x for x, _, _ in et]
            elif contradice == "extremo":
                et = [0 if x is None and v >= BLOQUE_IMAGEN else x for x, v, _ in et]
            else:
                # (con todos los candidatos a menos de 2 s es la misma escena: nada sale, va con el que más se parece)
                cerca = max(cands) - min(cands) <= 2.0
                et = [(int(np.argmax(vs)) if v >= BORDE_PLANO or (cerca and vs) else 0 if cerca else None)
                      if x is None else x for x, v, vs in et]
            claros = [x for x in et if x != "oscuro"]
            previo = claros[0] if claros else 0
            if not claros and contradice == "extremo":
                # (todo oscuro al principio o al final: con el trozo de al lado, que está medido; con el del tramo, que
                # ahí no lo está, no. Becker 1x02 fabricado: el segundo en negro antes de 17 s colocados con la imagen a
                # +0,04 se quedaba con el +2,00 del tramo de después, y el rodeo de la voz se llevaba luego los 17 s a
                # ese +2,00: el castellano iba 2 s tarde)
                junto = [n for n, q in ((1, izq), (1 + (izq is not None), der)) if q is not None and
                         (abs(segs[q][1] - r0) < 0.06 if q == izq else abs(segs[q][0] - r1) < 0.06)]
                previo = junto[0] if junto else 0
            for q, x in enumerate(et):          # (los oscuros, con el de antes; al principio, con el de después)
                if x == "oscuro":
                    et[q] = previo
                else:
                    previo = x
            # (y lo suelto de menos de PIEZA_UNIR s entre dos iguales, con ellos: no se trocea una escena)
            for _ in range(3):
                tandas_, q = [], 0
                while q < len(et):
                    r = q
                    while r + 1 < len(et) and et[r + 1] == et[q]:
                        r += 1
                    tandas_.append((q, r))
                    q = r + 1
                for (a0, a1), (b0, b1), (c0, c1) in zip(tandas_, tandas_[1:], tandas_[2:]):
                    if et[a0] == et[c0] and et[a0] is not None and cs[b1 + 1] - cs[b0] < PIEZA_UNIR:
                        et[b0:b1 + 1] = [et[a0]] * (b1 - b0 + 1)
            fuera, nuevos_ = [], []
            for (s0, s1), x in zip(zip(cs, cs[1:]), et):
                lista, val = (fuera, None) if x is None else (nuevos_, cands[x])
                if lista and abs(lista[-1][1] - s0) < 1e-6 and (x is None or lista[-1][2] == val):
                    lista[-1][1] = s1
                else:
                    lista.append([s0, s1, val])
            for nv in nuevos_:
                pos = sum(1 for x in segs if x[0] < nv[0])
                segs.insert(pos, nv)
                L.insert(pos, nv[2])
            for f0, f1, _ in fuera:
                n_ = int(((unicos >= f0) & (unicos <= f1)).sum())
                m_ = int(encajan(unicos[(unicos >= f0) & (unicos <= f1)], Li).sum())
                d0 = 0.0 if not any(x[0] < f0 for x in segs) else f0
                d1 = float("inf") if not any(x[1] > f1 for x in segs) else f1
                zonas.append(dict(z0=0.0, z1=0.0, d0=d0, d1=d1, a=f0, b=f1, n=n_, m=m_, tipo="resto"))
                p(f"Sin colocar: {mmss(f0)}-{mmss(f1)} del doblaje iba a {Li:+.2f} s, pero ni sus cambios de plano "
                  f"({m_} de {n_}) ni su imagen van con ese desfase ni con el de los tramos de al lado; va el audio "
                  "original" + (" (desde el principio del doblaje)" if d0 == 0.0 and f0 > 0.05 else "")
                  + (" (hasta el final del doblaje)" if d1 == float("inf") else ""))
    # (los seguidos con el mismo desfase, en uno: los que se tocan, a menos de 20 ms, y si no, a menos de 2 ms)
    unidos, Lu = [], []
    for sg, Li in zip(segs, L):
        if unidos and (abs(Lu[-1] - Li) < 0.002 or (abs(unidos[-1][1] - sg[0]) < 0.06 and abs(Lu[-1] - Li) < 0.02)):
            unidos[-1][1] = sg[1]
        else:
            unidos.append(list(sg))
            Lu.append(Li)
    segs, L = unidos, Lu
    for t0, t1, Lg, n, s, azar in sorted(hallados):
        p(f"Trozo colocado con la imagen: {mmss(t0)}-{mmss(t1)} del doblaje va en {mmss(t0 * (1 + k) + Lg)} del "
          f"original ({Lg:+.2f} s; {n} fotogramas lo encuentran ahí, parecido {s:.2f}, al azar {azar:.2f})")
    return segs, L, sorted(hallados), zonas


def bordes_con_imagen(segs, L, ev, ref, k, R, p=print):
    """Entre dos tramos seguidos del doblaje que en el original no van uno detrás del otro (bloques en otro orden), dónde
    acaba uno y empieza el otro, plano a plano con la imagen. Lo que hay entre el último encaje firme del primero (A) y
    el primero firme del segundo (B): cada plano (de cambio de plano a cambio de plano del doblaje) es de A si su imagen
    va con el desfase de A (BLOQUE_IMAGEN y BLOQUE_SOBRE_AZAR más que con el de B), de B al revés, o de ninguno; el salto
    va donde más planos quedan de su lado. Los que no son de ninguno junto al salto siguen con su tramo si ese trozo del
    original está libre (no lo ocupa ningún otro tramo); si no, no se colocan (sonarían encima de otra escena) y su sitio
    va con el original. Lo mismo entre dos tramos en orden si lo de en medio no va con ninguno (otro montaje en medio).
    Devuelve (tramos, desfases, zonas [dict como las de sin_encaje, con tipo «sin_sitio»])."""
    if R is None or len(segs) < 2:
        return segs, L, []
    unicos = ev[np.concatenate([[True], np.diff(ev) > 0.06])] if len(ev) else ev

    def firmes(sg):
        """(primer y último encaje firme del tramo), o sus bordes si no tiene."""
        e = unicos[(unicos >= sg[0]) & (unicos <= sg[1])]
        f = encajes_firmes(encajan_cortes(e, sg[2], ref, k)) if len(e) else []
        return (float(e[f[0]]), float(e[f[-1]])) if f else (sg[0], sg[1])

    segs, L = [list(s[:2]) + [Li] for s, Li in zip(segs, L)], list(L)
    ext = [firmes(sg) for sg in segs]
    orden = sorted(range(len(segs)), key=lambda i: ext[i][0] * (1 + k) + L[i])
    pos = {t: n for n, t in enumerate(orden)}
    originales = [list(sg) for sg in segs]      # (lo que ocupa cada uno, antes de mover bordes)
    # (lo que ocupa cada tramo: sus encajes firmes con su último plano y, además, de su principio a su fin; con solo los
    # encajes, un trozo dudoso «cabía» delante de un bloque que empezaba antes de su primer encaje firme, y en el
    # montaje se pisaban: Top Dog, 38:08)
    ocup = [(j, x, y) for j, sg in enumerate(originales) for x, y in ocupado(sg, unicos, ref, k, True)] +            [(j, sg[0] * (1 + k) + sg[2], sg[1] * (1 + k) + sg[2]) for j, sg in enumerate(originales)]

    def contradicen(d0, d1, Lg):
        """Los cambios de plano de d0-d1 del doblaje (3 o más) casi no encajan con el desfase Lg (menos del 40 %)."""
        e = unicos[(unicos > d0 + 0.05) & (unicos < d1 - 0.05)]
        return len(e) >= 3 and float(encajan_cortes(e, Lg, ref, k).mean()) < 0.4

    def sigue(o, largo, salvo, hacia_atras=False):
        """¿Puede ir ahí lo dudoso (largo s del original desde o, o hasta o)? Si ese trozo está libre (ningún otro tramo
        lo ocupa) y es corto (BORDE_DUDOSO: la cola de un fundido) o cabe justo (±1 s) en lo que queda libre."""
        if hacia_atras:
            libre_ = min([o - y for j, x, y in ocup if j != salvo and y <= o + 0.5] + [np.inf])
        else:
            libre_ = min([x - o for j, x, y in ocup if j != salvo and x >= o - 0.5] + [np.inf])
        return libre_ >= largo - min(0.5, largo / 2) and (largo <= BORDE_DUDOSO or abs(libre_ - largo) <= 1.0)
    zonas = []
    for i in range(len(segs) - 1):
        La, Lb = L[i], L[i + 1]
        lo, hi = ext[i][1], ext[i + 1][0]
        if hi <= lo:
            continue
        # dos tramos en el mismo orden que en el original: lo de en medio solo se mira si es largo, sus cambios de plano
        # no van con ninguno de los dos y su imagen tampoco (otro montaje en medio: El último superviviente 1x01,
        # 18:06-18:32 del doblaje, unos rastreadores con un portátil que la versión original no tiene; iban con el bloque
        # de antes, encima de otra escena)
        en_orden = pos[i + 1] == pos[i] + 1
        if en_orden and not (hi - lo >= BLOQUE_MIN_S and contradicen(lo, hi, La) and contradicen(lo, hi, Lb)):
            continue
        cortes_ = planos_de(lo, hi, unicos)
        planos, ajeno = [], 0.0     # (desde, hasta, +1 de A / -1 de B / 0); s de imagen que no es de ninguno
        for s0, s1 in zip(cortes_, cortes_[1:]):
            x, v, _ = etiqueta_plano(R, s0, s1, [La, Lb], k, con_valor=True)
            planos.append((s0, s1, 1 if x == 0 else -1 if x == 1 else 0))
            if x is None and np.isfinite(v) and v < BLOQUE_IMAGEN:
                ajeno += s1 - s0
        if en_orden and ajeno < 0.5 * (hi - lo):
            continue                # (lo de en medio es de los dos o no se ve: lo decide el audio, como siempre)
        if en_orden:
            p(f"Entre dos tramos en orden: {mmss(lo)}-{mmss(hi)} del doblaje no va con ninguno de los dos (sus cambios "
              f"de plano no encajan y {ajeno:.0f} s de su imagen no se parecen); se reparte plano a plano")
        # el salto: en el cambio de plano con más planos de A antes y de B después (por duración)
        puntos = [x[0] for x in planos] + [hi]
        valor = [sum((x[1] - x[0]) * x[2] for x in planos if x[1] <= c) - sum((x[1] - x[0]) * x[2] for x in planos
                                                                             if x[0] >= c) for c in puntos]
        def reparto(T):
            """(desde, hasta) de lo que no se coloca con el salto en T: lo dudoso junto al salto, desde el último plano
            de A (o su último encaje firme) y hasta el primero de B (o su encaje firme), salvo lo que pueda seguir con
            su bloque (sigue). (El plano que empieza en el último encaje firme de A no es de A por eso: ese cambio de
            plano puede ser el final de su último plano; en Top Dog, 24:17, empezaba ahí un plano que el original no
            tiene.)"""
            a_fin = max([x[1] for x in planos if x[2] == 1 and x[1] <= T] + [lo])
            b_ini = min([x[0] for x in planos if x[2] == -1 and x[0] >= T] + [hi])
            d0, d1 = a_fin, b_ini
            # (lo que sus cambios de plano contradicen no sigue con él aunque quepa: Top Dog en 25 fps, 47:51-48:34,
            # 33 s que cabían justo junto a un trozo de 5 s y lo arrastraron con ellos a «otro montaje»)
            if T - a_fin > 0.05 and sigue(a_fin * (1 + k) + La, T - a_fin, i) and not contradicen(a_fin, T, La):
                d0 = T
            if b_ini - T > 0.05 and sigue(b_ini * (1 + k) + Lb, b_ini - T, i + 1, hacia_atras=True) and                     not contradicen(T, b_ini, Lb):
                d1 = T
            return d0, d1
        # el salto: donde más planos quedan de su lado; entre los que empatan (planos oscuros o que no dicen nada junto
        # al salto), donde menos se queda sin colocar (un plano negro de 0,2 s al final de un bloque que cabe justo como
        # su cola, con él); y sin nada que lo diga, en el primero
        mejor_v = max(valor)
        T = min((c for c, v in zip(puntos, valor) if v >= mejor_v - 1e-9),
                key=lambda c: (max(0.0, reparto(c)[1] - reparto(c)[0]), puntos.index(c)))
        d0, d1 = reparto(T)
        # (cada uno acaba donde acaba lo que se coloca de él: lo de en medio no cuenta para juzgarlo luego, sin_encaje)
        segs[i][1], segs[i + 1][0] = (d0, d1) if d1 - d0 > 0.05 else (T, T)
        if d1 - d0 > 0.05:
            zonas.append(dict(z0=0.0, z1=0.0, d0=d0, d1=d1, a=d0, b=d1, tipo="sin_sitio", en_orden=en_orden,
                              n=sum(1 for c in unicos if d0 <= c <= d1), m=0))
            # (en orden, es lo que la RAW no tiene: una escena quitada en una versión recortada, otro montaje; la imagen
            # lo dice claro y no hay nada que revisar)
            p(f"Entre dos tramos en orden: {mmss(d0)}-{mmss(d1)} del doblaje no va con la imagen de ninguno de los dos: "
              "el original no lo tiene (una escena quitada u otro montaje) y no se coloca" if en_orden else
              f"Entre dos bloques en otro orden: {mmss(d0)}-{mmss(d1)} del doblaje no va con la imagen de ninguno de "
              "los dos y no hay sitio claro para él en el original; no se coloca (va el audio original)")
        if abs(T - lo) > 0.5 or abs(T - hi) > 0.5:
            p(f"Salto entre {'tramos' if en_orden else 'bloques en otro orden'} en {mmss(T)} del doblaje (con la "
              f"imagen, plano a plano, entre {mmss(lo)} y {mmss(hi)})")
    return segs, L, zonas


def sin_microexcursiones(segs, L, dur_max=3.0, salto_max=0.15, vuelta=0.03):
    """Tramos de menos de dur_max s con otro desfase (menos de salto_max) que vuelven al de antes: unos fotogramas de
    más y de menos de una captura de TV (Godzilla 1x09: +76 ms y -83 ms en medio segundo, +68 y -72 en un segundo).
    Cortar dos veces el doblaje, sin silencio, se oiría más que ir un par de fotogramas desfasado ese rato: se quitan."""
    segs, L = [list(s) for s in segs], list(L)
    i = 1
    while i < len(L) - 1:
        if (segs[i][1] - segs[i][0] < dur_max and abs(L[i] - L[i - 1]) < salto_max
                and abs(L[i + 1] - L[i - 1]) < vuelta):
            segs[i - 1][1] = segs[i + 1][1]
            del segs[i:i + 2], L[i:i + 2]
        else:
            i += 1
    for sg, Li in zip(segs, L):
        sg[2] = Li
    return segs, L


def punto_entre(db, lo, hi, salto):
    """Dónde cortar un salto de desfase que está entre dos cambios de plano del doblaje (lo, hi).
    Si el doblaje sobra, lo que se quita tiene que caber ahí; un salto pequeño (fotogramas sueltos)
    se lleva al silencio más cercano, como en la medida con audio: unos ms de más no se notan. salto None: entre dos
    bloques en otro orden (salto_a_cortar), sin salirse de lo y hi (lo de fuera sonaría en otra escena)."""
    quita = max(-salto, 0.0) if salto is not None else 0.0
    a, b = lo + quita / 2, hi - quita / 2
    if salto is not None and abs(salto) <= 0.3:
        a, b = a - 2.5, b + 2.5
    if b <= a:
        a = b = (lo + hi) / 2
    # (entre bloques en otro orden con el salto en un cambio de plano: la pausa más clara a ±PAUSA_SALTO; justo en el
    # cambio de plano, una frase que lo cruza se cortaba a medias: Top Dog, la cabecera)
    c = punto_silencio(db, (a + b) / 2, max((b - a) / 2, 0.05 if salto is not None else PAUSA_SALTO))
    if quita > 0.3:
        # (lo que se quita, entre los dos cambios de plano: recortes_en_pausas no lo saca de ahí)
        c["entre"] = (float(lo), float(hi))
    return c


PAUSA_SALTO = 0.3       # s
# Frases enteras en los bordes (Top Dog, 16-11-2026: en la cabecera el usuario oía frases cortadas). Donde se deja de
# poner el doblaje porque su imagen no está en el original, el corte caía donde acaba la imagen aunque la voz siguiera
# («...de la Suprema Raza Blanca»: se quedaba en «Raza»), y la pausa más floja de alrededor (±0,6 s) lo adelantaba aún
# más. Y un recorte más largo que la pausa del corte se quitaba centrado en ella, con media frase a cada lado
# («Llegarás tarde al colegio, date prisa, Matt. / Muy bien, abuelo.»: se iba «prisa, Matt. Muy bien, abu»). Las pausas,
# en la banda de la voz: con música debajo, el nivel de todo apenas baja entre frases
BANDA_VOZ = (300, 3400)     # Hz
PAUSA_VOZ = 10.0            # dB por debajo de la voz de alrededor (su percentil 90) para contar como pausa
PAUSA_FRASE = 0.2           # s de pausa que separa dos frases (entre dos palabras hay menos)
PAUSA_ZONA = 1.5            # s que se alarga, como mucho, lo que se coloca para acabar (o empezar) la frase
RECORTE_MOVER = 1.5         # s que se puede mover un recorte para que sus dos bordes caigan en pausas de la voz
RECORTE_ISLA = 0.6          # s: un trozo de voz más corto que quede pegado a un borde es una frase partida...
RECORTE_PARTIDA = 8.0       # ...y cuenta como si el borde estuviera estos dB más fuerte
RECORTE_DENTRO = 12.0       # dB de más para un borde dentro de una frase (en un hueco de menos de PAUSA_FRASE)
# (El último superviviente 1x01, 21:03: la emisión de TV añade 7,3 s de frases que el original no tiene; el recorte,
# a ±1,5 s de donde lo puso la medida, quitó de «Seguramente sea...» a «...los elementos naturales» y dejó «puede
# salvarle la vida, que pueden ayudarnos como estas espadañas»: sus bordes, en respiros de 0,17 y 0,09 s dentro de
# las frases, con la música debajo. Lo bueno, 3,8 s antes, entre pausas de 0,29 y 0,83 s: quitar justo las frases
# añadidas.) Con la imagen acotando el salto (c["entre"]), el recorte se mueve por todo lo que ella permite; los
# respiros cuentan menos que las pausas; y con Whisper (--cortes-whisper), un borde solo vale donde acaba una frase
PAUSA_CLARA = 0.25          # s: una pausa más corta en la banda de la voz puede ser un respiro dentro de la frase...
RECORTE_BREVE = 6.0         # ...y cuenta estos dB más fuerte
RECORTE_FRASE = 10.0        # dB de más si, según Whisper, el borde no está donde acaba una frase (dentro de una
                            # palabra, RECORTE_DENTRO)
FRASE_FIN_HUECO = 0.5       # s entre dos palabras que, aun sin puntuación, separan dos frases
RECORTE_HOLGURA = 0.3       # s que puede salirse lo que se quita de los cambios de plano que acotan el salto
# (y si ahí no cabe sin partir una frase, hasta RECORTE_FUERA s más allá, a RECORTE_FUERA_DB dB por segundo: 1x01,
# 26:32 quitaba «el pescado» de «...para desenrollar el pescado» y 35:55, «20 kilómetros»; las pausas buenas, a 1-4 s.
# Las frases, antes que la imagen: ese rato el castellano va unos segundos desplazado de ella)
RECORTE_FUERA = 5.0
RECORTE_FUERA_DB = 2.0
# Con Whisper, un trozo de frase que queda sin remedio donde empieza o acaba un trozo del doblaje en el resultado (no
# hay dónde quitar lo que sobra o empalmar sin partir una frase) va con el audio original, y también una frase entera
# de lo que el original no tiene (un resumen, un avance) que no cabe en lo que se quita (1x02, 24:24 del resultado:
# tras la cortinilla se oía «...tados Unidos.», del resumen que el doblaje repite tras la pausa). Un trozo de más de
# FRAGMENTO_MAX s se queda en castellano (se entiende; prima el castellano) y el informe lo dice
FRAGMENTO_MAX = 8.0
# (para ver si un punto del doblaje parte una frase, las palabras de Whisper con este contexto a cada lado: con 3 s,
# la primera o la última palabra se alargaba hasta el borde y parecía partida; 1x02, «...a la sombra.», «Me han dejado»)
FRASE_CONTEXTO = 8.0
# Lo que Whisper small da por partido se vuelve a escuchar con CONFIRMAR_MODELO, CONFIRMAR_LADO s a cada lado del
# punto, y solo cuenta si también lo parte: small alarga la última palabra hasta el corte o se come el punto según
# dónde empiece lo que escucha, y de 7 avisos en 1x01 y 1x02 seis eran falsos («...listo para cocinarse | Y ahora»,
# «...mucho tiempo. | Aunque»: dos frases); medium, con más contexto, puso bien el punto y dónde acaba cada palabra
# (y confirmó el de verdad: 1x01, 34:09,34 del doblaje, la última sílaba de «reaccionar.» al empezar un trozo)
CONFIRMAR_MODELO = "medium"
CONFIRMAR_LADO = 12.0
# veces que se vuelve a montar con lo arreglado (cada trozo que va con el original crea bordes nuevos, que se comprueban)
VUELTAS_MEDIA_FRASE = 2
# s: un trozo del doblaje así de corto, sin voz y entre dos que van con el original, también va con el original
PUENTE_CALLA = 2.0


def cierra_frase(w):
    """¿Acaba la frase en esta palabra de Whisper? (Con «...» o «…» marca lo que se queda a medias.)"""
    return bool(re.search(r"[.?!]$", w)) and not w.endswith("...")


# Palabras que, en minúscula tras una pausa, siguen la frase de antes aunque Whisper no puntúe (sigue_frase); y si la
# de antes de la pausa es una de ellas, también (ninguna frase acaba en «y» o «que»: «...to a river and [0,45 s] back to
# civilization», El último superviviente 1x02, 9:29). También las inglesas del original (1.4.18: solo había
# castellanas, y un «and» o un «but» tras una pausa se tomaba por frase nueva). Solo cuentan en minúscula: no se
# confunden con las castellanas ni con una frase que empieza («And then...», con mayúscula)
NEXOS = {"y", "e", "o", "u", "ni", "pero", "sino", "que", "porque", "aunque",
         "and", "but", "or", "nor", "so", "because", "cause", "that", "which", "who", "whom", "whose", "than",
         "though", "although", "unless", "until", "till", "while", "whereas", "whether", "if"}
PUNTUA_LADO = 12        # palabras a cada lado en las que Whisper tiene que puntuar algo para que su minúscula cuente


def sigue_frase(previas, siguientes):
    """¿Sigue tras una pausa la frase de previas (las palabras de Whisper de antes; la última, justo antes de la pausa) en
    siguientes (las de después; la primera, justo después)? Si la primera de después va en minúscula (Whisper pone
    mayúscula al empezar una frase: 1x01, 32:20,95 del doblaje, «...hay un río enorme [0,8 s] y está rodeado de
    acantilados»; el recorte se llevó lo de antes y dejó suelto «y está rodeado...»), y esa minúscula dice algo: la
    palabra de antes acaba en coma (3:12,3: «Estoy abajo, [1 s] un poco sucio»), ella o la de antes es un nexo (NEXOS:
    también en inglés) o Whisper puntúa
    en las PUNTUA_LADO palabras de antes o de después. A veces deja frases enteras sin puntuar ni mayúscula, según dónde
    empiece lo que escucha (16:08,6: «...mucha actividad animal [0,58 s] si miramos aquí debajo», y con 4 ms más de
    escucha, «animal. Si»): ahí la minúscula no dice nada."""
    sig = siguientes[0]
    c = sig.lstrip("¿¡\"«'(-—")[:1]
    if not (c.isalpha() and c.islower()):
        return False
    return (bool(re.search(r"[,;:]$", previas[-1])) or re.sub(r"[^\w]", "", sig.lower()) in NEXOS
            or re.sub(r"[^\w]", "", previas[-1].lower()) in NEXOS
            or any(re.search(r"[.,;:?!]$", x) for x in list(previas[-PUNTUA_LADO:]) + list(siguientes[:PUNTUA_LADO])))


def fin_de_frase(previas, siguientes, hueco):
    """¿Acaba la frase entre las palabras de Whisper previas (las de antes; la última, justo antes) y siguientes (las de
    después; la primera, justo después), con una pausa de hueco s entre las dos (de Whisper o de la voz)? Con su
    puntuación; sin ella, con FRASE_FIN_HUECO s o más si no sigue la frase (sigue_frase). Lo mismo en todo el programa:
    recortes, empalmes y la comprobación del montaje."""
    return cierra_frase(previas[-1]) or (hueco >= FRASE_FIN_HUECO and not sigue_frase(previas, siguientes))


def corta_frase(ws, s, pausa):
    """¿Parte s (s del doblaje) una frase? ws: [(palabra, inicio, fin)] de Whisper alrededor; pausa: lo que dura la pausa
    de la voz (banda) en la que cae s, 0 si ahí se habla. Tienen que decirlo los dos (Whisper alarga las palabras hacia
    las pausas, y la banda toma la música por voz): con una pausa de FRASE_FIN_HUECO s o más, no, salvo que lo de después
    siga la frase (fin_de_frase: ahí acaba una frase aunque Whisper no ponga el punto: 1x02, «...este lugar es precioso |
    El Moab forma parte...», 1,2 s); si no, una palabra partida (con la voz sonando, en una pausa de menos de
    PAUSA_CLARA) o una frase que sigue al otro lado (fin_de_frase con el hueco de Whisper y esa pausa). Devuelve None o
    (palabras de antes, de después, la partida o None)."""
    partida = next((w for w in ws if w[1] + 0.08 < s < w[2] - 0.08), None) if pausa < PAUSA_CLARA else None
    antes = [w for w in ws if (w[1] + w[2]) / 2 < s]
    despues = [w for w in ws if (w[1] + w[2]) / 2 >= s]
    sigue = bool(antes and despues and
                 not fin_de_frase([w[0] for w in antes], [w[0] for w in despues],
                                  max(despues[0][1] - antes[-1][2], pausa)))
    return (antes, despues, partida) if partida or sigue else None


def trozo_de_frase(ws, s, hacia, pausa_entre, escuchado=None):
    """Lo que queda de la frase que se parte en s, hacia un lado (hacia > 0: de s a donde acaba; < 0: de donde empieza
    a s), en s del doblaje, con la mitad de la pausa de al lado (hasta 0,25 s); None si no se ve dónde acaba dentro de
    ws (una frase más larga que lo escuchado). Acaba donde fin_de_frase, con el hueco de Whisper o la pausa de la voz
    entre los centros de las dos palabras, lo más largo (pausa_entre: función (desde, hasta) -> lo que hay ahí de pausas
    de la voz, sumado: una respiración parte una pausa en dos, 16:08,8; y solo lo de dentro: una pausa entera que asome
    ahí puede ser la de la palabra de al lado, 32:17,9 del doblaje, «quiero | ir. [1 s]»): Whisper alarga una palabra
    sobre la pausa de al lado y entre las dos no queda hueco (1x01, 16:08,62 del doblaje: «animal» y «si», este de
    1,34 s). escuchado: (desde, hasta) de lo que se ha escuchado con
    Whisper; la primera (o la última) palabra, sin otra antes (o después) en FRASE_FIN_HUECO s o más, empieza (o acaba)
    la frase (1x01, 3:11,35: «Estoy abajo,» tras 10 s de música). (Con la palabra partida, desde ella: si cierra la
    frase, el trozo es solo su cola; 1x01, 34:09,3 del doblaje, la de «...para reaccionar.», y «Pero es mejor que...»,
    entera, se queda.)"""
    lado = ([w for w in ws if w[2] > s + 0.03] if hacia > 0
            else [w for w in reversed(ws) if w[1] < s - 0.03])
    for n, w in enumerate(lado):
        if n + 1 == len(lado):
            borde = (escuchado[1] - w[2] if hacia > 0 else w[1] - escuchado[0]) if escuchado else 0.0
            if borde < FRASE_FIN_HUECO:
                return None
            margen = min(borde / 2, 0.25)
            return (s, w[2] + margen) if hacia > 0 else (w[1] - margen, s)
        sig = lado[n + 1]
        hueco = sig[1] - w[2] if hacia > 0 else w[1] - sig[2]
        primera, segunda = (w, sig) if hacia > 0 else (sig, w)
        pausa = pausa_entre((primera[1] + primera[2]) / 2, (segunda[1] + segunda[2]) / 2)
        if fin_de_frase([x[0] for x in ws if x[1] <= primera[1]], [x[0] for x in ws if x[1] >= segunda[1]],
                        max(hueco, pausa)):
            margen = min(max(hueco, 0.0) / 2, 0.25)
            return (s, w[2] + margen) if hacia > 0 else (w[1] - margen, s)
    return None



def voz_db(es, fs, a, b):
    """Nivel (dB) de la banda de la voz (BANDA_VOZ) del doblaje entre a y b (s), cada 10 ms; y dónde empieza (s)."""
    i0, i1 = max(0, int(a * fs)), min(len(es), int(b * fs))
    x = np.asarray(es[i0:i1], np.float64)
    x = x.mean(1) if x.ndim > 1 else x
    H = fs // 100
    if len(x) < 10 * H:
        return np.zeros(0), i0 / fs
    y = sosfiltfilt(butter(4, (BANDA_VOZ[0], min(BANDA_VOZ[1], 0.45 * fs)), btype="band", fs=fs, output="sos"), x)
    n = len(y) // H
    return uniform_filter1d(10 * np.log10((y[:n * H].reshape(n, H) ** 2).mean(1) + 1e-12), 3), i0 / fs


# Las pausas de la banda de la voz, con una segunda medida (1.4.21; en la escucha del usuario, 26-11-2026: «has pegado
# el corte en español sin acabar su frase... "si no le impo" y acto seguido suena en inglés "you"»). Sin Whisper, la
# banda tomaba el final flojo de una palabra por una pausa y una pausa con música por voz: empalmes_en_frases movía la
# unión de un relleno 0,28 s a mitad de «importa» (Pan 3x02), y en los trozos de los finales, hasta 1,5 s, con 6 s de
# castellano con voz fuera de su sitio en 5 de 21 rellenos (lo que queda entre los dos sitios va al otro lado del
# relleno). Esos empalmes ya no se mueven (ver sincronizar); pausa_frase sigue para los bordes de lo que no se coloca
# (bordes_de_zonas), ahora con el detector de voz de Whisper (Silero) como segunda medida: si t cae en una pausa de
# verdad según él (PAUSA_FRASE s o más), no se mueve; y si lo lleva a donde aún se oye voz (los bordes de la banda caen
# 0,1-0,2 s dentro de la palabra), va al borde de esa voz. Sin faster-whisper, como antes
SILERO_MARGEN = 0.05         # s alrededor de lo que Silero da por voz


def voz_silero_en(x, fs, a, b, umbral=0.5):
    """[(desde, hasta)] (s) de lo que el detector de voz de Whisper (Silero) da por voz en x (muestras a fs, con
    canales o no) entre a y b (s), con su umbral (0,5 el de serie; más bajo, más sensible); None sin faster-whisper."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except Exception:
        return None
    i0, i1 = max(0, int(a * fs)), min(len(x), int(b * fs))
    if i1 - i0 < fs // 2:
        return []
    z = a_16k(x[i0:i1], fs)
    return [(i0 / fs + v["start"] / 16000, i0 / fs + v["end"] / 16000)
            for v in get_speech_timestamps(z, VadOptions(threshold=umbral, min_silence_duration_ms=100,
                                                         speech_pad_ms=0))]


# Voz contra voz (1.4.24; el fallo del Hulk 1x02 que nada veía, 27-11-2026: dos frases 8 s antes y, donde se dicen, el
# silencio del fundido; la verificación solo cuenta las ventanas que encajan y trechos_descolocados no ve trozos de
# menos de ~8 s). Los actores de doblaje siguen los labios: donde el original habla, el castellano habla, y al revés.
# Con el detector de voz de Whisper (Silero, que no toma un golpe o la música por voz), en todo el resultado: un trozo
# donde el original habla y el castellano calla, con cerca otro parecido donde el castellano habla y el original calla,
# es una frase descolocada; y uno largo de un solo lado, castellano que falta o que sobra. Solo se avisa
VOZ_HOLGURA = 0.4           # s alrededor de cada voz (una frase doblada no empieza ni acaba justo donde la original)
VOZ_UNIR = 0.3              # s: dos trozos así de cerca son uno
VOZ_DESCOLOCADA = 1.5       # s de cada lado de una frase descolocada, como poco...
VOZ_PAREJA = 20.0           # ...a menos de esto el uno del otro...
VOZ_PROPORCION = 2.0        # ...y que no mida uno más del doble que el otro...
VOZ_ENTORNO = 120.0         # ...y si a ±120 s de ellos (sin ellos) el castellano sigue a la voz del original: lo que no
VOZ_SIGUE = 0.6             # casan en su sitio, como mucho el 60 % de lo que casan por casualidad (el castellano
VOZ_AZAR = (5, 7, 10, 14, 20)   # desplazado ±5-20 s). Con otro diálogo, que no sigue los labios, salían parejas por
                            # casualidad (la prueba estereo_otro_dialogo: cuatro, con el 72-92 %); una frase llevada 4-12
                            # s donde el original calla, en los casos reales de las pruebas, da el 4-50 % (Iron Man,
                            # donde el detector apenas oye la voz del original, el 65 %: ahí no se avisa)
VOZ_CONFIRMA_UMBRAL = 0.5   # ...y si los dos lados que callan callan de verdad: el detector, solo ahí (±3 s), no oye
VOZ_CONFIRMA = 0.3          # voz en el 30 % de cada uno. Pasado a trozos de 5 minutos, a veces pierde una frase (lo que
                            # suena antes cuenta): en el latino del Hulk 1x02, en el 51:44, una pareja falsa con el
                            # doblaje frase a frase con el inglés (gritos con música); solo ahí, el 86 % y el 71 %; en un
                            # desajuste de verdad del mismo latino (64:27 y 64:39), el 0 % y el 0 %. Con 26 frases del
                            # castellano descolocadas en su audio, avisan 19 (20 sin confirmar: en la otra, donde se
                            # quedaba callado el castellano, había voz que esa pasada no oía, el 35 %). Más sensible
                            # (0,35) perdía una más
VOZ_SOLA = 5.0             # s de un solo lado, sin pareja, para avisar...
VOZ_CALLA = -40.0           # ...si el otro calla de verdad ahí (dB, su nivel mediano): con música o ruido sonando, que
                            # el detector no oiga voz no dice nada (la prueba «otra mezcla», con la fase al azar)


def voz_contra_voz(voz_cast, voz_ori, duracion, excluir=(), nivel_cast=None, nivel_ori=None, confirmar=None):
    """voz_cast, voz_ori: [(desde, hasta)] (s del resultado) donde hablan el castellano (ya montado, sin rellenos) y
    el original; excluir: [(desde, hasta)] que van con el original (rellenos); nivel_cast, nivel_ori: su nivel en dB
    cada 10 ms (o None); confirmar(lado, desde, hasta): qué parte de ese trozo tiene voz del lado («castellano» u
    «original») con el detector solo ahí (VOZ_CONFIRMA_UMBRAL), o None para no confirmar. Devuelve los avisos [(desde,
    hasta, texto)]."""
    calla = lambda nivel, a, b: nivel is None or (len(nivel[int(a * 100):int(b * 100)]) and
                                                  float(np.median(nivel[int(a * 100):int(b * 100)])) < VOZ_CALLA)
    n = int(np.ceil(duracion * 100)) + 1
    def mascara(tramos, margen=0.0):
        m = np.zeros(n, bool)
        for a, b in tramos:
            m[max(0, int((a - margen) * 100)):max(0, int(np.ceil((b + margen) * 100)))] = True
        return m
    mc, mo = mascara(voz_cast), mascara(voz_ori)
    mcd, mod = mascara(voz_cast, VOZ_HOLGURA), mascara(voz_ori, VOZ_HOLGURA)
    fuera = mascara(excluir, VOZ_HOLGURA)
    solo_o = mo & ~mcd & ~fuera
    solo_c = mc & ~mod & ~fuera

    def trozos(m):
        out = []
        for i in np.flatnonzero(np.diff(np.concatenate([[0], m.astype(np.int8), [0]])) != 0).reshape(-1, 2):
            a, b = i[0] / 100, i[1] / 100
            if out and a - out[-1][1] <= VOZ_UNIR:
                out[-1][1] = b
            else:
                out.append([a, b])
        return [(a, b) for a, b in out]
    to, tc = trozos(solo_o), trozos(solo_c)

    P = max(VOZ_AZAR) * 100 + 1
    mcP, mcdP, validoP = np.pad(mc, P), np.pad(mcd, P), np.pad(~fuera, P)

    def sigue(a0, a1, c0, c1):
        """¿Alrededor de la pareja (VOZ_ENTORNO s, sin ella ni los rellenos) el castellano sigue a la voz del original?
        Lo que no casan en su sitio (la voz de cada uno sin la del otro cerca), frente a lo que no casan con el
        castellano desplazado unos segundos (VOZ_AZAR: la casualidad)."""
        i0, i1 = max(0, int((min(a0, c0) - VOZ_ENTORNO) * 100)), min(n, int((max(a1, c1) + VOZ_ENTORNO) * 100))
        v = validoP[i0:i1 + 2 * P].copy()           # (v[k] es el instante i0 - P + k)
        for x0, x1 in ((a0, a1), (c0, c1)):
            v[max(0, int(x0 * 100) + P - i0):max(0, int(np.ceil(x1 * 100)) + P - i0)] = False

        def no_casan(s):
            j0, j1 = i0 + P + s, i1 + P + s
            vale = v[P:P + i1 - i0] & v[P + s:P + s + i1 - i0]
            o, c = mo[i0:i1] & vale, mcP[j0:j1] & vale
            if np.count_nonzero(o) < 500 or np.count_nonzero(c) < 500:     # (menos de 5 s de voz: no se sabe)
                return None
            return 1 - (np.count_nonzero(o & mcdP[j0:j1]) / np.count_nonzero(o)
                        + np.count_nonzero(c & mod[i0:i1]) / np.count_nonzero(c)) / 2
        aqui = no_casan(0)
        azar = [x for x in (no_casan(s * 100) for d in VOZ_AZAR for s in (-d, d)) if x is not None]
        return aqui is not None and len(azar) >= 3 and aqui <= VOZ_SIGUE * float(np.median(azar))
    avisos, usados_o, usados_c = [], set(), set()
    for i, (a0, a1) in enumerate(to):
        if a1 - a0 < VOZ_DESCOLOCADA:
            continue
        cand = [(abs(c0 - a0), j) for j, (c0, c1) in enumerate(tc) if j not in usados_c and c1 - c0 >= VOZ_DESCOLOCADA
                and abs(c0 - a0) <= VOZ_PAREJA
                and max(c1 - c0, a1 - a0) <= VOZ_PROPORCION * min(c1 - c0, a1 - a0) and sigue(a0, a1, c0, c1)]
        # (la más cercana cuyos dos lados callan de verdad: el castellano en a0-a1, el original en la suya)
        if cand and confirmar is not None and confirmar("castellano", a0, a1) >= VOZ_CONFIRMA:
            cand = []
        j = next((j for _, j in sorted(cand) if confirmar is None or confirmar("original", *tc[j]) < VOZ_CONFIRMA),
                 None)
        if j is not None:
            c0, c1 = tc[j]
            usados_o.add(i)
            usados_c.add(j)
            avisos.append((min(a0, c0), max(a1, c1),
                           f"{mmss(c0)}-{mmss(c1)}: el castellano habla donde el original calla, y en {mmss(a0)}-"
                           f"{mmss(a1)} el original habla y el castellano calla (puede ir descolocado {a0 - c0:+.1f} s)"))
    for i, (a0, a1) in enumerate(to):
        if i not in usados_o and a1 - a0 >= VOZ_SOLA and calla(nivel_cast, a0, a1):
            avisos.append((a0, a1, f"{mmss(a0)}-{mmss(a1)}: el original habla y el castellano calla (¿falta castellano?)"))
    for j, (c0, c1) in enumerate(tc):
        if j not in usados_c and c1 - c0 >= VOZ_SOLA and calla(nivel_ori, c0, c1):
            avisos.append((c0, c1, f"{mmss(c0)}-{mmss(c1)}: el castellano habla donde el original calla (¿algo que el "
                                   "original no tiene?)"))
    return sorted(avisos)


def voces_silero(leer, n, fs, trozo=300.0, solape=2.0):
    """(lo que Silero da por voz [(desde, hasta)] en s, el nivel en dB cada 10 ms) de una señal de n muestras a fs,
    leída a trozos con leer(i0, i1) (una película entera a 16 kHz no se tiene en la RAM); None sin faster-whisper. A
    16 kHz: con la señal de análisis (8 kHz) no oía ni una voz (la cabecera de Xena con su música)."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except Exception:
        return None
    out, niveles, paso, sol = [], [], int(trozo * fs), int(solape * fs)
    for i0 in range(0, n, paso):
        a, b = max(0, i0 - sol), min(n, i0 + paso + sol)
        z = a_16k(leer(a, b), fs)
        for v in get_speech_timestamps(z, VadOptions(min_silence_duration_ms=100, speech_pad_ms=0)):
            # (lo del solape lo da el trozo de al lado)
            s, e = max(a / fs + v["start"] / 16000, i0 / fs), min(a / fs + v["end"] / 16000, min(n, i0 + paso) / fs)
            if e > s:
                out.append((s, e))
        propio = z[int(round((i0 - a) * 16000 / fs)):int(round((min(n, i0 + paso) - a) * 16000 / fs))]
        m = len(propio) // 160
        niveles.append(20 * np.log10(np.sqrt((propio[:m * 160].reshape(m, 160).astype(np.float64) ** 2).mean(1))
                                     + 1e-7))
    return out, (np.concatenate(niveles) if niveles else np.zeros(0))


def comprobar_voces(out, fs, pre, voz16, vel, duracion, excluir=()):
    """voz_contra_voz del resultado (out: el montaje a fs, desde la muestra pre; los rellenos, en excluir, no cuentan)
    frente al original (voz16: su pista en mono a 16 kHz leída de paso con cargar, a su velocidad; en el resultado va a
    1/vel). None sin faster-whisper o sin esa pista."""
    if out is None or not voz16 or not os.path.exists(voz16) or os.path.getsize(voz16) < 64000:
        return None
    vc = voces_silero(lambda a, b: out[pre + a:pre + b], len(out) - pre, fs)
    o = np.memmap(voz16, np.float32, "r")
    vo = voces_silero(lambda a, b: o[a:b], len(o), 16000) if vc is not None else None
    del o
    if vc is None or vo is None:
        return None
    # (el nivel del original, cada 10 ms de su tiempo, al del resultado: a 1/vel)
    t_res = np.arange(int(duracion * 100)) / 100 * float(vel)
    nivel_o = vo[1][np.minimum((t_res * 100).astype(int), len(vo[1]) - 1)] if len(vo[1]) else None

    def confirmar(lado, a, b):
        """Qué parte de a-b (s del resultado) tiene voz del lado con el detector solo ahí, ±3 s, y más sensible."""
        if lado == "castellano":
            x, f, t0, t1 = out[pre:], fs, a, b
        else:                   # (el original, a su velocidad)
            x, f, t0, t1 = np.memmap(voz16, np.float32, "r"), 16000, a * float(vel), b * float(vel)
        sv = voz_silero_en(x, f, t0 - 3.0, t1 + 3.0, VOZ_CONFIRMA_UMBRAL) or []
        return sum(max(0.0, min(e, t1) - max(s, t0)) for s, e in sv) / max(t1 - t0, 1e-6)
    return voz_contra_voz(vc[0], [(a / float(vel), b / float(vel)) for a, b in vo[0]], duracion, excluir,
                          vc[1], nivel_o, confirmar)


def comprobar_voces_intacto(es_path, st_es, desfase, carpeta, voz16, vel, duracion):
    """comprobar_voces del castellano que va tal cual (copiar_intacto: sin montar, con su primera muestra desfase s
    después de la del original): su pista leída a 16 kHz con ese desfase (en carpeta, si la hay, sin tenerla en la
    RAM). None sin faster-whisper o sin la pista original."""
    if not voz16 or not os.path.exists(voz16) or importlib.util.find_spec("faster_whisper") is None:
        return None
    x = cargar_pista(es_path, st_es, 16000, 1, carpeta, int(round(desfase * 16000)))
    try:
        return comprobar_voces(x, 16000, 0, voz16, vel, duracion)
    finally:
        del x                   # (suelta el archivo para poder borrarlo)


def pausa_frase(es, fs, t, hacia, tope, zona=PAUSA_ZONA):
    """Dónde acaba (hacia=+1) o empieza (hacia=-1) la frase del doblaje que cruza t (pausa_frase_banda), con el
    detector de voz (voz_silero_en) como segunda medida: t si cae en una pausa suya de PAUSA_FRASE s o más; si donde lo
    lleva aún se oye voz, al borde de esa voz (sin pasar de tope ni de zona; t si no cabe)."""
    r = pausa_frase_banda(es, fs, t, hacia, tope, zona)
    if abs(r - t) <= 0.005:
        return r
    # (con 3 s a cada lado: una frase cortada por el borde de lo que se escucha no es una frase que empieza o acaba ahí)
    w0, w1 = max(0.0, min(t, r) - 3.0), max(t, r) + 3.0
    sv = voz_silero_en(es, fs, w0, w1)
    if sv is None:
        return r
    pausas = [(a, b) for a, b in zip([w0] + [e for _, e in sv], [s for s, _ in sv] + [w1]) if b - a >= PAUSA_FRASE]
    if any(a <= t <= b for a, b in pausas):
        return t                        # (ninguna frase lo cruza)
    for s, e in sv:
        if s - SILERO_MARGEN < r < e + SILERO_MARGEN:
            if (s <= w0 + 0.01) if hacia < 0 else (e >= w1 - 0.01):
                return t                # (la voz sigue más allá de lo que se escucha)
            r2 = e + SILERO_MARGEN if hacia > 0 else s - SILERO_MARGEN
            cabe = (r2 - t) * hacia > 0 and (r2 <= tope if hacia > 0 else r2 >= tope) and abs(r2 - t) <= zona + 0.005
            return r2 if cabe else t
    return r


def pausa_frase_banda(es, fs, t, hacia, tope, zona=PAUSA_ZONA):
    """Dónde acaba (hacia=+1) o empieza (hacia=-1) la frase del doblaje que cruza t: la primera pausa de la voz de
    PAUSA_FRASE s o más (PAUSA_VOZ dB por debajo de la voz del lado que se queda) en ese sentido, sin pasar de tope
    (s del doblaje) ni de zona s. t si ya cae en una pausa o si no hay ninguna. (es puede ser también un trozo del
    original: sus frases en las uniones de un relleno)"""
    lejos = min(zona, (tope - t) * hacia)
    if lejos < 0.02:
        return t
    # (se mira un poco más allá del tope: una pausa que empieza justo en él tiene que verse entera)
    mas = lejos + PAUSA_FRASE + 0.1
    lv, a = voz_db(es, fs, *((t - 1.5, t + mas) if hacia > 0 else (t - mas, t + 1.5)))
    k0 = int(round((t - a) * 100))
    if not 0 < k0 < len(lv):
        return t
    lado = lv[:k0] if hacia > 0 else lv[k0:]
    if len(lado) < 20:
        return t
    q = np.append(lv < np.percentile(lado, 90) - PAUSA_VOZ, False)
    n, pausas, s0 = int(round(PAUSA_FRASE * 100)), [], None
    for j, v in enumerate(q):
        if v and s0 is None:
            s0 = j
        elif not v and s0 is not None:
            if j - s0 >= n:
                pausas.append((s0, j))
            s0 = None
    lim = int(round(lejos * 100))
    for s0, e0 in (pausas if hacia > 0 else pausas[::-1]):
        if (e0 <= k0) if hacia > 0 else (s0 >= k0):
            continue
        if s0 <= k0 <= e0:
            return t                    # (ya en una pausa)
        if (s0 - k0 > lim) if hacia > 0 else (k0 - e0 > lim):
            return t                    # (la frase sigue más allá de lo que cabe)
        x = a + ((s0 + min(10, (e0 - s0) // 2)) if hacia > 0 else (e0 - min(10, (e0 - s0) // 2))) / 100
        return min(x, tope) if hacia > 0 else max(x, tope)
    return t


def bordes_de_zonas(es, fs, zonas, L, cortes, dur, k=0.0):
    """Lo que no se coloca (zonas: d0, d1 en s del doblaje) empieza donde acaba la frase que cruza su principio y acaba
    donde empieza la que cruza su final (pausa_frase), sin que lo que se alarga pise en el resultado nada de lo que sí
    se coloca. Cambia zonas; devuelve [(de, a)] de los bordes movidos."""
    ini, fin = limites(cortes, L, dur)

    def piezas():
        fuera = sorted((z["d0"], z["d1"]) for z in zonas if z["d1"] > z["d0"])
        r = []
        for j in range(len(L)):
            trozos = [(ini[j], fin[j])]
            for d0, d1 in fuera:
                trozos = [x for s0, s1 in trozos for x in ((s0, min(s1, d0)), (max(s0, d1), s1)) if x[1] - x[0] > 1e-3]
            r += [(s0 * (1 + k) + L[j], s1 * (1 + k) + L[j], j, s0, s1) for s0, s1 in trozos]
        return r
    movidos = []
    for z in zonas:
        for clave, hacia in (("d0", 1), ("d1", -1)):
            t = z[clave]
            if not np.isfinite(t) or t <= 0.05 or t >= dur - 0.05:
                continue
            ps = piezas()
            mia = [q for q in ps if abs((q[4] if hacia > 0 else q[3]) - t) < 1e-3]
            if not mia:
                continue
            q0 = mia[0]
            r = q0[1] if hacia > 0 else q0[0]
            otras = [q for q in ps if q is not q0]
            if any(q[0] < r - 1e-3 < q[1] or q[0] < r + 1e-3 < q[1] for q in otras):
                continue                # (ya pisa algo)
            if hacia > 0:
                sitio = min([q[0] for q in otras if q[0] >= r - 1e-3] + [float("inf")]) - r
                tope = min(t + max(sitio - 0.05, 0.0) / (1 + k), fin[q0[2]], z["d1"])
            else:
                sitio = r - max([q[1] for q in otras if q[1] <= r + 1e-3] + [-float("inf")])
                tope = max(t - max(sitio - 0.05, 0.0) / (1 + k), ini[q0[2]], z["d0"])
            nt = pausa_frase(es, fs, t, hacia, tope)
            if abs(nt - t) > 0.005 and z["d0"] <= nt <= z["d1"]:
                movidos.append((t, nt))
                z[clave] = float(nt)
    return movidos


def recortes_en_pausas(es, fs, cortes, L, dur, db, saltar=(), palabras=None, ajenos=()):
    """Cada recorte (lo que sobra del doblaje en un corte: sobra_en_corte) va donde sus dos bordes caen en pausas de la
    voz: lo más flojo (banda de la voz: los 100 ms que se quedan a cada lado y lo más fuerte a ±30 ms de cada borde, y
    RECORTE_PARTIDA dB más si deja pegado un trozo de voz suelto, una frase partida; RECORTE_BREVE más en un respiro,
    una pausa de menos de PAUSA_CLARA), 2 dB por segundo que se aparte; solo si mejora 3 dB o más. palabras: función
    (desde, hasta) -> [(palabra, inicio, fin)] del doblaje según Whisper, o None: con ella, RECORTE_FRASE dB más si un
    borde no está donde acaba una frase (y RECORTE_DENTRO dentro de una palabra).
    Lo de antes y lo de después siguen donde iban: solo cambia qué trozo de lo que sobra se quita. saltar: cortes que
    no se tocan (los que se tapan alargando). Lo que se quita no sale de donde la medida pone el salto (c["entre"]: entre
    los dos cambios de plano de punto_entre, o a ±2,5 s del salto medido con el audio; RECORTE_HOLGURA s más): moverlo
    más allá quitaría algo que el original sí tiene (repaso de puntos débiles, 16-11-2026: en Iron Man 2x01 cabían
    0,45 s de margen para 4,2 s de recorte); dentro, por todo lo que permite (sin c["entre"], a RECORTE_MOVER s).
    Con Whisper, las frases de lo que el original no tiene (ajenos: [(desde, hasta)] en s del doblaje, los resúmenes y
    avances de repeticiones_en_audio) que se quedan van con el audio original: en c["vo"] = [(desde, hasta, por qué)].
    (El trozo de frase que deja un borde que la parte lo arregla la comprobación del montaje: castellano_a_medias.)
    Cambia cortes; devuelve [(corte, de, a, explicación)]."""
    movidos = []
    for i, c in enumerate(cortes):
        ini, fin = limites(cortes, L, dur)
        R = sobra_en_corte(cortes, L, dur, i)
        if R < 0.05 or i in saltar or c.get("fijo") or recorte_desplazado(cortes, L, dur, i, fin):
            continue
        s0 = fin[i]
        if c.get("entre"):
            lo_m, hi_m = c["entre"][0] - RECORTE_HOLGURA, c["entre"][1] - R + RECORTE_HOLGURA
        else:
            lo_m, hi_m = s0 - RECORTE_MOVER, s0 + RECORTE_MOVER
        # (y hasta RECORTE_FUERA s más allá, pagando RECORTE_FUERA_DB por segundo: solo gana si dentro no hay dónde
        # quitarlo sin partir una frase; la imagen se desplaza ese rato, la frase queda entera)
        lo, hi = max(lo_m - RECORTE_FUERA, ini[i] + 0.3), min(hi_m + RECORTE_FUERA, fin[i + 1] - R - 0.3)
        if hi <= lo + 0.01:
            continue
        lv, a = voz_db(es, fs, lo - 1.5, hi + R + 1.5)
        if len(lv) < 30:
            continue
        m = uniform_filter1d(lv, 10)
        # los trozos de voz (frases: con huecos de menos de PAUSA_FRASE dentro, como entre «¿Te» e «importa»), para ver
        # si un borde cae dentro de una frase y qué queda pegado a cada borde
        voz = np.append(lv > np.percentile(lv, 90) - PAUSA_VOZ, False)
        trozos, s_ = [], None
        for j_, v_ in enumerate(voz):
            if v_ and s_ is None:
                s_ = j_
            elif not v_ and s_ is not None:
                if trozos and s_ - trozos[-1][1] < PAUSA_FRASE * 100:
                    trozos[-1] = (trozos[-1][0], j_)
                else:
                    trozos.append((s_, j_))
                s_ = None

        def borde(t, antes):
            # (la media de los 100 ms que se quedan y lo más fuerte a ±30 ms del corte: con la media sola, una sílaba
            # corta justo en el borde se diluía en el silencio de detrás; Top Dog 27:39,75, en mitad de «¿Te...»)
            j = min(max(int(round((t - a) * 100)), 0), len(m) - 1)
            return max(float(m[min(max(j + (-5 if antes else 5), 0), len(m) - 1)]),
                       float(lv[max(j - 3, 0):j + 4].max()))

        def isla(t, antes):
            # lo que queda pegado al borde es un trozo de voz corto (RECORTE_ISLA) y la voz que se va con el recorte
            # le sigue (o le precede) a menos de 1 s: una frase partida en una pausa de dentro, como el «¿Por» de
            # «¿Por qué?» (Top Dog 2:18,9) o el «Pero...» de «Pero... ¡Haz el muerto!»
            j = int(round((t - a) * 100))
            if antes:
                k_ = [q for q, (s0_, e0_) in enumerate(trozos) if e0_ <= j + 3]
                if not k_ or k_[-1] == len(trozos) - 1:
                    return False
                (s1, e1), (s2, _) = trozos[k_[-1]], trozos[k_[-1] + 1]
                return e1 - s1 < RECORTE_ISLA * 100 and s2 - e1 <= 100
            k_ = [q for q, (s0_, e0_) in enumerate(trozos) if s0_ >= j - 3]
            if not k_ or k_[0] == 0:
                return False
            (s1, e1), (_, e0) = trozos[k_[0]], trozos[k_[0] - 1]
            return e1 - s1 < RECORTE_ISLA * 100 and s1 - e0 <= 100

        def dentro(t):
            # (en un hueco de dentro de una frase: el cierre de una «p», entre dos palabras; Top Dog 27:39,98, en
            # mitad de «¿Te importa...»)
            j = int(round((t - a) * 100))
            return any(s0_ + 2 < j < e0_ - 2 for s0_, e0_ in trozos)

        # lo que dura la pausa en la que cae cada punto (0 en la voz), para los respiros
        pausa = np.zeros(len(voz))
        j_ = 0
        while j_ < len(voz):
            if voz[j_]:
                j_ += 1
                continue
            k2 = j_
            while k2 < len(voz) and not voz[k2]:
                k2 += 1
            pausa[j_:k2] = (k2 - j_) / 100
            j_ = k2

        def pausa_en(t):
            return float(pausa[min(max(int(round((t - a) * 100)), 0), len(pausa) - 1)])

        def breve(t):
            return 0.0 < pausa_en(t) < PAUSA_CLARA

        # dónde acaba una frase según Whisper (su puntuación, o un hueco de FRASE_FIN_HUECO s entre dos palabras)
        pal = palabras(max(0.0, lo - 1.0), hi + R + 1.0) if palabras else None

        def hueco_w(t):
            # el hueco entre dos palabras según Whisper en el que cae t (con 0,1 s de margen a cada lado de ellas), o 0
            if not pal or any(s_w - 0.1 < t < e_w + 0.1 for _, s_w, e_w in pal):
                return 0.0
            antes = [e_w for _, _, e_w in pal if e_w <= t]
            despues = [s_w for _, s_w, _ in pal if s_w >= t]
            return (min(despues) if despues else t + 5.0) - (max(antes) if antes else t - 5.0)

        if pal is not None:
            # con Whisper, lo que no tiene palabras es pausa aunque suene música en la banda de la voz (1x01, 37:02-37:07
            # del doblaje: 5,3 s entre «...el frío.» y «En estos momentos» que la banda daba por voz; los recortes de
            # 1,04 y 1,3 s de al lado partían «...avanzado [20 kilómetros] antes» y «En estos momentos [no me encuentro
            # bien]»)
            pausa_banda, dentro_banda, isla_banda = pausa_en, dentro, isla

            def pausa_en(t):
                return max(pausa_banda(t), hueco_w(t))

            def dentro(t):
                return dentro_banda(t) and hueco_w(t) < PAUSA_CLARA

            def isla(t, antes):
                return isla_banda(t, antes) and hueco_w(t) < PAUSA_CLARA

        def frase(t):
            if not pal:
                return 0.0
            # (una pausa así de la voz separa dos frases aunque Whisper no ponga el punto y alargue la palabra de al
            # lado hasta ella: 1x02, 33:46,4 del doblaje, «...este lugar es precioso | El Moab forma parte...», 1,2 s;
            # salvo que lo de después siga la frase: fin_de_frase)
            if pausa_banda(t) >= FRASE_FIN_HUECO:
                a_ = [w for w in pal if (w[1] + w[2]) / 2 < t]
                d_ = [w for w in pal if (w[1] + w[2]) / 2 >= t]
                return (0.0 if not (a_ and d_) or fin_de_frase([w[0] for w in a_], [w[0] for w in d_], pausa_banda(t))
                        else RECORTE_FRASE)
            if any(s_w + 0.03 < t < e_w - 0.03 for _, s_w, e_w in pal):
                return RECORTE_DENTRO
            antes = [w for w in pal if w[2] <= t + 0.03]
            despues = [w for w in pal if w[1] >= t - 0.03]
            if not antes or not despues:
                return 0.0
            return (0.0 if fin_de_frase([w[0] for w in antes], [w[0] for w in despues], despues[0][1] - antes[-1][2])
                    else RECORTE_FRASE)

        def nivel(x):
            return (max(borde(x, True), borde(x + R, False))
                    + RECORTE_PARTIDA * (isla(x, True) + isla(x + R, False))
                    + RECORTE_DENTRO * (dentro(x) + dentro(x + R))
                    + RECORTE_BREVE * (breve(x) + breve(x + R)) + frase(x) + frase(x + R))
        def limpio(x):
            # los dos bordes en pausas de verdad (ni respiros ni huecos de dentro de una frase), sin dejar nada suelto y,
            # con Whisper, donde acaban las frases
            return (pausa_en(x) >= PAUSA_CLARA and pausa_en(x + R) >= PAUSA_CLARA and not (dentro(x) or dentro(x + R))
                    and not (isla(x, True) or isla(x + R, False)) and frase(x) + frase(x + R) == 0)

        sobra0, sobra1 = c["entre"] if c.get("entre") else (lo_m, hi_m + R)

        # las frases: con Whisper, sus palabras hasta un final (puntuación o hueco de FRASE_FIN_HUECO); si no, los trozos
        # de voz
        if pal:
            frases_, cur = [], None
            for n_, (w_, s_w, e_w) in enumerate(pal):
                cur = [s_w, e_w] if cur is None else [cur[0], e_w]
                if n_ + 1 == len(pal) or fin_de_frase([x[0] for x in pal[max(0, n_ + 1 - PUNTUA_LADO):n_ + 1]],
                                                      [x[0] for x in pal[n_ + 1:n_ + 1 + PUNTUA_LADO]],
                                                      pal[n_ + 1][1] - e_w):
                    frases_.append(tuple(cur))
                    cur = None
        else:
            frases_ = [(a + s_ / 100, a + e_ / 100) for s_, e_ in trozos]

        def quita_ajena(x):
            # se lleva entera una frase que está toda fuera de lo que la imagen dice que sobra (entre sus dos cambios de
            # plano: lo de fuera, el original sí lo tiene). (Una frase que empieza dentro puede irse: 1x01 26:32, «Ahí
            # está.» empezaba 0,4 s antes del cambio de plano, y por no llevársela se partía «...para desenrollar [el
            # pescado]»)
            return any(x <= f0 and f1 <= x + R and (f1 <= sobra0 or f0 >= sobra1) for f0, f1 in frases_)

        ss = np.arange(lo, hi + 1e-6, 0.01)
        fuera = np.maximum(lo_m - ss, 0.0) + np.maximum(ss - hi_m, 0.0)
        coste = np.array([nivel(x) for x in ss]) + 2.0 * np.abs(ss - s0) + RECORTE_FUERA_DB * fuera
        # fuera de donde la imagen pone el salto, solo si dentro no hay dónde quitarlo limpio, y fuera sí sin llevarse
        # una frase que el original tiene (eso sería quitar una frase para no partir otra: la prueba recorte_en_su_sitio,
        # de la 1.4.11)
        dentro_m = fuera <= 1e-9
        if dentro_m.any():
            limpio_dentro = any(limpio(float(x)) for x in ss[dentro_m][::5])
            vale = dentro_m | np.array([f_ > 1e-9 and not limpio_dentro and limpio(float(x)) and not quita_ajena(float(x))
                                        for x, f_ in zip(ss, fuera)])
            coste = np.where(vale, coste, np.inf)
        else:
            # (lo que sobra no cabe entre los cambios de plano que acotan el salto: todo sitio se sale; también entonces,
            # los que no parten una frase, si los hay. 1x02, 34:35 del doblaje: un recorte de 35,7 s en un resumen de
            # 34,5 s quitaba «Debéis tener» de «Debéis tener mucho cuidado...», y 3,5 s antes cabía entero)
            vale = np.array([limpio(float(x)) and not quita_ajena(float(x)) for x in ss])
            if vale.any():
                coste = np.where(vale, coste, np.inf)
        j = int(np.argmin(coste))
        movido = coste[j] <= nivel(s0) - 3.0
        if pal is not None:
            # las frases de lo que el original no tiene que se quedan, con el audio original (el trozo de frase que deja
            # un borde que la parte lo arregla la comprobación del montaje, castellano_a_medias)
            x = float(ss[j]) if movido else s0
            vo = []
            for z0, z1 in ajenos:
                if min(z1, x + R) - max(z0, x) <= 0:
                    continue
                for f0, f1 in frases_:
                    if z0 - 0.3 <= f0 and f1 <= z1 + 0.3 and (f1 <= x or f0 >= x + R):
                        vo.append((f0 - 0.1, f1 + 0.1, "una frase de lo que el original no tiene (resumen o avance) "
                                   "que no cabe en lo que se quita"))
            if vo:
                c["vo"] = vo
        if movido:
            x = float(ss[j])
            i_a, i_b = int(x * 100), int((x + R) * 100)
            suelo = max(float(db[max(i_a - 10, 0):i_a].min()) if 0 < i_a <= len(db) else -120.0,
                        float(db[i_b:i_b + 10].min()) if i_b < len(db) else -120.0)
            como = f"pausas de {pausa_en(x):.2f} y {pausa_en(x + R):.2f} s".replace(".", ",")
            if fuera[j] > 0.05:
                como += f"; {fuera[j]:.1f} s fuera de donde la imagen pone el salto".replace(".", ",")
            if pal is not None:
                como += ("; donde acaban las frases según Whisper" if frase(x) + frase(x + R) == 0
                         else "; Whisper no ve ahí un final de frase claro")
            movidos.append((i, c["c"], x + R / 2, como))
            c.update(c=x + R / 2, q0=x, q1=x + R, suelo=suelo, en_pausas=True)
    return movidos


# Rodeos de desfase con la voz seguida (El último superviviente 1x01, 4:04-4:31 del doblaje: la emisión de TV trae los
# planos algo cambiados, -2,2, -2, +2 y +2,3 s en 27 s, y vuelve al desfase de antes; la narración no para en todo ese
# rato y cada corte partía una frase: «puede ser [aterrador y es más fácil de lo que podéis] imaginaros», «con 11 años
# [de experiencia, Brennan Hawkins]», y dos rellenos en inglés que repetían lo que el castellano decía después). Si el
# desfase se aparta y vuelve (EXCURSION_VUELTA) en EXCURSION_MAX s o menos y alguno de sus cortes cae en plena voz (sin
# una pausa cerca que pueda con él), el rodeo no se corta: va con el desfase de antes y la imagen, ese rato, unos
# segundos desplazada
EXCURSION_MAX = 30.0        # s que dura, como mucho, el rodeo
EXCURSION_VUELTA = 0.3      # s: lo que puede diferir el desfase al que vuelve del de antes
EXCURSION_SALTO = 5.0       # s que se aparta, como mucho...
EXCURSION_MIN = 1.0         # ...y como poco (menos son ajustes finos de la sincronía: el contraste, unas décimas)
EXCURSION_BUSCA = 2.5       # s alrededor de cada corte donde se busca una pausa que pueda con él


def pausas_voz(es, fs, a, b):
    """[(desde, hasta)] (s del doblaje) de las pausas de la voz (banda de la voz, PAUSA_VOZ) que tocan a-b."""
    lv, a0 = voz_db(es, fs, a - 3.0, b + 3.0)
    if len(lv) < 30:
        return []
    voz = lv > np.percentile(lv, 90) - PAUSA_VOZ
    out, j = [], 0
    while j < len(voz):
        if voz[j]:
            j += 1
            continue
        k2 = j
        while k2 < len(voz) and not voz[k2]:
            k2 += 1
        if a0 + k2 / 100 > a and a0 + j / 100 < b:
            out.append((a0 + j / 100, a0 + k2 / 100))
        j = k2
    return out


def excursiones_con_voz(es, fs, cortes, L, dur, db):
    """Los rodeos de desfase con la voz seguida (lo de arriba), sin cortar: devuelve (cortes, desfases, [(desde, hasta
    del doblaje, desfases del rodeo, el de antes, el de después)])."""
    cortes, L = [dict(c) for c in cortes], list(L)
    hechos = []

    def en_voz(m):
        # el corte m cae en plena voz: ninguna pausa a EXCURSION_BUSCA s que pueda con lo que quita (entero) o, si
        # mete, de PAUSA_CLARA
        R = L[m] - L[m + 1]
        c = cortes[m]["c"]
        hace_falta = R + 0.1 if R > 0 else PAUSA_CLARA
        return not any(p1 - p0 >= hace_falta for p0, p1 in pausas_voz(es, fs, c - EXCURSION_BUSCA, c + EXCURSION_BUSCA))

    i = 1
    while i < len(L) - 1:
        ini, fin = limites(cortes, L, dur)
        k = i - 1
        j_ok = None
        for j in range(i, len(L) - 1):
            if fin[j] - ini[i] > EXCURSION_MAX or abs(L[j] - L[k]) > EXCURSION_SALTO:
                break
            if abs(L[j + 1] - L[k]) <= EXCURSION_VUELTA:
                j_ok = j
                break
        if j_ok is None or max(abs(x - L[k]) for x in L[i:j_ok + 1]) < EXCURSION_MIN or \
                not any(en_voz(m) for m in range(k, j_ok + 1)):
            i += 1
            continue
        j = j_ok
        hechos.append((ini[i], fin[j], L[i:j + 1], L[k], L[j + 1]))
        # los tramos del rodeo, con el desfase de antes: sin sus cortes; el último (lo que queda de diferencia), al
        # silencio más largo de alrededor, o fuera si no llega a 40 ms
        resto = L[j + 1] - L[k]
        ultimo = cortes[j]
        del cortes[k:j], L[k + 1:j + 1]
        if abs(resto) < 0.04:
            del cortes[k], L[k + 1]
        else:
            # (en la pausa de la voz más larga de alrededor: con el silencio más largo de todo el sonido caía en mitad de
            # «intentad mantener la | calma», 1x01 4:33)
            cortes[k] = {x: v for x, v in ultimo.items() if x not in ("entre", "en_pausas")}
            ps = [q for q in pausas_voz(es, fs, ultimo["c"] - 2 * EXCURSION_BUSCA, ultimo["c"] + 2 * EXCURSION_BUSCA)
                  if q[1] - q[0] >= max(PAUSA_CLARA, abs(resto) + 0.1)]
            if ps:
                p0, p1 = max(ps, key=lambda q: q[1] - q[0])
                trozo_db = db[max(int(p0 * 100), 0):max(int(p1 * 100), 1)]
                cortes[k].update(c=(p0 + p1) / 2, q0=p0, q1=p1,
                                 suelo=float(trozo_db.min()) if len(trozo_db) else ultimo.get("suelo", -60.0))
            else:
                cortes[k].update(punto_silencio(db, ultimo["c"], EXCURSION_BUSCA))
        i = k + 1
    return cortes, L, hechos


# Medida con la imagen: el castellano va donde va su imagen, pero dentro del propio archivo del doblaje el sonido puede ir
# desfasado de la imagen (una grabación de TV: Kojak 4x10, de Popular TV en AVI, 180 ms tarde, y al principio se oía
# en inglés lo que luego repetía el castellano). Aunque los dos audios apenas se parezcan (otra mezcla), lo poco que
# comparten (música, golpes) cae siempre en el mismo desplazamiento respecto a donde lo pone la imagen
BANDA_AV = (60, 300)       # Hz: donde más comparten dos audios con mezclas distintas (Kojak 4x10: 28 ventanas, del
                           # principio al final; con toda la banda, 12 y solo del principio)
MIN_AV = 0.04              # s: un desfase menor (un fotograma) no se toca


def ventanas_sonido(es8, en8, tramos, largo=8.0, paso=4.0):
    """Ventanas de 8 s cada 4 s de cada tramo del doblaje (es8, mono a AR) frente al original (en8, mono a AR, ya a la
    velocidad del resultado) donde las pone la imagen (tramos: [(desde, hasta, desfase)] en s del doblaje; desfase hasta
    el resultado sin el retraso del original), en ±1 s y en la banda BANDA_AV. Devuelve las que se parecen algo
    (> 0,08): array [centro, tramo, desplazamiento (negativo si su sonido va tarde), parecido]."""
    sos = butter(4, BANDA_AV, btype="band", fs=AR, output="sos")
    a, b = sosfiltfilt(sos, es8).astype(np.float32), sosfiltfilt(sos, en8).astype(np.float32)
    W, B, out = int(largo * AR), AR, []
    for i, (s0, s1, desf) in enumerate(tramos):
        for t0 in np.arange(s0, s1 - largo, paso):
            i0, o0 = int(t0 * AR), int((t0 + desf(t0 + largo / 2)) * AR) - B
            if o0 < 0 or o0 + W + 2 * B > len(b) or i0 + W > len(a):
                continue
            x, y = a[i0:i0 + W], b[o0:o0 + W + 2 * B]
            nx = float(np.linalg.norm(x))
            if nx < 1e-4:
                continue
            cs = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
            cc = fftconvolve(y, x[::-1], mode="valid") / (np.sqrt(np.maximum(cs[W:] - cs[:-W], 1e-12)) * nx)
            j = int(np.argmax(cc))
            if cc[j] > 0.08:
                out.append((t0 + largo / 2, i, (j - B) / AR, float(cc[j])))
    return np.array(out).reshape(-1, 4)


def pico_sonido(v, minimo=10, solape=1.0):
    """El desplazamiento que más se repite entre las ventanas v (filas de ventanas_sonido) si lo dicen al menos `minimo`
    y el triple de las que caerían ahí por casualidad (en ±40 ms de ±1 s, un 4 %): (desplazamiento, cuántas lo dicen,
    cuáles) o None. solape: cuántas ventanas seguidas comparten el mismo sonido (largo / paso): no son pruebas
    distintas, así que `minimo` cuenta trozos de sonido distintos (Diagnóstico asesinato 6x04 medido con la imagen: 13
    ventanas de 6 s cada 2 s, en un trecho sin nada en común con el original, cayeron en +309 ms por casualidad, unos 4
    trozos de sonido con parecidos de 0,12-0,18, y ese trozo quedó 307 ms descolocado)."""
    if len(v) < minimo * solape:
        return None
    h, bb = np.histogram(v[:, 2], bins=np.arange(-1.0, 1.0001, 0.02), weights=v[:, 3])
    centro = bb[int(np.argmax(h))] + 0.01
    cerca = np.abs(v[:, 2] - centro) <= 0.04
    if cerca.sum() < max(minimo * solape, 3 * len(v) * 0.04):
        return None
    return float(np.median(v[cerca, 2])), int(cerca.sum()), cerca


def desfase_imagen_sonido(es8, en8, tramos):
    """Desfase entre el sonido y la imagen del doblaje en todo el episodio (ventanas_sonido, pico_sonido), o None.
    Devuelve (desfase en s: negativo si su sonido va tarde, ventanas que lo dicen, ventanas que se parecen algo)."""
    v = ventanas_sonido(es8, en8, tramos)
    r = pico_sonido(v, solape=2.0)          # (ventanas de 8 s cada 4 s)
    return (r[0], r[1], len(v)) if r else None


# ...y puede no ser el mismo en todo el episodio: en el Kojak 4x24 (DVDRip con el audio latino puesto a mano) iba 430 ms
# adelantado hasta el 10:14, 490 hasta el 18, nada del 20 al 26... y no coincidía con los saltos de la imagen: donde al
# vídeo del DVD le faltan unos fotogramas (8:52, 0,2 s) el sonido sigue entero, y ese salto lo descolocaba más. Con un
# único desfase (el más repetido, +431 ms, no llegaba a fiarse) quedaba todo algo desfasado. Si las ventanas de un tramo
# dicen claramente otro desplazamiento, se sigue al sonido en ese tramo (y si cambia dentro del tramo, se parte)
VENTANA_AV_TRAMO = (6.0, 2.0)  # s de cada ventana y cada cuánto, para medirlo por tramos (con 8 s cada 4, del 20 al 26
                              # del 4x24 salía de -82 a +74 ms; con 6 s, -10 limpio)
MIN_AV_TRAMO = 10          # trozos de sonido distintos (ventanas sin solaparse) que tienen que decir lo mismo en un
                           # tramo, o en cada parte si se parte: 30 ventanas de 6 s cada 2 s, unos 60 s (hasta la 1.4.4
                           # eran 10 ventanas, 20 s, y 13 por casualidad descolocaron 307 ms un trozo: pico_sonido)
SOLAPE_AV_TRAMO = VENTANA_AV_TRAMO[0] / VENTANA_AV_TRAMO[1]
AV_VARIABLE = 0.2          # s que tiene que apartarse alguna parte del más repetido para seguir al sonido por tramos:
                           # lo que se nota (4x24: +0,43 a +0,5 s adelantado); en el 4x10, ya corregido, las partes
                           # quedaban a -2/-106/-40 ms del resto y con un único desfase iba bien


def partes_sonido(v, nivel=0):
    """Las partes de un tramo (sus ventanas, en orden) con un mismo desplazamiento del sonido: [(primera, última ventana
    que lo dicen, desplazamiento, cuántas)], o [] si no se sabe. Se parte en dos si cada lado dice claramente uno
    distinto (MIN_SALTO_VIDEO o más) y entre los dos lo dicen al menos MIN_AV_TRAMO ventanas más que sin partir."""
    r = pico_sonido(v, MIN_AV_TRAMO, SOLAPE_AV_TRAMO)
    mejor = None
    n_min = int(round(MIN_AV_TRAMO * SOLAPE_AV_TRAMO))         # (en ventanas)
    if nivel < 4 and len(v) >= 2 * n_min:
        # (aunque el tramo entero no diga nada claro: con dos desplazamientos a medias, ninguno destaca en todo él)
        for k in range(n_min, len(v) - n_min + 1):
            a, b = pico_sonido(v[:k], MIN_AV_TRAMO, SOLAPE_AV_TRAMO), pico_sonido(v[k:], MIN_AV_TRAMO, SOLAPE_AV_TRAMO)
            if (a and b and abs(a[0] - b[0]) >= MIN_SALTO_VIDEO and a[1] + b[1] >= (r[1] if r else 0) + n_min
                    and (mejor is None or a[1] + b[1] > mejor[0])):
                mejor = (a[1] + b[1], k)
    if mejor:
        return partes_sonido(v[:mejor[1]], nivel + 1) + partes_sonido(v[mejor[1]:], nivel + 1)
    if r is None:
        return []
    sel = v[r[2]]
    return [(float(sel[0, 0]), float(sel[-1, 0]), r[0], r[1])]


def seguir_al_sonido(v, L, cortes, db, dur, p):
    """Si el sonido del doblaje no va igual de desfasado de su imagen en todos los tramos (partes_sonido de las
    ventanas_sonido v; los tramos sin ventanas que lo digan, como el más cercano que sí), cada trozo va con su
    desplazamiento: los cambios dentro de un tramo, con un corte en el silencio entre las ventanas de cada lado; y los
    cortes de la imagen que el sonido no tiene (los dos lados quedan a menos de un fotograma), fuera.
    Solo si alguna parte se aparta AV_VARIABLE o más del desplazamiento más repetido del episodio; los tramos sin ventanas
    que lo digan van con ese (o, si no lo hay, con el del tramo medido más cercano).
    Devuelve (L, cortes, partes [(desde, hasta, desplazamiento, ventanas)], el más repetido o None) o None si va igual
    en todo el episodio (desfase_imagen_sonido)."""
    por_tramo = [partes_sonido(v[v[:, 1] == i]) for i in range(len(L))]
    medidos = [i for i, x in enumerate(por_tramo) if x]
    if not medidos:
        return None
    g = pico_sonido(v, solape=SOLAPE_AV_TRAMO)
    comun = g[0] if g else float(np.median([x[2] for i in medidos for x in por_tramo[i]]))
    if all(abs(x[2] - comun) < AV_VARIABLE for i in medidos for x in por_tramo[i]):
        return None
    nL, nc, partes = [], [], []
    for i in range(len(L)):
        if por_tramo[i]:
            ps = por_tramo[i]
        elif g:
            ps = [(None, None, comun, 0)]
        else:                            # sin medida: como el tramo medido más cercano (el de antes, si empatan)
            j = min(medidos, key=lambda j: abs(j - i))
            ps = [(None, None, por_tramo[j][-1 if j < i else 0][2], 0)]
        for k, x in enumerate(ps):
            if k:
                nc.append(punto_entre(db, ps[k - 1][1], x[0], x[2] - ps[k - 1][2]))
            nL.append(L[i] + x[2])
            partes.append(x)
        if i < len(L) - 1:
            nc.append(cortes[i])
    quitados, i = 0, 0
    while i < len(nc):
        if abs(nL[i + 1] - nL[i]) < 0.04:
            nL[i:i + 2] = [(nL[i] + nL[i + 1]) / 2]
            del nc[i]
            quitados += 1
        else:
            i += 1
    if quitados:
        p(f"Siguiendo al sonido: {quitados} corte{'s' if quitados > 1 else ''} de la imagen que el sonido no tiene "
          f"(fotogramas que le faltan al vídeo del doblaje, no a su audio) se quita{'n' if quitados > 1 else ''}")
    return nL, nc, [x for x in partes if x[0] is not None], (comun if g else None)


# Con una guía (la versión original dentro del doblaje) se mide con ella y se daba por hecho que la pista doblada va a la
# par dentro del archivo, y la verificación también se hacía con la guía. No siempre va: en Diagnóstico asesinato S06
# (avi con el castellano de la TDT y la VO de un DVD) el castellano iba de -90 a +180 ms de la VO, distinto en cada
# trozo (quien hizo el avi no dejó las dos pistas a la par), y la verificación daba «0,0 ms»; el usuario lo notó en el
# 6x04 (~200 ms, 02-11-2026). Ahora la propia pista doblada se contrasta con el original donde la pone la guía: lo que
# comparten (música y efectos) dice cuánto se aparta, y si se aparta claramente se corrige por trozos, con cortes en sus
# silencios. Probado a mano en siete episodios de esa serie antes de ponerlo aquí: de 90-180 ms a 0 ms de mediana
CONTRASTE_VENTANA = (15.0, 5.0)  # s de cada ventana y cada cuánto
CONTRASTE_BUSCA = 0.6            # s a cada lado de donde la pone la guía
CONTRASTE_FIABLE = 0.3           # parecido para dar una ventana por buena (con la mezcla o con los graves)
CONTRASTE_FLOJA = 0.2            # por debajo, la ventana no cuenta
CONTRASTE_AMBIGUA = 0.85         # otro pico así de alto a más de 10 ms (un timbre, música con ritmo: picos cada 14-30
                                 # ms casi iguales): la ventana no dice nada (el teléfono del 6x04 se tomaba por -300 ms)
CONTRASTE_CAMBIO = 1.0           # lo que cuesta cambiar de desfase en el recorrido (unas pocas ventanas claras)
CONTRASTE_JUNTAR = 0.015         # s: escalones menores se juntan si el trozo unido sigue apretado (±10 ms): no merece
                                 # la pena un corte por lo que no se nota
CONTRASTE_MIN = 0.015            # s: si ningún trozo se aparta tanto, va a la par de la guía y no se toca
CONTRASTE_MIN_VENTANAS = 10      # menos ventanas buenas: no se puede contrastar
CONTRASTE_LEJOS = 3.0            # s: al verificar, lo que no encaja a ±CONTRASTE_BUSCA se busca hasta aquí
CONTRASTE_LEJOS_SEGUIDAS = 2     # ventanas seguidas (de 15 s cada 5: unos 20 s) para buscarlas tan lejos
CONTRASTE_LEJOS_ENCAJA = 0.4     # parecido para darla por encajada lejos (más que en su sitio: hay más casualidades)
CONTRASTE_CORTO = 0.5            # parecido que tiene que dar la única ventana de un tramo corto para fiarse de ella
CONTRASTE_DUDA = 20.0            # s: si el cambio de un corte nuevo puede estar en cualquier punto de un hueco así (sin
                                 # ventanas buenas de ningún lado), se avisa: va en su silencio más largo, pero no se sabe
CONTRASTE_DUDA_SALTO = 0.040     # s: ...solo si el salto se notaría de caer en otro sitio (22 ms en el 6x04, no)
# Un máximo en el borde de la búsqueda no es un pico: el parecido sigue subiendo hacia fuera y el de verdad, si lo hay,
# está más lejos (como en las voces, pico_voz). El increíble Hulk 2x03 (1.4.37): dos ventanas en ±600 ms justos, las
# únicas del episodio, hacían un trozo de 53 s «600 ms tarde» entre ventanas que decían +200; el castellano salía 0,83 s
# adelantado y el usuario lo oyó
CONTRASTE_BORDE = 0.04           # s
# Comparando la onda, si queda sin medir o con pocas ventanas esta parte del episodio, se mide también con las envolventes
# y valen ellas si dejan dudoso la mitad o menos (1.4.38; El increíble Hulk 2x10 y 2x13: la guía encaja por la onda, pero
# el castellano lleva el tono corregido: 0 ventanas buenas en uno y 20 de 46 minutos dudosos en el otro)
CONTRASTE_DUDOSO = 0.25


def curvas_contraste(x, y, ventanas, largo=CONTRASTE_VENTANA[0], busca=CONTRASTE_BUSCA):
    """Para cada ventana (desde, desfase) en s: el parecido de x[desde, desde + largo] (mono a AR, tiempo del doblaje)
    con y (mono a AR, tiempo del resultado sin el retraso del original, como en ventanas_sonido) donde la pone el
    desfase, ±busca. Devuelve (curvas [ventana, ms]: el máximo de cada ms, desplazamiento del pico en ms afinado (nan si
    la ventana no se puede medir, o tiene el máximo en el borde de la búsqueda: CONTRASTE_BORDE)). Positivo: en el
    original suena más tarde de donde lo pone el desfase."""
    W, B, M = int(largo * AR), int(busca * AR), AR // 1000
    borde = int(CONTRASTE_BORDE * AR)
    nb = int(round(busca * 1000))
    N = 1 << int(np.ceil(np.log2(W + 2 * B)))
    curvas = np.zeros((len(ventanas), 2 * nb + 1), np.float32)
    picos = np.full(len(ventanas), np.nan)
    for w, (t0, desf) in enumerate(ventanas):
        i0, o0 = int(round(t0 * AR)), int(round((t0 + desf) * AR)) - B
        if i0 < 0 or o0 < 0 or i0 + W > len(x) or o0 + W + 2 * B > len(y):
            continue
        a, b = x[i0:i0 + W].astype(np.float64), y[o0:o0 + W + 2 * B].astype(np.float64)
        na = float(np.sqrt((a ** 2).sum()))
        if na < 1e-6 or b.std() < 1e-7:
            continue
        c = np.fft.irfft(np.fft.rfft(b, N) * np.conj(np.fft.rfft(a, N)), N)[:2 * B + 1]
        cs = np.concatenate(([0.0], np.cumsum(b ** 2)))
        c = c / (np.sqrt(np.maximum(cs[W:W + 2 * B + 1] - cs[:2 * B + 1], 1e-18)) * na)
        k = int(np.argmax(c))
        if min(k, 2 * B - k) <= borde:
            continue
        d = 0.0
        if 0 < k < 2 * B:
            den = c[k - 1] - 2 * c[k] + c[k + 1]
            d = 0.5 * (c[k - 1] - c[k + 1]) / den if den else 0.0
        picos[w] = (k - B + d) / AR * 1000
        cp = np.concatenate((np.full(M // 2, -1.0), c, np.full(M, -1.0)))
        curvas[w] = cp[:(2 * nb + 1) * M].reshape(2 * nb + 1, M).max(axis=1)
    return curvas, picos


def ambigua(c):
    """La curva tiene otro pico casi igual (CONTRASTE_AMBIGUA) a más de 10 ms del mejor, con un valle entre los dos (un
    timbre, música con ritmo): no dice dónde va. (Un solo pico ancho, como el de una envolvente, no es ambiguo.)"""
    k = int(np.argmax(c))
    top = float(c[k])
    picos = np.where((c == maximum_filter(c, size=7)) & (c >= CONTRASTE_AMBIGUA * top))[0]
    for j in picos[np.abs(picos - k) > 10]:
        a, b = sorted((j, k))
        if float(c[a:b + 1].min()) < float(c[j]) - 0.1 * top:
            return True
    return False


def envolvente_grave(x):
    """La envolvente de los graves (40-250 Hz, suavizada a 25 Hz, sin su media de ±1 s): con el tono corregido la onda
    no coincide nunca, pero los golpes de la música y los efectos sí (un doblaje fabricado así: 0,95-0,97, estable a
    ±1 ms; con la onda, 0,04-0,14)."""
    e = sosfiltfilt(butter(2, 25, fs=AR, output="sos"),
                    np.abs(sosfiltfilt(butter(4, (40, 250), btype="band", fs=AR, output="sos"),
                                       np.asarray(x, np.float64))))
    return (e - uniform_filter1d(e, 2 * AR)).astype(np.float32)


# Con el tono corregido solo se contrastaba con los graves (envolvente_grave), que miden poco: en los AVI de El increíble
# Hulk T2 (1.4.38) muchos trozos se quedaban con 2-7 ventanas buenas, y lo que decidía era la imagen, que en esos AVI va
# con la guía inglesa y no con el castellano (los dejaba 0,15-0,4 s descolocados). Las subidas de energía de todo el
# sonido (golpes, portazos, motores, entradas de la música: solo cuándo sube, no cuánto suena) las comparten el doblaje
# y el original aunque la mezcla, el tono y el idioma sean otros, y miden donde los graves no: en el Hulk 2x03,
# 16:16-18:08, 25 ventanas claras frente a 2
SUBIDAS_TRAMA = 0.005        # s de cada medida de energía
SUBIDAS_SUAVE = 0.015        # s con que se suaviza lo que sube


def subidas_energia(x):
    """Las subidas de energía de x (mono a AR): log-energía en SUBIDAS_TRAMA, solo lo que sube respecto a la trama
    anterior, suavizado y sin su media de ±1 s (como envolvente_grave, para que el parecido no salga por el nivel)."""
    n = max(1, int(round(SUBIDAS_TRAMA * AR)))
    e = np.log10(uniform_filter1d(np.square(np.asarray(x, np.float64)), n) + 1e-9)
    s = np.zeros_like(e)
    s[n:] = np.maximum(e[n:] - e[:-n], 0.0)
    s = uniform_filter1d(s, max(1, int(round(SUBIDAS_SUAVE * AR))))
    return (s - uniform_filter1d(s, 2 * AR)).astype(np.float32)


def sin_retardo(y, ref):
    """y (el original acelerado sin cambiar el tono) sin el retardo que le ha añadido atempo respecto a ref (el mismo
    original remuestreado, con el que se ha colocado la guía): un doblaje fabricado con el tono corregido salía 10-12 ms
    «adelantado» de su guía en los trozos que iban a la par. Se mide con la envolvente de los graves cada 30 s."""
    ventanas = [(float(t), 0.0) for t in np.arange(5.0, min(len(y), len(ref)) / AR - 25.0, 30.0)]
    if not ventanas:
        return y
    C, picos = curvas_contraste(envolvente_grave(ref), envolvente_grave(y), ventanas)
    ok = (C.max(axis=1) >= 0.5) & np.isfinite(picos)
    if ok.sum() < 3:
        return y
    n = int(round(float(np.median(picos[ok])) / 1000 * AR))
    return y[n:] if n > 0 else np.concatenate([np.zeros(-n, np.float32), y])


def senales_contraste(x, y, envolvente=False, y_golpes=None):
    """Los pares de señales (doblaje, original) con que se contrasta: la mezcla y los graves (< 250 Hz: la música y los
    golpes, sin la voz); con envolvente (el tono corregido), la envolvente de los graves y las subidas de energía
    (subidas_energia). Se filtran una vez y se miden las ventanas que hagan falta (medir_contraste). El primer par es el
    que sirve para buscar saltos (salto_en). y_golpes: el original remuestreado, para las subidas: acelerarlo sin cambiar
    el tono (atempo) emborrona los golpes (Hulk 2x02: 154 ventanas buenas; con el remuestreado, 211)."""
    if envolvente:
        return [(envolvente_grave(x), envolvente_grave(y)),
                (subidas_energia(x), subidas_energia(y if y_golpes is None else y_golpes))]
    sos = butter(4, 250, btype="low", fs=AR, output="sos")
    return [(x, y), (sosfiltfilt(sos, x).astype(np.float32), sosfiltfilt(sos, y).astype(np.float32))]


ENVOLVENTE_FS = 1000             # Hz con que se comparan las envolventes (no tienen nada por encima de ~100 Hz)
ENVOLVENTE_APOYO = 20.0          # ms: con envolventes, las ventanas que dicen esto de un trozo lo apoyan. Con la onda son 4,
                                 # pero el pico de una envolvente es ancho y baila 10-15 ms: en el Hulk 2x03, 15:56-18:26
                                 # contaba 7 ventanas de apoyo (dudoso) cuando lo decían 14 de 14 de graves y 22 de 22 de
                                 # golpes, y lo que se quedaba en «dudoso» lo movía la imagen
ENVOLVENTE_MIN = 0.025           # s: como CONTRASTE_MIN, con envolventes (con 15 ms corregía 16 de La pelu del señor Pan 3x02,
                                 # que iba a la par: es lo que baila la medida)
ENVOLVENTE_ANCHO = 12.0          # ms: lo que se reparte alrededor de su pico lo que dice cada ventana (para el recorrido)


def curvas_envolvente(x, y, ventanas, largo=CONTRASTE_VENTANA[0], busca=CONTRASTE_BUSCA):
    """Como curvas_contraste, para envolventes: a ENVOLVENTE_FS y muchas ventanas de golpe (unas 10 veces más rápido)."""
    m = AR // ENVOLVENTE_FS
    a1, b1 = (np.asarray(v[:len(v) // m * m], np.float32).reshape(-1, m).mean(1) for v in (x, y))
    W, B = int(largo * ENVOLVENTE_FS), int(round(busca * ENVOLVENTE_FS))
    borde = int(CONTRASTE_BORDE * ENVOLVENTE_FS)
    N = 1 << int(np.ceil(np.log2(W + 2 * B)))
    curvas, picos = np.zeros((len(ventanas), 2 * B + 1), np.float32), np.full(len(ventanas), np.nan)
    sitio = [(w, int(round(t0 * ENVOLVENTE_FS)), int(round((t0 + desf) * ENVOLVENTE_FS)) - B)
             for w, (t0, desf) in enumerate(ventanas)]
    sitio = [q for q in sitio if q[1] >= 0 and q[2] >= 0 and q[1] + W <= len(a1) and q[2] + W + 2 * B <= len(b1)]
    energia = np.concatenate(([0.0], np.cumsum(b1.astype(np.float64) ** 2)))
    for k in range(0, len(sitio), 64):
        grupo = sitio[k:k + 64]
        A = np.stack([a1[i:i + W] for _, i, _ in grupo]).astype(np.float64)
        Y = np.stack([b1[o:o + W + 2 * B] for _, _, o in grupo]).astype(np.float64)
        cc = np.fft.irfft(np.fft.rfft(Y, N, axis=1) * np.conj(np.fft.rfft(A, N, axis=1)), N, axis=1)[:, :2 * B + 1]
        na = np.sqrt((A ** 2).sum(1))
        for (w, _, o), c, n_a in zip(grupo, cc, na):
            nb = np.sqrt(np.maximum(energia[o + W:o + W + 2 * B + 1] - energia[o:o + 2 * B + 1], 0.0))
            if n_a < 1e-6 or nb.max() < 1e-6:
                continue
            c = c / (np.maximum(nb, 1e-3 * nb.max()) * n_a)
            q = int(np.argmax(c))
            if min(q, 2 * B - q) <= borde:
                continue
            den = c[q - 1] - 2 * c[q] + c[q + 1]
            picos[w] = (q - B + (0.5 * (c[q - 1] - c[q + 1]) / den if den else 0.0)) * 1000 / ENVOLVENTE_FS
            curvas[w] = c
    return curvas, picos


def medir_envolventes(pares, ventanas, largo=CONTRASTE_VENTANA[0], busca=CONTRASTE_BUSCA, sesgo=None):
    """Las ventanas medidas con las envolventes (graves y subidas de energía), sin las ambiguas de cada una: (curva de lo
    que dicen entre las dos [ventana, ms], pico de la que mejor mide en ms, su parecido, medidas [(picos, parecido)] de
    cada señal, sesgo). sesgo: lo que las subidas se apartan de siempre de los graves (ms; los ataques se ven antes), que
    se les descuenta; None: se mide con las ventanas que tienen las dos."""
    medidas = []
    for a, b in pares:
        cu, pk = curvas_envolvente(a, b, ventanas, largo, busca)
        fz = np.array([float(c.max()) if np.isfinite(k) and not ambigua(c) else 0.0 for c, k in zip(cu, pk)])
        medidas.append([np.where(fz > 0, pk, np.nan), fz])
    if sesgo is None:
        sesgo = 0.0
        if len(medidas) > 1:
            (p0, f0), (p1, f1) = medidas[:2]
            dos = (f0 >= CONTRASTE_FIABLE) & (f1 >= CONTRASTE_FIABLE)
            dif = (p1 - p0)[dos]
            dif = dif[np.abs(dif) < 40]
            if len(dif) >= CONTRASTE_MIN_VENTANAS:
                sesgo = float(np.median(dif))
    for med in medidas[1:]:
        med[0] = med[0] - sesgo
    nb = int(round(busca * 1000))
    ms = np.arange(-nb, nb + 1)
    C = np.zeros((len(ventanas), 2 * nb + 1), np.float32)
    for pk, fz in medidas:
        for w in np.where(fz >= CONTRASTE_FLOJA)[0]:
            C[w] += fz[w] * np.exp(-0.5 * ((ms - pk[w]) / ENVOLVENTE_ANCHO) ** 2)
    F = np.stack([fz for _, fz in medidas])
    mejor = F.argmax(axis=0)
    picos = np.stack([pk for pk, _ in medidas])[mejor, np.arange(len(ventanas))]
    return C, picos, F.max(axis=0), [tuple(m) for m in medidas], sesgo


def medir_contraste(pares, ventanas, largo=CONTRASTE_VENTANA[0], busca=CONTRASTE_BUSCA, envolvente=False, sesgo=None):
    """Las ventanas medidas con cada par de senales_contraste, quitando las ambiguas de cada una. Devuelve (curva que vale
    de cada ventana, su pico en ms, su parecido; 0 si no vale). Con envolvente, medir_envolventes."""
    if envolvente:
        return medir_envolventes(pares, ventanas, largo, busca, sesgo)[:3]
    senales = [curvas_contraste(a, b, ventanas, largo, busca) for a, b in pares]
    C = np.zeros_like(senales[0][0])
    picos, fuerza = np.full(len(ventanas), np.nan), np.zeros(len(ventanas))
    for w in range(len(ventanas)):
        validas = [(cu[w], pk[w]) for cu, pk in senales if np.isfinite(pk[w]) and not ambigua(cu[w])]
        if validas:
            C[w] = np.max([c for c, _ in validas], axis=0)
            picos[w] = max(validas, key=lambda v: float(v[0].max()))[1]
            fuerza[w] = float(C[w].max())
    return C, picos, fuerza


def recorrido_ms(E, cambio):
    """El desfase (columna, en ms) de cada ventana que da más E en total, pagando `cambio` cada vez que cambia."""
    W, D = E.shape
    dp = E[0].astype(np.float64).copy()
    atras = np.zeros((W, D), np.int32)
    for w in range(1, W):
        k = int(np.argmax(dp))
        usa = dp[k] - cambio > dp
        atras[w] = np.where(usa, k, np.arange(D))
        dp = np.where(usa, dp[k] - cambio, dp) + E[w]
    d = np.zeros(W, np.int32)
    d[-1] = int(np.argmax(dp))
    for w in range(W - 1, 0, -1):
        d[w - 1] = atras[w, d[w]]
    return d


CONTRASTE_SEGUIDAS = 3           # ventanas buenas seguidas y de acuerdo (±5 ms) que hacen trozo aunque el recorrido...
CONTRASTE_APARTE = 0.030         # s ...las haya metido en un trozo del que se apartan tanto (apartar_seguidas)


def apartar_seguidas(trozos, picos, fuerza):
    """Repaso del recorrido: si dentro de un trozo hay CONTRASTE_SEGUIDAS o más ventanas seguidas que dicen lo mismo (±5
    ms) y se apartan CONTRASTE_APARTE o más de él, son un trozo aparte; valen las flojas (CONTRASTE_FLOJA) si al menos
    una es buena. Con la envolvente (el tono corregido) las curvas son anchas y el recorrido apenas distingue -14 de
    -137 ms: en Mortadelo y Filemón 1x01, con 120 ms metidos a propósito del 3:00 al 5:00, el trozo a -14 de antes (una
    ventana buena y dos flojas, todas a -14) se lo tragaba el de -138 y se corregía 120 ms de más."""
    out = []
    for t in trozos:
        d_ms, w, tramos_ = t["d"] * 1000, t["w0"], []
        buena = lambda j: fuerza[j] >= CONTRASTE_FLOJA and np.isfinite(picos[j])
        while w <= t["w1"]:
            if buena(w) and abs(picos[w] - d_ms) >= CONTRASTE_APARTE * 1000:
                j = w
                while (j + 1 <= t["w1"] and buena(j + 1) and abs(picos[j + 1] - d_ms) >= CONTRASTE_APARTE * 1000
                       and abs(picos[j + 1] - float(np.median(picos[w:j + 1]))) <= 5):
                    j += 1
                if j - w + 1 >= CONTRASTE_SEGUIDAS and float(fuerza[w:j + 1].max()) >= CONTRASTE_FIABLE:
                    tramos_.append((w, j))
                w = j + 1
            else:
                w += 1
        if not tramos_:
            out.append(t)
            continue
        bordes = [t["w0"]] + [x for a, b in tramos_ for x in (a, b + 1)] + [t["w1"] + 1]
        for k in range(len(bordes) - 1):
            a, b = bordes[k], bordes[k + 1] - 1
            if b < a:
                continue
            if k % 2:           # una de las seguidas
                out.append(dict(w0=a, w1=b, d=float(np.median(picos[a:b + 1])) / 1000,
                                apoyo=[x for x in range(a, b + 1) if fuerza[x] >= CONTRASTE_FIABLE]))
            else:
                out.append(dict(w0=a, w1=b, d=t["d"], apoyo=[x for x in t["apoyo"] if a <= x <= b]))
    return out


def trozos_contraste(C, picos, fuerza, medidas=None):
    """Trozos seguidos de ventanas con el mismo desplazamiento (recorrido_ms; los escalones de menos de CONTRASTE_JUNTAR
    se juntan si el trozo sigue apretado): [dict(w0, w1, d en s, apoyo: ventanas buenas que lo dicen)]. medidas (de
    medir_envolventes): cada ventana apoya con la señal que más se acerque (sus picos se cambian por ese)."""
    tol = 4.0 if medidas is None else ENVOLVENTE_APOYO
    junto = 10.0 if medidas is None else ENVOLVENTE_APOYO
    nb = (C.shape[1] - 1) // 2
    E = C.astype(np.float64) - np.median(C, axis=1, keepdims=True)
    E[fuerza < CONTRASTE_FLOJA] = 0.0
    camino = recorrido_ms(np.maximum(E, 0.0), CONTRASTE_CAMBIO) - nb
    trozos, ini = [], 0
    for w in range(1, len(camino) + 1):
        if w == len(camino) or camino[w] != camino[ini]:
            d = int(camino[ini])
            for j in range(ini, w) if medidas else ():
                validas = [(abs(pk[j] - d), pk[j], fz[j]) for pk, fz in medidas if fz[j] >= CONTRASTE_FIABLE]
                if validas:
                    _, picos[j], fuerza[j] = min(validas)
            apoyo = [j for j in range(ini, w) if fuerza[j] >= CONTRASTE_FIABLE and abs(picos[j] - d) <= tol]
            trozos.append(dict(w0=ini, w1=w - 1, d=(float(np.median(picos[apoyo])) if apoyo else float(d)) / 1000,
                               apoyo=apoyo))
            ini = w
    trozos = apartar_seguidas(trozos, picos, fuerza)
    while True:
        mejor = None
        for i in range(len(trozos) - 1):
            dif = abs(trozos[i + 1]["d"] - trozos[i]["d"])
            if dif >= CONTRASTE_JUNTAR:
                continue
            ap = trozos[i]["apoyo"] + trozos[i + 1]["apoyo"]
            if ap:
                med = float(np.median(picos[ap]))
                p10, p90 = np.percentile(picos[ap] - med, [10, 90])
                if p10 < -junto or p90 > junto:
                    continue
                med /= 1000
            else:
                med = (trozos[i]["d"] + trozos[i + 1]["d"]) / 2
            if mejor is None or dif < mejor[0]:
                mejor = (dif, i, ap, med)
        if mejor is None:
            return trozos
        _, i, ap, med = mejor
        trozos[i:i + 2] = [dict(w0=trozos[i]["w0"], w1=trozos[i + 1]["w1"], d=med, apoyo=sorted(ap))]


CONTRASTE_LEJOS_MEJOR = 0.2      # lo que tiene que ganar lejos (±CONTRASTE_LEJOS) a lo que encaja cerca...
CONTRASTE_LEJOS_TROZO = 3        # ...en tantas ventanas seguidas, todas en el mismo desplazamiento (±20 ms)


def trozos_lejos(pares, ventanas, fuerza, largo=CONTRASTE_VENTANA[0], envolvente=False, sesgo=None):
    """Trozos del castellano desplazados dentro del propio doblaje más de CONTRASTE_BUSCA (lo que se busca al contrastar):
    CONTRASTE_LEJOS_TROZO o más ventanas seguidas que, buscadas a ±CONTRASTE_LEJOS, encajan bien (CONTRASTE_LEJOS_ENCAJA)
    y claramente mejor que cerca (fuerza: lo de cerca, de medir_contraste), todas en el mismo desplazamiento. El
    increíble Hulk 3x07 (AVI de Telegram): la cabecera castellana iba 0,68 s tarde de su inglés; a ±0,6 s el contraste
    se quedaba con un pico de su música (que tiene ritmo) y los 0,68 s se oían dos veces. [(w0, w1, d en s, ventanas)]."""
    _, pk, fz = medir_contraste(pares, ventanas, largo, CONTRASTE_LEJOS, envolvente, sesgo)
    cand = [w for w in range(len(ventanas)) if fz[w] >= CONTRASTE_LEJOS_ENCAJA and abs(pk[w]) > CONTRASTE_BUSCA * 1000
            and fz[w] >= fuerza[w] + CONTRASTE_LEJOS_MEJOR]
    out, i = [], 0
    while i < len(cand):
        j = i
        while j + 1 < len(cand) and cand[j + 1] == cand[j] + 1 and abs(pk[cand[j + 1]] - pk[cand[j]]) <= 20:
            j += 1
        grupo = cand[i:j + 1]
        if len(grupo) >= CONTRASTE_LEJOS_TROZO:
            d = float(np.median(pk[grupo]))
            ok = [w for w in grupo if abs(pk[w] - d) <= 20]
            if len(ok) >= CONTRASTE_LEJOS_TROZO:
                out.append((grupo[0], grupo[-1], d / 1000, ok))
        i = j + 1
    return out


def meter_lejos(trozos, lejos):
    """Los trozos de trozos_contraste con los de trozos_lejos metidos en su sitio (lo de cada lado sigue con lo suyo)."""
    for w0, w1, d, apoyo in lejos:
        nuevos = []
        for t in trozos:
            if t["w1"] < w0 or t["w0"] > w1:
                nuevos.append(t)
                continue
            if t["w0"] < w0:
                nuevos.append(dict(t, w1=w0 - 1, apoyo=[w for w in t["apoyo"] if w < w0]))
            if not nuevos or nuevos[-1].get("lejos") is not True or nuevos[-1]["w0"] != w0:
                nuevos.append(dict(w0=w0, w1=w1, d=d, apoyo=list(apoyo), lejos=True))
            if t["w1"] > w1:
                nuevos.append(dict(t, w0=w1 + 1, apoyo=[w for w in t["apoyo"] if w > w1]))
        trozos = nuevos
    return trozos


# Medido con la imagen, el contraste con la onda (la mezcla y los graves) necesita que el doblaje comparta sonido con el
# original, y con otra mezcla (otras risas, la música vuelta a poner) hay trozos sin una sola ventana buena: se quedaban
# donde los pone la imagen, con el desfase de todo el episodio. Aquellos maravillosos 70 3x04 (castellano de una
# plataforma a 23,976 frente a un BluRay a 25, 06-11-2026): el castellano iba de su imagen unos 320 ms en la escena de
# antes de la cabecera (hasta el 1:55, con su propio empalme ahí, dentro de un tramo de la imagen) y 200 ms del 5:21 al
# 6:49, frente a 134 en el resto; salía hasta 330 ms tarde y el usuario lo vio. Lo que sí comparten siempre son las voces:
# los actores de doblaje empiezan y acaban cada frase con los labios, así que la voz castellana cae donde la inglesa y,
# con ella, la envolvente de la mezcla. Cada frase suelta da su pico a ±100 ms (y alguna a medio segundo, por
# casualidad): no se cuentan picos, se suman las curvas de parecido de todas las ventanas de un trozo y vale el pico de la
# suma. Comprobado en ese 3x04 donde la música (la lateral) también mide: las dos dan lo mismo (de 0 a 18 ms) si la suma
# destaca CONTRASTE_VOZ_ALTURA; con menos (0,07) no se parecían
CONTRASTE_VOZ_VENTANA = (6.0, 3.0)     # s de cada ventana y cada cuánto
CONTRASTE_VOZ_MIN = 8                  # curvas (voz y envolvente de las ventanas) para decidir un trozo
CONTRASTE_VOZ_ALTURA = 0.09            # lo que destaca el pico de la suma sobre su mediana, por curva (3x04: lo que
                                       # mide bien, 0,10-0,43; lo que se equivocaba, 0,07)
CONTRASTE_VOZ_PARTE = 20.0             # s: un tramo se parte por las voces si cada lado dura esto o más...
CONTRASTE_VOZ_SALTO = 0.1              # s ...y dicen desfases que se separan esto o más (cada uno con 1,5 veces la altura)
CONTRASTE_VOZ_GANA = 1.25              # ...y entre los dos destacan esto más que el tramo entero
CONTRASTE_VOZ_BORDE = 0.04             # s: un máximo así de cerca del borde de la búsqueda no es un pico (pico_voz)
# Donde los cambios de plano del doblaje no encajan con lo medido (otro montaje: en ese 3x04, los primeros 36 s con planos
# recortados unas décimas y el castellano siguiéndolos, a +0,94 / +1,40 / +1,56 s frente a los +1,84 del resto del tramo:
# salía 0,6 s tarde y solo se avisaba, por ser una única medida), las voces son la segunda: ahí se busca más lejos y se
# admiten partes más cortas, con más altura
CONTRASTE_VOZ_LEJOS = 1.5              # s a cada lado
CONTRASTE_VOZ_PARTE_CORTA = 10.0       # s
# La corrección tiene que sostenerla la voz, no solo la envolvente (repaso de puntos débiles, 16-11-2026). Con música
# fuerte, la envolvente de la mezcla sigue a la música, y la voz queda tapada (voz_sonora apenas marca nada) o sigue al
# que canta: con habla real y una canción real movida 0,25-0,4 s en el doblaje (las frases a la par), se «corregía» lo
# que la música estaba movida, como en Top Dog. Y el sonido no distingue eso de un doblaje desfasado entero (la
# envolvente dice lo mismo en los dos casos): solo las voces. Vale si la curva de la voz sola tiene su pico donde la
# suma (±CONTRASTE_VOZ_ACUERDO) y destaca al menos CONTRASTE_VOZ_PROPIA de lo que destaca la de la envolvente sola (con
# música movida, como mucho 0,47; con el doblaje entero desplazado y diálogo claro, 0,5 o más; con las frases de la
# prueba, 0,8). Donde manda la música, las voces no corrigen: lo hacen los golpes y la onda, si miden
CONTRASTE_VOZ_ACUERDO = 0.04           # s
CONTRASTE_VOZ_PROPIA = 0.5
# Y no contra los golpes de los efectos (pruebas con los finales del usuario, 22-11-2026). Las voces se inventaron para
# lo que no mide nada más (Aquellos maravillosos 70 3x04: allí decían lo mismo que la música y las risas), pero en Crash
# Canyon 1x01 y Godzilla 1x09, medidos con la imagen, decían 170-200 ms «tarde» justo donde los golpes decían que estaba
# bien (luego los golpes lo devolvían a medias: en Crash Canyon, el primer minuto quedaba 100 ms adelantado de su
# imagen). Donde en ese mismo trozo GOLPES_SEGUIDAS ventanas de golpes o más dicen otra cosa (VOZ_CONTRA_GOLPES s o más
# de diferencia), las voces no corrigen
VOZ_CONTRA_GOLPES = 0.1                # s
CONTRASTE_VOZ_SOLA = 0.2               # s: con las voces solas (sin golpes que lo digan), un desplazamiento menor no se
                                       # corrige: la voz castellana se aparta así de la inglesa sin que el sonido vaya
                                       # desfasado de su imagen (finales aprobados, en su sitio: +58 ms en Becker 1x02 y
                                       # -137 en Crash Canyon 1x01, corregidos; -174/-180/-272, frenados por lo demás);
                                       # lo que sí había que corregir en las pruebas, 250-300 ms
# Y con dos rejillas de ventanas (1.4.21): las ventanas van desde el principio de cada tramo, y en Godzilla 1x09 (otra
# mezcla, medido con la imagen) con el corte de un relleno 0,8 s más allá las voces decían «272 ms tarde» en 40 s que
# estaban bien, y el resultado quedaba 200 ms descolocado; con la rejilla corrida 0,75, 1,5 o 2,25 s no decían nada (el
# tramo no se partía ahí: entero, va a la par). La corrección vale solo si la rejilla corrida media ventana decide lo
# mismo (voz_estable: una parte suya con ese desplazamiento, ±CONTRASTE_VOZ_ACUERDO y con la misma exigencia, en la mitad
# o más de ese trozo)


def voz_estable(cs2, desde, hasta, r, otro, parte):
    """¿Decide lo mismo que r (pico_voz del trozo desde-hasta, s del doblaje) la rejilla corrida media ventana (cs2,
    curvas_voz del mismo tramo)? Alguna de sus partes (partes_voz, con `parte`) que cubra la mitad o más del trozo, con su
    pico a ±CONTRASTE_VOZ_ACUERDO del de r, CONTRASTE_VOZ_MIN curvas, la altura de siempre y la voz sola sosteniéndolo."""
    medio = CONTRASTE_VOZ_VENTANA[0] / 2
    for a, b, r2 in partes_voz(cs2, parte=parte):
        if r2 is None or min(hasta, cs2[b][0] + medio) - max(desde, cs2[a][0] - medio) < 0.5 * (hasta - desde):
            continue
        if (abs(r2[0] - r[0]) <= CONTRASTE_VOZ_ACUERDO and r2[2] >= CONTRASTE_VOZ_MIN
                and r2[1] >= CONTRASTE_VOZ_ALTURA * (1.5 if otro else 1.0) and voz_sostiene(cs2[a:b + 1], r2)):
            return True
    return False


def voz_sonora(x, fs=AR):
    """Dónde se habla, 100 veces por segundo (1/0): tramas de 50 ms con tono de voz (autocorrelación >= 0,6 entre 80 y
    400 Hz, en 100-1000 Hz) y más fuertes que el ruido de fondo. A diferencia de curva_voz (la modulación de las sílabas,
    suavizada 150 ms), marca el principio y el final de cada frase con la precisión de una trama. x: mono a fs."""
    H, N = fs // 100, fs // 20
    y = sosfiltfilt(butter(4, [100, 1000], btype="band", fs=fs, output="sos"), np.asarray(x, np.float64)).astype(
        np.float32)
    n = max(0, (len(y) - N) // H + 1)
    tono, ener = np.zeros(n, np.float32), np.zeros(n)
    for i in range(0, n, 20000):                # por bloques (las tramas de una película no caben de una vez)
        j = min(n, i + 20000)
        fr = np.lib.stride_tricks.sliding_window_view(y[i * H:(j - 1) * H + N], N)[::H]
        fr = fr - fr.mean(axis=1, keepdims=True)
        ac = np.fft.irfft(np.abs(np.fft.rfft(fr, 2 * N)) ** 2, 2 * N)[:, :fs // 80 + 1]
        ener[i:j] = ac[:, 0]
        tono[i:j] = ac[:, fs // 400:].max(axis=1) / np.maximum(ac[:, 0], 1e-12)
    le = np.log(ener + 1e-9)
    return ((tono > 0.6) & (le > np.percentile(le, 30) + 1.0)).astype(np.float32) if n else tono


def envolvente_log(x, fs=AR):
    """La envolvente de la mezcla en dB, 1000 veces por segundo (10 ms), sin su media de ±1 s."""
    e = uniform_filter1d(np.abs(np.asarray(x, np.float32)), fs // 100)[::fs // 1000]
    e = np.log(e + 1e-4)
    return (e - uniform_filter1d(e, 2000)).astype(np.float32)


def ncc_desplazada(a, b):
    """Parecido de a a lo largo de b, quitando la media de cada trozo de b (para señales sin media cero, como la voz)."""
    a = a - a.mean()
    na = float(np.linalg.norm(a))
    if na < 1e-9 or len(b) < len(a):
        return None
    c = fftconvolve(b, a[::-1], mode="valid")
    n = len(a)
    b = np.asarray(b, np.float64)
    s2 = np.concatenate([[0.0], np.cumsum(b ** 2)])
    s1 = np.concatenate([[0.0], np.cumsum(b)])
    return c / (na * np.sqrt(np.maximum((s2[n:] - s2[:-n]) - (s1[n:] - s1[:-n]) ** 2 / n, 1e-12)))


def curvas_voz(vx, vy, ex, ey, s0, s1, L, busca=CONTRASTE_BUSCA):
    """Las ventanas (CONTRASTE_VOZ_VENTANA) del trozo s0-s1 del doblaje donde lo pone el desfase L: [(centro en s, curva
    de parecido a cada ms en ±busca, sumadas la de la voz y la de la envolvente, cuántas curvas, (curva de la voz,
    0/1), (curva de la envolvente, 0/1))]. Positivo: en el original suena más tarde."""
    largo, paso = CONTRASTE_VOZ_VENTANA
    nb = int(round(busca * 1000))
    ms = np.arange(-nb, nb + 1)
    out = []
    for t0 in np.arange(s0 + 1.0, s1 - largo - 1.0, paso):
        suma, n = np.zeros(2 * nb + 1), 0
        aparte = {True: (np.zeros(2 * nb + 1), 0), False: (np.zeros(2 * nb + 1), 0)}
        for a, b, fs, voz in ((vx, vy, 100, True), (ex, ey, 1000, False)):
            i0, j0, W, B = int(t0 * fs), int(round((t0 + L) * fs)), int(largo * fs), int(busca * fs)
            if i0 < 0 or j0 - B < 0 or i0 + W > len(a) or j0 + W + B > len(b):
                continue
            xa, yb = a[i0:i0 + W], b[j0 - B:j0 + W + B]
            if voz and (xa.sum() < 40 or yb.sum() < 40):        # menos de 0,4 s de voz: no dice nada
                continue
            c = ncc_desplazada(xa, yb)
            if c is None:
                continue
            if fs != 1000:              # (la voz va cada 10 ms: a cada ms, como la envolvente)
                c = np.interp(ms, (np.arange(len(c)) - B) * 1000 / fs, c)
            suma += np.maximum(c, 0.0)
            n += 1
            aparte[voz] = (np.maximum(c, 0.0), 1)
        out.append((float(t0 + largo / 2), suma, n, aparte[True], aparte[False]))
    return out


def pico_voz(cs):
    """(desplazamiento en s, altura por curva, curvas) del pico de la suma de las curvas cs, o None. Un máximo en el
    borde de la búsqueda (a menos de CONTRASTE_VOZ_BORDE) no es un pico: la suma sigue subiendo hacia fuera, así que el
    de verdad (si lo hay) está más lejos y no se ha medido (Top Dog, la pasada de la 1.4.8: diez trozos «600 ms tarde»
    con la búsqueda en ±600 ms, de lo que la guía inglesa del propio doblaje no decía nada)."""
    n = sum(w[2] for w in cs)
    if not n:
        return None
    tot = np.sum([w[1] for w in cs], axis=0)
    k = int(np.argmax(tot))
    medio = (len(tot) - 1) // 2
    if abs(k - medio) > medio - int(CONTRASTE_VOZ_BORDE * 1000):
        return None
    return (k - medio) / 1000, (float(tot[k]) - float(np.median(tot))) / n, n


def voz_sostiene(cs, r):
    """¿La voz sola sostiene el pico r (pico_voz) de las ventanas cs (curvas_voz)? Su pico, donde el de la suma
    (CONTRASTE_VOZ_ACUERDO), y destacando al menos CONTRASTE_VOZ_PROPIA de lo que destaca la envolvente sola."""
    rv = pico_voz([(w[0],) + tuple(w[3]) for w in cs])
    if rv is None or abs(rv[0] - r[0]) > CONTRASTE_VOZ_ACUERDO:
        return False
    re_ = pico_voz([(w[0],) + tuple(w[4]) for w in cs])
    return re_ is None or rv[1] * rv[2] >= CONTRASTE_VOZ_PROPIA * re_[1] * re_[2]


def partes_voz(cs, nivel=0, desde=0, parte=CONTRASTE_VOZ_PARTE):
    """Las partes de un tramo (sus ventanas cs, en orden) con su desplazamiento: [(primera, última ventana, pico_voz)].
    Se parte en dos donde cada lado dure CONTRASTE_VOZ_PARTE o más, diga claramente otro desplazamiento y entre los dos
    destaquen más que el tramo entero (como partes_sonido, con las voces). desde: índice de cs[0] en el tramo."""
    r = pico_voz(cs)
    mejor = None
    largo = CONTRASTE_VOZ_VENTANA[0]
    if nivel < 3:
        for k in range(1, len(cs)):
            if cs[k - 1][0] - cs[0][0] + largo < parte or cs[-1][0] - cs[k][0] + largo < parte:
                continue
            pa, pb = pico_voz(cs[:k]), pico_voz(cs[k:])
            if (not pa or not pb or min(pa[2], pb[2]) < CONTRASTE_VOZ_MIN or abs(pa[0] - pb[0]) < CONTRASTE_VOZ_SALTO
                    or min(pa[1], pb[1]) < 1.5 * CONTRASTE_VOZ_ALTURA):
                continue
            masa = pa[1] * pa[2] + pb[1] * pb[2]
            if (r is None or masa >= CONTRASTE_VOZ_GANA * r[1] * r[2]) and (mejor is None or masa > mejor[0]):
                mejor = (masa, k)
    if mejor:
        k = mejor[1]
        return partes_voz(cs[:k], nivel + 1, desde, parte) + partes_voz(cs[k:], nivel + 1, desde + k, parte)
    return [(desde, desde + len(cs) - 1, r)] if cs else []


def cambio_por_voz(vx, vy, db, lo, hi, La, Lb, planos=None):
    """Dónde cortar entre lo y hi (s del doblaje) un cambio de desfase de La a Lb (s, hasta el original) que han dicho
    las voces: en el silencio que deja más voz encajada, con La antes y con Lb después (el silencio más largo podía
    caer frases antes del cambio y dejarlas con el desfase que no era: con frases fabricadas, tres de cuatro).
    planos: cambios de plano del doblaje (s) si el cambio viene de otro montaje (planos recortados): junto a uno."""
    i0, i1 = max(0, int(lo * 100)), min(len(vx), len(db), int(hi * 100))
    if i1 - i0 < 3:
        return punto_silencio(db, (lo + hi) / 2, max((hi - lo) / 2, 0.05))
    idx = np.arange(i0, i1)
    encaja = lambda L: np.where((idx + int(round(L * 100)) >= 0) & (idx + int(round(L * 100)) < len(vy)),
                                vx[idx] * vy[np.clip(idx + int(round(L * 100)), 0, len(vy) - 1)], 0.0)
    a, b = np.cumsum(encaja(La)), encaja(Lb)
    puntos = np.concatenate([[0.0], a[:-1]]) + (b.sum() - np.cumsum(b) + b)     # voz encajada si se corta en cada uno
    nivel = np.asarray(db[i0:i1], np.float64)
    calla = (vx[i0:i1] == 0) & (nivel <= np.percentile(nivel, 40))
    if planos is not None and len(planos):
        cerca = np.min(np.abs(idx[:, None] / 100 - np.asarray(planos)[None, :]), axis=1) <= 0.3
        if (calla & cerca).any():
            calla &= cerca
    if not calla.any():
        return punto_silencio(db, (lo + hi) / 2, max((hi - lo) / 2, 0.05))
    c = int(np.argmax(np.where(calla, puntos - 1e-6 * nivel, -np.inf)))
    return punto_silencio(db, (i0 + c) / 100, 0.25)


# Medido con la imagen, el principio (y el final) del episodio iban con el desfase del primer (o último) tramo que la
# imagen había medido, y el sonido no se miraba ahí aunque fuera lo más claro de todo: la misma cortinilla en los dos.
# Aquellos maravillosos 70 3x04 (07-11-2026): el doblaje empieza con 1 s de silencio y su cortinilla, la misma que la
# del original, encajaba 1,10 s antes de lo que decía la imagen (otros 1,9 s le faltan a la escena de después); salía
# rellenado con la cortinilla del original y luego la del doblaje desde el principio: sonaba dos veces (como el
# usuario ya había visto en otra serie). Ahora la onda de los primeros y de los últimos segundos con sonido se busca en
# el original más lejos, y si varias ventanas seguidas dicen claramente otro desfase, ese trozo va con él
EXTREMO_VENTANA = (3.0, 1.0)   # s de cada ventana y cada cuánto
EXTREMO_MIRA = 40.0            # s del principio y del final que se miran
EXTREMO_BUSCA = 6.0            # s a cada lado de donde lo pone la imagen
EXTREMO_ONDA = 0.2             # parecido de la onda para que una ventana cuente
EXTREMO_SEGUIDAS = 3           # ventanas seguidas de acuerdo (±EXTREMO_ACUERDO), desde lo primero que suena
EXTREMO_ACUERDO = 0.015        # s
EXTREMO_MIN = 0.1              # s: menos, ya lo miran el contraste y las voces
EXTREMO_FLOJA = 0.1            # una ventana más floja que EXTREMO_ONDA no corta la racha si da el mismo desfase


def cambio_por_onda(x, y, db, lo, hi, La, Lb, pronto=True):
    """Dónde cortar entre lo y hi (s del doblaje) el cambio de La a Lb (s, hasta el original) de un trozo medido con la
    onda: en el silencio que deja más sonido encajado, con La antes y con Lb después (como cambio_por_voz). Donde no
    encaja ni con uno ni con otro da lo mismo, y entre los que empatan va el más cercano a lo medido: el primero
    (pronto) o el último (en el 3x04, sin esto, la escena de después de la cortinilla se iba 3 s con ella)."""
    F = AR // 100
    i0, i1 = max(0, int(lo * 100)), min(len(db), int(hi * 100), len(x) // F)
    if i1 - i0 < 3:
        return punto_silencio(db, (lo + hi) / 2, max((hi - lo) / 2, 0.05))

    def encaja(Ld):
        a = np.asarray(x[i0 * F:i1 * F], np.float64).reshape(-1, F)
        j = np.arange(i0 * F, i1 * F) + int(round(Ld * AR))
        b = np.where((j >= 0) & (j < len(y)), np.asarray(y)[np.clip(j, 0, len(y) - 1)], 0.0).reshape(-1, F)
        return (a * b).sum(1) / np.sqrt((a * a).sum() * (b * b).sum() / len(a) + 1e-18)
    a, b = np.cumsum(encaja(La)), encaja(Lb)
    puntos = np.concatenate([[0.0], a[:-1]]) + (b.sum() - np.cumsum(b) + b)
    nivel = np.asarray(db[i0:i1], np.float64)
    calla = nivel <= np.percentile(nivel, 40)
    mejor = float(np.max(puntos[calla]))
    empatan = np.flatnonzero(calla & (puntos >= mejor - 0.05 * max(mejor - float(np.min(puntos)), 1e-9)))
    c = int(empatan[0] if pronto else empatan[-1])
    return punto_silencio(db, (i0 + c) / 100, 0.25)


def extremos_por_sonido(x, y, L, cortes, dur, dame_db):
    """El principio y el final del doblaje (x, mono a AR) frente al original (y, como en contrastar_doblada): si lo
    primero (o lo último) que suena encaja en EXTREMO_SEGUIDAS ventanas seguidas o más con otro desfase (EXTREMO_MIN o
    más de donde lo pone L), ese trozo va con él, con un corte en el silencio de después (o de antes). Devuelve (L,
    cortes, partes [("Principio" | "Final", desde, hasta en s del doblaje, desplazamiento, ventanas)])."""
    largo, paso = EXTREMO_VENTANA
    W, B = int(largo * AR), int(EXTREMO_BUSCA * AR)
    L, cortes, partes = list(L), list(cortes), []
    for final in (False, True):
        ini, fin = limites(cortes, L, dur)
        i = len(L) - 1 if final else 0
        a0, a1 = (max(ini[i], fin[i] - EXTREMO_MIRA), fin[i]) if final else (ini[i], min(fin[i], ini[i] + EXTREMO_MIRA))
        ts = np.arange(a0, a1 - largo, paso)
        if final:
            ts = ts[::-1]
        medidas = []                    # (t, desplazamiento, parecido), desde el extremo hacia dentro
        for t in ts:
            xa = x[int(t * AR):int(t * AR) + W]
            if len(xa) < W or float(np.sqrt(np.mean(np.square(xa, dtype=np.float64)))) < 1e-3:
                if medidas:             # (lo que no suena antes de lo primero que suena no cuenta)
                    break
                continue
            # (antes del principio del original, silencio: lo primero del doblaje puede ir antes de él y se recortará)
            j0 = int(round((t + L[i]) * AR)) - B
            lo, hi = max(-W, j0), min(len(y), j0 + W + 2 * B)
            yb = np.concatenate([np.zeros(max(0, -lo), np.float32), np.asarray(y[max(0, lo):hi], np.float32)])
            c = ncc_curve(xa, yb) if hi - lo > W else None
            if c is None or not len(c):
                break
            k = int(np.argmax(c))
            medidas.append((float(t), (lo + k) / AR - t - L[i], float(c[k])))
        racha = []
        for j, (t, d, s) in enumerate(medidas):
            igual = racha and abs(d - float(np.median([r[1] for r in racha if r[2] >= EXTREMO_ONDA]))) <= EXTREMO_ACUERDO
            if s >= EXTREMO_ONDA and (not racha or igual) or (igual and s >= EXTREMO_FLOJA):
                racha.append((t, d, s))
            elif not racha and j < 2:           # (las dos primeras ventanas con sonido pueden coger el arranque)
                continue
            else:
                break
        if sum(1 for r in racha if r[2] >= EXTREMO_ONDA) < EXTREMO_SEGUIDAS:
            continue
        d = float(np.median([r[1] for r in racha if r[2] >= EXTREMO_ONDA]))
        if abs(d) < EXTREMO_MIN:
            continue
        db = dame_db()
        # el cambio, entre la última ventana que encaja y unos segundos más allá (la que lo pisa aún puede encajar)
        if final:
            desde = racha[-1][0]
            corte = cambio_por_onda(x, y, db, max(desde - 3.0, ini[i] + 0.1), desde + largo, L[i], L[i] + d,
                                    pronto=False)
            if not ini[i] < corte["c"] < fin[i]:
                continue
            L.append(L[i] + d)
            cortes.append(corte)
            partes.append(("Final", corte["c"], fin[i], d, len(racha)))
        else:
            hasta = racha[-1][0]
            corte = cambio_por_onda(x, y, db, hasta, min(hasta + largo + 3.0, fin[i] - 0.1), L[0] + d, L[0])
            if not ini[i] < corte["c"] < fin[i]:
                continue
            L.insert(0, L[0] + d)
            cortes.insert(0, corte)
            partes.append(("Principio", ini[i], corte["c"], d, len(racha)))
    return L, cortes, partes


def contrastar_voces(x, y, L, cortes, dur, dame_db, protegidos=(), distintas=(), planos=None, golpes=None, contra=None,
                     inestables=None, solas=None):
    """Después del contraste con la onda (con la imagen): los trozos donde la onda no ha medido (protegidos: donde sí,
    [(desde, hasta)] en s del doblaje) y las voces y la envolvente dicen claramente que el doblaje se aparta MIN_AV o
    más, van con ese desplazamiento; si dentro de un tramo cambia, con un corte en el silencio entre las ventanas de
    cada lado. distintas: [(desde, hasta)] en s del doblaje donde sus cambios de plano no encajan con lo medido (los
    tramos que las tocan, CONTRASTE_VOZ_LEJOS y CONTRASTE_VOZ_PARTE_CORTA; los cambios, junto a uno de sus planos:
    los cambios de plano del doblaje, en s). x, y: como en contrastar_doblada. La corrección la tiene que sostener la
    voz sola (voz_sostiene); si no, se anota en descartadas. golpes: función (desde, hasta en s del doblaje, desfase del
    tramo) -> lo que miden ahí los golpes de los efectos [s, una por ventana medida] (golpes_en); donde dicen otra cosa
    (VOZ_CONTRA_GOLPES), las voces no corrigen y se añade a contra (lista) (desde, hasta, lo de las voces, lo de los
    golpes). Lo que la rejilla corrida media ventana no dice igual (voz_estable) no se corrige y se añade a inestables
    (lista) (desde, hasta, desplazamiento). Menos de CONTRASTE_VOZ_SOLA sin golpes que lo digan (GOLPES_SEGUIDAS
    ventanas o más) no se corrige y se añade a solas (lista) (desde, hasta, desplazamiento). Devuelve (L, cortes, partes
    movidas [(desde, hasta en s del doblaje, desplazamiento, curvas)], cortes nuevos, descartadas [(desde, hasta,
    desplazamiento)])."""
    ini, fin = limites(cortes, L, dur)
    solas = [] if solas is None else solas
    vx, vy, ex, ey = voz_sonora(x), voz_sonora(y), envolvente_log(x), envolvente_log(y)
    medio = CONTRASTE_VOZ_VENTANA[0] / 2
    db = None
    nL, nc, movidas, nuevos, descartadas = [], [], [], 0, []
    contra = [] if contra is None else contra
    inestables = [] if inestables is None else inestables
    for i in range(len(L)):
        otro = any(q0 < fin[i] and q1 > ini[i] for q0, q1 in distintas)
        busca = CONTRASTE_VOZ_LEJOS if otro else CONTRASTE_BUSCA
        cs = curvas_voz(vx, vy, ex, ey, ini[i], fin[i], L[i], busca)
        cs2 = None              # (la rejilla corrida media ventana, solo si algo se va a corregir)
        parte = CONTRASTE_VOZ_PARTE_CORTA if otro else CONTRASTE_VOZ_PARTE
        ps = []
        for a, b, r in partes_voz(cs, parte=parte):
            desde, hasta = cs[a][0] - medio, cs[b][0] + medio
            vale = (r is not None and r[2] >= CONTRASTE_VOZ_MIN
                    and r[1] >= CONTRASTE_VOZ_ALTURA * (1.5 if otro else 1.0)
                    and abs(r[0]) >= MIN_AV and not any(desde < q1 and hasta > q0 for q0, q1 in protegidos))
            if vale and not voz_sostiene(cs[a:b + 1], r):
                vale = False
                descartadas.append((max(desde, ini[i]), min(hasta, fin[i]), r[0]))
            if vale:
                if cs2 is None:         # (media ventana antes: tantas ventanas como cs, o una más)
                    cs2 = curvas_voz(vx, vy, ex, ey, ini[i] - CONTRASTE_VOZ_VENTANA[1] / 2, fin[i], L[i], busca)
                if not voz_estable(cs2, desde, hasta, r, otro, parte):
                    vale = False
                    inestables.append((max(desde, ini[i]), min(hasta, fin[i]), r[0]))
            g = []
            if vale and golpes is not None:
                g = golpes(max(desde, ini[i]), min(hasta, fin[i]), L[i])
                if len(g) >= GOLPES_SEGUIDAS and abs(float(np.median(g)) - r[0]) >= VOZ_CONTRA_GOLPES:
                    vale = False
                    contra.append((max(desde, ini[i]), min(hasta, fin[i]), r[0], float(np.median(g))))
            if vale and abs(r[0]) < CONTRASTE_VOZ_SOLA and len(g) < GOLPES_SEGUIDAS:
                vale = False            # (las voces solas, menos de CONTRASTE_VOZ_SOLA: lo que se aparta el doblaje)
                solas.append((max(desde, ini[i]), min(hasta, fin[i]), r[0]))
            d = r[0] if vale else 0.0
            if ps and abs(ps[-1][2] - d) < 1e-9:
                ps[-1][1] = b
            else:
                ps.append([a, b, d, r[2] if vale else 0])
        if not ps:
            ps = [[0, -1, 0.0, 0]]
        bordes = [ini[i]]
        for k, (a, b, d, n) in enumerate(ps):
            if k:
                # el cambio puede estar en cualquier punto de las ventanas que tocan las dos partes
                lo = max(cs[ps[k - 1][1]][0] - 2 * medio, ini[i])
                hi = min(cs[a][0] + 2 * medio, fin[i])
                if db is None:
                    db = dame_db()
                nc.append(cambio_por_voz(vx, vy, db, lo, hi, L[i] + ps[k - 1][2], L[i] + d,
                                         planos[(planos >= lo) & (planos <= hi)] if otro and planos is not None
                                         else None))
                bordes.append(nc[-1]["c"])
                nuevos += 1
            nL.append(L[i] + d)
        bordes.append(fin[i])
        for k, (a, b, d, n) in enumerate(ps):
            if d:
                movidas.append((bordes[k], bordes[k + 1], d, n))
        if i < len(L) - 1:
            nc.append(cortes[i])
    return nL, nc, movidas, nuevos, descartadas


# Contraste con los golpes (Top Dog en 25 fps, 16-11-2026): el usuario oía el castellano unos 300 ms adelantado en varios
# trozos de 10-25 s de escenas de acción. Ahí el contraste con la onda apenas mide (otra mezcla), seguir al sonido mira
# los graves en ventanas largas y se deja llevar por el ritmo de la música, y las voces (voz_sonora) toman la música por
# voz: las tres habían «corregido» hasta 494 ms donde no hacía falta. Los golpes de los efectos (disparos, puñetazos,
# portazos), que el doblaje comparte con el original, se ven en los agudos al centésimo de segundo: en el MKV de Top Dog
# encajaban a ±30 ms casi todo el rato y señalaban justo esos trozos (+150 a +380 ms). Se miden al final, sobre lo ya
# colocado, y donde varias ventanas seguidas dicen lo mismo, se corrige.
# Las rachas, sin límite de ventanas sin medida entre medias (Top Dog, la pasada siguiente): exigir ventanas seguidas
# dejaba sin corregir justo lo que el usuario oía. En una escena con diálogo los golpes van a ratos (24:48-26:54 del
# resultado: 19 ventanas medidas, todas a +290/+300 ms, separadas por medio minuto de diálogo sin golpes) y solo se
# corregían los trozos con tres seguidas; el resto se quedaba 300 ms adelantado al lado de lo corregido. Ahora una racha
# solo la corta una ventana que mida otra cosa (las que miden 0 dicen que esa parte está bien), llega hasta el borde del
# tramo si nada lo impide, y el corte entre dos desplazamientos va donde lo dicen los propios golpes (tras el último que
# encaja con uno y antes del primero que encaja con el otro), en su silencio
GOLPES_FS = 16000              # Hz: se leen aparte a esta tasa (a AR = 8000 solo llegan hasta 3,8 kHz y en Top Dog se
                               # escapaba el trozo más claro, 67:23-67:38 a +372 ms)
GOLPES_BANDA = (1500, 6000)    # Hz (o hasta lo que dé la tasa)
GOLPES_VENTANA = (10.0, 1.0)   # s de cada ventana y cada cuánto (cada segundo: con menos, una zona que mide 0
                               # podía quedar sin ninguna ventana que lo dijera y la cruzaba una corrección)
GOLPES_BUSCA = 0.6             # s a cada lado
GOLPES_FIABLE = 0.2            # parecido del pico para que una ventana cuente...
GOLPES_MARGEN = 0.05           # ...y sobre el mejor de los demás a más de 80 ms (si no, es el ritmo de la música)
GOLPES_SEGUIDAS = 3            # ventanas medidas seguidas (las que no miden no cuentan) que dicen lo mismo...
GOLPES_ACUERDO = 0.03          # ...a ±30 ms...
GOLPES_ABARCA = 15.0           # ...y abarcan entre todas al menos esto (s)
GOLPES_EXTIENDE = 20.0         # s que llega, como mucho, un desplazamiento más allá de sus ventanas hacia lo que no se
                               # puede medir (lo que no se mide no se cambia a ciegas: en Top Dog se movía 1,5 min de
                               # diálogo por unas ventanas al final del tramo)
GOLPES_MIN = 0.06              # s: un desplazamiento menor no se toca (un fotograma y medio)
# Cada 2,5 ms (con tramas de 10 ms que se pisan), no cada 10 ms: el doblaje y el original casi nunca caen en la misma
# rejilla (un desfase de -359,355 s es media trama), cada golpe se reparte distinto entre tramas y, donde los golpes son
# flojos, eso solo decidía entre dos picos: en Top Dog, 70:09-70:26 medía +150 ms en cuatro ventanas con la rejilla del
# doblaje y +1 con la del resultado (lo que de verdad suena), y se «corregía» lo que estaba bien
GOLPES_HZ = 400                # tramas por segundo


def senal_golpes(x, fs=AR):
    """Los golpes del sonido en los agudos (GOLPES_BANDA: efectos, sin la música grave ni casi la voz), GOLPES_HZ veces
    por segundo: lo que sube el nivel de una trama de 10 ms a la de 10 ms antes, sin su media de medio segundo. La trama
    k empieza en k / GOLPES_HZ s. Por trozos de 60 s."""
    sos = butter(4, (GOLPES_BANDA[0], min(GOLPES_BANDA[1], 0.475 * fs)), btype="band", fs=fs, output="sos")
    x = np.asarray(x)
    N = max(fs // 100, 1)                       # muestras de una trama
    n = max(int((len(x) - N) * GOLPES_HZ // fs) + 1, 0) if len(x) >= N else 0
    es_, paso = [], 60 * GOLPES_HZ
    for m0 in range(0, n, paso):
        m1 = min(m0 + paso, n)
        ks = np.round(np.arange(m0, m1) * fs / GOLPES_HZ).astype(np.int64)
        a, b = max(0, int(ks[0]) - fs), min(len(x), int(ks[-1]) + N + fs)
        y = sosfiltfilt(sos, np.asarray(x[a:b], np.float64))
        y2 = np.concatenate([[0.0], np.cumsum(y * y)])
        e = (y2[ks - a + N] - y2[ks - a]) / N
        es_.append(np.log(np.maximum(e, 0.0) + 1e-9))
    e = np.concatenate(es_) if es_ else np.zeros(0)
    q = max(int(round(GOLPES_HZ / 100)), 1)     # (10 ms antes)
    d = np.maximum(e - np.concatenate([np.full(min(q, len(e)), e[0] if len(e) else 0.0), e[:-q]]), 0) if len(e) else e
    return (d - uniform_filter1d(d, max(int(0.5 * GOLPES_HZ), 1))).astype(np.float32)


GOLPES_SOLO = 0.1             # s a cada lado del golpe más fuerte de una ventana que se quitan para comprobar que no lo
                               # decide él solo


def medir_golpes(gx, gy, t, L):
    """Cuánto hay que mover (s; positivo: más tarde) la ventana del doblaje que empieza en t (gx, tiempo del doblaje)
    para que sus golpes caigan sobre los del original (gy, tiempo del resultado) con el desfase L, o None si no lo dice
    claramente (GOLPES_FIABLE, GOLPES_MARGEN) o si lo dice un solo golpe: sin el más fuerte de la ventana (GOLPES_SOLO)
    tiene que seguir diciendo lo mismo (±GOLPES_ACUERDO; con la mitad de exigencia). En Top Dog, una explosión colocada
    distinto en la mezcla del doblaje arrastraba las cuatro ventanas que la contenían (66:43-67:01, +517 ms) y se iba a
    mover medio minuto de diálogo que estaba bien."""
    W, B = int(GOLPES_VENTANA[0] * GOLPES_HZ), int(GOLPES_BUSCA * GOLPES_HZ)
    i0, j0 = int(round(t * GOLPES_HZ)), int(round((t + L) * GOLPES_HZ))
    if i0 < 0 or j0 - B < 0 or i0 + W > len(gx) or j0 + W + B > len(gy):
        return None
    b = gy[j0 - B:j0 + W + B].astype(np.float64)
    cs = np.concatenate([[0.0], np.cumsum(b)]), np.concatenate([[0.0], np.cumsum(b * b)])
    sb = cs[0][W:] - cs[0][:-W]
    var = np.maximum((cs[1][W:] - cs[1][:-W]) - sb * sb / W, 1e-12)
    lejos_ = 0.08 * GOLPES_HZ       # (a más de 80 ms)

    def pico(a, fiable, margen):
        a = a - a.mean()
        na = float(np.linalg.norm(a))
        if na < 1e-3:
            return None, None
        c = np.correlate(b, a, "valid") / (na * np.sqrt(var))
        k = int(np.argmax(c))
        lejos = np.abs(np.arange(len(c)) - k) > lejos_
        if c[k] < fiable or (lejos.any() and c[k] - c[lejos].max() < margen):
            return None, None
        return k, c
    a = np.asarray(gx[i0:i0 + W], np.float64)
    k, c = pico(a, GOLPES_FIABLE, GOLPES_MARGEN)
    if k is None:
        return None
    m, r = int(np.argmax(a)), int(GOLPES_SOLO * GOLPES_HZ)
    a2 = a.copy()
    a2[max(m - r, 0):m + r + 1] = 0.0
    k2, _ = pico(a2, GOLPES_FIABLE / 2, GOLPES_MARGEN / 2)
    if k2 is None or abs(k2 - k) > GOLPES_ACUERDO * GOLPES_HZ:
        return None
    if 0 < k < len(c) - 1:          # (al milisegundo, con la parábola del pico)
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        k = k + (0.5 * (c[k - 1] - c[k + 1]) / den if den < 0 else 0.0)
    return (k - B) / GOLPES_HZ


GOLPES_CORTE = (4.0, 0.25)     # s de las ventanas cortas que buscan dónde cambia el desplazamiento, y cada cuánto
GOLPES_CORTE_RADIO = 1.0       # s alrededor de ese punto donde se busca el silencio
GOLPES_INFORMA = 0.15          # diferencia de parecido (con un desplazamiento y con el otro) para que una ventana corta
                               # cuente al buscar el corte: sin golpes da 0,02-0,03 de media y 0,08 como mucho (medido);
                               # con golpes, 0,94


def corte_golpes(gx, gy, L, da, db_, lo, hi, niveles):
    """Dónde cambia el desplazamiento de da a db_ (s) entre lo y hi (s del doblaje; gx, gy: los golpes del doblaje y los
    del original): ventanas cortas (GOLPES_CORTE) que se parecen más con uno o con el otro (±20 ms); el cambio, donde
    más ventanas quedan de cada lado con el suyo (el máximo de la suma de las diferencias), y ahí, a GOLPES_CORTE_RADIO,
    el silencio más claro (punto_silencio con niveles, los del doblaje cada 10 ms). Golpe a golpe no vale: en una escena
    de acción hay de 5 a 10 por segundo y cualquier desplazamiento encuentra uno cerca (Top Dog: el corte caía 26 s
    antes de lo que medían las ventanas). Devuelve el corte (dict de punto_silencio)."""
    W, P = int(GOLPES_CORTE[0] * GOLPES_HZ), int(GOLPES_CORTE[1] * GOLPES_HZ)
    i0, i1 = max(int(lo * GOLPES_HZ), 0), min(int(hi * GOLPES_HZ), len(gx))
    T = int(round(0.02 * GOLPES_HZ))            # (±20 ms)
    centro, radio = (lo + hi) / 2, max((hi - lo) / 2, 0.05)
    if i1 - i0 >= W + 2 * P:
        ks = list(range(i0, i1 - W + 1, P))

        def parecido(k, d):
            a = np.asarray(gx[k:k + W], np.float64)
            a = a - a.mean()
            na = float(np.linalg.norm(a))
            mejor = 0.0
            for e in range(-T, T + 1):
                j = k + int(round((L + d) * GOLPES_HZ)) + e
                if j < 0 or j + W > len(gy) or na < 1e-9:
                    continue
                b = np.asarray(gy[j:j + W], np.float64)
                b = b - b.mean()
                mejor = max(mejor, float(a @ b) / (na * float(np.linalg.norm(b)) + 1e-9))
            return mejor
        dif = np.array([parecido(k, da) - parecido(k, db_) for k in ks])
        # (las ventanas sin golpes no dicen nada: su diferencia es ruido que, sumado, decidía el corte en cualquier
        # punto de un hueco sin golpes. Fuera, y el cambio, en la mitad de lo que queda igual de bueno. Locomundo de Tex
        # Avery 1x60 con 300 ms metidos en 2:00-3:00: el corte caía en 1:52, 8 s antes; con un hueco fabricado de 20 s,
        # en cualquier punto entre 42 y 58 s)
        dif = np.where(np.abs(dif) >= GOLPES_INFORMA, dif, 0.0)
        D = np.concatenate([[0.0], np.cumsum(dif)])       # D[n]: las n primeras ventanas con da, el resto con db_
        n = int(np.argmax(D))
        a_, b_ = n, n
        while a_ > 0 and D[a_ - 1] >= D[n] - 1e-9:
            a_ -= 1
        while b_ < len(D) - 1 and D[b_ + 1] >= D[n] - 1e-9:
            b_ += 1
        n = (a_ + b_) // 2
        medios = [(k + W / 2) / GOLPES_HZ for k in ks]
        t = lo if n == 0 else hi if n == len(ks) else (medios[n - 1] + medios[n]) / 2
        a, b = max(lo, t - GOLPES_CORTE_RADIO), min(hi, t + GOLPES_CORTE_RADIO)
        centro, radio = (a + b) / 2, max((b - a) / 2, 0.05)
    return punto_silencio(niveles, centro, radio)


def golpes_en(gx, gy, d0, d1, Li):
    """Lo que miden los golpes (medir_golpes; gx, gy: senal_golpes del doblaje y del original) en las ventanas de
    GOLPES_VENTANA que caben entre d0 y d1 (s del doblaje) con el desfase Li: [s] de las que miden algo."""
    largo, paso = GOLPES_VENTANA
    ms = (medir_golpes(gx, gy, t, Li) for t in np.arange(d0, d1 - largo + 1e-6, paso))
    return [m for m in ms if m is not None]


def contrastar_golpes(x, y, L, cortes, dur, dame_db, protegidos=(), fs=AR, senales=None):
    """Al final, sobre lo ya colocado (L, cortes): ventanas de GOLPES_VENTANA de cada tramo del doblaje (x, mono)
    frente al original (y, como en contrastar_doblada) con los golpes (medir_golpes). Las ventanas medidas seguidas de un
    tramo que dicen lo mismo (±GOLPES_ACUERDO; las que no miden no cuentan ni cortan, y una que discrepe se pasa por alto
    si la mayoría de las tres medidas siguientes siguen con lo de antes) son una racha; la última de un tramo y la primera del siguiente, si van seguidos en
    el resultado y dicen lo mismo, cuentan juntas. Una racha que se aparta GOLPES_MIN o más, con GOLPES_SEGUIDAS ventanas
    o más que abarcan GOLPES_ABARCA s o más, va con ese desplazamiento; lo que se aparta pero no llega va con la racha de
    al lado si está más cerca de ella que de 0, y lo demás (lo que mide 0) se queda donde está. Cada desplazamiento llega
    hasta el de al lado o hasta el borde del tramo, pero no más de GOLPES_EXTIENDE s más allá de sus ventanas, y el
    corte entre dos va donde lo dicen los golpes, en su silencio (corte_golpes). protegidos: [(desde, hasta)] del doblaje que no se tocan
    (el principio y el final colocados con su sonido). x, y a la tasa fs (mejor GOLPES_FS); senales: (senal_golpes de
    x, de y), si ya se tienen. Devuelve (L, cortes, partes movidas [(desde, hasta en s del doblaje, desplazamiento,
    ventanas)], cortes nuevos)."""
    ini, fin = limites(cortes, L, dur)
    gx, gy = senales if senales is not None else (senal_golpes(x, fs), senal_golpes(y, fs))
    x = y = None
    largo, paso = GOLPES_VENTANA
    # 1) las rachas de cada tramo
    todas, tss = [], []
    for i in range(len(L)):
        ts = list(np.arange(ini[i] + 0.5, fin[i] - largo - 0.5 + 1e-6, paso))
        ms = [medir_golpes(gx, gy, t, L[i]) for t in ts]
        # (lo protegido cuenta como medido en 0: no se mueve y corta las rachas)
        ms = [0.0 if any(t < q1 and t + largo > q0 for q0, q1 in protegidos) else m for t, m in zip(ts, ms)]
        med = [(w, m) for w, m in enumerate(ms) if m is not None]
        grupos, k = [], 0
        while k < len(med):
            ws, vals = [med[k][0]], [med[k][1]]
            k += 1
            while k < len(med):
                mediana = float(np.median(vals))
                if abs(med[k][1] - mediana) <= GOLPES_ACUERDO:
                    ws.append(med[k][0])
                    vals.append(med[k][1])
                    k += 1
                else:
                    # ¿suelta? Si de las tres medidas siguientes dicen más lo de antes que lo de esta, se pasa por alto
                    # (mirar solo la siguiente se tragaba el principio de un desplazamiento cuando justo detrás venía
                    # otra suelta: Top Dog 72:01-72:21, +300 ms en tres de cuatro ventanas)
                    sig = [m for _, m in med[k + 1:k + 4]]
                    if (sum(abs(m - mediana) <= GOLPES_ACUERDO for m in sig) >
                            sum(abs(m - med[k][1]) <= GOLPES_ACUERDO for m in sig)):
                        k += 1
                    else:
                        break
            grupos.append(dict(ws=ws, vals=vals, d=float(np.median(vals)), t0=ts[ws[0]] + L[i],
                               t1=ts[ws[-1]] + largo + L[i], vale=False))
        todas.append(grupos)
        tss.append(ts)
    vale = lambda vals, t0, t1: (abs(float(np.median(vals))) >= GOLPES_MIN and len(vals) >= GOLPES_SEGUIDAS
                                 and t1 - t0 >= GOLPES_ABARCA - 1e-6)
    for grupos in todas:
        for g in grupos:
            g["vale"] = vale(g["vals"], g["t0"], g["t1"])
    # 2) la última racha de un tramo y la primera del siguiente, seguidos en el resultado y diciendo lo mismo: juntas
    for i in range(len(L) - 1):
        if not (todas[i] and todas[i + 1]) or abs(fin[i] + L[i] - ini[i + 1] - L[i + 1]) > 0.5:
            continue
        g1, g2 = todas[i][-1], todas[i + 1][0]
        if (abs(g1["d"]) >= GOLPES_MIN and abs(g1["d"] - g2["d"]) <= GOLPES_ACUERDO
                and not (g1["vale"] and g2["vale"]) and vale(g1["vals"] + g2["vals"], g1["t0"], g2["t1"])):
            d = float(np.median(g1["vals"] + g2["vals"]))
            for g in (g1, g2):
                g.update(vale=True, d=d)
    # 3) los trozos de cada tramo y los cortes entre ellos
    db = None
    nL, nc, movidas, nuevos = [], [], [], 0
    for i in range(len(L)):
        ts, grupos = tss[i], []
        # lo que se aparta pero no llega (pocas ventanas) se corrige si al lado hay una racha que lo hace y está más cerca
        # de ella que de 0: con 0 frenaba como si dijera que está bien (Top Dog 75:18-75:33: +416 en dos ventanas tras
        # siete a +370; se quedaban 8 s a 400 ms). Con lo que mide él (a +223 junto a +372, con lo de la racha se pasaba
        # 147 ms), salvo que diga casi lo mismo que ella
        # Lo que se aparta menos de GOLPES_MIN y está más cerca de la racha de al lado que de 0, con ella (sin corrección
        # propia: menos de GOLPES_MIN no se corrige): dejarlo en 0 era peor (más lejos de lo que mide) y dejaba una isla
        # con dos cortes (repaso de puntos débiles, Locomundo de Tex Avery 1x60: 0:43-1:01 a -48 ms entre -74 y -144)
        vs = [g["d"] if g["vale"] else 0.0 for g in todas[i]]
        for j, g in enumerate(todas[i]):
            if g["vale"]:
                continue
            cerca = [vs[q] for q in (j - 1, j + 1) if 0 <= q < len(vs) and todas[i][q]["vale"]
                     and abs(g["d"] - vs[q]) < abs(g["d"])]
            if cerca:
                v = min(cerca, key=lambda v_: abs(g["d"] - v_))
                if abs(g["d"]) < GOLPES_MIN:
                    vs[j] = v
                else:
                    vs[j] = v if abs(g["d"] - v) <= GOLPES_ACUERDO else g["d"]
        # Lo que se aparta (GOLPES_MIN o más) sin llegar a racha ni ir con las de al lado no dice que esa parte esté bien:
        # cuenta como sin medida, no como 0 (que frena). Una ventana suelta a +565 ms entre -448 y -111 dejaba en medio
        # 16 s en 0 con dos cortes (repaso de puntos débiles, Locomundo de Tex Avery 1x60 con 300 ms metidos)
        pares = [(g, v) for g, v in zip(todas[i], vs)
                 if g["vale"] or abs(g["d"]) < GOLPES_MIN or v != 0.0]
        # (seguidos con lo mismo: uno solo; con lo que mide su primera y su última parte, que es lo que hay junto a cada
        # corte: con la mediana de todo, lo absorbido junto al corte no encajaba con ninguno de los dos lados y el corte
        # lo decidía el ruido, 5 s antes de donde cambiaba)
        for g, v in pares:
            if grupos and (grupos[-1][1] == v or (v and grupos[-1][1] and abs(grupos[-1][1] - v) <= GOLPES_ACUERDO)):
                grupos[-1][0] += g["ws"]
                grupos[-1][2] += len(g["ws"])
                grupos[-1][3] += g["vals"]
                grupos[-1][5] = list(g["vals"])
            else:
                grupos.append([list(g["ws"]), v, len(g["ws"]), list(g["vals"]), list(g["vals"]), list(g["vals"])])
        if not any(g[1] for g in grupos):
            nL.append(L[i])
            if i < len(L) - 1:
                nc.append(cortes[i])
            continue
        if db is None:
            db = dame_db()
        bordes, ds, ns = [ini[i]], [grupos[0][1]], [grupos[0][2]]
        ult = grupos[0][0][-1]              # (la última ventana de lo que va con ds[-1])
        medido = float(np.median(grupos[0][5]))
        t0 = ts[grupos[0][0][0]]
        if grupos[0][1] and t0 - ini[i] > GOLPES_EXTIENDE:
            # (lo desplazado empieza lejos del principio del tramo: hasta GOLPES_EXTIENDE s antes, en su pausa más clara)
            c = punto_silencio(db, t0 - GOLPES_EXTIENDE / 2, GOLPES_EXTIENDE / 2)
            if ini[i] < c["c"] < t0 + largo:
                nc.append(c)
                bordes, ds, ns = [ini[i], c["c"]], [0.0, grupos[0][1]], [0, grupos[0][2]]
                nuevos += 1
        for g in grupos[1:]:
            # entre la última ventana de lo de antes y el final de la primera de esto; con lo que mide cada lado,
            # aunque no se corrija (lo que se queda puede estar a +40 ms: comparado con 0 no encaja con ninguno de los
            # dos y el corte lo decidía el ruido; Top Dog 35:33-35:58, +131 y luego +40). Lo desplazado, como mucho
            # GOLPES_EXTIENDE s más allá de sus ventanas
            lo = max(ts[ult], bordes[-1] + 0.5)
            hi = min(ts[g[0][0]] + largo, fin[i] - 0.5)
            if ds[-1] and not g[1]:
                hi = min(hi, ts[ult] + largo + GOLPES_EXTIENDE)
            elif g[1] and not ds[-1]:
                lo = max(lo, ts[g[0][0]] - GOLPES_EXTIENDE)
            m_g = float(np.median(g[4]))
            c = corte_golpes(gx, gy, L[i], medido, m_g, lo, hi, db) if hi > lo else None
            ult = g[0][-1]
            medido = float(np.median(g[5]))
            if c is None or not (bordes[-1] < c["c"] < fin[i]):
                ns[-1] += g[2]
                continue                    # (no cabe: sigue con lo de antes)
            nc.append(c)
            bordes.append(c["c"])
            ds.append(g[1])
            ns.append(g[2])
            nuevos += 1
        t1 = ts[ult] + largo
        if ds[-1] and fin[i] - t1 > GOLPES_EXTIENDE:
            # (lo desplazado acaba lejos del final del tramo: hasta GOLPES_EXTIENDE s después, en su pausa más clara)
            c = punto_silencio(db, t1 + GOLPES_EXTIENDE / 2, GOLPES_EXTIENDE / 2)
            if max(bordes[-1], t1 - largo) < c["c"] < fin[i]:
                nc.append(c)
                bordes.append(c["c"])
                ds.append(0.0)
                ns.append(0)
                nuevos += 1
        bordes.append(fin[i])
        for j, d in enumerate(ds):
            nL.append(L[i] + d)
            if d:
                movidas.append((bordes[j], bordes[j + 1], d, ns[j]))
        # (los cortes nuevos de este tramo, en orden, y luego el que lo separa del siguiente)
        if i < len(L) - 1:
            nc.append(cortes[i])
    return nL, nc, movidas, nuevos


# El cambio de desfase entre dos trozos del contraste se sabía entre dos ventanas buenas, a veces con minutos en medio, y
# el corte iba en el silencio más largo de ese hueco: en El increíble Hulk 2x13 (1.4.38), 55 s antes de tiempo, y todo ese
# trecho 315 ms tarde. En el hueco no hay ventanas de 15 s que midan un desfase, pero con los dos que pueden ser ya
# conocidos basta ver, en ventanas cortas, con cuál encajan mejor las subidas de energía
ACOTAR_HUECO = 3.0           # s: con un hueco menor no se acota
ACOTAR_VENTANA = (6.0, 0.5)  # s de cada ventana y cada cuánto
ACOTAR_DUDA = 1.0            # lo que puede perder otro punto frente al mejor (suma de parecidos) y seguir valiendo


def golpes_entre_dos(x, y, lo, hi, La, Lb):
    """Cuánto mejor encajan las subidas de energía de x (mono a AR) en y (el original remuestreado) con el desfase La que
    con Lb, en ventanas de ACOTAR_VENTANA centradas de lo a hi (s del doblaje): [diferencia de parecidos de cada una]; 0
    donde no encajan con ninguno de los dos."""
    largo, paso = ACOTAR_VENTANA
    m = AR // ENVOLVENTE_FS
    W = int(largo * ENVOLVENTE_FS)
    tol = int(min(25.0, abs(La - Lb) * 1000 / 3))
    a0, a1 = max(0.0, lo - largo), min(len(x) / AR, hi + largo)
    o0 = max(0.0, a0 + min(La, Lb) - 1.0)
    trozo = lambda v, i, j: subidas_energia(v[int(i * AR):int(j * AR)])
    X, Y = trozo(x, a0, a1), trozo(y, o0, min(len(y) / AR, a1 + max(La, Lb) + 1.0))
    X, Y = (v[:len(v) // m * m].reshape(-1, m).mean(1).astype(np.float64) for v in (X, Y))
    desfases = np.arange(-tol, tol + 1, 2)
    centros = np.arange(lo, hi + 1e-6, paso)
    gana = np.zeros(len(centros))
    for k, c in enumerate(centros):
        i = int(round((c - largo / 2 - a0) * ENVOLVENTE_FS))
        if i < 0 or i + W > len(X):
            continue
        u = X[i:i + W]
        nu = np.sqrt((u ** 2).sum())
        r = []
        for L_ in (La, Lb):
            j = int(round((c - largo / 2 + L_ - o0) * ENVOLVENTE_FS))
            if nu < 1e-6 or j - tol < 0 or j + tol + W > len(Y):
                break
            vs = [Y[j + d:j + d + W] for d in desfases]
            r.append(max(float(u @ v_) / (nu * max(1e-6, float(np.sqrt((v_ ** 2).sum())))) for v_ in vs))
        # (solo donde uno de los dos encaja de verdad: sin sonido en común, la suma de casualidades también tiene máximo)
        if len(r) == 2 and max(r) >= CONTRASTE_FIABLE:
            gana[k] = r[0] - r[1]
    return gana


def acotar_cambio(x, y, lo, hi, La, Lb):
    """Dónde, entre lo y hi (s del doblaje), deja x (mono a AR) de ir con el desfase La respecto a y (el original
    remuestreado) y pasa a ir con Lb: (desde, hasta), el hueco más estrecho que no se puede descartar; (lo, hi) si no
    se sabe."""
    paso = ACOTAR_VENTANA[1]
    gana = golpes_entre_dos(x, y, lo, hi, La, Lb)
    # el punto k (el cambio, justo antes del centro k) con más parecido en total: antes con La, después con Lb
    suma = np.concatenate(([0.0], np.cumsum(gana)))
    J = 2 * suma - suma[-1]
    k = int(np.argmax(J))
    valen = J >= J[k] - ACOTAR_DUDA
    i = j = k
    while i > 0 and valen[i - 1]:
        i -= 1
    while j < len(J) - 1 and valen[j + 1]:
        j += 1
    borde = lambda q: lo + (q - 0.5) * paso
    desde, hasta = max(lo, borde(i) - 1.0), min(hi, borde(j) + 1.0)
    return (desde, hasta) if hasta - desde >= 1.0 else (lo, hi)


def contrastar_doblada(x, y, L, cortes, dur, dame_db, envolvente=False, estricto=False, y_golpes=None):
    """La pista doblada x (mono a AR, tiempo del doblaje) frente al original y (mono a AR, como en ventanas_sonido) donde
    la ponen los tramos medidos (L, cortes: con la guía o con la imagen). Si algún trozo se aparta CONTRASTE_MIN o más,
    cada uno va con su desplazamiento: los cambios dentro de un tramo, con un corte en el silencio entre las ventanas de
    cada lado (dame_db(): niveles de la pista doblada cada 10 ms, solo si hace falta cortar). Un tramo demasiado corto
    para una ventana entera se mide con una a su medida (si se parece CONTRASTE_CORTO o más).
    estricto (medido con la imagen: otra mezcla, menos que compartir): cada trozo necesita CONTRASTE_FIRME ventanas
    buenas, y un tramo sin medida se queda donde lo pone la imagen (no como el de al lado).
    Devuelve (L, cortes, informe): informe = dict(estado "corregido" | "igual" | "sin_medida", n ventanas buenas,
    mediana en s, partes [(desde, hasta, desplazamiento en s, ventanas, nota)] en s del doblaje, nuevos cortes,
    envolvente: si al final se ha medido con ellas). y_golpes: senales_contraste."""
    largo, paso = CONTRASTE_VENTANA
    ini, fin = limites(cortes, L, dur)
    ventanas, de_tramo = [], []
    for i, (s0, s1) in enumerate(zip(ini, fin)):
        for t0 in np.arange(s0 + 0.5, s1 - largo - 0.5, paso):
            ventanas.append((float(t0), L[i]))
            de_tramo.append(i)
    if not ventanas:
        return L, cortes, dict(estado="sin_medida", n=0, envolvente=envolvente)

    def medir(env):
        pares = senales_contraste(x, y, env, y_golpes)
        medidas = sesgo = None
        if env:
            C, picos, fuerza, medidas, sesgo = medir_envolventes(pares, ventanas)
        else:
            C, picos, fuerza = medir_contraste(pares, ventanas)
        n = int((fuerza >= CONTRASTE_FIABLE).sum())
        trozos = trozos_contraste(C, picos, fuerza, medidas) if n >= CONTRASTE_MIN_VENTANAS else []
        dudoso = (sum(t["w1"] - t["w0"] + 1 for t in trozos if len(t["apoyo"]) < CONTRASTE_FIRME
                      and abs(t["d"]) >= CONTRASTE_MIN) / len(ventanas) if trozos else 1.0)
        return pares, sesgo, picos, fuerza, n, trozos, dudoso

    pares, sesgo, picos, fuerza, n, trozos, dudoso = medir(envolvente)
    if not envolvente and dudoso >= CONTRASTE_DUDOSO:
        otra = medir(True)
        if otra[5] and otra[6] <= dudoso / 2:
            # (si con la onda no se medía nada, lo que salga con pocas ventanas no mueve nada: se queda donde estaba)
            estricto = estricto or not trozos
            pares, sesgo, picos, fuerza, n, trozos, dudoso = otra
            envolvente = True
    if not trozos:
        return L, cortes, dict(estado="sin_medida", n=n, envolvente=envolvente)
    # los tramos sin ventana entera (7-16 s), con una ventana a su medida
    cortos = {}
    for i, (s0, s1) in enumerate(zip(ini, fin)):
        if i not in de_tramo and s1 - s0 >= 7.0:
            _, pk, fz = medir_contraste(pares, [(s0 + 0.5, L[i])], s1 - s0 - 1.0, CONTRASTE_BUSCA, envolvente, sesgo)
            if fz[0] >= CONTRASTE_CORTO:
                cortos[i] = float(pk[0]) / 1000
    buenas = fuerza >= CONTRASTE_FIABLE
    mediana = float(np.median(picos[buenas])) / 1000
    if estricto:
        # (lo medido con la imagen no se aparta de ella con menos de CONTRASTE_FIRME ventanas: con 3-7, en dos episodios
        # de El increíble Hulk medidos con la imagen, los trozos se iban 80-430 ms por picos falsos de la música; 1.4.31)
        for t in trozos:
            if len(t["apoyo"]) < CONTRASTE_FIRME:
                t["apoyo"] = []
    # trozos desplazados más de lo que se busca (CONTRASTE_BUSCA): la cabecera del Hulk 3x07, 0,68 s, se tomaba por un
    # pico falso de su música a ±0,6 s y se quedaba repetida
    lejos = trozos_lejos(pares, ventanas, fuerza, largo, envolvente, sesgo)
    if lejos:
        trozos = meter_lejos(trozos, lejos)
    pares_salto = [(a_, b_, 0, 0) for a_, b_ in pares[:1]] if lejos else None
    pares = None
    # dónde ha medido la onda (s del doblaje): lo que se mida después con las voces no lo toca (contrastar_voces)
    apoyos = sorted((ventanas[w][0], ventanas[w][0] + largo) for t in trozos for w in t["apoyo"])
    minimo = ENVOLVENTE_MIN if envolvente else CONTRASTE_MIN
    if all(abs(t["d"]) < minimo or not t["apoyo"] for t in trozos) and all(abs(d) < minimo for d in cortos.values()):
        return L, cortes, dict(estado="igual", n=n, mediana=mediana, apoyos=apoyos, envolvente=envolvente)
    de_ventana = np.zeros(len(ventanas), int)
    for j, t in enumerate(trozos):
        de_ventana[t["w0"]:t["w1"] + 1] = j
    centro = lambda w: ventanas[w][0] + largo / 2
    apoya = lambda j, w: not isinstance(j, str) and w in trozos[j]["apoyo"]
    db = None
    nL, nc, partes, nuevos, dudas = [], [], [], 0, []
    for i in range(len(L)):
        ws = [w for w in range(len(ventanas)) if de_tramo[w] == i]
        ps = []
        for w in ws:
            if ps and ps[-1][0] == de_ventana[w]:
                ps[-1][1].append(w)
            else:
                ps.append((int(de_ventana[w]), [w]))
        # dentro de un tramo solo se parte si cada lado lo dicen ventanas buenas suyas: en un trecho sin medida el
        # recorrido cambia en cuanto puede, y ese cambio va mejor en el corte que ya hay (Diagnóstico asesinato 6x04:
        # el trozo nuevo partía el tramo 16 s antes de su corte, con sonido, y el cambio de verdad era el corte)
        apoyadas = [(j, wsj) for j, wsj in ps if any(apoya(j, w) for w in wsj)]
        if apoyadas and len(apoyadas) < len(ps):
            juntas = []
            for j, wsj in ps:
                if any(apoya(j, w) for w in wsj) or not juntas:
                    juntas.append((j, list(wsj)))
                else:
                    juntas[-1][1].extend(wsj)
            if not any(apoya(juntas[0][0], w) for w in juntas[0][1]) and len(juntas) > 1:
                juntas[1] = (juntas[1][0], juntas[0][1] + juntas[1][1])
                juntas = juntas[1:]
            ps = juntas
        elif not apoyadas:
            if i in cortos:
                ps = [("corto", ws)]
            elif estricto:
                ps = [("imagen", ws)]
            else:
                # sin ventanas buenas (o corto): como la ventana buena más cercana (la de antes, si empatan)
                buenas_w = [w for t in trozos for w in t["apoyo"]] or list(range(len(ventanas)))
                cerca = min(buenas_w, key=lambda w: (abs(centro(w) - (ini[i] + fin[i]) / 2), -w))
                ps = [(int(de_ventana[cerca]), ws, "vecino")]
        # un trozo desplazado (trozos_lejos) en un borde del tramo: su salto puede caer dentro del tramo antes de su
        # primera ventana (o después de la última), donde no cabe ninguna entera; lo de ese lado va como el resto del
        # tramo (El increíble Hulk 3x07: la cabecera desplazada empezaba 4 s después del corte del tramo, y esos 4 s
        # se adelantaban también)
        d_borde, t_borde = {}, {}
        if pares_salto and ps:
            resto = [pp[0] for pp in ps if not isinstance(pp[0], str) and not trozos[pp[0]].get("lejos")]
            for lado, nombre in ((0, "cerca"), (-1, "cerca_fin")):
                jl = ps[lado][0]
                if isinstance(jl, str) or not trozos[jl].get("lejos"):
                    continue
                if resto:
                    d_c = trozos[resto[0] if lado == 0 else resto[-1]]["d"]
                elif lado == 0 and i > 0 and nL:
                    d_c = nL[-1] - L[i - 1]
                else:
                    continue
                ap = [w for w in ps[lado][1] if apoya(jl, w)] or ps[lado][1]
                a_, b_ = (ini[i], centro(ap[0])) if lado == 0 else (centro(ap[-1]), fin[i])
                if b_ - a_ < 1.0:
                    continue
                La, Lb = (L[i] + d_c, L[i] + trozos[jl]["d"]) if lado == 0 else (L[i] + trozos[jl]["d"], L[i] + d_c)
                tj = salto_fino(pares_salto, salto_en(pares_salto, (a_ + b_) / 2, La, Lb, 0.0, (b_ - a_) / 2, 0.25, 0.02),
                                La, Lb, 0.0)
                # (1.4.38; El increíble Hulk 2x07: los 4 s antes del salto iban ya con el trozo desplazado y se dejaban como el
                # resto, 0,44 s fuera de su sitio: si los golpes encajan con él, no hay nada que dejar)
                de_, a_b = (ini[i], tj) if lado == 0 else (tj, fin[i])
                ya_va = float(golpes_entre_dos(x, y if y_golpes is None else y_golpes, de_, a_b, La, Lb).sum())
                if a_b - de_ >= 0.5 and (ya_va if lado == 0 else -ya_va) >= -ACOTAR_DUDA / 2:
                    d_borde[nombre], t_borde[nombre] = d_c, tj
            if "cerca" in d_borde:
                ps.insert(0, ("cerca", [], "cerca"))
            if "cerca_fin" in d_borde:
                ps.append(("cerca_fin", [], "cerca"))
        bordes = [ini[i]]
        for k, parte in enumerate(ps):
            j, wsj = parte[0], parte[1]
            d = (dict(corto=cortos.get(i, 0.0), imagen=0.0, **d_borde)[j] if isinstance(j, str) else trozos[j]["d"])
            if k and (ps[k - 1][0] == "cerca" or j == "cerca_fin"):
                if db is None:
                    db = dame_db()
                nc.append(dict(corte_exacto(db, t_borde["cerca" if ps[k - 1][0] == "cerca" else "cerca_fin"]),
                               fijo=True, desplazado=True))
                bordes.append(nc[-1]["c"])
                nuevos += 1
            elif k:
                # entre la última ventana buena del trozo de antes y la primera de este (con 3 s de margen: el cambio
                # puede caer dentro de cualquiera de las dos)
                prev_j, prev_ws = ps[k - 1][0], ps[k - 1][1]
                ap_a = [w for w in prev_ws if apoya(prev_j, w)] or prev_ws
                ap_b = [w for w in wsj if apoya(j, w)] or wsj
                lo = max(centro(ap_a[-1]) - 3, ini[i])
                hi = min(centro(ap_b[0]) + 3, fin[i])
                if db is None:
                    db = dame_db()
                d_prev = trozos[prev_j]["d"] if not isinstance(prev_j, str) else 0.0
                es_lejos = pares_salto and any(not isinstance(jj, str) and trozos[jj].get("lejos") for jj in (j, prev_j))
                if es_lejos:
                    # un trozo desplazado dentro del propio doblaje: el salto está donde el castellano salta (ni en un
                    # silencio cualquiera ni movido a una pausa: lo de entre los dos sitios sonaría dos veces o faltaría)
                    La, Lb = L[i] + d_prev, L[i] + d
                    tj = salto_en(pares_salto, (lo + hi) / 2, La, Lb, 0.0, (hi - lo) / 2 + 1.0, 0.25, 0.02)
                    nc.append(dict(corte_exacto(db, salto_fino(pares_salto, tj, La, Lb, 0.0)), fijo=True,
                                   desplazado=True))
                else:
                    if hi - lo >= ACOTAR_HUECO and abs(d - d_prev) >= CONTRASTE_DUDA_SALTO:
                        lo, hi = acotar_cambio(x, y if y_golpes is None else y_golpes, lo, hi, L[i] + d_prev, L[i] + d)
                    nc.append(punto_entre(db, lo, hi, d - d_prev))
                bordes.append(nc[-1]["c"])
                nuevos += 1
                if not es_lejos and hi - lo >= CONTRASTE_DUDA and abs(d - d_prev) >= CONTRASTE_DUDA_SALTO:
                    dudas.append((lo, hi, nc[-1]["c"]))
            nL.append(L[i] + d)
            nota = parte[2] if len(parte) > 2 else (j if isinstance(j, str) else "")
            partes.append([None, None, d, sum(1 for w in wsj if apoya(j, w)), nota])
        bordes.append(fin[i])
        for k in range(len(ps)):
            partes[len(partes) - len(ps) + k][:2] = bordes[k], bordes[k + 1]
        if i < len(L) - 1:
            nc.append(cortes[i])
    # tramos que se quedan con el mismo desplazamiento: el corte entre ellos sobra
    i = 0
    while i < len(nc):
        if abs(nL[i + 1] - nL[i]) < 0.001:
            del nL[i + 1], nc[i]
        else:
            i += 1
    # partes seguidas con el mismo desplazamiento (de tramos distintos), juntas en el informe
    unidas = []
    for pt in map(tuple, partes):
        if unidas and abs(unidas[-1][2] - pt[2]) < 1e-9:
            u = unidas[-1]
            unidas[-1] = (u[0], pt[1], pt[2], u[3] + pt[3], u[4] if u[4] == pt[4] else "")
        else:
            unidas.append(pt)
    # las ventanas buenas, cada una con donde pone ella el castellano (sin las de los trozos desplazados lejos, que
    # se han medido cerca): sin trozos firmes, con ellas juntas se calibra la imagen (arbitrar_con_imagen)
    buenas_v = [(centro(w), ventanas[w][1] + float(picos[w]) / 1000) for w in range(len(ventanas))
                if buenas[w] and np.isfinite(picos[w]) and not trozos[de_ventana[w]].get("lejos")]
    return nL, nc, dict(estado="corregido", n=n, mediana=mediana, partes=unidas, nuevos=nuevos, dudas=dudas,
                        apoyos=apoyos, ventanas=buenas_v, envolvente=envolvente)


def avisos_dudas(inf, de="del castellano"):
    """Avisos de los cortes nuevos del contraste cuyo cambio podía estar en cualquier punto de un hueco largo."""
    return [f"corte {mmss(c)}: el cambio de desfase {de} puede estar en cualquier punto entre {mmss(lo)} y {mmss(hi)} "
            "del doblaje (no hay sonido en común con el original para saberlo); va en el silencio más largo, conviene "
            "escuchar ese trozo" for lo, hi, c in inf.get("dudas", [])]


def texto_contraste(inf, de="del castellano", ref="la guía"):
    """Las líneas del informe que explican el contraste (contrastar_doblada). de: «del castellano», «de la pista 3...»;
    ref: con qué se había colocado («la guía», «su imagen»)."""
    pct = lambda d: (f"{abs(d) * 1000:.0f} ms {'tarde' if d < 0 else 'adelantado'} respecto a {ref}"
                     if abs(d) >= 0.0005 else f"a la par de {ref}")
    if inf["estado"] == "sin_medida":
        return [f"Contraste {de} con el original: se parecen demasiado poco para comprobar que va a la par de "
                f"{ref} ({inf['n']} ventanas buenas); se da por hecho"]
    if inf["estado"] == "igual":
        return [f"Contraste {de} con el original: va a la par de {ref} ({inf['n']} ventanas buenas, "
                f"mediana {inf['mediana'] * 1000:+.0f} ms)"]
    ds = [x[2] for x in inf["partes"]]
    out = [f"Contraste {de} con el original: dentro del doblaje NO va a la par de {ref} (de "
           f"{min(ds) * 1000:+.0f} a {max(ds) * 1000:+.0f} ms según el trozo; {inf['n']} ventanas buenas); se corrige "
           f"por trozos" + (f", con {inf['nuevos']} corte{'s' if inf['nuevos'] != 1 else ''} nuevo"
                            f"{'s' if inf['nuevos'] != 1 else ''} en sus silencios" if inf["nuevos"] else "") + ":"]
    notas = {"corto": " (tramo corto: medido con una sola ventana)",
             "imagen": " (sin medida: se deja donde lo pone la imagen)",
             "vecino": " (sin ventanas propias: como el trozo de al lado)",
             "cerca": " (antes o después de donde salta el trozo desplazado: como el resto del tramo)"}
    for a, b, d, nv, nota in inf["partes"]:
        out.append(f"  {mmss(a):>9}-{mmss(b)} del doblaje: iba {pct(d)}"
                   + (notas[nota] if nota in notas else f" ({nv} ventanas)"))
    return out


def verificar_contraste(x, y, L, cortes, en_len, excluir=(), envolvente=False, y_golpes=None):
    """La pista doblada x (mono a AR), montada con L y los cortes, frente al original y: dict(n ventanas buenas,
    p50 y p90 del desplazamiento que queda en ms (en valor absoluto), por_seg [(ventanas, mediana en ms)] de cada tramo
    colocado, colocación). excluir: [(desde, hasta)] en s del resultado (rellenos con el original)."""
    out, coloc, _ = montar(x.reshape(-1, 1), AR, 0.0, L, cortes, en_len, 0)
    z = out[:, 0]
    out = None
    largo, paso = CONTRASTE_VENTANA
    ventanas = [(float(t0), 0.0) for t0 in np.arange(0.5, len(z) / AR - largo - 0.5, paso)
                if not any(t0 < e1 and t0 + largo > e0 for e0, e1 in excluir)]
    if not ventanas:
        return dict(n=0, por_seg=[], coloc=coloc)
    pares, sesgo = senales_contraste(z, y, envolvente, y_golpes), None
    if envolvente:
        _, picos, fuerza, _, sesgo = medir_envolventes(pares, ventanas)
    else:
        _, picos, fuerza = medir_contraste(pares, ventanas)
    ok = fuerza >= CONTRASTE_FIABLE
    r = np.abs(picos[ok])
    centros = np.array([t0 + largo / 2 for t0, _ in ventanas])
    por_seg = []
    for a0, a1 in coloc:
        m = ok & (centros > a0 + largo / 2) & (centros < a1 - largo / 2)
        por_seg.append((int(m.sum()), float(np.median(picos[m])) if m.any() else None))
    # las que no encajan en su sitio (±CONTRASTE_BUSCA), más lejos: un trozo del castellano descolocado más de lo que
    # mide el contraste no se vería si no
    descolocados = []
    i = 0
    while i < len(ventanas):
        if ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(ventanas) and not ok[j + 1] and ventanas[j + 1][0] - ventanas[j][0] <= paso + 0.01:
            j += 1
        n = j - i + 1
        if n >= CONTRASTE_LEJOS_SEGUIDAS:
            _, pk, fz = medir_contraste(pares, ventanas[i:j + 1], largo, CONTRASTE_LEJOS, envolvente, sesgo)
            lejos = [v / 1000 for v, f in zip(pk, fz) if f >= CONTRASTE_LEJOS_ENCAJA and abs(v) > CONTRASTE_BUSCA * 1000]
            if len(lejos) >= max(CONTRASTE_LEJOS_SEGUIDAS, 0.6 * n):
                d = float(np.median(lejos))
                acuerdo = sum(1 for v in lejos if abs(v - d) <= 0.02)
                if acuerdo >= max(CONTRASTE_LEJOS_SEGUIDAS, 0.6 * n):
                    descolocados.append((ventanas[i][0], ventanas[j][0] + largo, d, acuerdo, n))
        i = j + 1
    return dict(n=int(ok.sum()), total=len(ventanas), p50=float(np.median(r)) if len(r) else None,
                p90=float(np.percentile(r, 90)) if len(r) else None, por_seg=por_seg, coloc=coloc,
                descolocados=descolocados)


# Comprobación final del castellano ya montado, en todo el resultado y sin excepciones (1.4.38). La verificación con el
# castellano avisa por tramos enteros y se salta lo que ha colocado la imagen: en El increíble Hulk 2x13 un trozo de 4
# minutos 0,4 s adelantado salía solo como «escúchalo», y se vio midiendo el resultado a mano contra la RAW. Es esa
# medida: las subidas de energía en ventanas cortas, con el pico claramente por encima de todo lo demás
MONTADO_VENTANA = (8.0, 2.5)     # s de cada ventana y cada cuánto
MONTADO_BUSCA = 1.5              # s a cada lado de su sitio
MONTADO_MARGEN = 0.1             # lo que el pico gana a todo lo que esté a más de 150 ms de él
MONTADO_SEGUIDAS = 4             # ventanas medidas seguidas (sin otra medida entre medias) que dicen lo mismo (+-40 ms)...
MONTADO_MS = 80.0                # ms: ...y se apartan esto o más: se avisa (75 ms, en el Hulk 2x03, no se notaban; 225, sí)
MONTADO_CORREGIR = 100.0         # ms: desde aquí, antes de montar, se corrige (repasar_trechos)
MONTADO_MAXIMO = 12              # trechos que se corrigen como mucho: con más, algo de fondo va mal y es mejor avisar
MONTADO_MINUTOS = 0.25           # minutos con alguna medida, del total, para poder decir que se ha comprobado


# Con las subidas solas hacen falta MONTADO_SEGUIDAS ventanas seguidas. Si además los graves y la voz dicen lo mismo, la
# ventana cuenta más, y más aún si se parecen mucho (1.4.39): en El increíble Hulk 2x12, 31:18-31:30, tres ventanas decían
# 331 ms tarde, dos de ellas con las tres señales (parecido de hasta 0,91), el usuario lo oía mal «y bastante» y no se
# avisaba; en 37:05 y 37:34 del mismo episodio solo dos decían 126 ms, con 0,23-0,41, y él lo oye bien
MONTADO_ACUERDO = 20.0           # ms que se pueden separar las tres señales de una ventana
MONTADO_FUERTE = 0.55            # parecido de los graves y de la voz (con el margen de MONTADO_MARGEN) para contar más
MONTADO_PESOS = (1.0, 4 / 3, 2.0)    # lo que cuenta cada ventana: las subidas solas, las tres de acuerdo, y muy parecidas


def senales_montado(v):
    """Las tres señales con que se comprueba el castellano montado: las subidas de energía, la envolvente de los graves y
    la de la voz."""
    return subidas_energia(v), envolvente_grave(v), envolvente_ar(v)


def comprobar_montado(z, y, excluir=()):
    """El castellano z ya montado (mono a AR, tiempo del resultado) frente al original y (mono a AR, remuestreado, o sus
    senales_montado): dict(n ventanas medidas, minutos con alguna medida, de cuántos, trechos [(desde, hasta, ms,
    ventanas)] que se apartan; positivo: el castellano va adelantado; sesgo de la medida en ms; sin_medida [(desde, hasta)]
    de medio minuto o más sin ninguna medida). excluir: [(desde, hasta)] en s (rellenos con el original)."""
    largo, paso = MONTADO_VENTANA
    sy = y if isinstance(y, tuple) else senales_montado(y)
    fin = min(len(z), len(sy[0])) / AR
    libres = [float(t) for t in np.arange(MONTADO_BUSCA + 0.5, fin - largo - MONTADO_BUSCA - 0.5, paso)
              if not any(t < e1 and t + largo > e0 for e0, e1 in excluir)]
    minutos = {int(t // 60) for t in libres}
    if not libres:
        return dict(n=0, minutos=0, de=0, trechos=[], sesgo=0.0, sin_medida=[])
    curvas = [curvas_envolvente(a, b, [(t, 0.0) for t in libres], largo, MONTADO_BUSCA)
              for a, b in zip(senales_montado(z), sy)]
    pk = curvas[0][1]
    ms = np.arange(curvas[0][0].shape[1]) - curvas[0][0].shape[1] // 2

    def clara(j, minimo):
        return np.array([bool(np.isfinite(k) and c.max() >= minimo
                              and c.max() - c[np.abs(ms - k) > 150].max() >= MONTADO_MARGEN) for c, k in zip(*curvas[j])])
    sola = clara(0, CONTRASTE_FIABLE)
    # (las subidas se ven siempre unos ms antes que los graves, con los que se coloca: ese sesgo no es un desfase)
    def sesgo_de(k, ok):
        cerca = k[ok & (np.abs(np.where(np.isfinite(k), k, 999.0)) < 40)]
        return float(np.median(cerca)) if len(cerca) >= CONTRASTE_MIN_VENTANAS else 0.0
    sesgo = sesgo_de(pk, sola)
    picos = np.stack([k - (sesgo if j == 0 else sesgo_de(k, c.max(axis=1) >= CONTRASTE_FIABLE))
                      for j, (c, k) in enumerate(curvas)])
    fuertes = np.stack([c.max(axis=1) for c, _ in curvas]) >= CONTRASTE_FIABLE
    with np.errstate(invalid="ignore"):
        juntas = np.isfinite(picos).all(axis=0) & fuertes.all(axis=0) & \
            (picos.max(axis=0) - picos.min(axis=0) <= MONTADO_ACUERDO)
    muy = clara(1, MONTADO_FUERTE) & clara(2, MONTADO_FUERTE)
    peso = np.where(juntas, np.where(muy, MONTADO_PESOS[2], MONTADO_PESOS[1]), MONTADO_PESOS[0])
    med = [(t, float(np.median(p_)) if j else float(p_[0]), float(q))
           for t, p_, u, j, q in zip(libres, picos.T, sola, juntas, peso) if u or j]
    trechos, i = [], 0
    while i < len(med):
        j = i
        while j + 1 < len(med) and abs(med[j + 1][1] - med[i][1]) <= 40:
            j += 1
        d = float(np.median([k for _, k, _ in med[i:j + 1]]))
        if abs(d) >= MONTADO_MS and sum(q for *_, q in med[i:j + 1]) >= MONTADO_SEGUIDAS - 0.01:
            trechos.append((med[i][0], med[j][0] + largo, d, j - i + 1))
        i = j + 1
    # lo que no se ha podido medir, con sus minutos: decir solo «en su sitio en todo lo que se puede medir» escondía el minuto
    # descolocado del Hulk 2x13 (1.4.39)
    sin_medida, previo = [], libres[0] - largo
    for t in [t for t, *_ in med] + [libres[-1] + largo]:
        if t - (previo + largo) >= 30.0:
            sin_medida.append((previo + largo, t))
        previo = t
    return dict(n=len(med), minutos=len({int(t // 60) for t, *_ in med}), de=len(minutos), trechos=trechos, sesgo=sesgo,
                sin_medida=sin_medida)


# Un trozo del castellano que no encaja donde está (ni a ±CONTRASTE_LEJOS) se daba por otra mezcla, sin nada que medir. Puede
# ser de otro sitio: en el AVI de El increíble Hulk 2x13 (1.4.39) la pista castellana traía 7,3 s de silencio digital metidos
# donde el inglés sonaba, y el minuto siguiente iba 7 s tarde; encajaba clarísimo 7 s antes, pero nadie miraba tan lejos y
# el informe decía «en su sitio en todo lo que se puede medir». Ahora se busca cada ventana en TODO el original, con las
# subidas de energía de dos bandas, y vale si su mejor sitio de todo el episodio (no el mejor de por aquí: una música que se
# repite encaja en varios) está cerca, destaca mucho más que el suyo y lo dicen varias seguidas
TROZO_HZ = 100                   # Hz de las señales
TROZO_BANDAS = ((60, 300), (300, 3500))
TROZO_VENTANA = (15.0, 5.0)      # s de cada ventana y cada cuánto
TROZO_CERCA = 30.0               # s: lo más lejos que puede estar su sitio
TROZO_CLARO = 8.0                # desviaciones típicas que destaca su mejor sitio sobre todos los demás...
TROZO_AQUI = 0.6                 # ...y lo que puede destacar, respecto a eso, donde está ahora (±0,6 s)
TROZO_SEGUIDAS = 3               # ventanas seguidas que dicen el mismo sitio (±TROZO_IGUAL)
TROZO_IGUAL = 0.04               # s


def senales_trozo(x):
    """Las subidas de energía de x (mono a AR) en cada banda de TROZO_BANDAS, a TROZO_HZ."""
    H, out = AR // TROZO_HZ, []
    x = np.asarray(x[:len(x) // H * H], np.float64)
    for banda in TROZO_BANDAS:
        e = np.log10((sosfiltfilt(butter(4, banda, btype="band", fs=AR, output="sos"), x).reshape(-1, H) ** 2).mean(1)
                     + 1e-7)
        out.append(uniform_filter1d(np.maximum(np.diff(e, prepend=e[:1]), 0.0), 3).astype(np.float32))
    return out


def buscar_trozos(z, y, excluir=()):
    """Los trozos del castellano z ya montado (mono a AR, tiempo del resultado) que son de otro sitio del original y (mono a
    AR, remuestreado): [(desde, hasta, s, ventanas)]; positivo: en el original suena más tarde (el castellano va
    adelantado), como en comprobar_montado. excluir: [(desde, hasta)] en s (rellenos con el original)."""
    sz, sy = senales_trozo(z), senales_trozo(y)
    n, W = min(len(sz[0]), len(sy[0])), int(TROZO_VENTANA[0] * TROZO_HZ)
    if n < 4 * W:
        return []
    N = sp_fft.next_fast_len(n + W, True)
    F = [sp_fft.rfft(r[:n], N) for r in sy]
    sumas = [(np.concatenate(([0.0], np.cumsum(r[:n], dtype=np.float64))),
              np.concatenate(([0.0], np.cumsum(np.square(r[:n], dtype=np.float64))))) for r in sy]
    # (lo que varía cada sitio del original; donde apenas suena nada, como si sonara algo: el parecido no sale de la nada)
    raiz = []
    for k1, k2 in sumas:
        v = np.maximum(k2[W:] - k2[:-W] - (k1[W:] - k1[:-W]) ** 2 / W, 0.0)
        raiz.append(np.sqrt(np.maximum(v, 0.05 * float(np.median(v)) + 1e-9)).astype(np.float32))
    lejos = []
    for t in np.arange(0.0, n / TROZO_HZ - TROZO_VENTANA[0], TROZO_VENTANA[1]):
        if any(t < e1 and t + TROZO_VENTANA[0] > e0 for e0, e1 in excluir):
            continue
        i, total = int(round(t * TROZO_HZ)), 0.0
        for a, Fr, rz in zip(sz, F, raiz):
            u = a[i:i + W] - a[i:i + W].mean()
            total = total + sp_fft.irfft(Fr * np.conj(sp_fft.rfft(u, N)), N)[:n - W + 1] / (
                rz * max(float(np.sqrt((u ** 2).sum())), 1e-6))
        desv = float(total.std())
        if desv < 1e-9:
            continue
        k, media = int(np.argmax(total)), float(total.mean())
        claro = (float(total[k]) - media) / desv
        aqui = (float(total[max(0, i - 60):i + 61].max()) - media) / desv
        d = k / TROZO_HZ - t
        if 0.6 <= abs(d) <= TROZO_CERCA and claro >= TROZO_CLARO and aqui <= TROZO_AQUI * claro:
            lejos.append((float(t), d))
    out, i = [], 0
    while i < len(lejos):
        j = i
        while (j + 1 < len(lejos) and lejos[j + 1][0] - lejos[j][0] <= 2 * TROZO_VENTANA[1] + 0.01
               and abs(lejos[j + 1][1] - lejos[j][1]) <= TROZO_IGUAL):
            j += 1
        if j - i + 1 >= TROZO_SEGUIDAS:
            out.append((lejos[i][0], lejos[j][0] + TROZO_VENTANA[0], float(np.median([d for _, d in lejos[i:j + 1]])),
                        j - i + 1))
        i = j + 1
    return out


def desfase_mas_dicho(x, y_golpes, a_, b_, Lr, sesgo=0.0):
    """El desfase (s) que más ventanas de x (mono a AR) dicen entre a_ y b_ (s del doblaje), buscado a ±MONTADO_BUSCA de Lr
    (se coloque ahora como se coloque: en un trecho puede haber varios tramos, y lo que se aparta se ha medido respecto a uno
    de ellos), o None. sesgo: ms que la medida se aparta siempre (comprobar_montado)."""
    largo = MONTADO_VENTANA[0]
    i0, o0 = max(0.0, a_ - 1.0), max(0.0, a_ - 1.0 + Lr - MONTADO_BUSCA - 1.0)
    X = subidas_energia(x[int(i0 * AR):int((b_ + 1.0) * AR)])
    Y = subidas_energia(y_golpes[int(o0 * AR):int((b_ + Lr + MONTADO_BUSCA + 2.0) * AR)])
    vs = [(float(q - i0), Lr + i0 - o0) for q in np.arange(a_, b_ - largo + 1e-6, 0.5)]
    if not vs:
        return None
    C, pk = curvas_envolvente(X, Y, vs, largo, MONTADO_BUSCA)
    pk = np.array([k for c, k in zip(C, pk) if np.isfinite(k) and c.max() >= CONTRASTE_FIABLE])
    if not len(pk):
        return None
    votos = [(np.abs(pk - k) <= 20).sum() for k in pk]
    return Lr + (float(np.median(pk[np.abs(pk - pk[int(np.argmax(votos))]) <= 20])) - sesgo) / 1000


def repasar_trozos(x, y_golpes, L, cortes, dur, en_len, db):
    """Los trozos del castellano que, montado como va a quedar, son de otro sitio (buscar_trozos), a donde encajan: lo que
    sobra antes (un silencio metido, metraje repetido) se quita, y donde falta castellano queda el hueco. Cada uno se queda
    solo si allí encajan los golpes claramente mejor. Devuelve (L, cortes, líneas del informe, movidos [(desde, hasta) en s
    del resultado, ya en su sitio, y lo que se apartaba en s], los que se quedan como estaban, como en buscar_trozos)."""
    L, cortes, lineas, movidos, quedan = list(L), list(cortes), [], [], []
    for a, b, d, n in buscar_trozos(montar(x.reshape(-1, 1), AR, 0.0, L, cortes, en_len, 0)[0][:, 0], y_golpes):
        ini, fin = limites(cortes, L, dur)
        centro = (a + b) / 2
        i = min(range(len(L)), key=lambda k: max(ini[k] + L[k] - centro, centro - fin[k] - L[k], 0.0))
        d0, d1 = a - L[i], b - L[i]
        que = (f"Trozo de otro sitio: {mmss(a)}-{mmss(b)} del resultado, el castellano no encaja ahí y sí {abs(d):.2f} s "
               f"{'después' if d > 0 else 'antes'} ({n} ventanas seguidas)")
        Ln = desfase_mas_dicho(x, y_golpes, d0, d1, L[i] + d)
        Ln = L[i] + d if Ln is None or abs(Ln - L[i] - d) > 0.1 else Ln
        en = lambda q: next((k for k in range(len(L)) if ini[k] <= q < fin[k]), len(L) - 1 if q > 0 else 0)
        margen = TROZO_VENTANA[0]
        lados = []
        for lo, hi, entra in ((max(0.0, d0 - margen), d0 + margen / 2, True), (d1 - margen / 2, min(dur, d1 + margen), False)):
            fuera = L[en(lo if entra else hi)]
            if (lo <= 1.0 and entra) or (hi >= dur - 1.0 and not entra):
                lados.append(None)
                continue
            antes, despues = (fuera, Ln) if entra else (Ln, fuera)
            lo, hi = acotar_cambio(x, y_golpes, lo, hi, antes, despues)
            quita = max(antes - despues, 0.0)
            # (lo que se quita tiene que caber entre los dos lados: lo de en medio no va con ninguno)
            falta = quita - (hi - lo)
            if falta > 0:
                lo, hi = max(0.0, lo - falta / 2), min(dur, hi + falta / 2)
            lados.append(punto_entre(db, lo, hi, despues - antes))
        if lados[0] is not None and lados[1] is not None and lados[1]["c"] - lados[0]["c"] < 5.0:
            lineas.append(que + ", pero no hay dónde cortarlo; se deja")
            quedan.append((a, b, d, n))
            continue
        nL, nc = poner_trecho(L, cortes, lados[0], lados[1], Ln, dur)
        gana = float(golpes_entre_dos(x, y_golpes, d0 + 4.0, d1 - 4.0, Ln, L[i]).sum())
        if gana > ACOTAR_DUDA:
            L, cortes = nL, nc
            lineas.append(que + "; se lleva a su sitio")
            movidos.append((max(0.0, a + d), b + d, d))
        else:
            lineas.append(que + ", pero los golpes no lo confirman; se deja")
            quedan.append((a, b, d, n))
    return L, cortes, lineas, movidos, quedan


def poner_trecho(L, cortes, c0, c1, Ln, dur):
    """(L, cortes) con lo de c0 a c1 (dict de corte, o None: el principio o el final) al desfase Ln."""
    t0, t1 = (0.0 if c0 is None else c0["c"]), (dur if c1 is None else c1["c"])
    bordes = [0.0] + [c["c"] for c in cortes] + [dur]
    partes = []                     # (desde, corte con que empieza, desfase)
    for i, l_ in enumerate(L):
        a, b, c = bordes[i], bordes[i + 1], (cortes[i - 1] if i else None)
        if a < t0:
            partes.append((a, c, l_))
        if a <= t0 < b or (t0 == 0.0 and i == 0):
            partes.append((t0, c0, Ln))
        if b > t1 and t1 < dur:
            partes.append((max(a, t1), c if a >= t1 else c1, l_))
    nL, nc = [partes[0][2]], []
    for _, c, l_ in partes[1:]:
        if abs(l_ - nL[-1]) < 0.002:
            continue
        nL.append(l_)
        nc.append(c)
    return nL, nc


# La guía puede dar varios saltos seguidos (una cabecera remontada) que el castellano no da. En la de El increíble Hulk 2x14
# (1.4.39), seis trozos de 3-25 s en un minuto, a 2,46, 1,86, 1,43, 2,46...: en ninguno cabe una medida que valga por sí
# sola, pero sumando las de todos, un solo desfase encajaba el séxtuple que los suyos. Ahí el castellano va seguido
RACHA_TROZO = 30.0               # s: los trozos de la racha duran menos...
RACHA_TROZOS = 3                 # ...van al menos tantos seguidos...
RACHA_SUYO = 0.2                 # ...y cada uno se parece menos de esto donde está (media de las tres señales)
RACHA_PARECIDO = 0.12            # el desfase único: parecido medio de toda la racha...
RACHA_GANA = 2.0                 # ...y cuántas veces el de cualquier otro, y el de los suyos


def quitar_rachas(x, sy, L, cortes, dur):
    """Las rachas de trozos cortos sin medir a las que les vale un solo desfase, juntas con él. x: la pista doblada (mono a
    AR); sy: senales_montado del original. Devuelve (L, cortes, líneas del informe)."""
    L, cortes, lineas = list(L), list(cortes), []
    largo, paso = MONTADO_VENTANA

    def medir(i, j):
        """(parecidos medios de la racha i-j para cada desfase, esos desfases, parecido de cada trozo donde está)"""
        a, b = ini[i], fin[j]
        medio = (min(L[i:j + 1]) + max(L[i:j + 1])) / 2
        busca = (max(L[i:j + 1]) - min(L[i:j + 1])) / 2 + CONTRASTE_BUSCA
        ts = [float(t) for t in np.arange(a, b - largo + 1e-6, paso)]
        if not ts:
            return None
        o, q = max(0.0, a - 1.0), max(0.0, a + medio - busca - 2.0)
        X = senales_montado(x[int(o * AR):int((b + 1.0) * AR)])
        C = sum(curvas_envolvente(u, w[int(q * AR):int((b + medio + busca + 2.0) * AR)],
                                  [(t - o, medio + o - q) for t in ts], largo, busca)[0] for u, w in zip(X, sy)) / len(sy)
        n = C.shape[1] // 2
        suyos = {k: [] for k in range(i, j + 1)}
        for fila, t in zip(C, ts):
            k = max(k for k in range(i, j + 1) if k == i or ini[k] <= t + largo / 2)
            d = n + int(round((L[k] - medio) * 1000))
            suyos[k].append(float(fila[max(0, d - 20):d + 21].max()))
        return C.mean(0), medio + (np.arange(C.shape[1]) - n) / 1000, suyos

    i = 0
    while i < len(L):
        ini, fin = limites(cortes, L, dur)
        j = i
        while j < len(L) and fin[j] - ini[j] < RACHA_TROZO:
            j += 1
        # (fuera de la racha los de los lados que sí encajan donde están)
        m = medir(i, j - 1) if j - i >= RACHA_TROZOS else None
        while m is not None:
            bien = [k for k, v_ in m[2].items() if v_ and np.mean(v_) >= RACHA_SUYO]
            if not bien:
                break
            i0, j0 = (bien[0] + 1, j) if bien[0] - i <= j - 1 - bien[0] else (i, bien[0])
            i, j = i0, j0
            m = medir(i, j - 1) if j - i >= RACHA_TROZOS else None
        if m is not None:
            S, ds, suyos = m
            k = int(np.argmax(S))
            otro = float(S[np.abs(ds - ds[k]) > 0.15].max())
            suyo = float(np.mean([v_ for vs in suyos.values() for v_ in vs]))
            if S[k] >= RACHA_PARECIDO and S[k] >= RACHA_GANA * max(otro, suyo):
                lineas.append(f"Racha de cortes: {mmss(ini[i])}-{mmss(fin[j - 1])} del doblaje, los {j - i - 1} cortes que da ahí la "
                              f"guía no los da el castellano (su sonido encaja todo seguido, {S[k]:.2f} frente a {suyo:.2f}): va "
                              "sin cortar")
                L[i:j], cortes[i:j - 1] = [float(ds[k])], []
                j = i + 1
        i = max(j, i + 1)
    return L, cortes, lineas


def repasar_trechos(x, y_golpes, L, cortes, dur, en_len, db, sy=None):
    """Repaso de lo que, montado como va a quedar, sigue fuera de su sitio en un trecho corto (comprobar_montado: el
    contraste mide con ventanas de 15 s y un trecho de 20 s dentro de un trozo no lo ve). Cada uno de MONTADO_CORREGIR o
    más se lleva a su sitio, con sus bordes donde cambia el sonido (acotar_cambio); si al lado ya va así, lo que estaba
    mal era el corte, y se mueve. Se queda solo si al volver a medir desaparece sin que salga otro. Devuelve (L, cortes,
    líneas del informe). sy: las senales_montado del original, si ya están."""
    sesgo, sy = [0.0], sy or senales_montado(y_golpes)

    def medir(L_, c_):
        m = comprobar_montado(montar(x.reshape(-1, 1), AR, 0.0, L_, c_, en_len, 0)[0][:, 0], sy)
        sesgo[0] = m["sesgo"]
        return [q for q in m["trechos"] if abs(q[2]) >= MONTADO_CORREGIR]

    malo = lambda ts: sum(b - a for a, b, _, _ in ts)
    largo = MONTADO_VENTANA[0]
    L, cortes, lineas, vistos = list(L), list(cortes), [], []
    trechos = medir(L, cortes)
    if len(trechos) > MONTADO_MAXIMO:
        return L, cortes, [f"Repaso del castellano montado: {len(trechos)} trechos fuera de su sitio, demasiados para "
                           "corregirlos uno a uno; se dejan y se avisa"]
    while True:
        t = next((q for q in trechos if not any(abs(q[0] - v) < 1.0 for v in vistos)), None)
        if t is None:
            return L, cortes, lineas
        vistos.append(t[0])
        ini, fin = limites(cortes, L, dur)
        centro = (t[0] + t[1]) / 2
        i = min(range(len(L)), key=lambda k: max(ini[k] + L[k] - centro, centro - fin[k] - L[k], 0.0))
        que = (f"Repaso del castellano montado: {mmss(t[0])}-{mmss(t[1])} del resultado, seguía {abs(t[2]):.0f} ms "
               f"{'adelantado' if t[2] > 0 else 'tarde'} ({t[3]} ventanas)")
        Ln = desfase_mas_dicho(x, y_golpes, t[0] - L[i], t[1] - L[i], L[i], sesgo[0])
        if Ln is None:
            Ln = L[i] + t[2] / 1000
        d0, d1 = t[0] - L[i], t[1] - L[i]
        en = lambda q: next((k for k in range(len(L)) if ini[k] <= q < fin[k]), len(L) - 1 if q > 0 else 0)
        # (si lo de un lado ya va a ese desfase, el suyo justo: el trecho llega hasta ahí y no hace falta otro corte)
        Ln = next((L[en(q)] for q in (d0 - largo, d1 + largo) if abs(L[en(q)] - Ln) <= 0.04), Ln)
        lados = []
        for lo, hi, entra in ((d0 - largo, d0 + largo / 2, True), (d1 - largo / 2, d1 + largo, False)):
            fuera = L[en(lo if entra else hi)]
            if (lo <= 1.0 and entra) or (hi >= dur - 1.0 and not entra):
                lados.append(None)
                continue
            if abs(fuera - Ln) <= 0.002:
                lados.append(corte_exacto(db, lo if entra else hi))
                continue
            lo, hi = acotar_cambio(x, y_golpes, lo, hi, *((fuera, Ln) if entra else (Ln, fuera)))
            lados.append(punto_entre(db, lo, hi, (Ln - fuera) * (1 if entra else -1)))
        if lados[0] is not None and lados[1] is not None and lados[1]["c"] - lados[0]["c"] < 2.0:
            lineas.append(que + ", pero no hay dónde cortarlo; se deja")
            continue
        nL, nc = poner_trecho(L, cortes, lados[0], lados[1], Ln, dur)
        nuevos = medir(nL, nc)
        if malo(nuevos) <= malo(trechos) - 0.5 * (t[1] - t[0]):
            L, cortes, trechos = nL, nc, nuevos
            lineas.append(que + "; se lleva a su sitio")
        else:
            lineas.append(que + ", pero moverlo no lo arregla; se deja")


def residuos_por_tramos(vc, L, montado, maximo, fijos=()):
    """Los tramos del castellano que, ya montado, se apartan más de maximo ms según verificar_contraste (vc): [(desde, hasta
    en s del resultado, ms, ventanas, seguro)]; positivo: en el original suena más tarde, el castellano va adelantado. Con
    menos de CONTRASTE_FIRME ventanas solo es seguro si comprobar_montado (montado), con sus tres señales, ve ahí algo hacia
    el mismo lado: en El increíble Hulk 2x12, 36:52-37:53, tres ventanas decían 240 ms tarde y el usuario lo oye perfecto
    (1.4.39). fijos: [(desde, hasta)] en s del doblaje colocados con la imagen porque el sonido medía poco: eso mismo es lo que
    dice aquí, y ya tiene su aviso."""
    out = []
    for i, ((n, med), (a0, a1)) in enumerate(zip(vc["por_seg"], vc["coloc"])):
        centro = (a0 + a1) / 2 - L[i] if i < len(L) else None
        if med is None or n < 3 or abs(med) <= maximo or (centro is not None and any(f0 <= centro <= f1 for f0, f1 in fijos)):
            continue
        seguro = (n >= CONTRASTE_FIRME or montado is None or not montado["n"]
                  or any(a0 < t1 and t0 < a1 and d * med > 0 for t0, t1, d, _ in montado["trechos"]))
        out.append((a0, a1, med, n, seguro))
    return out


# El contraste corta el castellano cada vez que se aparta 15 ms: en los AVI de El increíble Hulk T2 eran 20-30 cortes por
# episodio (a mano, el usuario hace unos 4) y casi la mitad corregían menos de 100 ms. Él nota 100 ms, y 50 no («una tolerancia
# de 100 ms yo sí la noto, al menos en 50 ms»): los trozos seguidos a los que les vale un mismo desfase sin que ninguno quede
# a más de eso van juntos, con ese, sin cortar entre ellos (1.4.39). Los largos, menos: con 45 ms para todos, un tercio de
# cada episodio iba a más de 30 ms por quitar uno o dos cortes más; así, un 5 %
TOLERANCIA_TROZOS = 0.045        # s (y unos 5 ms que puede fallar la medida)
TOLERANCIA_LARGOS = (90.0, 0.030)    # s: desde esto, el trozo es largo, y lo que se puede apartar
TROZO_MINIMO = 0.5               # s


def juntar_trozos_cerca(L, cortes, dur, aparte=()):
    """Los tramos seguidos que caben en un mismo desfase (ninguno a más de TOLERANCIA_TROZOS de él, o de TOLERANCIA_LARGOS si
    es largo), juntos y con los menos cortes que se puede; el desfase, el que menos aparta al conjunto (la mediana, con lo que dura cada uno). Uno de menos de TROZO_MINIMO
    entre dos que van igual sobra: son dos cortes para nada. aparte: [(desde, hasta)] en s del doblaje; los tramos que los
    tocan se quedan como están. Devuelve (L, cortes, cuántos se han quitado)."""
    L, cortes, de = list(L), list(cortes), len(cortes)
    i = 1
    while i < len(L) - 1:
        ini, fin = limites(cortes, L, dur)
        if fin[i] - ini[i] < TROZO_MINIMO and abs(L[i + 1] - L[i - 1]) <= 2 * TOLERANCIA_LARGOS[1]:
            # (queda el corte de un lado, por si los dos no van exactamente igual; si van igual, se junta abajo)
            del L[i], cortes[i]
        else:
            i += 1
    ini, fin = limites(cortes, L, dur)
    tol = [TOLERANCIA_LARGOS[1] if b - a >= TOLERANCIA_LARGOS[0] else TOLERANCIA_TROZOS for a, b in zip(ini, fin)]
    solo = [any(ini[k] < q1 and q0 < fin[k] for q0, q1 in aparte) for k in range(len(L))]
    # (los desfases que les valen a todos los del grupo: de «desde» a «hasta»)
    grupos = [[[0], L[0] - tol[0], L[0] + tol[0]]]
    for i in range(1, len(L)):
        desde, hasta = max(grupos[-1][1], L[i] - tol[i]), min(grupos[-1][2], L[i] + tol[i])
        if desde <= hasta and not solo[i] and not solo[i - 1]:
            grupos[-1] = [grupos[-1][0] + [i], desde, hasta]
        else:
            grupos.append([[i], L[i] - tol[i], L[i] + tol[i]])
    nL = []
    for g, desde, hasta in grupos:
        orden = sorted(g, key=lambda k: L[k])
        peso = np.cumsum([fin[k] - ini[k] for k in orden])
        centro = L[orden[min(len(g) - 1, int(np.searchsorted(peso, peso[-1] / 2)))]]
        nL.append(float(np.clip(centro, desde, hasta)))
    nc = [cortes[g[0] - 1] for g, _, _ in grupos[1:]]
    return nL, nc, de - len(nc)


def quitar_cortes_de_mas(x, sy, L, cortes, dur, en_len):
    """juntar_trozos_cerca, comprobado: montado con los trozos juntos, lo que salga fuera de su sitio y antes no salía (un
    trozo que ya llevaba algo de error dentro) se queda como estaba. sy: senales_montado del original. Devuelve (L, cortes,
    cuántos cortes menos)."""
    if juntar_trozos_cerca(L, cortes, dur)[2] == 0:
        return L, cortes, 0

    def medir(L_, c_):
        return comprobar_montado(montar(x.reshape(-1, 1), AR, 0.0, L_, c_, en_len, 0)[0][:, 0], sy)["trechos"]
    antes, aparte = medir(L, cortes), []
    for _ in range(3):
        nL, nc, quitados = juntar_trozos_cerca(L, cortes, dur, aparte=aparte)
        if not quitados:
            break
        ini, fin = limites(nc, nL, dur)
        nuevos = []
        for a, b, d, _n in medir(nL, nc):
            if any(a < b1 and a1 < b and abs(d - d1) <= 10 for a1, b1, d1, _ in antes):
                continue
            m = (a + b) / 2
            i = min(range(len(nL)), key=lambda k: max(ini[k] + nL[k] - m, m - fin[k] - nL[k], 0.0))
            nuevos.append((a - nL[i], b - nL[i]))
        if not nuevos:
            return nL, nc, quitados
        aparte += nuevos
    return L, cortes, 0


# ventanas buenas de un tramo que, ya contrastado, siguen diciendo que va desplazado... (1.4.31: como lo firme del
# contraste, CONTRASTE_FIRME; con 3, en el Hulk 3x11 un tramo se movía 47 ms con solo 3 ventanas)
REPASO_VENTANAS = 8
REPASO_RESIDUO = 25.0        # ms ...más que esto (lo mismo que se avisa al final como «desfase residual»)


def repasar_contraste(x, y, L, cortes, en_len, envolvente=False, fijos=(), y_golpes=None):
    """Repaso del contraste antes de montar: la pista doblada x, montada (a AR) como va a quedar, otra vez frente al
    original y (verificar_contraste). Un tramo que con REPASO_VENTANAS o más ventanas buenas sigue desplazado más de
    REPASO_RESIDUO se lleva a donde dicen, y se queda así solo si al volver a comprobarlo queda al menos a la mitad de lo
    que se apartaba y ningún otro tramo empeora. El increíble Hulk 3x06 (AVI con el castellano desajustado de su inglés):
    tres trozos corregidos con 1-4 ventanas se movieron al revés (quedaban 127-158 ms desplazados); la comprobación final
    lo veía, pero solo avisaba, y el usuario lo oyó. fijos: [(desde, hasta)] en s del doblaje que ha colocado la imagen
    (arbitrar_con_imagen): no se mueven. Devuelve (L, líneas del informe)."""
    v0 = verificar_contraste(x, y, L, cortes, en_len, (), envolvente, y_golpes)
    fijo = lambda i: any(a_ - 1e-6 <= (v0["coloc"][i][0] + v0["coloc"][i][1]) / 2 - L[i] <= b_ + 1e-6
                         for a_, b_ in fijos)
    malos = {i: med for i, (n, med) in enumerate(v0["por_seg"])
             if med is not None and n >= REPASO_VENTANAS and abs(med) > REPASO_RESIDUO and not fijo(i)}
    if not malos:
        return L, []
    nL = [l_ + malos.get(i, 0.0) / 1000 for i, l_ in enumerate(L)]
    v1 = verificar_contraste(x, y, nL, cortes, en_len, (), envolvente, y_golpes)
    for i, (n0, m0) in enumerate(v0["por_seg"]):
        n1, m1 = v1["por_seg"][i]
        if i not in malos and m1 is not None and n1 >= REPASO_VENTANAS and \
                abs(m1) > max(abs(m0) if m0 is not None else 0.0, REPASO_RESIDUO) + 10:
            return L, [f"Repaso del contraste: moverlo empeoraría el tramo {mmss(v0['coloc'][i][0])}-"
                       f"{mmss(v0['coloc'][i][1])} del resultado; se deja como estaba"]
    pct = lambda m: f"{abs(m):.0f} ms {'adelantado' if m > 0 else 'tarde'}"
    lineas, bien = [], {}
    for i, med in malos.items():
        a0, a1 = v0["coloc"][i]
        n1, m1 = v1["por_seg"][i]
        if m1 is not None and n1 >= REPASO_VENTANAS and abs(m1) <= abs(med) / 2:
            bien[i] = med
            lineas.append(f"Repaso del contraste: {mmss(a0)}-{mmss(a1)} del resultado, el castellano seguía {pct(med)} "
                          f"({v0['por_seg'][i][0]} ventanas); se lleva donde dicen y queda a {m1:+.0f} ms")
        else:
            lineas.append(f"Repaso del contraste: {mmss(a0)}-{mmss(a1)} del resultado, el castellano sigue {pct(med)}, "
                          "pero moverlo no lo arregla; se deja")
    return [l_ + bien.get(i, 0.0) / 1000 for i, l_ in enumerate(L)], lineas


# Con guía, el contraste mueve el castellano adonde lo pone su sonido frente al del original. Con muchas ventanas es una
# medida de verdad (los AVI «DVD+DVB» traen el castellano de la tele puesto a mano sobre el vídeo del DVD, y su inglés,
# de otro máster, tampoco va siempre a la par), pero con pocas salía por picos falsos de la música y nadie lo
# comprobaba: con la guía que encaja en todo el episodio, la imagen no se lee (GUIA_SIN_IMAGEN). El increíble Hulk 3x11
# (15-12-2026): los primeros 5 minutos, corregidos con 3-5 ventanas, quedaban 140-280 ms tarde de la imagen, y 45:28-46:08
# (4 ventanas) 185 ms adelantado, y el usuario lo oyó; en el 3x13, seis trozos de 1-7 ventanas se iban 100-440 ms, cuando
# la imagen del doblaje iba seguida. Ahora lo corregido con pocas ventanas se confirma con la imagen del doblaje
# (descontado lo que su imagen se aparta de su sonido donde el contraste mide firme; sin trozos firmes, según todas sus
# ventanas buenas juntas, 1.4.32): si la imagen lo contradice, va donde ella; sin imagen, un trozo suelto entre dos que
# van igual va como ellos; lo que nada puede comprobar, se avisa.
CONTRASTE_FIRME = 8          # ventanas buenas desde las que lo que mide el contraste no lo discute la imagen
IMAGEN_CORTES_TROZO = 4      # cambios de plano que tienen que encajar en un trozo para que su imagen decida
IMAGEN_BUSCA = 0.7           # s alrededor de donde lo pone el contraste en que se busca el cambio de plano del original
IMAGEN_TOLERANCIA = 0.06     # s: lo que diga la imagen a menos de esto de lo corregido lo confirma (fotograma y medio)
CORTES_CALIBRAR = 10         # cambios de plano en trozos firmes para saber cuánto se aparta la imagen de su sonido
ISLA_MIN = 0.10              # s: un trozo sin imagen que se aparta esto de sus dos vecinos...
ISLA_VECINOS = 0.04          # s: ...que no se apartan entre sí más que esto, va como ellos
# Un trozo con pocas ventanas que se aparta de la guía lo mismo que un trozo firme de al lado (a menos de
# CONTRASTE_VECINO) lo confirma ese vecino: la imagen no lo mueve. Donde la imagen del doblaje va con su castellano, los
# confirmaría a los dos; si los separa, es que no va con él. El increíble Hulk 2x03 (1.4.37): en esos AVI la imagen va con
# la guía inglesa, no con el castellano (de -209 a +175 ms según el trozo firme), y movía 215 ms un trozo de 6 ventanas
# que decía +199, como el firme de al lado (+221); el castellano salía adelantado y el usuario lo oyó
CONTRASTE_VECINO = 0.04      # s
# ¿La imagen del doblaje va con su castellano o con la guía? Se ve en los trozos firmes: si va con el castellano, se
# aparta de él siempre lo mismo (el redondeo a fotogramas) y de la guía, lo que el contraste ha movido cada trozo; si va
# con la guía, al revés. En los AVI de El increíble Hulk T2 (1.4.38) iba con la guía (de -24 a -44 ms en todos los trozos
# del 2x13, y de -181 a +367 respecto al castellano): donde el contraste medía poco la imagen lo devolvía a la guía y el
# castellano quedaba 0,15-0,4 s descolocado (justo lo que lo movía). Entonces la imagen no dice nada del castellano: no
# mueve nada, ni se aplica la isla (en esos AVI cada escena del castellano va puesta a mano, y la isla también fallaba)
IMAGEN_GUIA_MOVIDO = 0.12    # s: lo que tiene que haber movido el contraste un trozo firme respecto a los demás para
IMAGEN_GUIA_TROZOS = 2       # que distinga los dos casos; hacen falta al menos tantos trozos así (uno solo puede
                             # tener su propio desfase entre imagen y sonido)...
IMAGEN_GUIA_VECES = 2.0      # ...y la imagen, tantas veces más dispersa respecto a uno que respecto al otro
# Y aunque no vaya claramente con la guía: si en más de un tercio de los trozos firmes (al menos 3) la imagen, calibrada,
# no acierta donde está el castellano (a menos de IMAGEN_TOLERANCIA), tampoco se le puede creer en los dudosos. En el Hulk
# 2x11 fallaba en unos 100 ms arriba o abajo y movió de 133 a 332 ms siete trozos que el contraste tenía bien
IMAGEN_FALLOS = 1 / 3


def imagen_no_sirve(por_seg, L, info, firme):
    """(1.4.38) Por qué la imagen del doblaje no sirve para colocar su castellano (texto para el informe), o None si
    sirve o no se puede saber. Se ve en los trozos firmes con al menos IMAGEN_CORTES_TROZO cambios de plano (de cada uno,
    la mediana de los suyos): va con la guía, o falla en más de IMAGEN_FALLOS de ellos. L: ya corregido por el contraste
    (el castellano); la guía estaba en L - d (d = info[i][2])."""
    con = [i for i in range(len(L)) if firme[i] and len(por_seg[i]) >= IMAGEN_CORTES_TROZO]
    a = np.array([float(np.median(por_seg[i])) - L[i] for i in con])
    d = np.array([info[i][2] for i in con])
    if len(a) < 3:
        return None
    disp = lambda v: float(np.mean(np.abs(v - np.median(v))))
    if (np.abs(d - np.median(d)) >= IMAGEN_GUIA_MOVIDO).sum() >= IMAGEN_GUIA_TROZOS:
        da, dg = disp(a), disp(a + d)
        if dg * IMAGEN_GUIA_VECES < da and da - dg >= IMAGEN_TOLERANCIA / 2:
            return (f"la imagen del doblaje va con la guía, no con el castellano (en los trozos firmes se aparta de la "
                    f"guía {float(np.median(a + d)) * 1000:+.0f} ms ±{dg * 1000:.0f} y del castellano ±{da * 1000:.0f})")
    fallan = int((np.abs(a - np.median(a)) > IMAGEN_TOLERANCIA).sum())
    if fallan > IMAGEN_FALLOS * len(a):
        return (f"la imagen del doblaje no va a la par de su castellano (falla en {fallan} de los {len(a)} trozos firmes, "
                f"de {float((a - np.median(a)).min()) * 1000:+.0f} a {float((a - np.median(a)).max()) * 1000:+.0f} ms)")
    return None


def avisos_poca_medida(partes, de="el castellano"):
    """Avisos de lo que el contraste ha movido con menos de CONTRASTE_FIRME ventanas sin que nada lo haya podido
    comprobar (sin imagen, o sin con qué calibrarla): partes de contrastar_doblada; las seguidas, en un solo aviso. Sin
    ellos, en Avisos solo salía que el castellano se había colocado con su propio sonido (1.4.32). de: «la pista 3...»."""
    grupos = []
    for a, b, d, nv, *_ in partes:
        if nv >= CONTRASTE_FIRME or abs(d) < CONTRASTE_MIN:
            continue
        if grupos and abs(grupos[-1][1] - a) < 1e-6:
            grupos[-1][1:] = [b, grupos[-1][2] + nv]
        else:
            grupos.append([a, b, nv])
    return [f"{mmss(a)}-{mmss(b)} del doblaje: {de} se ha movido con poca medida ("
            + (f"{v} ventana{'s' if v != 1 else ''}" if v else "sin ventanas propias")
            + ") y sin imagen que lo confirme; conviene escucharlo" for a, b, v in grupos]


def arbitrar_con_imagen(L, cortes, contraste, dur, cambios, p, sonido=None):
    """Lo que el contraste (contrastar_doblada, con guía) ha corregido con menos de CONTRASTE_FIRME ventanas, frente a
    la imagen: cambios = (tm, sm, te, se) de cortes_de_los_dos (los del original a la velocidad del doblaje). Devuelve
    (L, cortes, fijos [(desde, hasta)] en s del doblaje de lo que ha colocado la imagen, avisos). sonido: (x, y), la
    pista doblada y el original remuestreado, en mono a AR: antes de mover un trozo se mira con los golpes cuál de los dos
    sitios encaja, el del contraste o el nuevo, y si es el del contraste no se mueve (1.4.38; en El increíble Hulk 2x02 la
    imagen acertaba en los trozos firmes y aun así movió cuatro mal, de 90 a 470 ms)."""
    tm, sm, te, se = cambios

    def gana_el_sonido(i, nuevo):
        """Lo que ganan los golpes donde lo tiene el contraste frente a `nuevo` (negativo: encajan en el nuevo)."""
        if sonido is None or abs(nuevo - L[i]) < CONTRASTE_DUDA_SALTO:
            return 0.0
        margen = min(ACOTAR_VENTANA[0] / 2, (fin[i] - ini[i]) / 4)
        return float(golpes_entre_dos(*sonido, ini[i] + margen, fin[i] - margen, L[i], nuevo).sum())
    ref = np.sort(np.asarray(te)[np.asarray(se) > 0.3])
    # (sin los destellos, donde cualquier desfase encuentra un cambio de plano cerca: en la cabecera del Hulk 3x11 la
    # imagen «confirmaba» un trozo corregido 150 ms de más)
    dob, _ = sin_destellos(np.sort(np.asarray(tm)[np.asarray(sm) > 0.5]))
    ref, _ = sin_destellos(ref)
    L, cortes = list(L), list(cortes)
    ini, fin = limites(cortes, L, dur)
    partes = contraste.get("partes", [])
    avisos, fijos = [], []
    if len(ref) < 5 or len(dob) < 5 or not partes:
        p("Contraste con la imagen: no hay bastantes cambios de plano para comprobarlo")
        return L, cortes, fijos, avisos_poca_medida(partes)

    def parte(i):
        t = (ini[i] + fin[i]) / 2
        return next((pt for pt in partes if pt[0] - 1e-6 <= t <= pt[1] + 1e-6), None)

    # dónde pone la imagen cada tramo: el desfase de cada cambio de plano del doblaje con el del original más cercano
    por_seg = [[] for _ in L]
    for t in dob:
        i = next((j for j in range(len(L)) if ini[j] + 0.5 < t < fin[j] - 0.5), None)
        if i is None:
            continue
        x = t + L[i]
        j = int(np.searchsorted(ref, x))
        cerca = sorted((ref[q] - x for q in (j - 2, j - 1, j, j + 1) if 0 <= q < len(ref)), key=abs)
        # (sin dudas: el siguiente cambio de plano del original, al menos al doble de lejos y a más de 0,3 s; con
        # cortes muy seguidos, el más cercano puede serlo por casualidad)
        if cerca and abs(cerca[0]) < IMAGEN_BUSCA and \
                (len(cerca) < 2 or abs(cerca[1]) >= max(2 * abs(cerca[0]), abs(cerca[0]) + 0.3)):
            por_seg[i].append(L[i] + cerca[0])
    info = [parte(i) for i in range(len(L))]
    firme = [pt is not None and pt[3] >= CONTRASTE_FIRME for pt in info]
    debil = [pt is not None and pt[3] < CONTRASTE_FIRME and abs(pt[2]) >= CONTRASTE_MIN for pt in info]
    if not any(debil):
        return L, cortes, fijos, avisos
    motivo = imagen_no_sirve(por_seg, L, info, firme)
    if motivo:
        p(f"Contraste con la imagen: {motivo}; no sirve para comprobar los {sum(debil)} trozo(s) corregidos con menos de "
          f"{CONTRASTE_FIRME} ventanas: se quedan como los mide el sonido")
        return L, cortes, fijos, avisos_poca_medida(partes)
    offs = [o - L[i] for i in range(len(L)) if firme[i] for o in por_seg[i]]
    if len(offs) >= CORTES_CALIBRAR:
        c = float(np.median(offs))
        como = f"donde el contraste mide firme; {len(offs)} cambios de plano"
    else:
        # sin trozos firmes (o sin cambios de plano en ellos), con todas las ventanas buenas del contraste juntas, cada
        # una frente a la imagen de su tramo: lo que no dice ningún trozo por sí solo, lo dicen entre todas (El increíble
        # Hulk 3x09: 10 ventanas buenas, de -32 a -107 ms, partían el episodio en -69 y -38 ms con un corte en el 37:43
        # donde la imagen no salta, y nada lo comprobaba ni avisaba)
        cs = []
        for t, donde in contraste.get("ventanas", []):
            i = next((j for j in range(len(L)) if ini[j] <= t < fin[j]), None)
            if i is not None and len(por_seg[i]) >= IMAGEN_CORTES_TROZO:
                cs.append(float(np.median(por_seg[i])) - donde)
        if len(cs) < CONTRASTE_FIRME:
            p(f"Contraste con la imagen: ningún trozo mide firme y solo {len(cs)} ventanas buenas tienen cambios de plano "
              "en su tramo; no se puede saber cuánto se aparta la imagen de su sonido y no se comprueba")
            return L, cortes, fijos, avisos_poca_medida(partes)
        c = float(np.median(cs))
        como = f"con las {len(cs)} ventanas buenas del contraste juntas, que ningún trozo mide firme"
    p(f"Contraste con la imagen: {sum(debil)} trozo(s) corregidos con menos de {CONTRASTE_FIRME} ventanas, frente a la "
      f"imagen del doblaje (que va {c * 1000:+.0f} ms respecto a su sonido {como}; se descuenta):")
    nL = list(L)
    fiable = list(firme)            # (lo que vale de vecino para un trozo sin imagen)
    sin_imagen = []
    # lo que dicen los golpes de cada trozo que la imagen movería; si la desmienten en la mayoría (y al menos en dos),
    # tampoco se la cree donde no hay golpes que lo digan
    golpes = {i: gana_el_sonido(i, float(np.median(por_seg[i])) - c) for i in range(len(L))
              if debil[i] and len(por_seg[i]) >= IMAGEN_CORTES_TROZO
              and abs(float(np.median(por_seg[i])) - c - L[i]) > IMAGEN_TOLERANCIA}
    contra = sum(g > ACOTAR_DUDA for g in golpes.values())
    desmentida = contra >= 2 and contra > sum(g < -ACOTAR_DUDA for g in golpes.values())
    for i in range(len(L)):
        if not debil[i]:
            continue
        v = info[i][3]
        vecino = next((info[j] for j in (i - 1, i + 1) if 0 <= j < len(L) and firme[j]
                       and abs(info[j][2] - info[i][2]) <= CONTRASTE_VECINO), None)
        if vecino is not None:
            fiable[i] = True
            p(f"  {mmss(ini[i])}-{mmss(fin[i])} del doblaje ({v} ventanas): lo confirma el trozo firme de al lado "
              f"({vecino[2] * 1000:+.0f} ms, {vecino[3]} ventanas); la imagen no lo mueve")
            continue
        if len(por_seg[i]) >= IMAGEN_CORTES_TROZO:
            objetivo = float(np.median(por_seg[i])) - c
            fiable[i] = True
            if golpes.get(i, 0.0) > ACOTAR_DUDA or (i in golpes and desmentida and golpes[i] >= -ACOTAR_DUDA):
                p(f"  {mmss(ini[i])}-{mmss(fin[i])} del doblaje ({v} ventanas): la imagen lo pone "
                  f"{(objetivo - L[i]) * 1000:+.0f} ms más allá, pero "
                  + ("los golpes encajan donde está" if golpes[i] > ACOTAR_DUDA else
                     "los golpes la desmienten en los demás trozos y aquí no dicen nada") + "; se queda")
                if golpes[i] <= ACOTAR_DUDA:
                    avisos.append(f"{mmss(ini[i])}-{mmss(fin[i])} del doblaje: el castellano se ha movido con poca medida "
                                  f"({v} ventanas) y sin imagen que lo confirme; conviene escucharlo")
            elif abs(objetivo - L[i]) > IMAGEN_TOLERANCIA:
                nL[i] = objetivo
                fijos.append((ini[i], fin[i]))
                p(f"  {mmss(ini[i])}-{mmss(fin[i])} del doblaje ({v} ventanas): la imagen lo pone "
                  f"{(objetivo - L[i]) * 1000:+.0f} ms más allá ({len(por_seg[i])} cambios de plano); va donde ella")
                avisos.append(f"{mmss(ini[i])}-{mmss(fin[i])} del doblaje: corregido con la imagen (el contraste, con "
                              f"{v} ventanas, lo ponía {abs(objetivo - L[i]) * 1000:.0f} ms "
                              f"{'antes' if objetivo > L[i] else 'después'}); conviene escucharlo")
            else:
                p(f"  {mmss(ini[i])}-{mmss(fin[i])} del doblaje ({v} ventanas): la imagen lo confirma "
                  f"({len(por_seg[i])} cambios de plano)")
        else:
            sin_imagen.append(i)
    for i in sin_imagen:
        v = info[i][3]
        if 0 < i < len(L) - 1 and fiable[i - 1] and fiable[i + 1]:
            izq, der = nL[i - 1], nL[i + 1]
            if abs(izq - der) <= ISLA_VECINOS and min(abs(L[i] - izq), abs(L[i] - der)) >= ISLA_MIN and \
                    not desmentida and gana_el_sonido(i, (izq + der) / 2) <= ACOTAR_DUDA:
                nL[i] = (izq + der) / 2
                fijos.append((ini[i], fin[i]))
                p(f"  {mmss(ini[i])}-{mmss(fin[i])} del doblaje ({v} ventanas): sin imagen que lo confirme, entre dos "
                  f"trozos que van igual; va como ellos ({(nL[i] - L[i]) * 1000:+.0f} ms)")
                avisos.append(f"{mmss(ini[i])}-{mmss(fin[i])} del doblaje: corregido con la imagen (el contraste, con "
                              f"{v} ventanas, lo apartaba {abs(nL[i] - L[i]) * 1000:.0f} ms de los trozos de al lado); "
                              "conviene escucharlo")
                continue
        p(f"  {mmss(ini[i])}-{mmss(fin[i])} del doblaje ({v} ventanas): sin imagen que lo confirme; se queda así")
        avisos.append(f"{mmss(ini[i])}-{mmss(fin[i])} del doblaje: el castellano se ha movido con poca medida ({v} "
                      "ventanas) y sin imagen que lo confirme; conviene escucharlo")
    # los cortes junto a lo que ha cambiado que ya no mueven nada (los dos lados, al mismo desfase), fuera
    cambiados = {i for i in range(len(L)) if nL[i] != L[i]}
    for i in range(len(cortes) - 1, -1, -1):
        if (i in cambiados or i + 1 in cambiados) and abs(nL[i + 1] - nL[i]) < 0.002:
            del cortes[i]
            del nL[i + 1]
    vivos = {round(cc["c"], 3) for cc in cortes}
    contraste["dudas"] = [x for x in contraste.get("dudas", []) if round(x[2], 3) in vivos]
    return nL, cortes, fijos, avisos


# Correcciones a mano, para lo que la medida no puede ver: un desfase entre la imagen y el sonido del propio archivo del
# doblaje (Ninja Sasuke 2: el compañero del usuario lo oía 100 ms tarde en todo el episodio) o un trozo que le falta y
# luego le sobra en medio de un destello, donde los cambios de plano encajan con cualquier desfase (los 0,7 s de 15:44)
# (las décimas, con coma o, tras los dos puntos, también con punto: «0:32.3»; «1.42» sigue siendo 1 min 42 s)
RE_CORRECCION = re.compile(r"^\s*(?:(\d+)(?::(\d\d(?:[.,]\d+)?)|\.(\d\d(?:,\d+)?))\s*-\s*"
                           r"(\d+)(?::(\d\d(?:[.,]\d+)?)|\.(\d\d(?:,\d+)?))\s+)?([+-]?\d+)\s*(?:ms)?\s*$")


def leer_correcciones(texto):
    """'-100; 15:44-16:09 +700' -> [(None, None, -0.1), (944.0, 969.0, 0.7)]: ms que se retrasa (+) o se adelanta (-) el
    castellano, en todo el episodio o entre dos tiempos del resultado (mm:ss, el vídeo final). Se separan con ';' o
    líneas. ValueError si algo no se entiende."""
    out = []
    for parte in re.split(r"[;\n]", texto or ""):
        if not parte.strip():
            continue
        m = RE_CORRECCION.match(parte)
        if not m:
            raise ValueError(f"no se entiende «{parte.strip()}» (ejemplos: «-100» o «15:44-16:09 +700»)")
        d = int(m[7]) / 1000
        if m[1] is None:
            out.append((None, None, d))
            continue
        a, b = (int(mm) * 60 + float(ss.replace(",", ".")) for mm, ss in ((m[1], m[2] or m[3]), (m[4], m[5] or m[6])))
        if b <= a:
            raise ValueError(f"en «{parte.strip()}» el final va antes del principio")
        out.append((a, b, d))
    return out


def aplicar_correcciones(correcciones, L, cortes, db, dur, p, curva=None, escala=1.0):
    """Las correcciones de leer_correcciones sobre los tramos ya medidos (L, cortes; los tiempos del resultado sin el
    retraso del original). Lo de todo el episodio se suma a todos los tramos; lo de un trozo pone un corte a cada lado
    (en el silencio más cercano, ±1 s, o en uno que ya haya a menos de 0,3 s) y se suma a los tramos de en medio.
    escala (escala_final): las correcciones vienen con los tiempos y los ms del vídeo final; el montaje va a 1/escala.
    Devuelve (L, cortes)."""
    L, cortes = list(L), list(cortes)
    escala = float(escala or 1.0)
    correcciones = [(None if a is None else a / escala, None if b is None else b / escala, d / escala, a, b, d)
                    for a, b, d in correcciones]
    desf = lambda t, i: L[i] + (float(deriva_en(t, curva)) if curva is not None else 0.0)

    def a_doblaje(T):
        """Instante del doblaje que cae en T del resultado (en un hueco, el principio del tramo siguiente)."""
        starts, ends = limites(cortes, L, dur)
        for i, (s0, s1) in enumerate(zip(starts, ends)):
            if T < s0 + desf(s0, i):
                return s0
            if T <= s1 + desf(s1, i):
                t = T - desf(T - L[i], i)
                return min(max(t, s0), s1)
        return dur

    def partir(t):
        """Un corte en t (o el que ya haya cerca); devuelve su instante."""
        bordes = [c["c"] for c in cortes]
        cerca = [b for b in bordes if abs(b - t) < 0.3]
        if cerca:
            return min(cerca, key=lambda b: abs(b - t))
        c = punto_silencio(db, t, 1.0)
        j = int(np.searchsorted(bordes, t))
        izq, der = (bordes[j - 1] if j else 0.0), (bordes[j] if j < len(bordes) else dur)
        if not izq < c["c"] < der:
            c = corte_exacto(db, t)
        c["manual"] = True
        j = int(np.searchsorted(bordes, c["c"]))
        cortes.insert(j, c)
        L.insert(j + 1, L[j])
        return c["c"]

    for T0, T1, d, V0, V1, dv in correcciones:
        if T0 is None:
            L = [x + d for x in L]
            p(f"Corrección a mano: {dv * 1000:+.0f} ms en todo el doblaje")
            continue
        c0 = partir(a_doblaje(T0))
        c1 = partir(a_doblaje(T1))
        bordes = [0.0] + [c["c"] for c in cortes] + [dur]
        for i in range(len(L)):
            if bordes[i] >= c0 - 1e-6 and bordes[i + 1] <= c1 + 1e-6:
                L[i] += d
        p(f"Corrección a mano: {dv * 1000:+.0f} ms de {mmss(V0)} a {mmss(V1)} del "
          + ("vídeo final" if escala != 1 else "resultado") + f" (doblaje {mmss(c0)}-{mmss(c1)})")
    return L, cortes


# Medida con audio: un trozo largo sin coincidencias (una cabecera con la canción doblada, unos créditos distintos) se
# queda con el desfase del tramo de al lado aunque al doblaje le falte o le sobre algo ahí. Si los dos archivos son
# vídeos, ese trozo se mide con los cambios de plano (Buzz Lightyear 1x09: la cabecera del doblaje era 0,48 s más corta
# y el castellano iba medio segundo tarde en ella; el resto, al milisegundo con el audio).
MIN_HUECO_AUDIO = 12.0       # s seguidos sin coincidencias del audio que se miden con la imagen
GUIA_SIN_IMAGEN = 0.95       # con guía, si encaja en esta parte de las ventanas (y sin huecos) no se mide con la imagen
MIN_SALTO_VIDEO = 0.10       # s: una diferencia menor (2-3 fotogramas) no se toca
MIN_CORTES_TRAMO_VIDEO = 10  # cambios de plano que tienen que encajar para cambiar el desfase de un trozo


# (1.4.36, --imagen-parcial; El increíble Hulk 2x01: la RAW en HEVC de 10 bits, que muchas gráficas no descodifican,
# tardó 24 de los 40 min en leerse entera por un solo hueco del audio, con la guía encajando en el 96 %; el 2x02, 11 de
# 17 min para confirmar 16 trozos del contraste) con guía, la imagen solo se lee donde hace falta: los huecos del audio
# con un margen a cada lado (completar_con_video calibra el salto con los tramos de al lado) y lo que el contraste mide
# con pocas ventanas, con un poco de los trozos firmes vecinos para calibrar la imagen frente a su sonido
# (arbitrar_con_imagen). El resto del episodio no se repasa con la imagen (escenas en otro orden, repeticiones...):
# como cuando la guía encaja en todo. Por eso es una opción, sin marcar de serie. Medido con ella: el 2x01, 19 min en
# vez de 39 con el montaje idéntico; el 2x02, 12,5 en vez de 17, con las mismas decisiones y la calibración de la
# imagen 4 ms distinta (una muestra de los trozos firmes en vez de todos)
IMAGEN_PARCIAL_MARGEN = 60.0     # s de imagen a cada lado de un hueco del audio
IMAGEN_PARCIAL_CALIBRAR = 90.0   # s de cada trozo firme junto a uno débil que se leen para calibrar la imagen
IMAGEN_PARCIAL_HOLGURA = 5.0     # s de más en el original, por lo que aún pueda moverse lo medido


def juntar_trozos(trozos, dur):
    """[(desde, hasta)] recortados a [0, dur], en orden y con los que se solapan o están a menos de 1 s, unidos."""
    out = []
    for a, b in sorted((max(0.0, float(a)), min(float(dur), float(b))) for a, b in trozos):
        if b - a <= 0:
            continue
        if out and a <= out[-1][1] + 1.0:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def trozos_del_original(trozos, desfases, vel, dur_en, extra=0.0):
    """Lo que corresponde en el original (s de su pista) a los trozos del doblaje: desfases(a, b) = (el menor y el
    mayor) de lo que va el original respecto al doblaje en ese trozo (sus tramos); los cambios de plano del original se
    usan a la velocidad del doblaje (cortes_de_los_dos los divide por vel). Con IMAGEN_PARCIAL_HOLGURA (+ extra) s de
    más a cada lado."""
    out = []
    for a, b in trozos:
        lo, hi = desfases(a, b)
        h = IMAGEN_PARCIAL_HOLGURA + extra
        out.append(((a + lo) * float(vel) - h, (b + hi) * float(vel) + h))
    return juntar_trozos(out, dur_en)


def desfases_en(ini, fin, L):
    """desfases(a, b) para trozos_del_original con los tramos [ini, fin] -> L (el menor y el mayor de los que tocan)."""
    def desfases(a, b):
        ls = [L[i] for i in range(len(L)) if ini[i] < b and fin[i] > a] or [L[0]]
        return min(ls), max(ls)
    return desfases


def trozos_para_arbitrar(L, cortes, contraste, dur, vel, dur_en):
    """(--imagen-parcial) Lo que arbitrar_con_imagen necesita leer: los trozos que el contraste ha movido con menos de
    CONTRASTE_FIRME ventanas, enteros, y de cada trozo firme junto a uno de ellos, hasta IMAGEN_PARCIAL_CALIBRAR s (con
    sus cambios de plano se sabe cuánto se aparta la imagen de su sonido). (doblaje, original), o None si no hay nada."""
    partes = contraste.get("partes", [])
    debiles = [(a, b) for a, b, d, nv, *_ in partes if nv < CONTRASTE_FIRME and abs(d) >= CONTRASTE_MIN]
    if not debiles:
        return None
    firmes = [(a, b) for a, b, d, nv, *_ in partes if nv >= CONTRASTE_FIRME]
    trozos = [(a - 2.0, b + 2.0) for a, b in debiles]
    for a, b in debiles:
        for fa, fb in firmes:
            if abs(fb - a) < 1.0:
                trozos.append((max(fa, fb - IMAGEN_PARCIAL_CALIBRAR), fb))
            if abs(fa - b) < 1.0:
                trozos.append((fa, min(fb, fa + IMAGEN_PARCIAL_CALIBRAR)))
    dob = juntar_trozos(trozos, dur)
    ini, fin = limites(cortes, L, dur)
    return dob, trozos_del_original(dob, desfases_en(ini, fin, L), vel, dur_en, IMAGEN_BUSCA)


def pintar_tramo(segs, x0, x1, nivel):
    """Los tramos [inicio, fin, desfase] con [x0, x1] puesto a `nivel` (lo que había ahí se recorta)."""
    out = []
    for s0, s1, lv in segs:
        if s1 <= x0 or s0 >= x1:
            out.append([s0, s1, lv])
            continue
        if s0 < x0:
            out.append([s0, x0, lv])
        if s1 > x1:
            out.append([x1, s1, lv])
    out.append([x0, x1, nivel])
    return sorted(out, key=lambda s: s[0])


def cortes_de_los_dos(es_path, en_path, st_es, st_en, vel, p, deco="cpu", miniaturas=(None, None), trozos=None):
    """Cambios de plano de los dos vídeos enteros, (tm, sm, te, se), los del original ya a la velocidad del doblaje;
    o None si no se pueden leer. Se leen una vez y sirven para los huecos del audio y para la comprobación.
    miniaturas: dónde guardar de paso las de cada vídeo (cortes_video), para comparar su contenido.
    trozos: (los del doblaje, los del original) en s de su pista de audio: solo esos (--imagen-parcial)."""
    if trozos is None:
        p("Leyendo los cambios de plano de los dos vídeos para medir también con la imagen...")
    else:
        p(f"Leyendo los cambios de plano solo donde hace falta: {len(trozos[0])} trozo(s) del doblaje "
          f"({duracion(sum(b - a for a, b in trozos[0]))}) y lo que les corresponde del original...")
    try:
        (_, tm, sm), (_, te, se) = cortes_de_ambos(es_path, en_path, st_es, st_en, deco, p, miniaturas, trozos=trozos)
    except Exception as e:
        p(f"Medida con la imagen: no se han podido leer los vídeos ({e}); se mide solo con el audio")
        return None
    return tm, sm, te / float(vel), se


def tramos_imagen(tm, sm, te, se, k, lag0, extra=()):
    """Tramos según la imagen: [primer corte, último corte, desfase, cambios de plano que encajan] y los puntos que
    encajan (t, desfase, 1). Los desfases candidatos, como en medir_video: los que aparecen de forma coherente
    siguiendo ventanas de 20 s (con cortes sueltos, una cabecera llena de cortes seguidos daba desfases casuales),
    más los de `extra` (los del audio). El desfase de cada tramo es la mediana de sus cambios de plano."""
    ev, ref = tm[sm > 0.3], te[se > 0.15]
    ev, _ = sin_destellos(ev)
    if len(ev) < 5 or len(ref) < 5:
        return [], np.zeros((0, 3))
    pv0 = seguir_video(senal_cortes(tm, sm), senal_cortes(te, se), lag0)
    niveles = niveles_video(pv0, ev, ref, k) if len(pv0) else []
    for x in extra:
        if all(abs(x - n) >= MIN_JUMP for n in niveles):
            niveles.append(x)
    if not niveles:
        return [], np.zeros((0, 3))
    tv = tramos_video(ev, ref, k, sorted(niveles), min_ev=5)
    pv = puntos_video(ev, ref, k, tv)
    for sg in tv:
        m = (pv[:, 0] >= sg[0]) & (pv[:, 0] <= sg[1])
        sg.append(int(m.sum()))
        if m.sum():
            sg[2] = float(np.median(pv[m, 1] - k * pv[m, 0]))
    unidos = [tv[0]]            # seguidos con casi el mismo desfase: uno solo (sumando sus cambios de plano)
    for sg in tv[1:]:
        if abs(sg[2] - unidos[-1][2]) < MIN_JUMP:
            unidos[-1][1], unidos[-1][3] = sg[1], unidos[-1][3] + sg[3]
        else:
            unidos.append(sg)
    return unidos, pv


def nivel_en(segs, t):
    """Desfase de los tramos [inicio, fin, desfase] en t (fuera de ellos, el del extremo)."""
    return next((s[2] for s in segs if s[0] <= t <= s[1]), segs[0][2] if t < segs[0][0] else segs[-1][2])


def cubierto_por_audio(pts, t):
    """¿t está en una ventana de seguir() (6 s) que encajó con claridad?"""
    fi = np.sort(pts[pts[:, 2] > 0.4, 0]) if len(pts) else np.zeros(0)
    i = np.searchsorted(fi, t)
    return np.minimum(np.abs(t - fi[np.clip(i, 0, len(fi) - 1)]),
                      np.abs(t - fi[np.clip(i - 1, 0, len(fi) - 1)])) <= 3.0 if len(fi) else np.zeros_like(t, bool)


def salto_con_imagen(ev, ref, k, a, b, l1, l2, c):
    """Dónde pasa el desfase de l1 a l2 (los midió el audio a cada lado) dentro de un trozo [a, b] sin coincidencias
    del audio. No se buscan desfases nuevos, solo el punto: los cambios de plano de antes encajan con l1 y los de
    después con l2 (c: lo que difieren audio e imagen). Si al doblaje le sobra metraje (l2 < l1), entre el último que
    encaja antes y el primero después tiene que caber lo que sobra: si dos «encajan» más juntos, uno es casual (Iron
    Man 2x01: un corte de censura de 4,24 s en el original; un corte del doblaje caía por casualidad junto a otro del
    original y el salto quedaba 40 s tarde con la búsqueda de desfases libre). Devuelve (último cambio de plano que
    encaja antes, primero después, cuántos encajan, cuántos hay) o None."""
    cand = ev[(ev >= a - 3) & (ev <= b + 3)]
    if len(cand) < 4:
        return None
    encaja = lambda v: np.array([np.min(np.abs(ref - (t * (1 + k) + v))) < 2.5 * SIGMA for t in cand])
    e1, e2 = encaja(l1 - c), encaja(l2 - c)
    t1, t2 = cand[e1], cand[e2]
    quita = max(0.0, l1 - l2)
    mejor = None
    # frontera: último cambio de plano que encaja con l1 (o el principio) y primero que encaja con l2 (o el final)
    for lo in np.concatenate([[a - 3], t1]):
        n1 = int((t1 <= lo).sum())
        for hi in np.concatenate([t2, [b + 3]]):
            if hi - lo < max(quita - 0.1, 0.0):
                continue
            # más cortes que encajan; a igualdad, el hueco justo. (Uno que encaja con los dos, lo = hi, cuenta una vez: contado
            # dos, una casualidad así ganaba a todo; El último superviviente 1x02, 17:44: «6 de 5 cambios de plano»)
            clave = (n1 + int((t2 >= hi).sum()) - int(hi == lo), -(hi - lo))
            if mejor is None or clave > mejor[0]:
                mejor = (clave, float(lo), float(hi))
    if mejor is None:
        return None
    n = mejor[0][0]
    if n < 5 or n < 0.3 * len(cand):
        return None
    return mejor[1], mejor[2], n, len(cand)


# Calibración de un trozo sin coincidencias del audio: lo que difieren audio e imagen en la zona de alrededor, medida con
# los dos. Solo contaban los cambios de plano a menos de 80 ms del desfase del audio, como si la imagen del doblaje fuera
# siempre a la par de su sonido; en El último superviviente 1x02 (Man vs. Wild, 18-11-2026) va 198 ms desplazada en todo
# el episodio y no pasaba casi ninguno (1 de 42 junto a 8:59-9:35; hacían falta 5): los diez trozos sin coincidencias se
# quedaban con el salto donde lo había puesto el audio («la imagen no dice con claridad»), y el de 8:57 iba 5 s antes de
# su sitio, partiendo una frase, aunque 12 de 13 cambios de plano lo ponían entre 8:59 y 9:04. Ahora se busca hasta
# CAL_HUECO_MAX y vale lo que más se repite (±CAL_HUECO_MODA): las casualidades se reparten y lo que difieren de verdad
# se amontona (allí, 67 parejas a +198 ms; el siguiente montón, 9)
CAL_HUECO_MAX = 0.5          # s
CAL_HUECO_MODA = 0.04        # s (un fotograma PAL)
CAL_HUECO_MIN = 5            # cambios de plano del doblaje en ese montón
HUECO_SALTO_AUDIO = 3.0      # s: un salto del audio que sobra así de cerca de donde lo pone la imagen se deja
                             # (completar_con_video; lo que tarda el audio en volver a encajar tras lo que sobra)


def calibrar_hueco(ev, ref, k, nivel):
    """Lo que difieren audio e imagen (el desfase del audio menos el de la imagen) con los cambios de plano ev del doblaje
    (de la zona medida con el audio) frente a los del original (ref), o None si no encajan bastantes. nivel(t): el
    desfase del audio en t."""
    pares = []                  # (cambio de plano del doblaje, audio - imagen) con cada uno del original a ±CAL_HUECO_MAX
    for t in ev:
        x = t * (1 + k) + nivel(t)
        pares += [(t, float(x - r)) for r in ref[(ref >= x - CAL_HUECO_MAX) & (ref <= x + CAL_HUECO_MAX)]]
    if len(pares) < CAL_HUECO_MIN:
        return None
    d = np.sort(np.array([q[1] for q in pares]))
    n = np.searchsorted(d, d + CAL_HUECO_MODA, "right") - np.searchsorted(d, d - CAL_HUECO_MODA, "left")
    centro = float(d[int(np.argmax(n))])
    cerca = [q for q in pares if abs(q[1] - centro) <= 2 * CAL_HUECO_MODA]
    if len({q[0] for q in cerca}) < CAL_HUECO_MIN:
        return None
    return float(np.median([q[1] for q in cerca]))


def huecos_audio(pts, dur_es):
    """Trozos (inicio, fin) de al menos MIN_HUECO_AUDIO s sin ninguna ventana de seguir() que encaje con claridad."""
    fi = np.sort(pts[pts[:, 2] > 0.4, 0]) if len(pts) else np.zeros(0)
    # cada punto de seguir() mide una ventana de 6 s: cubre ±3 s alrededor
    bordes = np.concatenate([[-3.0], fi, [dur_es + 3.0]])
    return [(max(0.0, a + 3), min(dur_es, b - 3)) for a, b in zip(bordes, bordes[1:]) if b - a - 6 >= MIN_HUECO_AUDIO]


def completar_con_video(segs, k, pts, dur_es, p, cambios):
    """Trozos de al menos MIN_HUECO_AUDIO s sin coincidencias del audio, medidos con los cambios de plano (cambios:
    los de los dos vídeos, de cortes_de_los_dos). El salto que ve la imagen respecto al tramo de al lado, que sí se
    midió con audio, se suma a su desfase: así lo que la imagen no ve igual que el audio (unos ms de diferencia entre
    los dos archivos) no cuenta. Devuelve (tramos, {índice del salto: (último cambio de plano antes, primero después,
    cambios de plano, calibración)}) para cortar esos saltos entre cambios de plano: los dos cambios de plano, en el
    tiempo del sonido del doblaje (el de la imagen menos la calibración: lo que va la imagen desplazada de su sonido)."""
    if not len(pts) or (pts[:, 2] > 0.4).sum() < 10:
        return segs, {}
    huecos = huecos_audio(pts, dur_es)
    if not huecos:
        return segs, {}
    nivel = lambda t: nivel_en(segs, t)
    tm_t, sm_t, te_t, se_t = cambios
    saltos = {}             # tiempo del salto -> (lo, hi, cambios)
    for a, b in huecos:
        if a > 0 and b < dur_es and abs(nivel(a - 5) - nivel(b + 5)) < MIN_JUMP:
            # el audio tiene el mismo desfase a los dos lados: dentro no ha cambiado el montaje. Si la imagen dice otra
            # cosa es que la captura se retrasa unos fotogramas y luego los recupera, y el audio no se mueve por eso
            # (Buzz 1x09, 14:52-15:16: +120 ms con 7 cambios de plano)
            continue
        r0, r1 = max(0.0, a - 60), min(dur_es, b + 90)
        ln = nivel(b + 5) if b + 5 < dur_es else nivel(a - 5)
        me, mo = (tm_t >= r0) & (tm_t <= r1), (te_t >= r0 + ln - 25) & (te_t <= r1 + ln + 25)
        tm, sm, te, se = tm_t[me], sm_t[me], te_t[mo], se_t[mo]
        if a > 0 and b < dur_es:
            # el audio sabe el desfase de los dos lados: la imagen solo tiene que decir dónde se pasa de uno a otro
            l1, l2 = nivel(a - 5), nivel(b + 5)
            ev, ref = tm[sm > 0.3], te[se > 0.15]
            ev, _ = sin_destellos(ev)
            # calibración: audio - imagen en las zonas medidas con audio (calibrar_hueco)
            c = calibrar_hueco(ev[(ev < a - 3) | (ev > b + 3)], ref, k, nivel) if len(ref) else None
            res = salto_con_imagen(ev, ref, k, a, b, l1, l2, c) if c is not None else None
            if res is None:
                p(f"Sin coincidencias del audio {mmss(a)}-{mmss(b)}: la imagen no dice con claridad dónde está el salto; "
                  "se deja donde lo puso el audio")
                continue
            lo, hi, n, total = res
            lo, hi = lo - c, hi - c                 # (en el tiempo del sonido)
            x = (lo + hi) / 2
            desplazada = (f"; la imagen del doblaje va ahí {c * 1000:+.0f} ms desplazada de su sonido"
                          if abs(c) >= MIN_SALTO_VIDEO else "")
            sa = next((s for s in segs if s[0] <= max(a - 5, 0.0) <= s[1]), None)
            sb = next((s for s in segs if s[0] <= min(b + 5, dur_es) <= s[1]), None)
            cerca = max(l1 - l2, HUECO_SALTO_AUDIO)
            if (l2 < l1 and sa is not None and sb is not None and abs(sa[1] - sb[0]) < 1e-6
                    and lo - cerca <= sa[1] <= hi + cerca):
                # al doblaje le sobra algo y el audio puso el salto ahí mismo (a menos de lo que sobra, o de
                # HUECO_SALTO_AUDIO, de esos dos cambios de plano: es el mismo recorte). Se deja donde lo puso:
                # pintarlo en medio partía lo que sobra en dos trozos demasiado cortos para buscarlos en otra parte (El
                # último superviviente 1x02, 6:00: el audio en 6:13,2, la imagen entre 5:56,8 y 6:10,4, y en medio la
                # escena de «Me han dejado en medio del desierto de Moab», que va en el 9:11 del original: se perdía; con
                # la imagen a la par de su sonido habría pasado igual). Más lejos, sí se pinta (Iron Man 2x01: 4,24 s
                # de más y el audio 40 s tarde)
                p(f"Sin coincidencias del audio {mmss(a)}-{mmss(b)}: medido con los cambios de plano, el salto de "
                  f"{(l2 - l1) * 1000:+.0f} ms va entre {mmss(lo)} y {mmss(hi)} ({n} de {total} cambios de plano "
                  f"encajan{desplazada}), donde ya lo había puesto el audio ({mmss(sa[1])}); se deja ahí")
                continue
            # desde donde acaba el tramo del audio de antes y hasta donde empieza el de después si el audio puso su salto
            # fuera de [a - 3, b + 3] (puede, sin coincidencias que lo digan): si no, quedaba un trozo suelto con el
            # desfase del otro lado, que salía como dos cortes de más (insertar y recortar lo mismo)
            p0 = min(a - 3, sa[1]) if sa is not None else a - 3
            p1 = max(b + 3, sb[0]) if sb is not None else b + 3
            segs = pintar_tramo(pintar_tramo(segs, p0, x, l1), x, p1, l2)
            saltos[x] = (lo, hi, (tm, sm, te, se), c)
            p(f"Sin coincidencias del audio {mmss(a)}-{mmss(b)}: medido con los cambios de plano, el salto de "
              f"{(l2 - l1) * 1000:+.0f} ms va entre {mmss(lo)} y {mmss(hi)} ({n} de {total} cambios de plano encajan"
              f"{desplazada})")
            continue
        tv, pv = tramos_imagen(tm, sm, te, se, k, ln)
        if not tv:
            p(f"Sin coincidencias del audio {mmss(a)}-{mmss(b)}: la imagen tampoco da una medida clara; se deja así")
            continue
        # calibración: lo que difieren audio e imagen donde se midió con los dos (mediana de todos los cambios de plano
        # de esa zona: el vídeo de una captura de TV va uno o dos fotogramas arriba y abajo)
        fuera = (pv[:, 0] < a - 3) | (pv[:, 0] > b + 3)
        if fuera.sum() < 5:
            p(f"Sin coincidencias del audio {mmss(a)}-{mmss(b)}: la imagen no encaja en la zona medida con el "
              "audio; se deja así")
            continue
        c = float(np.median([nivel(t) - (lag - k * t) for t, lag, _ in pv[fuera]]))
        cambio = False
        for i, sg in enumerate(tv):
            centro = (sg[0] + sg[1]) / 2
            if not (a <= centro <= b) or sg[3] < MIN_CORTES_TRAMO_VIDEO:
                continue
            nuevo, actual = sg[2] + c, nivel(centro)
            if abs(nuevo - actual) < MIN_SALTO_VIDEO:
                continue
            # (los cambios de plano, en el tiempo del sonido: el de la imagen menos c)
            x0 = 0.0 if i == 0 and r0 == 0 else ((tv[i - 1][1] + sg[0]) / 2 if i > 0 else sg[0]) - c
            x1 = dur_es if i == len(tv) - 1 and r1 >= dur_es else ((sg[1] + tv[i + 1][0]) / 2 if i < len(tv) - 1
                                                                    else sg[1]) - c
            lim0, lim1 = (a - 3 if a > 0 else 0.0), (b + 3 if b < dur_es else dur_es)
            x0, x1 = max(x0, lim0), min(x1, lim1)
            cambios = (tm, sm, te, se)
            # el corte se busca entre los cambios de plano de cada lado, pero sin salir del trozo sin coincidencias:
            # más allá manda lo que midió el audio (Buzz 1x01: el siguiente cambio de plano estaba 20 s después)
            if i > 0 and x0 > 0:
                saltos[x0] = (min(max(tv[i - 1][1] - c, lim0), x0), max(sg[0] - c, x0), cambios, c)
            if i < len(tv) - 1 and x1 < dur_es:
                saltos[x1] = (min(sg[1] - c, x1), max(min(tv[i + 1][0] - c, lim1), x1), cambios, c)
            segs = pintar_tramo(segs, x0, x1, nuevo)
            cambio = True
            p(f"Sin coincidencias del audio {mmss(a)}-{mmss(b)}: medido con los cambios de plano, "
              f"{mmss(x0)}-{mmss(x1)} va a {nuevo * 1000:+.0f} ms ({(nuevo - actual) * 1000:+.0f} ms respecto al "
              f"tramo de al lado; {sg[3]} cambios de plano)")
        if not cambio:
            p(f"Sin coincidencias del audio {mmss(a)}-{mmss(b)}: los cambios de plano confirman el desfase del tramo "
              "de al lado")
    # pintar puede dejar tramos seguidos con el mismo desfase: uno solo (si no, saldría un corte de 0 ms, como el de
    # 1:58 del Iron Man 2x01)
    segs = fusionar_iguales([list(s) for s in segs])
    entre = {i: saltos[s[1]] for i, s in enumerate(segs[:-1]) if s[1] in saltos}
    return segs, entre


# Medido con el audio, donde la imagen pone otro desfase y el audio confirma el suyo se dejaba el del audio (la imagen
# del doblaje podía ir desfasada de su sonido). Pero el audio se mide con la lateral, la música y los efectos, y en El
# último superviviente 1x02 (Man vs. Wild, 18-11-2026) los del doblaje iban desplazados de su voz y de su imagen en los
# primeros 2:33 (2,35 s hasta el 0:35, 1,43 s hasta el 2:33): las frases castellanas, con la imagen (a 0-0,6 s de las
# inglesas, como en el resto del episodio), y el castellano salió 2,35 s adelantado, sin «Me llamo Bear Grylls» (antes
# del principio del original). Donde la imagen y el audio se separan VOZ_DESEMPATE_SALTO o más, decide la voz: dónde
# se habla en el doblaje y en el original (voz_sonora) a cada desfase, ±VOZ_DESEMPATE_HOLGURA (el castellano no
# empieza a la vez que el inglés), frente a lo que se parecen a otros desfases (±VOZ_DESEMPATE_FONDO, sin los dos):
# va con la imagen si con ella destaca VOZ_DESEMPATE_Z desviaciones de ese fondo o más, VOZ_DESEMPATE_GANA más que con
# el audio, al menos VOZ_DESEMPATE_VECES lo de con el audio y al menos VOZ_DESEMPATE_MIN. Allí, con la imagen 0,11-0,12
# (2,5-2,8 desviaciones: 28 s con poca voz; el umbral de voz_sonora sale del audio entero, y cambia con lo que dure) y
# 0,15-0,16 (6,2-6,3), con el audio 0,04-0,08 (0,9-1,9: la voz_sonora también marca algo de música, que va con el
# audio), de 2 a 2,75 veces menos; donde tenía razón el audio (la imagen mal calibrada en una copia de 6 min, e imágenes
# falsas a ±1,5 y +2,4 s), con la imagen 0,035-0,066 (0,8-1,7 desviaciones), con el audio 0,19-0,32 (5,4-18,2). Cada
# umbral, entre los dos. Quedarse con la voz del centro (sin lo que suena igual en la lateral) no los separa más. Hace
# falta VOZ_DESEMPATE_HABLA s de voz en cada uno
VOZ_DESEMPATE_SALTO = 1.0      # s
VOZ_DESEMPATE_HOLGURA = 0.3    # s
VOZ_DESEMPATE_FONDO = 4.0      # s
VOZ_DESEMPATE_Z = 2.0
VOZ_DESEMPATE_GANA = 1.0       # desviaciones del fondo
VOZ_DESEMPATE_VECES = 1.5
VOZ_DESEMPATE_MIN = 0.08
VOZ_DESEMPATE_HABLA = 3.0      # s
VOZ_DESEMPATE_TRAMO = 5.0      # s que se comparan como poco


def voz_desempata(vx, vy, a, b, k, La, Li):
    """¿Dónde va la voz del doblaje entre a y b (s)? vx, vy: voz_sonora del doblaje y del original (100 por segundo);
    La, Li: los desfases del audio y de la imagen (hasta el original, en el tiempo del sonido del doblaje). Se compara
    solo lo que se puede comparar con los dos. Devuelve (parecido con Li, con La, media y desviación del de los demás
    desfases), o None si no hay voz bastante para decir nada."""
    H, F = int(round(VOZ_DESEMPATE_HOLGURA * 100)), int(round(VOZ_DESEMPATE_FONDO * 100))
    medio = (a + b) / 2
    d = {L: int(round((L + k * medio) * 100)) for L in (La, Li)}
    i0 = max(int(a * 100), H - min(d.values()), 0)
    i1 = min(int(b * 100), len(vx), len(vy) - max(d.values()) - H)
    if i1 - i0 < VOZ_DESEMPATE_TRAMO * 100:
        return None
    x = np.asarray(vx[i0:i1], np.float64)
    if x.sum() < VOZ_DESEMPATE_HABLA * 100 or x.std() == 0:
        return None

    def parecido(e, recortar=False):
        u0, u1 = (max(i0, -e), min(i1, len(vy) - e)) if recortar else (i0, i1)
        if u1 - u0 < 0.8 * (i1 - i0):
            return None
        y = np.asarray(vy[u0 + e:u1 + e], np.float64)
        if y.sum() < VOZ_DESEMPATE_HABLA * 100 or y.std() == 0:
            return None
        xs = x[u0 - i0:u1 - i0]
        return float(np.corrcoef(xs, y)[0, 1]) if xs.std() > 0 else None

    def mejor(c):
        rs = [r for e in range(c - H, c + H + 1) if (r := parecido(e)) is not None]
        return max(rs) if rs else None
    vi, va = mejor(d[Li]), mejor(d[La])
    fondo = [r for e in range(min(d.values()) - F, max(d.values()) + F + 1, 5)
             if all(abs(e - c) > 2 * H for c in d.values()) and (r := parecido(e, True)) is not None]
    if vi is None or va is None or len(fondo) < 20:
        return None
    return vi, va, float(np.mean(fondo)), max(float(np.std(fondo)), 1e-3)


def revisar_audio_con_imagen(segs, entre, k, pts, cambios, calibracion, imagen, p, candidatos=(), voces=None):
    """El contenido de la imagen sobre lo medido con el audio (revisar_con_imagen): donde la imagen pone claramente
    otro desfase y el audio no tenía pruebas (ninguna ventana fiable con su desfase: seguía el de al lado), se corrige y
    el salto va entre las ventanas de la imagen de cada lado (como un salto de completar_con_video); si el audio sí lo
    confirma, solo se avisa, salvo que la voz vaya con la imagen (voz_desempata). entre: los saltos que ya ha puesto la
    imagen ({índice: (desde, hasta, cambios, calibración)}, en el tiempo del sonido). candidatos: los desfases que mide la imagen (comprobar_con_imagen), que
    también se prueban: con un único desfase del audio en todo el episodio no habría con qué comparar. voces: función
    que da el doblaje y el original en mono a AR (solo se leen sus voces si hace falta).
    Devuelve (tramos, entre, avisos)."""
    tm, sm, te, se = cambios
    pts = np.asarray(pts).reshape(-1, 3)
    guardadas = []

    def apoyo(a, b, nivel, de_imagen=None):
        m = (pts[:, 0] >= a) & (pts[:, 0] <= b) & (pts[:, 2] > 0.4)
        if int((m & (np.abs(pts[:, 1] - k * pts[:, 0] - nivel) <= 0.03)).sum()) < 3:
            return False
        if voces is None or de_imagen is None or abs(de_imagen - nivel) < VOZ_DESEMPATE_SALTO:
            return True
        if not guardadas:
            x, y = voces()
            guardadas.append((voz_sonora(x), voz_sonora(y)))
        r = voz_desempata(*guardadas[0], a, b, k, nivel, de_imagen)
        if r is None:
            return True
        vi, va, mu, sd = r
        if (vi < VOZ_DESEMPATE_MIN or vi - mu < VOZ_DESEMPATE_Z * sd or vi - va < VOZ_DESEMPATE_GANA * sd
                or vi < VOZ_DESEMPATE_VECES * va):
            return True
        return (f"la voz va con la imagen (dónde se habla en los dos se parece {vi:.2f}, {(vi - mu) / sd:.1f} "
                f"desviaciones sobre los demás desfases; con el audio, {va:.2f}, {(va - mu) / sd:.1f})")

    saltos = {segs[i][1]: v for i, v in entre.items()}
    L = [sg[2] for sg in segs]
    nuevos, L2, _, avisos = revisar_con_imagen([list(s) for s in segs], L, k, tm[sm > 0.3], te[se > 0.15], imagen, p,
                                               candidatos, calibracion=calibracion, apoyo=apoyo)
    # los huecos que deja una corrección (entre la última ventana de un lado y la primera del otro) pasan a ser el
    # sitio del salto, como los de completar_con_video (también en el tiempo del sonido: las ventanas son de la imagen)
    c = float(calibracion or 0.0)
    for i in range(len(nuevos) - 1):
        if nuevos[i + 1][0] - nuevos[i][1] > 0.5:
            lo, hi = nuevos[i][1] - c, nuevos[i + 1][0] - c
            x = (lo + hi) / 2
            saltos[x] = (lo, hi, cambios, c)
            nuevos[i][1] = nuevos[i + 1][0] = x
    nuevos = fusionar_iguales([list(s) for s in nuevos])
    return nuevos, {i: saltos[s[1]] for i, s in enumerate(nuevos[:-1]) if s[1] in saltos}, avisos


AUDIO_BLOQUE = 0.3         # parecido del audio (la señal con que se mide) para que una ventana confirme un bloque
AUDIO_BLOQUE_VENTANA = (4.0, 2.0)   # s de cada ventana y cada cuánto
AUDIO_BLOQUE_BUSCA = 0.5   # s a cada lado de lo que dice la imagen


def audio_confirma(a, b, t0, t1, Lg, k):
    """¿El audio del doblaje (a, a AR) entre t0 y t1 encaja con el del original (b) con el desfase Lg? Ventanas de
    AUDIO_BLOQUE_VENTANA en ±AUDIO_BLOQUE_BUSCA: las que pasan de AUDIO_BLOQUE tienen que ser la mitad o más y al menos dos
    (una si el trozo solo da para una, con más exigencia), y decir lo mismo (±40 ms). Devuelve (sí o no, el desfase
    afinado con el audio, cuántas encajan, cuántas hay)."""
    largo, paso = AUDIO_BLOQUE_VENTANA
    if t1 - t0 < largo + 0.5:
        ts, largo = [t0 + 0.25], max(t1 - t0 - 0.5, 1.0)
    else:
        ts = list(np.arange(t0 + 0.25, t1 - largo - 0.25 + 1e-6, paso))
    W, B = int(largo * AR), int(AUDIO_BLOQUE_BUSCA * AR)
    medidas = []
    for t in ts:
        i0, j0 = int(t * AR), int(round((t * (1 + k) + Lg) * AR)) - B
        if i0 < 0 or j0 < 0 or i0 + W > len(a) or j0 + W + 2 * B > len(b):
            continue
        cc = ncc_curve(np.asarray(a[i0:i0 + W], np.float32), np.asarray(b[j0:j0 + W + 2 * B], np.float32))
        if cc is None or not len(cc):
            continue
        j = int(np.argmax(cc))
        medidas.append(((j - B) / AR, float(cc[j])))
    buenas = [d for d, v in medidas if v >= (AUDIO_BLOQUE if len(medidas) > 1 else AUDIO_BLOQUE + 0.1)]
    if not buenas:
        return False, Lg, 0, len(medidas)
    centro = float(np.median(buenas))
    juntas = [d for d in buenas if abs(d - centro) <= 0.04]
    ok = len(juntas) >= max(min(2, len(medidas)), 0.5 * len(medidas))
    return ok, Lg + float(np.median(juntas)), len(juntas), len(medidas)


BORDE_SONIDO = 3.0          # s a cada lado del borde de un tramo que se miran para afinarlo por el sonido...
BORDE_VENTANA = 0.25        # ...con ventanas así de largas (cada 0,05 s, ±10 ms)...
BORDE_NEUTRO = 0.3          # ...que suman su parecido con el desfase del tramo menos esto


def borde_por_sonido(a, b, t, L, k, hacia):
    """Dónde acaba (hacia=+1) o empieza (hacia=-1) de verdad, por el sonido, un tramo con el desfase L que el audio
    acaba (o empieza) cerca de t: ventanas cortas (BORDE_*) desde el lado del tramo, cada una con su parecido menos
    BORDE_NEUTRO, y el borde donde la suma es mayor (lo que viene después resta). Los bordes de los tramos van un segundo
    arriba o abajo: lo que se quita entre dos tramos (un avance que el original no tiene) empezaba 0,9 s antes de tiempo
    y se llevaba el final de la escena de antes. Con la suma, una racha floja (la lateral a -50 dB en El último
    superviviente 1x02, 24:09-24:10, parecidos de 0,26 a 0,43) no acaba el tramo, y un parecido suelto al azar no lo
    alarga. Si del lado del tramo no suma nada, o suma hasta el final, el borde está más allá: se mira BORDE_SONIDO s más
    (hasta 4 veces; en una prueba con 30 s de una escena de después, el audio acababa el tramo 3,4 s tarde). t si no se
    encuentra (la lateral calla: una escena en mono)."""
    W, H, B = int(BORDE_VENTANA * AR), int(0.05 * AR), int(0.01 * AR)
    dentro, fuera = BORDE_SONIDO, BORDE_SONIDO       # s que se miran del lado del tramo y del otro
    for _ in range(4):
        i0 = int((t - (dentro if hacia > 0 else fuera)) * AR)
        s = []
        for i in range(i0, int((t + (fuera if hacia > 0 else dentro)) * AR) - W + 1, H):
            j = int(round((i / AR * (1 + k) + L) * AR)) - B
            cc = None
            if i >= 0 and j >= 0 and i + W <= len(a) and j + W + 2 * B <= len(b):
                cc = ncc_curve(np.asarray(a[i:i + W], np.float32), np.asarray(b[j:j + W + 2 * B], np.float32))
            s.append(float(cc.max()) - BORDE_NEUTRO if cc is not None and len(cc) else 0.0)
        if not s:
            return t
        suma = np.cumsum(s if hacia > 0 else s[::-1])
        n = int(np.argmax(suma))
        if suma[n] <= 0:
            dentro += BORDE_SONIDO
        elif n >= len(s) - 2:
            fuera += BORDE_SONIDO
        else:
            x = (i0 + (n if hacia > 0 else len(s) - 1 - n) * H) / AR
            return x + BORDE_VENTANA if hacia > 0 else x
    return t


def bloques_en_audio(segs, entre, k, cambios, calibracion, imagen, a, b, p):
    """Escenas en otro orden también cuando se mide con el audio (doble medida). El audio solo coloca en el mismo orden:
    una escena que el doblaje tiene minutos antes que el original la tomaba por castellano que sobra (se quitaba) y su
    sitio en el original iba con el audio original (El último superviviente / Man vs. Wild 1x02, 18-11-2026: 6:00-6:12
    del doblaje es 9:10-9:23 del original, «Me han dejado en medio del desierto de Moab...»). La imagen propone, como al
    medir con ella (bloques_lejanos, piezas_por_imagen, en el tiempo de la imagen: los desfases del audio menos
    calibracion), y el audio decide: solo se mueve lo que en su sitio nuevo encaja también por el audio (una escena
    movida trae su música y sus efectos) y no encaja donde estaba (audio_confirma), con el desfase que dé el audio. Con la
    imagen sola, un resumen narrado sobre planos de otra parte se ponía en ella (la frase sonaba dos veces) y, donde la
    imagen del doblaje va desfasada de su sonido, se cambiaba lo que el audio había medido bien. Lo que queda entre el
    bloque y un corte del audio a menos de BORDE_DUDOSO s va con él (el final de su escena), y el corte entre bloques lo
    decide el sonido al montar (afinar_salto): con la imagen sola, una frase que empieza antes del cambio de plano se
    partía. entre: los saltos que ya ha puesto la imagen ({índice: (desde, hasta, cambios, calibración)}, en el tiempo del sonido). a, b: las señales con que se
    ha medido. Devuelve (tramos, entre, avisos)."""
    tm, sm, te, se = cambios
    ev, ref = tm[sm > 0.3], te[se > 0.15]
    ev, _ = sin_destellos(ev)
    if len(ev) < 10 or len(ref) < 10 or imagen is None or a is None or b is None:
        return segs, entre, []
    c = float(calibracion or 0.0)
    saltos = {segs[i][1]: v for i, v in entre.items()}
    callado = lambda *_: None            # (lo que proponen no sale en el informe: solo lo que se acepta)
    segs_i = [[s[0], s[1], s[2] - c] for s in segs]
    R = rasgos_de(imagen)
    segs_i, L_i, bloques, restos = bloques_lejanos(segs_i, [s[2] for s in segs_i], ev, ref, k, R, callado)
    _, _, piezas, _ = piezas_por_imagen(segs_i, L_i, ev, ref, k, R, callado, restos)
    nuevos, avisos, puestos = [list(s) for s in segs], [], []
    bordes = [s[1] for s in segs[:-1]]
    # En dos vueltas. La primera, la de siempre: en orden, lo que el audio confirma, y lo de después se pinta encima de lo
    # de antes (una escena precisa dentro de una grande que ya se ha puesto, con su desfase). Lo que el audio no confirma
    # ni ahí ni donde está, a la segunda, después de colocar todo lo demás y solo en lo que haya quedado libre: con las
    # ventanas de una escena ya colocada con otro desfase que la imagen había incluido, el audio no la confirmaba, y lo
    # libre se quedaba con un desfase que no decía nada (El increíble Hulk 1x02, dos episodios unidos: 59:27-60:01 del
    # doblaje, 5 de 15 ventanas, con 59:27-59:39 ya colocado; 59:39-60:04 se quedaba a -130,24 y su sitio, con el
    # original). En la segunda, si donde está no lo sostiene nada (ni una ventana del audio ni la imagen), basta con que
    # el audio lo apoye en un tercio de las ventanas donde lo pone la imagen (ahí, 4 de 9). Un resumen que así acabe
    # encima de su escena lo quita después repeticiones_en_audio
    pendientes = []
    for vuelta, propuestas in ((0, [tuple(x[:3]) + (None,) for x in sorted(bloques + piezas)]), (1, pendientes)):
        for t0, t1, Lg, antes in propuestas:
            Lb = Lg + c
            if vuelta == 1:
                libres = [(t0, t1)]
                for q0_, q1_, Lp in puestos:
                    if abs(Lp - Lb) >= MIN_SALTO_VIDEO:
                        libres = [(x0, x1) for y0, y1 in libres for x0, x1 in ((y0, min(y1, q0_)), (max(y0, q1_), y1))
                                  if x1 - x0 > 1e-6]
                libre = max(libres, key=lambda x: x[1] - x[0]) if libres else (t0, t0)
                if libre[1] - libre[0] < min(BLOQUE_MIN_S, t1 - t0):
                    p(f"Escena en otro orden (con la imagen): {mmss(t0)}-{mmss(t1)} del doblaje iría en "
                      f"{mmss(t0 * (1 + k) + Lb)} del original, pero el audio no lo confirma ({antes[0]} de {antes[1]} "
                      "ventanas); se deja")
                    continue
                t0, t1 = libre
            # (en la segunda vuelta, lo que hay ahí ahora: lo de antes de colocar los demás bloques puede no estar)
            La = nivel_en(segs if vuelta == 0 else nuevos, (t0 + t1) / 2)
            if abs(Lb - La) < MIN_SALTO_VIDEO:
                continue
            ok, Lr, n, tot = audio_confirma(a, b, t0, t1, Lb, k)
            okA, _, nA, _ = audio_confirma(a, b, t0, t1, La, k)
            if vuelta == 0 and not ok and not okA:
                pendientes.append((t0, t1, Lg, (n, tot)))
                continue
            apoyo = (vuelta == 1 and not ok and not okA and nA == 0 and n >= 2 and n >= tot / 3
                     and confirmado_por_imagen(R, t0, t1, La - c, k) is None)
            if (not ok and not apoyo) or okA:
                p(f"Escena en otro orden (con la imagen): {mmss(t0)}-{mmss(t1)} del doblaje iría en "
                  f"{mmss(t0 * (1 + k) + Lb)} del original, pero el audio no lo confirma ({n} de {tot} ventanas); se deja")
                continue
            # los bordes, alargados por el sonido (borde_por_sonido, con el desfase del bloque): la imagen lo encuentra de su
            # primer cambio de plano que encaja al último, y lo de antes o después (a mitad de plano) se quedaba con el tramo
            # de al lado salvo que hubiera un borde del audio a BORDE_DUDOSO s. Así no depende de dónde quedó ese borde (en
            # la prueba escena_movida_audio, con el salto del audio donde lo dejó, se perdían los 3,9 s del principio de la
            # escena; con el salto pintado en medio, la escena salía en dos mitades de 8 s, y en El último superviviente 1x02,
            # 6:00, con mitades de 7 s no salía). Sin pisar en el original lo que se queda de los demás tramos: el sonido
            # se pasa una ventana (0,15-0,2 s) y, solapado, el montaje ya no veía un bloque en otro orden sino 110 s que
            # faltaban y 125 que sobraban
            d0, d1 = min(t0, borde_por_sonido(a, b, t0, Lr, k, -1)), max(t1, borde_por_sonido(a, b, t1, Lr, k, +1))
            if d0 < t0 or d1 > t1:
                sitio = [(x0 * (1 + k) + s[2], x1 * (1 + k) + s[2]) for s in nuevos
                         for x0, x1 in ((s[0], min(s[1], d0)), (max(s[0], d1), s[1])) if x1 - x0 > 1e-6]
                r0, r1 = t0 * (1 + k) + Lr, t1 * (1 + k) + Lr      # (lo que encontró la imagen, en el original)
                q0, q1 = d0 * (1 + k) + Lr, d1 * (1 + k) + Lr
                q0 = max([q0] + [min(y, r0) for x, y in sitio if x < r0 and y > q0])
                q1 = min([q1] + [max(x, r1) for x, y in sitio if y > r1 and x < q1])
                t0, t1 = (q0 - Lr) / (1 + k), (q1 - Lr) / (1 + k)
            t0e = max([x for x in bordes if t0 - BORDE_DUDOSO <= x <= t0], default=t0)
            t1e = min([x for x in bordes if t1 <= x <= t1 + BORDE_DUDOSO], default=t1)
            nuevos = pintar_tramo(nuevos, t0e, t1e, Lr)
            puestos.append((t0e, t1e, Lr))
            p(f"Escena en otro orden: {mmss(t0e)}-{mmss(t1e)} del doblaje va en {mmss(t0e * (1 + k) + Lr)} del original "
              f"({Lr:+.2f} s; la imagen la encuentra ahí y el audio lo " +
              (f"apoya en {n} de {tot} ventanas, y donde iba no lo sostenía nada)" if apoyo else
               f"confirma: {n} de {tot} ventanas)"))
            avisos.append(f"{mmss(t0e)}-{mmss(t1e)} del doblaje: escena en otro orden que en el original (va en "
                          f"{mmss(t0e * (1 + k) + Lr)}); conviene comprobarlo")
    if not avisos:
        return segs, entre, []
    # los tramos de al lado que, según el audio, se meten en el sitio del original de un bloque colocado, hasta su borde,
    # y lo que les sobra, con el tramo vecino: el borde de un tramo medido con el audio puede ir unos segundos tarde (en
    # una escena de TVE movida a propósito, 4 s), y con eso el montaje ya no veía un bloque en otro orden sino 125 s que
    # sobraban y 110 que faltaban (como hacía bordes_con_imagen al medir con la imagen)
    es_puesto = lambda s: any(abs(s[2] - Lp) < 1e-9 and s[0] < p1_ and s[1] > p0_ for p0_, p1_, Lp in puestos)
    # las rendijas entre dos bloques colocados (lo que queda de otro tramo entre el final de uno y el principio del
    # otro, más corto que BLOQUE_MIN_S y sin que el audio confirme su desfase) son el sitio del salto de uno a otro, como
    # los huecos que deja revisar_audio_con_imagen: se quedaban con el desfase de un tramo que ya no estaba ahí y, al
    # montar, eran un bloque en otro orden de nada (El increíble Hulk 1x02, dos episodios unidos: de 0,6 a 3,3 s entre
    # escenas colocadas, con el -150,56 que el audio daba a media hora sin coincidencias; por una, 141 s del original en
    # el sitio de 144 s de castellano que se quitaban, y por otras, el original sonando encima del castellano)
    j = 1
    while j + 1 < len(nuevos):
        s, A, B = nuevos[j], nuevos[j - 1], nuevos[j + 1]
        if (not es_puesto(s) and es_puesto(A) and es_puesto(B) and abs(A[1] - s[0]) < 1e-6
                and abs(B[0] - s[1]) < 1e-6 and s[1] - s[0] < BLOQUE_MIN_S
                and not audio_confirma(a, b, s[0], s[1], s[2], k)[0]):
            lo, hi = s[0], s[1]
            x = (lo + hi) / 2
            saltos[x] = (lo, hi, cambios, c)
            A[1] = B[0] = x
            del nuevos[j]
            p(f"Entre dos escenas colocadas: {mmss(lo)}-{mmss(hi)} del doblaje es el sitio del salto de una a otra (no "
              f"va con el desfase de {s[2]:+.2f} s, que no confirma nada)")
        else:
            j += 1
    for b0, b1, Lb in puestos:
        o0, o1 = b0 * (1 + k) + Lb, b1 * (1 + k) + Lb
        for j, s in enumerate(nuevos):
            if es_puesto(s):
                continue
            q0, q1 = s[0] * (1 + k) + s[2], s[1] * (1 + k) + s[2]
            if q0 < o0 < q1 <= o1 + BORDE_DUDOSO and j + 1 < len(nuevos) and not es_puesto(nuevos[j + 1]) \
                    and abs(nuevos[j + 1][0] - s[1]) < 1e-6:
                # (su final entra en el sitio del bloque: se acaba donde empieza el bloque en el original)
                corte = (o0 - s[2]) / (1 + k)
                if s[0] < corte < s[1] and s[1] - corte <= BORDE_DUDOSO + 2.0:
                    nuevos[j + 1][0], s[1] = corte, corte
            elif o0 - BORDE_DUDOSO <= q0 < o1 < q1 and j > 0 and not es_puesto(nuevos[j - 1]) \
                    and abs(nuevos[j - 1][1] - s[0]) < 1e-6:
                # (su principio entra en el sitio del bloque: empieza donde acaba el bloque en el original)
                corte = (o1 - s[2]) / (1 + k)
                if s[0] < corte < s[1] and corte - s[0] <= BORDE_DUDOSO + 2.0:
                    nuevos[j - 1][1], s[0] = corte, corte
    nuevos = fusionar_iguales([s for s in nuevos if s[1] - s[0] > 1e-6])
    return nuevos, {i: saltos[s[1]] for i, s in enumerate(nuevos[:-1]) if s[1] in saltos}, avisos


REPETICION_MIN = 4.0        # s: un tramo más corto no se mira (los bordes de los tramos van unos segundos arriba o abajo)
REPETICION_DENTRO = 0.8     # parte de su sitio en el original que tienen que ocupar ya otros tramos
REPETICION_LARGO = 1.5      # sin la imagen para decidirlo, sobra el más corto si el otro es al menos así de largo
REPETICION_HUECO = 2.0      # s sin fotogramas con el desfase de la imagen que puede haber dentro de un trozo (paso 1)...
REPETICION_OTRO_SITIO = 1.0     # ...que la imagen y el audio ponen al menos así de lejos (con menos, es la imagen del
                                # doblaje desplazada de su sonido, y el audio, que busca a ±0,5 s, lo devolvía a su sitio)


def repeticiones_en_audio(segs, entre, k, cambios, calibracion, imagen, a, b, p, ajenos=None):
    """Dos trozos del doblaje en el mismo sitio del original (El último superviviente / Man vs. Wild 1x02, 18-11-2026:
    lo que tiene el doblaje antes y después de las pausas). Tres pasos, con la imagen y el audio:
    1) Un tramo que la imagen no pone con su desfase y que el audio también confirma donde lo pone la imagen (una música
       que se repite: 33:45-34:16 del doblaje encajaba en 11 de 14 ventanas a -36,57 s y en 14 de 14 a -56,19, donde está
       su imagen) pasa a ese desfase (el del audio). Sin eso ninguna medida lo proponía (piezas_por_imagen no pone nada
       encima de lo que ya va, y su sitio lo ocupaba un resumen colocado por el audio).
    2) Un avance de «a continuación» antes de la pausa, con planos y música de las escenas que vienen después: medido con
       el audio, cada trozo del avance iba encima de su escena, y el montaje, al ver bajar el desfase desde el último
       trozo hasta la escena, tomaba por castellano que sobraba el principio de la escena (25:15-26:50: 94 s quitados, y
       70 s del original con su audio); y un trozo que el audio pone donde la imagen pone el de al lado (23:37-23:53: 19,6 s
       quitados). Un tramo de REPETICION_MIN s o más cuyo sitio en el original ocupan ya otros (REPETICION_DENTRO) está de
       más si la imagen confirma ahí a los otros y a él no; o, si la imagen no lo decide (confirma a los dos, como en un
       avance, o a ninguno), si es el corto (REPETICION_LARGO). Se quita, y lo que deja va con el tramo de al lado si la
       imagen lo pone con él; si no, es algo que el original no tiene y el corte entre los de al lado va en ese hueco
       (entre: lo que se quita cabe ahí, punto_entre). Se repite hasta que no queda ninguno.
    3) Un recorte que no cabe en el hueco entre dos tramos (lo que bajan sus desfases es más que el hueco: se pisan en el
       original): lo que sobra está en el final del de antes o en el principio del de después, el que la imagen no pone
       con su desfase si al otro sí (25:26-25:38, el final del avance, iba con la escena de después, y el recorte de 86 s,
       centrado en un hueco de 74 s, se llevaba 6 s de cada escena).
    calibracion: lo que va el audio por delante de la imagen (los desfases de la imagen son los del audio menos eso). a,
    b: las señales con que se ha medido. ajenos: lista a la que se añade (desde, hasta) de lo que no está en el
    original (para recortes_en_pausas). Devuelve (tramos, entre, avisos)."""
    if imagen is None or a is None or b is None:
        return segs, entre, []
    c = float(calibracion or 0.0)
    sitio = lambda s: (s[0] * (1 + k) + s[2], s[1] * (1 + k) + s[2])
    R = rasgos_de(imagen)

    def ve(t0, t1, Lg):
        """True si la imagen pone t0-t1 del doblaje con el desfase Lg (el del audio), False si no, None si no se puede
        comparar."""
        if not np.isfinite(parecido_desfase(R, t0, t1, Lg - c, k)):
            return None
        return confirmado_por_imagen(R, t0, t1, Lg - c, k) is not None

    nuevos = [list(s) for s in segs]
    saltos = {segs[i][1]: v for i, v in entre.items()}
    avisos, cambiado = [], False

    # 1) lo que la imagen pone en otro sitio y el audio también
    for s in [list(x) for x in segs]:
        if s[1] - s[0] < BLOQUE_MIN_S or ve(s[0], s[1], s[2]) is not False:
            continue
        ts = np.arange(s[0] + PIEZA_PASO / 2, s[1], PIEZA_PASO)
        cand = [[d for d, _ in lst] for _, lst in mas_parecidos(R, ts, k)]
        # el desfase de la imagen que tienen más fotogramas (por décimas, cada fotograma una vez, con los de ±0,3 s; a
        # igualdad, el de la décima misma: si no, con todos en -30,0, salía -30,3 y quedaba fuera la mitad), y su tanda
        # más larga
        votos = Counter(q for lst in cand for q in {round(y * 10) for y in lst})
        if not votos:
            continue
        d = max(votos, key=lambda q: (sum(votos.get(q + e, 0) for e in range(-3, 4)), votos[q])) / 10
        si = [n for n, lst in enumerate(cand) if any(abs(y - d) <= 0.3 + 1e-6 for y in lst)]
        tandas, n0 = [], si[0]
        for x, y in zip(si, si[1:] + [None]):
            if y is None or (y - x) * PIEZA_PASO > REPETICION_HUECO:
                tandas.append((n0, x))
                n0 = y
        i0, i1 = max(tandas, key=lambda t: t[1] - t[0])
        t0, t1 = float(ts[i0]) - PIEZA_PASO / 2, float(ts[i1]) + PIEZA_PASO / 2
        if t1 - t0 < BLOQUE_MIN_S:
            continue
        # (lo que queda del tramo a un lado, si es más corto que REPETICION_MIN, va con él: con el desfase de antes
        # quedaba un trozo suelto que el paso 2 no mira)
        t0, t1 = (s[0] if t0 - s[0] < REPETICION_MIN else t0), (s[1] if s[1] - t1 < REPETICION_MIN else t1)
        Lg = float(np.median([y for lst in cand[i0:i1 + 1] for y in lst if abs(y - d) <= 0.3 + 1e-6]))
        if abs(Lg + c - s[2]) < REPETICION_OTRO_SITIO or confirmado_por_imagen(R, t0, t1, Lg, k) is None:
            continue
        ok, Lr, n, tot = audio_confirma(a, b, t0, t1, Lg + c, k)
        if not ok or abs(Lr - s[2]) < REPETICION_OTRO_SITIO:
            continue
        nuevos = pintar_tramo(nuevos, t0, t1, Lr)
        cambiado = True
        p(f"Desfase con la imagen: {mmss(t0)}-{mmss(t1)} del doblaje va en {mmss(t0 * (1 + k) + Lr)} del original "
          f"({Lr:+.2f} s: ahí está su imagen y el audio también encaja, {n} de {tot} ventanas; el audio lo ponía a "
          f"{s[2]:+.2f}, donde la imagen no está)")
        avisos.append(f"{mmss(t0)}-{mmss(t1)} del doblaje: va donde lo pone la imagen ({Lr:+.2f} s), no donde lo ponía "
                      "el audio; conviene comprobarlo")

    # 2) lo que va encima de otra cosa
    for _ in range(len(nuevos)):        # (cada vuelta quita uno o se acaba)
        quitar = None
        for i, s in enumerate(nuevos):
            largo = s[1] - s[0]
            if largo < REPETICION_MIN:
                continue
            o0, o1 = sitio(s)
            # (lo que ocupan los otros de su sitio, sin contar dos veces lo que se pisan entre ellos)
            otros = sorted(((max(o0, u0), min(o1, u1), j) for j, u in enumerate(nuevos) if j != i
                            for u0, u1 in [sitio(u)] if min(o1, u1) > max(o0, u0)), key=lambda x: x[:2])
            cubierto, hasta = 0.0, o0
            for x0, x1, _ in otros:
                cubierto += max(0.0, x1 - max(x0, hasta))
                hasta = max(hasta, x1)
            if cubierto < REPETICION_DENTRO * (o1 - o0):
                continue
            yo = ve(s[0], s[1], s[2])
            ellos = any(ve((x0 - nuevos[j][2]) / (1 + k), (x1 - nuevos[j][2]) / (1 + k), nuevos[j][2])
                        for x0, x1, j in otros)
            mas_largo = max(nuevos[j][1] - nuevos[j][0] for _, _, j in otros) >= REPETICION_LARGO * largo
            if ellos and not yo:
                quitar = (i, "la imagen pone ahí el otro")
            elif mas_largo and ellos == bool(yo):
                quitar = (i, "el otro es más largo")
            else:
                continue
            break
        if quitar is None:
            break
        i, porque = quitar
        s = nuevos.pop(i)
        cambiado = True
        o0, o1 = sitio(s)
        izq = nuevos[i - 1] if i > 0 and abs(nuevos[i - 1][1] - s[0]) < 1e-6 else None
        der = nuevos[i] if i < len(nuevos) and abs(nuevos[i][0] - s[1]) < 1e-6 else None
        p(f"Repetición: {mmss(s[0])}-{mmss(s[1])} del doblaje iría, según el audio, en {mmss(o0)}-{mmss(o1)} del "
          f"original, que ya tiene su castellano ({porque}): no se pone ahí")
        # lo que deja: con el de al lado si la imagen lo pone con él
        con = [(parecido_desfase(R, s[0], s[1], u[2] - c, k), u) for u in (der, izq)
               if u is not None and ve(s[0], s[1], u[2])]
        if con:
            u = max(con, key=lambda x: x[0])[1]
            if u is der:
                u[0] = s[0]
            else:
                u[1] = s[1]
            p(f"   {mmss(s[0])}-{mmss(s[1])} del doblaje va con el tramo de al lado ({u[2]:+.2f} s; lo dice la imagen)")
        elif ajenos is not None and (i == 0 or i == len(nuevos)):
            # al principio o al final del doblaje, sin tramo al otro lado, lo que deja no está en el original (un resumen
            # del episodio anterior, un avance del siguiente): sin apuntarlo, al montar el primer tramo volvía a empezar
            # en el 0 del doblaje y lo que caía dentro del original sonaba (El increíble Hulk 1x02, dos episodios unidos:
            # 1,1 s del final del resumen donde el original calla). Hasta donde empieza o acaba el tramo de al lado por
            # el sonido (borde_por_sonido, como el hueco entre dos tramos), y sitio_ajeno lo saca del montaje
            if i == 0:
                hi = s[1]
                if der is not None:
                    hi2 = min(borde_por_sonido(a, b, s[1], der[2], k, -1), der[1] - 1.0)
                    hi = hi2 if abs(hi2 - s[1]) <= BORDE_SONIDO else s[1]
                    der[0] = hi
                ajenos.append((0.0, hi))
                avisos.append(f"0:00.00-{mmss(hi)} del doblaje: no está en el original (un resumen o un avance que solo "
                              "tiene el doblaje) y no se usa; conviene comprobarlo")
            else:
                lo = s[0]
                if izq is not None:
                    lo2 = max(borde_por_sonido(a, b, s[0], izq[2], k, +1), izq[0] + 1.0)
                    lo = lo2 if abs(lo2 - s[0]) <= BORDE_SONIDO else s[0]
                    izq[1] = lo
                ajenos.append((lo, float("inf")))
                avisos.append(f"{mmss(lo)} hasta el final del doblaje: no está en el original (un resumen o un avance "
                              "que solo tiene el doblaje) y no se usa; conviene comprobarlo")

    # 3) un recorte que no cabe en su hueco: lo que sobra, en el borde que la imagen no pone con su desfase
    for A, B in zip(nuevos, nuevos[1:]):
        (a0, a1), (b0, b1) = sitio(A), sitio(B)
        pisan = a1 - b0
        if pisan < REPETICION_MIN or not (b0 > a0 and b1 > a1) or pisan >= min(A[1] - A[0], B[1] - B[0]):
            continue                    # (poco, o un bloque en otro orden, o uno entero dentro del otro: eso es el 2)
        cola, cabeza = (A[1] - pisan / (1 + k), A[1]), (B[0], B[0] + pisan / (1 + k))
        va, vb = ve(*cola, A[2]), ve(*cabeza, B[2])
        if va and vb is False:
            B[0], quita = cabeza[1], cabeza
        elif vb and va is False:
            A[1], quita = cola[0], cola
        else:
            continue
        cambiado = True
        p(f"Recorte de {A[2] - B[2]:.1f} s entre {mmss(A[1])} y {mmss(B[0])} del doblaje: {mmss(quita[0])}-"
          f"{mmss(quita[1])} va en el recorte (la imagen no lo pone con su tramo y al de al lado sí)")
    if not cambiado:
        return segs, entre, []
    # (el corte entre los de al lado, en el hueco que deja lo que no está en el original: lo que se quita cabe ahí)
    nuevos = [s for s in nuevos if s[1] - s[0] > 1e-6]
    for A, B in zip(nuevos, nuevos[1:]):
        lo, hi = A[1], B[0]
        sobra = (A[2] - B[2]) / (1 + k)
        if hi - lo > 1e-6 and sobra > 0:
            # los bordes del hueco, afinados por el sonido (borde_por_sonido), si con ellos el hueco mide lo que se
            # quita (±BORDE_SONIDO / 2: lo que no cabe se reparte a los dos lados; en El último superviviente, 24:13-25:38
            # por el sonido para 86,1 s, con la imagen 24:13-25:39,5, y los del audio iban 1,1 y 1,5 s antes). Más
            # grande no: donde la lateral calla, el borde por el sonido se queda en lo último que se oye
            lo2 = min(max(borde_por_sonido(a, b, lo, A[2], k, +1), A[0] + 1.0), B[1] - 1.0)
            hi2 = max(min(borde_por_sonido(a, b, hi, B[2], k, -1), B[1] - 1.0), lo2)
            if abs(hi2 - lo2 - sobra) <= BORDE_SONIDO / 2 and max(abs(lo2 - lo), abs(hi2 - hi)) > 0.1:
                p(f"Recorte de {sobra:.1f} s entre {mmss(lo)} y {mmss(hi)} del doblaje: por el sonido, entre "
                  f"{mmss(lo2)} y {mmss(hi2)}")
                A[1], B[0] = lo, hi = lo2, hi2
        if hi - lo > 1e-6:
            saltos[lo] = (lo, hi, cambios, c)
            if ajenos is not None:
                ajenos.append((lo, hi))
            avisos.append(f"{mmss(lo)}-{mmss(hi)} del doblaje: no está en el original (un avance o un resumen que solo "
                          f"tiene el doblaje)" + (f"; el recorte de {sobra:.1f} s va ahí" if sobra > 0 else "") +
                          "; conviene comprobarlo")
    nuevos = fusionar_iguales(nuevos)
    return nuevos, {i: saltos[s[1]] for i, s in enumerate(nuevos[:-1]) if s[1] in saltos}, avisos


# Frases junto a un salto que solo la voz pone en su sitio (El increíble Hulk 1x02: dos episodios unidos frente a la
# película entera). Al final del primero, el montaje de la tele quitó los planos donde se dicen «I think he's headed
# toward the house. Come on, we'll take my car» y puso las frases 8 s antes, encima de los planos de antes: la imagen
# ponía esos planos con su tramo (con razón: son los de la RAW, 0,97), la onda del audio apenas encajaba en ningún sitio
# (0,24) y el castellano sonaba 8 s antes de que lo dijeran; donde lo dicen, el silencio del fundido del episodio. Con
# una guía (el idioma del original), en lo último y lo primero de cada tramo junto a un salto: lo que no encaja en su
# sitio, con el resto del tramo encajando, se busca con la envolvente de la banda de la voz (cuándo se habla y cómo
# sube y baja: 0,79 en su sitio de verdad, 0,30 donde iba). La frase que encaja claramente en otro desfase, dentro de
# lo que ningún tramo confirma junto al salto, va ahí, con sus dos cortes fijos; donde iba, el original, y lo que en la
# junta no es de ningún sitio, también
JUNTA_MIRA = 20.0               # s del final (o del principio) de un tramo que se miran
JUNTA_VENTANA = (2.0, 0.5)      # s de cada ventana del audio y cada cuánto
JUNTA_MALA = 0.15               # parecido del audio en su sitio por debajo del cual la ventana no encaja...
JUNTA_BUENA = 0.3               # ...y por encima, sí
JUNTA_MALAS = 3                 # ventanas que no encajan, como poco...
JUNTA_BUENAS = 3                # ...y que encajan en el tramo justo después (si no, todo el borde es dudoso)
JUNTA_BUSCA = 15.0              # s a cada lado de su desfase
JUNTA_VOZ_VENTANA = (2.8, 0.25) # s de la envolvente de la voz que se compara y cada cuánto
JUNTA_VOZ = 0.6                 # parecido de la envolvente de la voz para ponerla en otro sitio...
JUNTA_VENTAJA = 0.3             # ...esto más que en su sitio (±0,3 s)...
JUNTA_PICO = 0.15               # ...y esto más que con cualquier otro desfase a más de 0,5 s
JUNTA_ACUERDO = 0.06            # s: lo que pueden diferir los desfases de las ventanas de la frase
JUNTA_SALTO = 1.0               # s que tiene que apartarse del desfase de su tramo
JUNTA_CONFIRMA = 0.5            # parecido de la envolvente de la voz que confirma un trozo en su sitio
# (solo frases: donde no se habla, la guía y la doblada llevan el mismo sonido, la música y los efectos, y su banda de la
# voz va igual: 0,83-0,93 en el Hulk, frente a 0,22-0,39 con diálogo; mover eso no recupera castellano y añade dos
# cortes. Con la frase justa: con el silencio de alrededor, sube y baja igual en las dos y parece que no se habla; trama a
# trama no vale, que lo fino lo cambia la codificación de cada pista: 0,55-0,68 de «diálogo» donde no se hablaba)
JUNTA_DIALOGO = 0.6             # parecido de la banda de la voz de la guía con la de la doblada desde el que no hay diálogo


def envolvente_voz(x, t0, t1, fs=AR):
    """La envolvente de la banda de la voz (300-3000 Hz) de x entre t0 y t1 (s, desde 0), en dB, 100 veces por segundo."""
    i0, i1 = int(round(t0 * fs)), min(int(round(t1 * fs)), len(x))
    if i0 < 0 or i1 - i0 < fs // 2:
        return np.zeros(0, np.float32)
    y = sosfiltfilt(butter(4, (300, 3000), btype="band", fs=fs, output="sos"), np.asarray(x[i0:i1], np.float64))
    n = fs // 100
    e = np.sqrt((y[:len(y) // n * n].reshape(-1, n) ** 2).mean(1))
    return (20 * np.log10(e + 1e-6)).astype(np.float32)


def ncc_con_media(w, x):
    """Correlación normalizada de w a lo largo de x, quitando también la media de cada trozo de x (ncc_curve no la
    quita: con una envolvente en dB, que no ronda el cero, todo salía casi igual de flojo), o None."""
    n = len(w)
    if n < 2 or len(x) < n:
        return None
    w = np.asarray(w, np.float64) - float(np.mean(w))
    nw = float(np.linalg.norm(w))
    if nw < 1e-9:
        return None
    x = np.asarray(x, np.float64)
    c = fftconvolve(x, w[::-1], mode="valid")
    s1, s2 = np.concatenate([[0.0], np.cumsum(x)]), np.concatenate([[0.0], np.cumsum(x * x)])
    suma, suma2 = s1[n:] - s1[:-n], s2[n:] - s2[:-n]
    return c / (nw * np.sqrt(np.maximum(suma2 - suma * suma / n, 1e-12)))


def encaje_ventanas(a, b, t0, t1, L, k):
    """El parecido del audio (a contra b, como audio_confirma) de cada ventana de JUNTA_VENTANA entre t0 y t1 del
    doblaje con el desfase L (±0,3 s): [(inicio, parecido)]."""
    largo, paso = JUNTA_VENTANA
    W, S = int(largo * AR), int(0.3 * AR)
    out = []
    for t in np.arange(t0, t1 - largo + 1e-6, paso):
        i0, j0 = int(t * AR), int(round((t * (1 + k) + L) * AR)) - S
        if i0 < 0 or j0 < 0 or i0 + W > len(a) or j0 + W + 2 * S > len(b):
            continue
        cc = ncc_curve(np.asarray(a[i0:i0 + W], np.float32), np.asarray(b[j0:j0 + W + 2 * S], np.float32))
        out.append((float(t), float(cc.max()) if cc is not None and len(cc) else 0.0))
    return out


def voz_en_desfases(va, vb, u, L, k, busca=JUNTA_BUSCA):
    """La envolvente de la voz de la ventana del doblaje que empieza en u (JUNTA_VOZ_VENTANA) contra la del original con
    los desfases de L - busca a L + busca: (desfases, parecidos) o None. va, vb: la guía y el original en mono a AR."""
    largo = JUNTA_VOZ_VENTANA[0]
    o0 = u * (1 + k) + L - busca
    ga = envolvente_voz(va, u, u + largo)
    gb = envolvente_voz(vb, o0, o0 + largo + 2 * busca)
    if len(ga) < 50 or len(gb) <= len(ga):
        return None
    cc = ncc_con_media(ga, gb)
    return None if cc is None else (L - busca + np.arange(len(cc)) / 100, cc)


def frase_por_la_voz(va, vb, u0, u1, L, k, hacia):
    """La frase de la guía entre u0 y u1 (s del doblaje) que la envolvente de la voz pone claramente en otro desfase,
    más tarde (hacia=+1) o antes (-1) que L: (desfase, principio de su primera ventana, fin de la última, parecido, el de
    su sitio) o None."""
    largo, paso = JUNTA_VOZ_VENTANA
    buenas = []
    for u in np.arange(max(u0, 0.0), u1 - largo + 1e-6, paso):
        r = voz_en_desfases(va, vb, u, L, k)
        if r is None:
            continue
        Ls, cc = r
        j = int(np.argmax(cc))
        v, Lj = float(cc[j]), float(Ls[j])
        cerca = np.abs(Ls - L) <= 0.3
        aqui = float(cc[cerca].max()) if cerca.any() else 0.0
        otros = cc[np.abs(Ls - Lj) > 0.5]
        segundo = float(otros.max()) if len(otros) else 0.0
        if v >= JUNTA_VOZ and v - aqui >= JUNTA_VENTAJA and v - segundo >= JUNTA_PICO and \
                (Lj - L) * hacia >= JUNTA_SALTO:
            buenas.append((float(u), Lj, v, aqui))
    if len(buenas) < 2:
        return None
    centro = float(np.median([x[1] for x in buenas]))
    juntas = [x for x in buenas if abs(x[1] - centro) <= JUNTA_ACUERDO]
    if len(juntas) < 2:
        return None
    return (float(np.median([x[1] for x in juntas])), juntas[0][0], juntas[-1][0] + largo,
            max(x[2] for x in juntas), max(x[3] for x in juntas))


def con_dialogo(va, vd, t0, t1, nivel=None):
    """¿Se habla entre t0 y t1 (s del doblaje)? Si la banda de la voz de la guía (va) y la de la doblada (vd) no van
    igual: el mismo sonido (la música, los efectos) va igual en las dos; las voces, no (JUNTA_DIALOGO). nivel: el de la
    frase de al lado (dB, lo más fuerte de la guía en 0,1 s): lo que no llega a PAUSA_VOZ dB de él es silencio, no
    diálogo (dos ruidos de fondo se parecen al azar: -0,22 en el Hulk 1x02, 78:36, antes de «Hold on, Mel»)."""
    eg, ed = envolvente_voz(va, t0, t1), envolvente_voz(vd, t0, t1)
    n = min(len(eg), len(ed))
    if n < 50 or eg[:n].std() < 1e-3 or ed[:n].std() < 1e-3:
        return False
    if nivel is not None and float(np.convolve(eg[:n], np.ones(10) / 10, mode="valid").max()) < nivel - PAUSA_VOZ:
        return False
    return float(np.corrcoef(eg[:n], ed[:n])[0, 1]) < JUNTA_DIALOGO


JUNTA_PAUSA = 1.5           # s que se busca, desde el borde de la frase, la pausa de cada voz (sin ella, no se mueve)
JUNTA_PAUSA_RAW = 0.5       # s de pausa que acaba una frase del original (entre «mind,» y «wasn't he?» había 0,2, y
                            # entre «I» y «think», 0,3: con eso el relleno se quedaba el «I» de la frase que se mueve)


def borde_de_frase(v, t, lado, minimo=0.0):
    """El borde de la frase de una voz (la guía o la doblada) cerca de t (s del doblaje), en una pausa de su banda de la
    voz (como en pausas_voz: PAUSA_VOZ dB por debajo de su percentil 90 de alrededor, en 0,1 s): con lado=-1, donde
    empieza (lo último de la pausa de antes), y con +1, donde acaba (lo primero de la de después). Cada voz tiene las
    suyas: el castellano empezaba 0,24 s después de la guía y acababa 0,3 s más tarde, y con una pausa de las dos juntas
    la frase castellana se quedaba sin el final («...va a doler. Aguan-») o la inglesa dejaba su «I» en el relleno.
    minimo: s que tiene que durar la pausa a la que se va (entre dos palabras también hay un respiro). None si a
    JUNTA_PAUSA s no hay pausa."""
    t0 = max(t - 3.0, 0.0)
    e = envolvente_voz(v, t0, t + 3.0)
    if len(e) < 100:
        return None
    m = np.convolve(e, np.ones(10) / 10, mode="same")
    i, lim = min(max(int(round((t - t0) * 100)), 0), len(m) - 1), int(JUNTA_PAUSA * 100)

    def con(pausa):
        paso = 1 if (lado < 0) == bool(pausa[i]) else -1  # (hacia la frase dentro de la pausa; hacia la pausa, si no)
        j = i
        if pausa[i]:
            while 0 <= j + paso < len(m) and pausa[j + paso] and abs(j + paso - i) <= lim:
                j += paso
        else:
            while True:
                while 0 <= j + paso < len(m) and not pausa[j] and abs(j + paso - i) <= lim:
                    j += paso
                if not pausa[j]:
                    return None
                p0_, p1_ = j, j                 # (la pausa entera: si es un respiro, se sigue)
                while p0_ > 0 and pausa[p0_ - 1]:
                    p0_ -= 1
                while p1_ + 1 < len(m) and pausa[p1_ + 1]:
                    p1_ += 1
                if p1_ - p0_ + 1 >= minimo * 100:
                    break
                j = p1_ + 1 if paso > 0 else p0_ - 1
                if not 0 <= j < len(m) or abs(j - i) > lim:
                    return None
        return t0 + j / 100
    # una pausa clara; y si no la hay (con música debajo, la voz apenas baja entre frases), lo más callado de alrededor, a
    # 3 dB de lo más bajo (el castellano del Hulk 1x02, 47:41, no bajaba de -28,3 dB y la pausa clara era -27,7). Solo si
    # no: lo más callado cae también dentro de una palabra («aguan-ta», 78:41)
    clara = con(m < np.percentile(m, 90) - PAUSA_VOZ)
    return clara if clara is not None else con(m < float(m[max(i - lim, 0):i + lim + 1].min()) + 3.0)


def confirmado_en_borde(a, b, va, vb, s, k, hacia):
    """Lo primero (hacia=+1, desde el principio del tramo s) o lo último (hacia=-1, desde su final) que confirma el tramo
    s en su sitio, en JUNTA_MIRA s: donde encaja el audio (JUNTA_BUENA; afinado por el sonido, borde_por_sonido: la
    ventana que encaja puede empezar con algo que no) o la voz (JUNTA_CONFIRMA). None si nada."""
    t0, t1 = (s[0], min(s[1], s[0] + JUNTA_MIRA)) if hacia > 0 else (max(s[0], s[1] - JUNTA_MIRA), s[1])
    largo, (lv, pv) = JUNTA_VENTANA[0], JUNTA_VOZ_VENTANA
    hay = [(t, t + largo) for t, f in encaje_ventanas(a, b, t0, t1, s[2], k) if f >= JUNTA_BUENA]
    if hay:
        x0, x1 = hay[0] if hacia > 0 else hay[-1]
        x = borde_por_sonido(a, b, (x0 + x1) / 2, s[2], k, -hacia)
        if x0 - 0.5 <= x <= x1 + 0.5:       # (la primera, o la última, desde donde encaja de verdad)
            if hacia > 0:
                hay[0] = (x, x1)
            else:
                hay[-1] = (x0, x)
    for u in np.arange(t0, t1 - lv + 1e-6, pv):
        r = voz_en_desfases(va, vb, float(u), s[2], k, busca=0.3)
        if r is not None and float(r[1].max()) >= JUNTA_CONFIRMA:
            hay.append((float(u) + lv / 2, float(u) + lv / 2))     # (encaja si encaja más de la mitad: desde su centro)
    if not hay:
        return None
    return min(x[0] for x in hay) if hacia > 0 else max(x[1] for x in hay)


class MonoAlCortar:
    """Los dos canales de z sumados, trozo a trozo al cortarlo (una película entera en mono a AR son cientos de MB)."""
    def __init__(self, z):
        self.z = z

    def __len__(self):
        return len(self.z)

    def __getitem__(self, trozo):
        x = self.z[trozo]
        return x[:, 0] + x[:, 1] if x.ndim == 2 else x


def frases_junto_a_saltos(segs, entre, k, a, b, va, vb, cambios, calibracion, p, vd=None):
    """Las frases junto a un salto entre dos tramos que la voz de la guía pone en otro sitio (JUNTA_*). a, b: las
    señales del audio (las de audio_confirma); va, vb: la guía y el original en mono a AR (con su voz); vd: la pista
    doblada en mono a AR, para que los bordes de la frase caigan también en sus pausas (o None). Devuelve
    (tramos, entre, lo que no se coloca [(desde, hasta) del doblaje: su sitio va con el original], los saltos que pone
    esto [el final del tramo de antes de cada uno: van ahí mismo, que nada los mueva], avisos)."""
    segs = [list(s) for s in segs]
    saltos = {segs[i][1]: v for i, v in entre.items()}
    fuera, fijos, avisos = [], [], []
    largo = JUNTA_VENTANA[0]
    i = 0
    while i < len(segs) - 1:
        A, B = segs[i], segs[i + 1]
        for hacia in (+1, -1):          # el final de A (la frase va más tarde) o el principio de B (más pronto)
            s, otro = (A, B) if hacia > 0 else (B, A)
            t0, t1 = (max(s[0], s[1] - JUNTA_MIRA), s[1]) if hacia > 0 else (s[0], min(s[1], s[0] + JUNTA_MIRA))
            w = encaje_ventanas(a, b, t0, t1, s[2], k)
            w = w[::-1] if hacia > 0 else w                 # (desde el salto hacia dentro del tramo)
            n = next((x for x, (_, f) in enumerate(w) if f >= JUNTA_BUENA), len(w))
            malas, resto = w[:n], w[n:n + 2 * JUNTA_BUENAS]
            if sum(f < JUNTA_MALA for _, f in malas) < JUNTA_MALAS or \
                    sum(f >= JUNTA_BUENA for _, f in resto) < JUNTA_BUENAS:
                continue
            # (lo que no encaja, del salto a lo que sí, con 1 s más hacia dentro: la frase puede empezar ahí)
            m0, m1 = (malas[-1][0] - 1.0, s[1]) if hacia > 0 else (s[0], malas[-1][0] + largo + 1.0)
            r = frase_por_la_voz(va, vb, max(m0, s[0]), min(m1, s[1]), s[2], k, hacia)
            if r is None:
                continue
            Lw, u0, u1, v, aqui = r
            # la frase: lo que ponen ahí las ventanas de la voz, sin entrar en lo que su sonido encaja en su sitio ni pasar
            # de donde deja de encajar con el desfase nuevo (borde_por_sonido, si la onda lo dice), con los bordes en las
            # pausas de las dos voces. Sin diálogo (la música o los efectos que las dos pistas comparten: con_dialogo),
            # no se mueve
            if vd is None:
                continue
            # (dentro de las ventanas, de donde sube la voz de la guía a donde baja, a 6 dB de lo más fuerte: una ventana
            # encaja con la frase al final de ella, y empezaba hasta 2 s antes de que se hablara; lo de en medio pisaba el
            # final de la frase inglesa del relleno de antes: Hulk 1x02, 76:12, «Your son was old enough to make...»)
            ev = envolvente_voz(va, u0, u1)
            v0, v1 = u0, u1
            if len(ev) >= 50:
                sv = np.convolve(ev, np.ones(10) / 10, mode="same")
                fuerte = np.flatnonzero(sv >= np.percentile(sv, 90) - 6.0)
                v0, v1 = u0 + fuerte[0] / 100, u0 + (fuerte[-1] + 1) / 100
            if hacia > 0:
                b0 = max(borde_por_sonido(a, b, malas[-1][0] + largo / 2, s[2], k, +1), v0)
                b1 = borde_por_sonido(a, b, u1 - 0.5, Lw, k, +1)
                b1 = min(b1, v1) if b1 != u1 - 0.5 else v1
            else:
                b1 = min(borde_por_sonido(a, b, malas[-1][0] + largo / 2, s[2], k, -1), v1)
                b0 = borde_por_sonido(a, b, u0 + 0.5, Lw, k, -1)
                b0 = max(b0, v0) if b0 != u0 + 0.5 else v0
            # (cada voz entera: desde donde empieza la primera hasta donde acaba la última, borde_de_frase; sin pasar del
            # tramo, que lo de fuera ya no es de esta frase)
            ini = [borde_de_frase(x, b0, -1) for x in (va, vd)]
            fin = [borde_de_frase(x, b1, +1) for x in (va, vd)]
            if None in ini or None in fin:
                continue
            ini, fin = min(ini), max(fin)
            if ini < s[0] + (1.0 if hacia > 0 else 0.0) or fin > s[1] - (0.0 if hacia > 0 else 1.0):
                continue
            # (lo que el original dice justo donde empieza o acaba lo que se mueve, y el doblaje no tiene —una frase que
            # quitó el montaje de la tele—, no se pisa: empieza después, o acaba antes, si lo que se deja del doblaje no es
            # diálogo; Hulk 1x02, 76:12: «Your son was old enough to make up his own mind, wasn't he?» se quedaba en
            # «...make», tapado por la música de antes de «Hold on, Mel»)
            ef = envolvente_voz(va, ini, fin)
            nivel = float(np.convolve(ef, np.ones(10) / 10, mode="valid").max()) if len(ef) >= 10 else None
            d0 = ini * (1 + k) + Lw
            r_ = borde_de_frase(vb, d0, +1, JUNTA_PAUSA_RAW)
            if r_ is not None and r_ > d0 + 0.05:
                x = (r_ - Lw) / (1 + k)
                if x < fin - 1.0 and not con_dialogo(va, vd, ini, x, nivel):
                    ini = x
            d1 = fin * (1 + k) + Lw
            r_ = borde_de_frase(vb, d1, -1, JUNTA_PAUSA_RAW)
            if r_ is not None and r_ < d1 - 0.05:
                x = (r_ - Lw) / (1 + k)
                if x > ini + 1.0 and not con_dialogo(va, vd, x, fin, nivel):
                    fin = x
            if fin - ini < 1.0 or not con_dialogo(va, vd, ini, fin):
                continue                # (no se habla: es la música o los efectos, que las dos pistas comparten)
            q = confirmado_en_borde(a, b, va, vb, otro, k, hacia)
            if q is None:
                continue
            d0, d1 = ini * (1 + k) + Lw, fin * (1 + k) + Lw
            conf = q * (1 + k) + otro[2]
            if (d1 > conf) if hacia > 0 else (d0 < conf):
                continue                # (pisaría lo que el otro tramo sí confirma)
            R = (Lw - otro[2]) * hacia  # (lo que sobra del doblaje entre la frase y lo confirmado del otro tramo)
            if R > 0 and ((q - R / (1 + k) < fin - 1e-6) if hacia > 0 else (q + R / (1 + k) > ini + 1e-6)):
                continue                # (el recorte se comería el final o el principio de la frase)
            saltos.pop(A[1], None)
            if hacia > 0:
                e = q - R / (1 + k) if R > 0 else fin
                nuevo = [ini, e, Lw]
                if (e if R > 0 else q) - fin > 0.05:
                    fuera.append((fin, e if R > 0 else q))
                A[1], B[0] = ini, q
                saltos[ini] = (ini, ini, cambios, calibracion, (ini, ini))
                saltos[e] = (e, q, cambios, calibracion) if R > 0 else (e, e, cambios, calibracion, (e, q))
                fijos += [ini, e]
            else:
                e = q + R / (1 + k) if R > 0 else ini
                nuevo = [e, fin, Lw]
                if ini - (e if R > 0 else q) > 0.05:
                    fuera.append((e if R > 0 else q, ini))
                A[1], B[0] = q, fin
                saltos[q] = (q, e, cambios, calibracion) if R > 0 else (q, q, cambios, calibracion, (q, ini))
                saltos[fin] = (fin, fin, cambios, calibracion, (fin, fin))
                fijos += [q, fin]
            segs.insert(i + 1, nuevo)
            p(f"Frase junto a un salto: {mmss(ini)}-{mmss(fin)} del doblaje va en {mmss(d0)} del original "
              f"({Lw:+.2f} s; la voz de la guía la pone ahí, {v:.2f}, y en su sitio {aqui:.2f}: el montaje del doblaje "
              "la movió); donde iba, el audio original")
            avisos.append(f"{mmss(ini)}-{mmss(fin)} del doblaje: frase junto a un salto que va donde la pone la voz de "
                          f"la guía ({mmss(d0)} del original, {Lw:+.2f} s), no donde la ponía su tramo; conviene "
                          "comprobarlo")
            i += 1                      # (el tramo nuevo ya está mirado)
            break
        i += 1
    return segs, {i: saltos[s[1]] for i, s in enumerate(segs[:-1]) if s[1] in saltos}, fuera, fijos, avisos


# Un salto que pone la imagen entre dos cambios de plano del doblaje (el último que encaja con el tramo de antes y el
# primero que encaja con el de después) se cortaba en el silencio más largo de entre los dos. En El último superviviente
# 1x02 (8:57), de 8:59,4 a 9:03,6 del doblaje: su montaje salta a mitad de plano en 9:02,16 (un cambio de plano que no
# encaja con ninguno de los dos desfases), justo al acabar «El único problema que tengo es cómo bajar»; cortar en otro
# sitio de esos 4 s pone castellano con la escena que no es. Si al doblaje no le sobra nada ahí (le falta metraje o es
# un bloque en otro orden), el salto es un punto: plano a plano con la imagen (etiqueta_plano, como bordes_con_imagen),
# entre el último plano de lo de antes y el primero de lo de después, si los hay y van en orden; si entre ellos queda
# algún plano que no se parece a ninguno, el salto va en el silencio de ahí, como antes. Al montar, ahí mismo (hasta
# la 1.4.20 se movía para no partir la frase que lo cruzara). Si al doblaje le sobra algo, no: eso tiene que caber
# entre los dos
SALTO_PLANOS_MIN = 1.0       # s: los saltos más pequeños, en el silencio (la imagen apenas distingue los dos desfases)
# Y dentro de un plano, fotograma a fotograma (1.4.21): midiendo con la imagen, un hueco a mitad de plano (sin cambio de
# plano en el original a ninguno de sus lados, que empalme_video no ve) se cortaba en el silencio más largo de entre los
# cambios de plano de al lado, de 0,14 a 2,1 s antes o después del empalme, y lo de entre los dos sitios sonaba al otro
# lado del relleno (el usuario, en la escucha de los rellenos: «se llega a oír parte de una frase anterior del
# narrador»). Cada fotograma del doblaje, frente al del original con cada desfase: hasta el empalme se parece al del
# primero mucho más que al del segundo, y desde él al revés (en 17 empalmes de 9 series, junto al empalme, de 0,43 a
# 0,95 con el suyo y de 0,32 a 0,92 más que con el otro; todos en su fotograma). Si la imagen no lo dice así (oscura,
# fija o igual con los dos desfases), como antes
EMPALME_PARECIDO = 0.35      # parecido medio (imagen y movimiento) de los fotogramas junto al empalme con su desfase...
EMPALME_SOBRE = 0.25         # ...y sobre el del otro desfase
EMPALME_JUNTO = 6            # fotogramas de cada lado que lo tienen que decir
EMPALME_MARGEN = 0.5         # s que se miran más allá de los dos cambios de plano de al lado...
EMPALME_BUSCA = 3.0          # ...o, midiendo con la imagen, hasta esto, si todo lo de en medio lo dice igual: tras los
                             # destellos de la cabecera de Becker 1x02 el salto iba en un cambio de plano que encajaba por
                             # casualidad con los dos desfases, 2,1 s antes del empalme


def empalme_por_fotogramas(R, lo, hi, La, Lb, k, desde=None, hasta=None):
    """El instante (s del doblaje, en el tiempo de su imagen) en que empieza su primer fotograma con el desfase Lb tras
    los del desfase La, entre lo y hi: donde más se parecen los de antes al original con La y los de después con Lb.
    Se busca entre desde y hasta (por omisión, EMPALME_MARGEN más allá de lo y hi); fuera de lo y hi solo vale si todo
    lo de en medio va claro con su lado. None si junto a él la imagen no lo dice claro (EMPALME_PARECIDO,
    EMPALME_SOBRE). R: rasgos_de."""
    td, xd = R["md"]
    to, xo = R["mo"]
    desde = lo - EMPALME_MARGEN if desde is None else desde
    hasta = hi + EMPALME_MARGEN if hasta is None else hasta
    i0, i1 = np.searchsorted(td, [desde, hasta])
    i0 = max(int(i0), 1)
    if i1 - i0 < 2 * EMPALME_JUNTO + 2:
        return None
    t = np.asarray(td[i0:i1], np.float64)
    ya, yb = t * (1 + k) + La, t * (1 + k) + Lb
    j0 = max(1, int(np.searchsorted(to, min(ya[0], yb[0]) - 0.3)))
    j1 = int(np.searchsorted(to, max(ya[-1], yb[-1]) + 0.3))
    if j1 - j0 < 2 * EMPALME_JUNTO:
        return None
    # (cada trozo con el fotograma de antes: el movimiento del primero, frente a él)
    Id, Md = (np.asarray(z[1:], np.float32) for z in rasgos_imagen(xd[i0 - 1:i1], R["zd"], t=td[i0 - 1:i1]))
    Io, Mo = (np.asarray(z[1:], np.float32) for z in rasgos_imagen(xo[j0 - 1:j1], R["zo"], t=to[j0 - 1:j1]))
    tt = np.asarray(to[j0:j1], np.float64)

    def cerca(y):
        j = np.clip(np.searchsorted(tt, y), 1, len(tt) - 1)
        return np.where(np.abs(tt[j - 1] - y) < np.abs(tt[j] - y), j - 1, j)
    ja, jb = cerca(ya), cerca(yb)
    ia, ib = (Id * Io[ja]).sum(1), (Id * Io[jb]).sum(1)
    qd_, qo_ = quietos(Md), quietos(Mo)
    sa = parecido_par(ia, (Md * Mo[ja]).sum(1), qd_, qo_[ja])
    sb = parecido_par(ib, (Md * Mo[jb]).sum(1), qd_, qo_[jb])
    # el punto, con la imagen sola: el movimiento del primer fotograma de después es el propio salto, y si es un cambio
    # de plano se parece al del original con el primer desfase, que ahí también cambia de plano (iba un fotograma tarde
    # en Crash Canyon 1x01). Lo claro que es, con los dos y sin ese fotograma
    s = int(np.argmax(np.concatenate([[0.0], np.cumsum(ia - ib)])))
    if not EMPALME_JUNTO <= s <= len(t) - EMPALME_JUNTO - 1:
        return None

    def claro(a, b, de_a):
        x, y = (sa[a:b], sb[a:b]) if de_a else (sb[a:b], sa[a:b])
        return len(x) > 0 and x.mean() >= EMPALME_PARECIDO and (x - y).mean() >= EMPALME_SOBRE
    T = float(t[s])
    if not (claro(s - EMPALME_JUNTO, s, True) and claro(s + 1, s + 1 + EMPALME_JUNTO, False)):
        return None
    if T > hi + 0.05 and not claro(int(np.searchsorted(t, hi)), s, True):
        return None
    if T < lo - 0.05 and not claro(s + 1, int(np.searchsorted(t, lo)), False):
        return None
    return T


def empalmes_con_imagen(segs, L, k, R, p=print):
    """Los empalmes con lo que le falta al doblaje (el desfase sube SALTO_PLANOS_MIN o más de un tramo al siguiente)
    que la imagen pone en un fotograma (empalme_por_fotogramas, hasta EMPALME_BUSCA más allá de los cambios de plano de
    al lado y dentro de los dos tramos): [(instante, desfase de antes, el de después)]. Si va fuera de esos cambios de
    plano, los tramos acaban y empiezan ahí."""
    out = []
    for i in range(len(segs) - 1):
        if L[i + 1] - L[i] < SALTO_PLANOS_MIN:
            continue
        lo, hi = segs[i][1], segs[i + 1][0]
        T = empalme_por_fotogramas(R, lo, hi, L[i], L[i + 1], k, max(segs[i][0], lo - EMPALME_BUSCA),
                                   min(segs[i + 1][1], hi + EMPALME_BUSCA))
        if T is None:
            continue
        if not lo - 0.05 <= T <= hi + 0.05:
            p(f"Salto de {L[i + 1] - L[i]:.2f} s en {mmss(lo)}" + (f"-{mmss(hi)}" if hi - lo > 0.05 else "") +
              f" del doblaje: la imagen, fotograma a fotograma, lo pone en {mmss(T)}")
            segs[i][1] = segs[i + 1][0] = T
        out.append((T, L[i], L[i + 1]))
    return out


def empalme_de(empalmes, lo, hi, La, Lb):
    """El de empalmes (empalmes_con_imagen) que va entre lo y hi con esos desfases, o None."""
    return next((T for T, a, b in empalmes if lo - 0.1 <= T <= hi + 0.1 and abs(a - La) < 0.1 and abs(b - Lb) < 0.1),
                None)


def salto_plano_a_plano(segs, entre, k, cambios, imagen, dur, p):
    """Los saltos de entre ({índice: (desde, hasta, cambios, calibración)}, en el tiempo del sonido) que van en un punto,
    con la imagen plano a plano (en el tiempo de la imagen: el del sonido más la calibración). Devuelve (tramos, entre):
    los de un punto, (T, T, cambios, calibración, (desde, hasta) de antes)."""
    tm, sm, te, se = cambios
    ev, _ = sin_destellos(tm[sm > 0.3])
    unicos = ev[np.concatenate([[True], np.diff(ev) > 0.06])] if len(ev) else ev
    segs, L = [list(s) for s in segs], [s[2] for s in segs]
    R, out = None, dict(entre)
    for i, v in sorted(entre.items()):
        lo, hi, c = v[0], v[1], (v[3] if len(v) > 3 else 0.0)
        s = salto_a_cortar(segs, L, dur, i)
        if hi - lo < 0.2 or abs(L[i + 1] - L[i]) < SALTO_PLANOS_MIN or (s is not None and s < 0):
            continue
        if R is None:
            R = rasgos_de(imagen)
        bordes = planos_de(lo + c, hi + c, unicos)
        planos = [(s0, s1, etiqueta_plano(R, s0, s1, [L[i] - c, L[i + 1] - c], k)) for s0, s1 in zip(bordes, bordes[1:])]
        de_a, de_b = [q for q in planos if q[2] == 0], [q for q in planos if q[2] == 1]
        fin_a = max([q[1] for q in de_a] + [lo + c])
        ini_b = min([q[0] for q in de_b] + [hi + c])
        if fin_a > ini_b + 1e-6:
            continue                    # (planos de los dos en desorden: no se sabe)
        # (entre el último plano de lo de antes y el primero de lo de después, fotograma a fotograma: un empalme a
        # mitad de plano)
        T = empalme_por_fotogramas(R, fin_a, ini_b, L[i] - c, L[i + 1] - c, k) if ini_b - fin_a > 1e-6 else None
        if T is not None and not fin_a - 0.05 <= T <= ini_b + 0.05:
            T = None                    # (no dentro de un plano que ya es de un lado)
        if T is not None:
            fin_a = ini_b = T
        elif not de_a and not de_b:
            continue                    # (la imagen no dice nada)
        fin_a, ini_b = fin_a - c, ini_b - c
        if ini_b - fin_a > 1e-6:
            if fin_a - lo > 0.05 or hi - ini_b > 0.05:
                out[i] = (fin_a, ini_b, v[2], c)
                p(f"Salto entre {mmss(lo)} y {mmss(hi)} del doblaje: plano a plano con la imagen, entre {mmss(fin_a)} y "
                  f"{mmss(ini_b)}")
            continue
        out[i] = (fin_a, fin_a, v[2], c, (lo, hi))
        segs[i][1] = segs[i + 1][0] = fin_a
        p(f"Salto entre {mmss(lo)} y {mmss(hi)} del doblaje: " + (
            f"fotograma a fotograma con la imagen, en {mmss(fin_a)} (a mitad de plano)" if T is not None else
            f"plano a plano con la imagen, en {mmss(fin_a)} ({len(de_a)} plano(s) con lo de antes y {len(de_b)} con lo "
            "de después)"))
    return segs, out


def frase_entera_en(es, fs, T, lo, hi, La, Lb, sitio, k, palabras=None):
    """Dónde cortar en T (s del doblaje; de un lado va con el desfase La y del otro con Lb) sin partir la frase del
    doblaje que lo cruce: donde acaba o donde empieza (pausa_frase), lo que quede más cerca, sin salir de (lo, hi) ni
    hacer que lo que se alarga pise en el original lo que ocupan los demás tramos (sitio: [(desde, hasta)] en el
    original); T si cae en una pausa o si no hay ninguna a mano. palabras (palabras_doblaje): si eso aún parte una frase
    según Whisper (corta_frase; 1x01, 32:08 del doblaje: «Mientras la noche se acerca, | mi día...», en una pausa de
    0,22 s), T o el otro sitio si no la parten, o el final de frase de Whisper más cerca dentro de lo que se puede mover.
    Devuelve (dónde, parte una frase)."""
    ra, rb = T * (1 + k) + La, T * (1 + k) + Lb      # (dónde acaba uno y empieza el otro en el original)
    # lo de antes se puede alargar hasta lo primero que haya después de ra en el original, y lo de después echar atrás
    # hasta lo último que haya antes de rb (si al doblaje le falta metraje, entre los dos hay sitio: el que se rellena)
    tras_a = [max(x, ra) for x, y in sitio if y > ra + 1e-3] + ([rb] if rb >= ra else [])
    ante_b = [min(y, rb) for x, y in sitio if x < rb - 1e-3] + ([ra] if rb >= ra else [])
    libre_a, libre_b = min(tras_a, default=np.inf) - ra, rb - max(ante_b, default=-np.inf)
    hasta = min(hi, T + max(libre_a - 0.05, 0.0) / (1 + k))
    desde = max(lo, T - max(libre_b - 0.05, 0.0) / (1 + k))
    movidos = [x for x in (pausa_frase(es, fs, T, 1, hasta), pausa_frase(es, fs, T, -1, desde)) if abs(x - T) > 0.005]
    nT = min(movidos, key=lambda x: abs(x - T)) if movidos else T
    if palabras is None:
        return nT, False
    ws = palabras(max(0.0, desde - FRASE_CONTEXTO), hasta + FRASE_CONTEXTO)
    corta = lambda t: corta_frase(ws, t, max([b - a for a, b in pausas_voz(es, fs, t - 0.01, t + 0.01)
                                              if a <= t <= b] + [0.0])) is not None
    if not corta(nT):
        return nT, False
    fronteras = [(w[2] + w2[1]) / 2 for n, (w, w2) in enumerate(zip(ws, ws[1:]))
                 if fin_de_frase([x[0] for x in ws[max(0, n + 1 - PUNTUA_LADO):n + 1]],
                                 [x[0] for x in ws[n + 1:n + 1 + PUNTUA_LADO]], w2[1] - w[2])]
    otros = [x for x in sorted({T, *movidos}, key=lambda x: abs(x - T)) if x != nT] + \
            sorted((x for x in fronteras if desde <= x <= hasta), key=lambda x: abs(x - T))
    return next(((x, False) for x in otros if not corta(x)), (nT, True))

# Las frases, enteras también donde se empalma con el original (pedido del usuario, 18-11-2026). El corte que empalma
# con lo que le falta al doblaje se movía hasta donde acaba o empieza la frase castellana que lo cruzara; desde la
# 1.4.21, no (va en su sitio: ver sincronizar). En el relleno, la frase del original que cruce su principio o su final
# (hasta RELLENO_FRASE s) va sin voz (montar) si su lateral lleva el fondo (LATERAL_FONDO): media frase inglesa cortada
# contra el castellano (El último superviviente 1x02, 9:10: «I've abseiled into the...» y luego la pausa con que empieza
# la escena castellana)
RELLENO_FRASE = 4.0          # s
# Qué es voz: las pausas de la banda de la voz (pausa_frase) también las hacen la música y los efectos, y en el episodio
# quitaban 2-3 s de música donde no se habla (31:28-31:35, 37:49-37:55 del original). Con la lateral sin diálogo, la voz
# es lo que en esa banda suena en el centro y no en la lateral: allí, hablando, el centro 18-60 dB por encima; con
# música o efectos solos, de -9 a +12,7 (su percentil 25, de 0,8 a 3,4). Cuánto depende de la mezcla: en la prueba
# frase_en_relleno, con la música de la lateral más fuerte que la voz, el percentil 25 es -9,9 y hablando, de 0 a +10.
# Vale lo que pase VOZ_CENTRO_SOBRE de su percentil 25 (lo de solo música y efectos), y con VOZ_CENTRO_DB siempre vale
VOZ_CENTRO_SOBRE = 10.0      # dB del centro (L+R) sobre la lateral (L-R) en la banda de la voz, más que lo normal ahí
VOZ_CENTRO_DB = 16.0         # dB: con esto o más, voz aunque lo normal ahí esté más alto
VOZ_CENTRO_MIN = -60.0       # dBFS: más flojo no cuenta (casi silencio)
VOZ_MARGEN = 0.15            # s alrededor de lo que es voz
FRASE_COLA = 0.25            # s: a una frase que solo cruza el borde esto, la del original se deja entera
# Y antes que dejarla sin voz, entera si cabe: donde al otro lado el castellano calla, el relleno se alarga sobre él
# hasta que acabe la frase del original (El último superviviente 1x02, 9:29,8: el relleno acababa en «...lead me to a
# river and», y el castellano no vuelve a hablar hasta el 9:37,6; el usuario: «da tiempo de sobra para que diga la frase
# y lo empalmes con el castellano»). Una pausa de menos de FRASE_HUECO no acaba la frase: ahí, 0,45 s antes de «back
# to civilization»
FRASE_HUECO = 0.6            # s
RELLENO_ALARGA = 4.0         # s que se alarga un relleno, como mucho, sobre el castellano que calla...
CALLA_ADEMAS = 1.0           # ...si calla también esto más allá: si no, lo que viene es la frase castellana que
                             # traduce esa (9:11,4: «I've abseiled into the middle of the Moab Desert» y, 0,1-0,2 s
                             # después de donde acabaría, «Me han dejado en medio del desierto de Moab»: dos veces y
                             # pegadas; allí, sin voz)


def frase_que_cruza(hablan, t, lejos=8.0):
    """La frase de hablan (voz_en_centro, 100 por segundo) que cruza t, (desde, hasta) en s: tramas con voz con pausas
    de menos de FRASE_HUECO s entre ellas, con t dentro (en una o en una pausa así entre dos), hasta `lejos` s de t;
    None si t cae en una pausa más larga, si no hay voz cerca o si es casi nada (menos de 0,1 s con voz)."""
    v = np.where(hablan)[0]
    k, H = int(round(t * 100)), int(round(FRASE_HUECO * 100))
    i = int(np.searchsorted(v, k))
    if i == 0 or i >= len(v) or v[i] - v[i - 1] > H:
        return None
    j0, j1 = i - 1, i
    while j0 > 0 and v[j0] - v[j0 - 1] <= H and k - v[j0 - 1] <= lejos * 100:
        j0 -= 1
    while j1 < len(v) - 1 and v[j1 + 1] - v[j1] <= H and v[j1 + 1] - k <= lejos * 100:
        j1 += 1
    return (v[j0] / 100, (v[j1] + 1) / 100) if j1 - j0 + 1 >= 10 else None


def frase_de_palabras(ws, t, lejos=8.0):
    """La frase de Whisper (ws: [(palabra, inicio, fin)], en s) que cruza t: (desde, hasta) en s; None si t cae entre
    dos frases (fin_de_frase) o lejos de toda palabra. Con el mismo criterio que el castellano: con la voz por el centro
    (frase_que_cruza), un narrador que casi no para juntaba varias frases en una de 15 s, que no cabía «sin voz» y se
    oía cortada contra el castellano (1x01, 15:45,05 del original: «...where badgers have been | burrowing around»)."""
    pal = [w[0] for w in ws]
    # (entre la palabra i y la siguiente acaba una frase; una pausa de 2 s o más, siempre)
    corte = lambda i: ws[i + 1][1] - ws[i][2] >= 2.0 or fin_de_frase(pal[:i + 1], pal[i + 1:], ws[i + 1][1] - ws[i][2])
    antes = [n for n, w in enumerate(ws) if w[1] < t]
    if not antes or antes[-1] + 1 >= len(ws) and ws[antes[-1]][2] <= t:
        return None
    k = antes[-1]
    if ws[k][2] <= t and corte(k):          # (entre dos palabras, la k y la siguiente, donde acaba una frase)
        return None
    j = k
    while j > 0 and not corte(j - 1) and t - ws[j - 1][1] <= lejos:
        j -= 1
    while k + 1 < len(ws) and not corte(k) and ws[k + 1][2] - t <= lejos:
        k += 1
    return ws[j][1], ws[k][2]


def frases_de_palabras(ws):
    """Las frases de Whisper (ws: [(palabra, inicio, fin)], en s): [(desde, hasta, texto)], partidas como en
    frase_de_palabras (fin_de_frase, o una pausa de 2 s o más)."""
    pal, out, i0 = [w[0] for w in ws], [], 0
    for i in range(len(ws)):
        if i + 1 == len(ws) or ws[i + 1][1] - ws[i][2] >= 2.0 or \
                fin_de_frase(pal[max(0, i + 1 - PUNTUA_LADO):i + 1], pal[i + 1:i + 1 + PUNTUA_LADO], ws[i + 1][1] - ws[i][2]):
            out.append((ws[i0][1], ws[i][2], " ".join(pal[i0:i + 1])))
            i0 = i + 1
    return out


ABREVIATURAS = {"dr", "mr", "mrs", "ms", "st", "jr", "sr", "prof", "mt", "ft", "vs", "lt", "sgt", "gen", "col", "capt",
                "sra", "srta", "dra", "ud", "uds", "etc"}


def pausas_de_frase(f, ws, voz=None):
    """Dónde acaba una frase dentro de f ((desde, hasta, texto), de frases_de_palabras, que puede juntar varias: Whisper
    puntúa distinto según lo que oye): entre dos palabras (ws: [(palabra, inicio, fin)], en s) con un punto, una
    interrogación o una exclamación en la primera (cierra_frase; la pausa sola no lo dice: dentro de una frase hay
    pausas de 0,8 s, «winners, [0,86 s] construction workers», y entre dos, de 0,5 s). Donde acaba y vuelve la voz, por
    la pausa más larga de voz (bool cada 10 ms desde el s 0, True donde se habla; Whisper alarga las palabras sobre las
    pausas), si dura PAUSA_FRASE s o más. Devuelve [(donde acaba la voz antes, donde vuelve, el texto de antes, el de
    después)], solo donde las dos quedan enteras: dentro de f (no en sus bordes: «...each other. | Then», con «Then»
    al final de f) y sin abreviaturas («a Dr. | M.»)."""
    ws = [w for w in ws if f[0] - 0.3 <= (w[1] + w[2]) / 2 <= f[1] + 0.3]
    out = []
    for q in range(len(ws) - 1):
        w, w2 = ws[q], ws[q + 1]
        letras = re.sub(r"[^a-z]", "", w[0].lower())
        if not cierra_frase(w[0]) or letras in ABREVIATURAS or len(letras) < 2 or \
                (w[1] + w[2]) / 2 < f[0] or (w2[1] + w2[2]) / 2 > f[1] or w2[1] > f[1] - 0.1:
            continue
        fin, ini = w[2], w2[1]
        if voz is not None:
            # (la pausa más larga de la voz que empieza entre los centros de las dos palabras; puede acabar dentro de la
            # segunda, que Whisper alarga hacia atrás sobre la pausa: Invasion, 1997, Parte 2, 18:45, «left[9,04-9,44]
            # if[9,44-9,92]», y «If» empieza 0,45 s después de «left.»)
            i0, i1 = max(int(round((w[1] + w[2]) * 50)), 0), max(int(round(w2[2] * 100)), 0)
            medio2 = int(round((w2[1] + w2[2]) * 50)) - i0
            tramo = np.r_[True, np.asarray(voz[i0:i1], bool), True].astype(np.int8)
            cambios = np.flatnonzero(np.diff(tramo))        # (por pares: donde empieza y donde acaba cada pausa)
            pausas_v = [(b_ - a_, a_, b_) for a_, b_ in zip(cambios[0::2], cambios[1::2]) if a_ <= medio2]
            if pausas_v:
                largo, a_, b_ = max(pausas_v)
                if largo >= PAUSA_FRASE * 100:
                    fin, ini = (i0 + a_) / 100, (i0 + b_) / 100
        out.append((fin, ini, " ".join(v[0] for v in ws[:q + 1]), " ".join(v[0] for v in ws[q + 1:])))
    return out


# Desde la 1.4.16, con Whisper, el empalme de un relleno con el castellano se decide por lo que se dice a cada lado, sin
# segundos fijos de silencio (empalme_con_frases). Invasion (1997), Parte 2: de 20 trozos de inglés «sin voz», en los 20
# la frase cabía en el silencio del castellano (lo impedía CALLA_ADEMAS: 1 s más de silencio, puesto para no oír dos
# veces una frase cuyo doblaje viene justo detrás, 1x02 9:11); y el inglés se cortaba entre dos frases de una
# conversación con el castellano aún callado. El usuario: «el programa debe ser capaz de realizar bien los empalmes, no
# guiándose por segundos establecidos; habrá momentos que suenen muy cerca, en ese caso, intentar mantener una
# sincronía, reducir el volumen, solapar audios, pero notándose lo menos posible»
EMPALME_POR_FRASES = True    # (False: como hasta la 1.4.15; para comparar en las pruebas)
EMPALME_HOLGURA = 0.1        # s entre la última voz de un idioma y la primera del otro
EMPALME_SEGUIDA = 1.5        # s como mucho entre dos frases del original para que la segunda siga la conversación
REESCUCHA_MARGENES = (0.5, 2.0)     # s alrededor de la frase que cruza al volver a escucharla, si junta dos
DUPLICA_HASTA = 6.0          # s del castellano desde el borde, como mucho, que se traducen para no oír una frase dos veces
EMPALME_PAUSA = 0.15       # s: una pausa así en la banda de la voz del castellano no es voz aunque Whisper alargue ahí
SOLAPE_MAX = 0.8             # s que el inglés puede seguir (o empezar) por debajo de la voz castellana, con los márgenes
                             # (VOZ_MARGEN, EMPALME_HOLGURA y los 0,1 s de las palabras de Whisper: las dos voces a la
                             # vez, hasta unos 0,45 s)...
SOLAPE_NIVEL = 0.35          # ...a este nivel (-9 dB), bajando hasta nada (o subiendo desde él cuando se va el castellano)
EMPALME_FUNDIDO = 0.08       # s del fundido del castellano en un empalme con solape
# Para no oír una frase dos veces: lo que dice el castellano al otro lado, traducido al inglés por Whisper, comparado
# con la frase del original por sus palabras con contenido
PALABRAS_VACIAS = set("""a an the and or but so to of in on at by for with from up down out off over into onto about
    as is are was were be been being am do does did have has had i you he she it we they me him her us them my your his
    its our their this that these those there here what which who whom whose when where why how not no yes oh ok okay
    all any some just very really can could will would shall should may might must got get gets go going gonna wanna
    let lets now then than too also only well right yeah hey uh um mm hmm one come""".split())


def palabras_con_contenido(texto):
    """Las palabras con contenido de un texto en inglés (en minúscula, sin las vacías y con la raíz tosca: sin la «s»
    del plural, ni «'s», «ing» o «ed» del final, ni la «e» que queda: «samples» y «sample», las dos «sampl»)."""
    out = set()
    for w in re.findall(r"[a-zA-Z']+", texto.lower()):
        w = w.strip("'")
        if w.endswith("'s"):
            w = w[:-2]
        if len(w) < 3 or w in PALABRAS_VACIAS or "'" in w:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                w = w[:-len(suf)]
                break
        if w.endswith("e") and len(w) > 3:
            w = w[:-1]
        out.add(w)
    return out


INTERJECCIONES = [set("yes yeah yep ok okay right alright sure fine".split()), set("no nope".split()),
                  set("go come let let's lets move hurry run".split()),
                  set("oh ow ah ouch wow hey god gosh damn jesus".split())]


def mismo_dicho(a, b):
    """¿Dicen lo mismo a (una frase del original) y b (lo que dice el doblaje, traducido al inglés)? Comparten al menos 2
    de sus palabras con contenido y el 40 % de las de la más corta (o la única, en una de una o dos). Una sin palabras
    con contenido («Yes.», «Okay.», «Let's go!») es la misma si lo primero que dice el doblaje tampoco las tiene y es
    de la misma clase (INTERJECCIONES) o comparten palabra («Sí.» -> «Yes.», «¡Vamos!» -> «Let's go!»: su doblaje, al
    lado; por las palabras con contenido no se veía; «No.» y «Ow! I'm sorry.», no)."""
    wa, wb = palabras_con_contenido(a), palabras_con_contenido(b)
    if not wa:
        primera = re.split(r"(?<=[.!?])\s+", b.strip())[0] if b.strip() else ""
        if not re.search(r"[a-zA-Z]{2}", primera) or palabras_con_contenido(primera):
            return False
        pa, pb = set(re.findall(r"[a-z']+", a.lower())), set(re.findall(r"[a-z']+", primera.lower()))
        return bool(pa & pb) or any(pa & g and pb & g for g in INTERJECCIONES)
    if not wb:
        return False
    n, m = len(wa & wb), min(len(wa), len(wb))
    return n >= max(1, round(0.4 * m)) and (n >= 2 or m <= 2)


# Y la frase del original que ya va dentro del relleno, pegada al castellano (pruebas con el final de Invasion, 1997,
# Parte 2, 22-11-2026: el usuario oyó «un par de diálogos que repite lo mismo en inglés y castellano»; en sus 198 bordes
# salieron dos, p. ej. 37:28, «...no queremos haceros daño. ¡Cállese!» y, empezando el relleno, «We want to work with
# him. Shut up!»). Solo se miraba al alargar el relleno; la que ya cae dentro sonaba siempre. Se le quita la voz (va su
# lateral, sin diálogo) si dice lo mismo que el castellano de al lado, con una comparación más exigente que al alargar
# (allí un falso «igual» solo deja de alargar; aquí quitaría inglés que no se repite): mismo_dicho_seguro
REPETIDA_CERCA = 3.0         # s del borde del relleno, como mucho, a los que empieza (o acaba) la frase del original
REPETIDA_LADO = 6.0          # s del castellano de al lado que se traducen para compararla


def mismo_dicho_seguro(a, b, junto="primera"):
    """Como mismo_dicho, pero sin dudas, para quitarle la voz a una frase del original (a) que dice lo que el doblaje
    (b, traducido) junto a ella: comparten todas las palabras con contenido de la más corta (o el 60 %, si son 3 o
    más), no una suelta («We want to work with him» y «we don't want to hurt you» solo comparten «want»). Sin palabras
    con contenido («Shut up!» sí tiene; «Yes.», «Come on!» no), solo si la frase del doblaje que va justo al lado
    (junto: "primera" si el doblaje va después, "ultima" si va antes) tampoco las tiene y es de la misma clase."""
    wa, wb = palabras_con_contenido(a), palabras_con_contenido(b)
    if not wa:
        frases = [x for x in re.split(r"(?<=[.!?])\s+", b.strip()) if x]
        lado = (frases[0] if junto == "primera" else frases[-1]) if frases else ""
        if not re.search(r"[a-zA-Z]{2}", lado) or palabras_con_contenido(lado):
            return False
        pa, pb = set(re.findall(r"[a-z']+", a.lower())), set(re.findall(r"[a-z']+", lado.lower()))
        return any(pa & g and pb & g for g in INTERJECCIONES)
    if not wb:
        return False
    n, m = len(wa & wb), min(len(wa), len(wb))
    return n >= 1 and (n == m or (n >= 3 and n >= 0.6 * m))


def traductor_doblaje(es, fs, idioma):
    """Lo que dice el doblaje entre dos instantes (s del doblaje), traducido al inglés por Whisper small (para ver si es
    el doblaje de una frase del original: mismo_dicho); guarda lo ya traducido."""
    lengua = (idioma or "es").split("-")[0].lower()
    hechos = {}

    def f(a, b):
        clave = (round(a, 2), round(b, 2))
        if clave not in hechos:
            i0, i1 = int(max(a, 0.0) * fs), int(min(b, len(es) / fs) * fs)
            texto = ""
            if i1 - i0 > fs // 2:
                segs, _ = forzados_vo.modelo_whisper("small").transcribe(
                    a_16k(es[i0:i1], fs), language=lengua, task="translate", beam_size=5, vad_filter=False,
                    condition_on_previous_text=False)
                texto = " ".join(s.text.strip() for s in segs if forzados_vo._vale(s))
            hechos[clave] = texto
        return hechos[clave]
    return f


def lateral_util(z):
    """¿z (estéreo) tiene lateral (L-R) de verdad? Por debajo de 0,1 de la mezcla es ruido de codificación (lo de
    siempre: la señal de análisis)."""
    if z is None or np.ndim(z) != 2 or z.shape[1] != 2 or not len(z):
        return False
    lat = float(np.mean((np.asarray(z[:, 0], np.float64) - z[:, 1]) ** 2))
    return lat / max(float(np.mean((np.asarray(z[:, 0], np.float64) + z[:, 1]) ** 2)), 1e-12) > 0.01


def voz_en_centro(x, fs):
    """Dónde se habla (100 veces por segundo, bool) en x (estéreo, unos segundos o más), si su lateral no lleva
    diálogo: en la banda de la voz, el centro por encima de la lateral VOZ_CENTRO_SOBRE dB más que en su percentil 25
    (o VOZ_CENTRO_DB), y por encima de VOZ_CENTRO_MIN."""
    sos = butter(4, (BANDA_VOZ[0], min(BANDA_VOZ[1], 0.45 * fs)), btype="band", fs=fs, output="sos")
    H, nv = fs // 100, []
    for s in ((x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2):
        y = sosfiltfilt(sos, np.asarray(s, np.float64))
        n = len(y) // H
        nv.append(uniform_filter1d(10 * np.log10((y[:n * H].reshape(n, H) ** 2).mean(1) + 1e-12), 5))
    exceso, suena = nv[0] - nv[1], nv[0] >= VOZ_CENTRO_MIN
    if not suena.any():
        return suena
    umbral = min(VOZ_CENTRO_DB, float(np.percentile(exceso[suena], 25)) + VOZ_CENTRO_SOBRE)
    return (exceso >= umbral) & suena


def se_habla(es, fs, t, cerca=0.1, alrededor=10.0):
    """¿Se habla (voz_en_centro, medido en ±alrededor s) en el doblaje a ±cerca s de t?"""
    i0 = max(0, int((t - alrededor) * fs))
    v = voz_en_centro(np.asarray(es[i0:int((t + alrededor) * fs)], np.float32), fs)
    j = int(round((t - i0 / fs) * 100))
    return bool(v[max(0, j - int(cerca * 100)):j + int(cerca * 100) + 1].any())




# Un corte que empalma con lo que le falta al doblaje va donde se mide (1.4.21). Hasta la 1.4.20 se movía siempre hasta
# donde acaba o empieza la frase castellana que lo cruzara, y con la medida bien hecha lo de entre los dos sitios iba
# al otro lado del relleno, fuera de su sitio (en la escucha del usuario partía «importa»). Pero donde a los dos lados
# se habla fuerte, el sonido no ve el empalme (en la prueba empalme_solape la medida caía 1,6 s tarde, a mitad de
# «Mañana saldremos | temprano hacia el norte», y los dos trozos de la frase se iban con el audio original): se lleva al
# borde de la frase solo si lo de entre los dos sitios no encaja claramente con ninguno de los dos lados (lado_claro).
# Los que la imagen pone en un fotograma (empalme_video, empalme_por_fotogramas, salto_plano_a_plano) no se mueven
EMPALME_CLARO = 0.3          # parecido del trozo con el original con el desfase de su lado...
EMPALME_CLARO_SOBRE = 0.15   # ...y sobre el del otro


def lado_claro(a, b, t0, t1, L, Lotro, k):
    """¿El trozo t0-t1 (s) del doblaje encaja claramente con el original con el desfase L, y no con Lotro? a, b: las
    señales de análisis (a AR) del doblaje y del original; False si no las hay o el trozo es muy corto."""
    if a is None or b is None:
        return False
    i0, i1, F = int(round(t0 * AR)), int(round(t1 * AR)), int(0.01 * AR)
    if i1 - i0 < int(0.05 * AR) or i0 < 0 or i1 > len(a):
        return False
    x = np.asarray(a[i0:i1], np.float32)

    def parecido(Lx):
        j0 = int(round((t0 * (1 + k) + Lx) * AR)) - F
        if j0 < 0 or j0 + (i1 - i0) + 2 * F > len(b):
            return 0.0
        cc = ncc_curve(x, np.asarray(b[j0:j0 + (i1 - i0) + 2 * F], np.float32))
        return float(np.abs(cc).max()) if cc is not None else 0.0       # (con los canales cambiados, al revés)
    s_ = parecido(L)
    return s_ >= EMPALME_CLARO and s_ >= parecido(Lotro) + EMPALME_CLARO_SOBRE


def empalmes_en_frases(es, fs, cortes, L, dur, k, saltar=(), centro=False, palabras=None, senales=(None, None)):
    """Los cortes que no quitan nada (los que empalman con lo que falta, que se rellena con el original, y los de un
    bloque en otro orden), sin partir la frase del doblaje que los cruce (frase_entera_en, a PAUSA_ZONA s como mucho y sin
    salir de sus tramos); los que quitan algo ya van a pausas (recortes_en_pausas). Antes solo los exactos (los que se
    empalman midiendo con el audio): midiendo con la imagen, El último superviviente 1x01 tenía cuatro frases castellanas
    partidas por un relleno («Después de cuatro días de búsqueda [2 s del original] lo encontraron deshidratado»).
    centro: el doblaje es estéreo con la lateral sin diálogo; solo se mueve si ahí se habla (se_habla), no por una bajada
    de la música. palabras (palabras_doblaje): con Whisper (frase_entera_en). Si no hay dónde no partirla, lo que queda
    de ella lo arregla la comprobación del montaje (castellano_a_medias). Desde la 1.4.21, solo si el sonido no dice
    con qué desfase va lo de entre los dos sitios (lado_claro, con senales: las de análisis del doblaje y del original;
    sin ellas, no lo dice), y nunca los que ha puesto la imagen en un fotograma (firme).
    Cambia cortes; devuelve [(i, de, a)]."""
    movidos = []
    for i, c in enumerate(cortes):
        if i in saltar or i + 1 >= len(L) or c.get("firme") or sobra_en_corte(cortes, L, dur, i) > 0:
            continue
        ini, fin = limites(cortes, L, dur)
        T = float(c["c"])
        if centro and not se_habla(es, fs, T):
            continue
        lo, hi = max(T - PAUSA_ZONA, ini[i] + 0.3), min(T + PAUSA_ZONA, fin[i + 1] - 0.3)
        if hi <= lo:
            continue
        sitio = [(ini[j] * (1 + k) + L[j], fin[j] * (1 + k) + L[j]) for j in range(len(L))
                 if j not in (i, i + 1) and fin[j] > ini[j]]
        nT = frase_entera_en(es, fs, T, lo, hi, L[i], L[i + 1], sitio, k, palabras)[0]
        if abs(nT - T) > 0.005:
            # (si lo de entre los dos sitios encaja claramente con el lado en que lo pone la medida, está bien medido)
            if (lado_claro(*senales, nT, T, L[i], L[i + 1], k) if nT < T
                    else lado_claro(*senales, T, nT, L[i + 1], L[i], k)):
                continue
            # (el suelo, como en corte_exacto: lo más flojo a ±50 ms)
            db = niveles_db(np.asarray(es[max(0, int((nT - 0.05) * fs)):int((nT + 0.05) * fs)], np.float32), fs)
            cortes[i] = dict(c, c=nT, q0=nT, q1=nT, suelo=float(db.min()) if len(db) else c["suelo"])
            movidos.append((i, T, nT))
    return movidos
def comprobar_con_imagen(segs, k, pts, cambios, p):
    """Doble medida (siempre que los dos archivos sean vídeos; pedido del usuario, 12-10-2026): el episodio entero
    medido también con los cambios de plano y comparado tramo a tramo con lo que se va a montar. Lo que difieren
    audio e imagen donde se midió con los dos se descuenta (unos ms entre los dos archivos); si en un trozo de al menos
    10 s con MIN_CORTES_TRAMO_VIDEO cambios de plano la imagen dice otra cosa (MIN_SALTO_VIDEO o más), aviso con el
    minuto. Devuelve (avisos, lo que difieren audio e imagen en todo el episodio, o None si no se ha podido medir,
    los desfases de los tramos de la imagen, ya en los del audio)."""
    tm, sm, te, se = cambios
    tv, pv = tramos_imagen(tm, sm, te, se, k, nivel_en(segs, 60.0), sorted({s[2] for s in segs}))
    t = pv[:, 0]
    cub = cubierto_por_audio(pts, t) if len(t) else np.zeros(0, bool)
    if not tv or cub.sum() < 10:
        p("Comprobación con la imagen: no encajan bastantes cambios de plano para comprobar la medida")
        return [], None, []
    r = np.array([nivel_en(segs, x) for x in t]) - (pv[:, 1] - k * t)     # audio - imagen en cada cambio de plano
    c0 = float(np.median(r[cub]))
    r -= c0
    avisos = []
    for sg in tv:
        m = (t >= sg[0]) & (t <= sg[1])
        if m.sum() < MIN_CORTES_TRAMO_VIDEO or sg[1] - sg[0] < 10:
            continue
        d = -float(np.median(r[m]))
        if abs(d) >= MIN_SALTO_VIDEO:
            avisos.append(f"{mmss(sg[0])}-{mmss(sg[1])}: la imagen y el audio no coinciden (la imagen lo pone "
                          f"{d * 1000:+.0f} ms; {int(m.sum())} cambios de plano), conviene comprobarlo")
    # sin las casualidades (cortes que encajan a medio segundo o más: en Iron Man 2x01 daban 1422 ms de desviación
    # con un p90 de 50 ms)
    rc = r[cub & (np.abs(r) < 0.5)]
    dt, p90 = float(np.std(rc)) * 1000, float(np.percentile(np.abs(rc), 90)) * 1000
    p(f"Comprobación con la imagen: {len(t)} cambios de plano encajan; donde se midió con los dos, desviación típica "
      f"{dt:.0f} ms, p90 {p90:.0f} ms (el redondeo a fotogramas)"
      + (f"; NO coinciden en {len(avisos)} trozo(s), ver avisos" if avisos else "; coinciden en todo el episodio"))
    if abs(c0) >= MIN_SALTO_VIDEO:
        # Buzz 1x06: 210 ms en todo el episodio. Manda el audio (al oído, el resultado bueno era el del audio)
        p(f"Comprobación con la imagen: en el doblaje, la imagen va {c0 * 1000:+.0f} ms desplazada respecto a su "
          "propio sonido en todo el episodio; se sigue al sonido, que es lo que cuadra con el original")
    return avisos, c0, [sg[2] + c0 for sg in tv]


# La verificación solo medía los cambios de plano que encajan, y no decía nada de los que no: en el Kojak 4x10, 4 minutos
# a -34,6 s en vez de +1,5 daban «38,9 ms» igual. Ahora también avisa de los trechos en que ninguno encaja
MIN_SUELTOS = 6            # cambios de plano seguidos del doblaje (sin los dobles) que no encajan con el resultado...
MIN_S_SUELTOS = 15.0       # ...en al menos tantos segundos: aviso


def verificar_video(cambios, mapa, starts, ends, excluir=()):
    """Cambios de plano del doblaje llevados con el mapa final frente a los del original. excluir: trozos del doblaje
    (s) con otro montaje, que van con el audio original y no dicen nada de la sincronía. Lo que se quita del doblaje
    (entre ends[i] y starts[i + 1]) tampoco cuenta. sueltos: [(desde, hasta en el doblaje, desde, hasta en el original,
    cuántos)] de los trechos con MIN_SUELTOS cambios de plano seguidos que no encajan en MIN_S_SUELTOS s o más."""
    tm, sm, te, se = cambios
    ref = te[se > 0.3]
    r, todos = [], []
    dob = tm[sm > 0.5]
    for a_, b_ in excluir:
        dob = dob[(dob < a_) | (dob > b_)]
    for e_, s_ in zip(ends, starts[1:]):
        dob = dob[(dob <= e_) | (dob >= s_)]
    for t in dob:
        x = mapear(t, mapa) - mapa["pre"]
        j = int(np.clip(np.searchsorted(ref, x), 1, len(ref) - 1))
        d = min(ref[j] - x, ref[j - 1] - x, key=abs)
        if abs(d) < 0.1:
            r.append((t, d * 1000))
        if not todos or t - todos[-1][0] > 0.06:            # (sin los dobles de un fundido)
            todos.append((t, x, abs(d) < 0.1))
    sueltos, racha = [], []
    for t, x, ok in todos + [(np.inf, np.inf, True)]:
        if not ok:
            racha.append((t, x))
            continue
        if len(racha) >= MIN_SUELTOS and racha[-1][1] - racha[0][1] >= MIN_S_SUELTOS:
            sueltos.append((racha[0][0], racha[-1][0], racha[0][1], racha[-1][1], len(racha)))
        racha = []
    r = np.array(r).reshape(-1, 2)
    por_seg = []
    for a0, a1 in zip(starts, ends):
        m = r[(r[:, 0] > a0) & (r[:, 0] < a1)]
        por_seg.append((len(m), float(np.median(m[:, 1])) if len(m) else None))
    return dict(n=len(r), p50=float(np.median(np.abs(r[:, 1]))) if len(r) else None,
                p90=float(np.percentile(np.abs(r[:, 1]), 90)) if len(r) else None, por_seg=por_seg,
                total=len(dob), sueltos=sueltos)


def mezcla_de(x, desde, hasta):
    """x[desde:hasta] (estéreo) en mono, L+R, con ceros fuera de x."""
    out = np.zeros(max(hasta - desde, 0), np.float32)
    a, b = max(desde, 0), min(hasta, len(x))
    if b > a:
        out[a - desde:b - desde] = np.asarray(x[a:b, 0], np.float32) + np.asarray(x[a:b, 1], np.float32)
    return out


def trozos_mezcla(x, desde0, transformar=None):
    """La mezcla de x (estéreo a AR) a trozos: trozo(i0, n) = n muestras desde x[desde0 + i0], con transformar (la
    envolvente) hecha con 7 s de margen a cada lado (sus filtros). Entera, en una película, serían cientos de MB más."""
    M = 7 * AR if transformar is not None else 0

    def trozo(i0, n):
        y = mezcla_de(x, desde0 + i0 - M, desde0 + i0 + n + M)
        return (transformar(y) if transformar is not None else y)[M:M + n]
    return trozo


def trozos_mezcla_original(en, vel, ana):
    """Como trozos_mezcla para el original (en, estéreo a AR): trozo(i0, n) = n muestras de acelerar(ana(L+R), vel), lo
    mismo que se ha hecho con su lateral, pero solo ese trozo (i0 en muestras del tiempo acelerado)."""
    v, P = float(vel), 7 * AR + AR // 2         # el margen de ana y el de los filtros de acelerar

    def trozo(i0, n):
        j0, j1 = int(np.floor(i0 * v)) - P, int(np.ceil((i0 + n) * v)) + P
        y = acelerar(ana(mezcla_de(en, j0, j1)), vel)
        o = max(int(round(i0 - j0 / v)), 0)     # y[0] es el instante j0 / v del tiempo acelerado
        y = np.asarray(y[o:o + n], np.float32)
        return np.concatenate([y, np.zeros(n - len(y), np.float32)]) if len(y) < n else y
    return trozo


def verificar(out, fs, pre, en_a, lateral, colocacion, excluir=(), transformar=None, en_mezcla=None):
    """excluir: tramos (s, sin contar pre) rellenados con el audio original, que coinciden con él
    por construcción y no dicen nada de la sincronía. transformar: lo mismo que a la señal del original (en_a), como
    envolvente_ar con el tono corregido.
    en_mezcla: con la lateral, la mezcla del original a trozos (trozos_mezcla_original): las ventanas que no encajan con
    la lateral se miran también con la mezcla. Donde la lateral calla (una escena en mono) no se comprobaba nada: en
    One Piece 1x01 de Netflix encajaban 165 de 237, y un empalme 5 s descolocado junto a una escena en mono salía «0,0
    ms» (1.4.6)."""
    x = out[pre:]
    # lateral: 0 = mezcla, 1 = lateral, -1 = lateral invertida (canales cambiados en uno de los archivos)
    x = (x[:, 0] - x[:, 1]) * lateral if lateral else x[:, :2].sum(1)
    fr = Fraction(AR, fs)
    a = resample_poly(x, fr.numerator, fr.denominator).astype(np.float32)
    if transformar is not None:
        a = transformar(a)
    mezcla = (trozos_mezcla(out, pre, transformar), en_mezcla) if lateral and en_mezcla is not None and fs == AR \
        else None
    WIN, STEP, S = 4 * AR, 2 * AR, int(0.3 * AR)
    r = []
    for t in range(S, min(len(a), len(en_a)) - WIN - S, STEP):
        c = ncc_curve(a[t:t + WIN], en_a[t - S:t + WIN + S])
        if mezcla is not None and (c is None or c.max() <= 0.45):
            cm = ncc_curve(mezcla[0](t, WIN), mezcla[1](t - S, WIN + 2 * S))
            if cm is not None and (c is None or cm.max() > c.max()):
                c = cm
        if c is not None:
            i = int(np.argmax(c)); r.append(((t + WIN / 2) / AR, (i - S) / AR * 1000, float(c[i])))
    r = np.array(r).reshape(-1, 3)
    for e0, e1 in excluir:
        r = r[(r[:, 0] < e0 - 2) | (r[:, 0] > e1 + 2)]
    g = r[r[:, 2] > 0.45]
    por_seg = []
    for a0, a1 in colocacion:
        m = g[(g[:, 0] > a0 + 2) & (g[:, 0] < a1 - 2)]
        por_seg.append((len(m), float(np.median(m[:, 1])) if len(m) else None))
    return dict(n=len(g), p50=float(np.median(np.abs(g[:, 1]))) if len(g) else None,
                p90=float(np.percentile(np.abs(g[:, 1]), 90)) if len(g) else None, por_seg=por_seg, total=len(r),
                descolocados=trechos_descolocados(a, en_a, r, WIN, mezcla),
                empalmes=empalmes_dudosos(a, en_a, excluir, mezcla))


# Un relleno con el original va donde al doblaje le falta un trozo: lo de antes del corte, con el desfase de antes, y
# lo de después, con el de después. Si el corte cae tarde, lo que suena justo antes del relleno es de después del
# hueco (sonará dos veces: ahí y al final del relleno, con el original) y lo que entra del original lo hace a medias
# (One Piece 1x01 de Netflix: 1 s de ambiente repetido y la música de la cortinilla entrando de golpe). La
# verificación deja fuera ±2 s alrededor de cada relleno y busca como mucho a ±VERIF_LEJOS, y ese trozo está a lo que
# dure el hueco: no lo veía. Se mira aparte, a cada lado del relleno, si encaja en su sitio o a un hueco de distancia
EMPALME_VENTANA = 1.0   # s de cada lado, a EMPALME_MARGEN del relleno
EMPALME_MARGEN = 0.1
EMPALME_ENCAJA = 0.5    # parecido mínimo con el otro lado del hueco para avisar...
EMPALME_VENTAJA = 0.2   # ...y cuánto más que en su sitio


def empalmes_dudosos(a, en_a, rellenos, mezcla=None):
    """Los rellenos (s del resultado, sin pre) cuyo empalme parece descolocado: [(desde, hasta, lado, parecido con el
    otro lado del hueco, parecido en su sitio)]; lado «antes»: lo de justo antes del relleno es de después del hueco
    (el corte va tarde); «después»: lo de justo después es de antes (va pronto). Con la lateral y, si se da, la mezcla
    (como en verificar)."""
    W, S, M = int(EMPALME_VENTANA * AR), int(0.03 * AR), int(EMPALME_MARGEN * AR)

    def parecido(t, desf):              # la ventana del resultado desde t, con el original desplazado desf muestras
        lo, hi = t + desf - S, t + desf + W + S
        if t < 0 or t + W > len(a) or lo < 0 or hi > len(en_a):
            return None
        c = ncc_curve(a[t:t + W], en_a[lo:hi])
        mejor = float(c.max()) if c is not None else None
        if mezcla is not None:
            cm = ncc_curve(mezcla[0](t, W), mezcla[1](lo, hi - lo))
            if cm is not None and (mejor is None or cm.max() > mejor):
                mejor = float(cm.max())
        return mejor

    out = []
    for e0, e1 in rellenos:
        g, i0, i1 = int(round((e1 - e0) * AR)), int(round(e0 * AR)), int(round(e1 * AR))
        for lado, t, otro in (("antes", i0 - M - W, g), ("después", i1 + M, -g)):
            mal = parecido(t, otro)
            if mal is None or mal < EMPALME_ENCAJA:
                continue
            bien = parecido(t, 0)
            if mal >= (bien or 0.0) + EMPALME_VENTAJA:
                out.append((e0, e1, lado, mal, bien))
    return out


def avisos_empalmes(empalmes, que="del doblaje"):
    """Los avisos (para revisar) de empalmes_dudosos."""
    return [f"relleno {mmss(e0)}-{mmss(e1)}: lo {que} que suena justo {lado} encaja con el original del otro lado del "
            f"hueco ({mal:.2f} frente a {bien or 0.0:.2f} en su sitio); el empalme del relleno puede ir "
            f"{'tarde' if lado == 'antes' else 'pronto'} y ese trozo sonar repetido, conviene escuchar la unión"
            for e0, e1, lado, mal, bien in empalmes]


# La verificación solo cuenta las ventanas que encajan en su sitio (±0,3 s): un trozo descolocado 1-2 s no encaja, se
# quedaba fuera de la cuenta y el p90 salía igual de bonito (como el «0,0 ms» de la guía en Diagnóstico asesinato, que
# no veía el castellano). Los trechos seguidos que no encajan se buscan más lejos, y si encajan claramente en otro
# desfase, se avisa (con la corrección a mano que lo arreglaría). Un trozo así de corto (menos de unos 10 s) tampoco
# llega a ser un desfase de la medida (buscar_niveles), así que esto es lo que lo ve. No se corrige solo: sería
# decidir con una única medida
VERIF_SEGUIDAS = 3     # ventanas seguidas (de 4 s cada 2 s: unos 8 s) que no encajan, para buscarlas más lejos
VERIF_LEJOS = 5.0      # s a cada lado
VERIF_LEJOS_ENCAJA = 0.5   # parecido para darla por encajada más lejos (algo más exigente que en su sitio)
VERIF_ACUERDO = 0.04   # s: lo que pueden diferir entre ellas las ventanas del trecho


def trechos_descolocados(a, en_a, r, win, mezcla=None):
    """De las ventanas de verificar (r: centro en s, desfase en ms, parecido; en orden): los trechos de VERIF_SEGUIDAS o
    más seguidas que no encajan en su sitio y que, buscadas a ±VERIF_LEJOS, encajan casi todas (60 %) en un mismo
    desfase lejos de su sitio: [(desde, hasta en s del resultado, desfase en s, ventanas que lo dicen, del trecho)].
    Positivo: en el original suena más tarde (el castellano tendría que ir más tarde).
    mezcla: (resultado, original) a trozos, como en verificar: también se buscan con la mezcla."""
    out, lejos_n = [], int(VERIF_LEJOS * AR)
    malas = r[:, 2] <= 0.45 if len(r) else np.zeros(0, bool)
    i = 0
    while i < len(r):
        if not malas[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(r) and malas[j + 1] and r[j + 1, 0] - r[j, 0] <= 4.5:
            j += 1
        n = j - i + 1
        if n >= VERIF_SEGUIDAS:
            lejos = []
            for centro in r[i:j + 1, 0]:
                t = int(round(centro * AR - win / 2))
                lo, hi = t - lejos_n, t + win + lejos_n
                if lo < 0 or hi > min(len(en_a), len(a) + lejos_n):
                    continue
                c = ncc_curve(a[t:t + win], en_a[lo:hi])
                if mezcla is not None and (c is None or c.max() <= VERIF_LEJOS_ENCAJA):
                    cm = ncc_curve(mezcla[0](t, win), mezcla[1](lo, hi - lo))
                    if cm is not None and (c is None or cm.max() > c.max()):
                        c = cm
                if c is not None:
                    k = int(np.argmax(c))
                    if c[k] > VERIF_LEJOS_ENCAJA:
                        lejos.append((k - lejos_n) / AR)
            if len(lejos) >= max(VERIF_SEGUIDAS, 0.6 * n):
                d = float(np.median(lejos))
                acuerdo = sum(1 for x in lejos if abs(x - d) <= VERIF_ACUERDO)
                if acuerdo >= max(VERIF_SEGUIDAS, 0.6 * n) and abs(d) > 0.3:
                    out.append((float(r[i, 0] - win / AR / 2), float(r[j, 0] + win / AR / 2), d, acuerdo, n))
        i = j + 1
    return out


def avisos_descolocados(trechos, que="del castellano"):
    """Los avisos (para revisar) de trechos_descolocados, con la corrección a mano que lo arreglaría, escrita como la
    lee leer_correcciones (segundos enteros, hacia fuera: «15:44-16:09 +700»)."""
    seg = lambda t, arriba: (lambda s: f"{s // 60}:{s % 60:02d}")(int(np.ceil(t)) if arriba else int(np.floor(t)))
    return [f"{mmss(a)}-{mmss(b)}: {k} de {n} ventanas seguidas {que} no encajan con el original en su sitio, "
            f"sino {abs(d):.2f} s {'más tarde' if d > 0 else 'antes'}; puede estar descolocado, conviene comprobarlo "
            f"(si lo está, la corrección a mano sería «{seg(a, False)}-{seg(b, True)} {d * 1000:+.0f}»)"
            for a, b, d, k, n in trechos]


# ---------------------------------------------------------------- subtítulos

SRT_T = re.compile(rb"(\d+):(\d\d):(\d\d)[,.](\d{3})(\s*-->\s*)(\d+):(\d\d):(\d\d)[,.](\d{3})")


def mapear(t, mapa):
    """Tiempo del doblaje -> tiempo de la pista sincronizada (la misma transformación que el audio)."""
    i = max(0, int(np.searchsorted(mapa["inicios"], t, side="right")) - 1)
    t = min(t, mapa["fines"][i])        # dentro de un trozo recortado: se queda en el corte
    if mapa.get("curva"):               # velocidad variable con el castellano estirado: la curva en vez de la deriva
        return max(0.0, mapa["pre"] + t + float(deriva_en(t, mapa["curva"])) + mapa["L"][i])
    return max(0.0, mapa["pre"] + t * (1 + mapa["k"]) + mapa["L"][i])


def ajustar_srt(src, dst, mapa, t0=0.0):
    """Reescribe solo las marcas de tiempo; el texto y la codificación quedan intactos.
    t0: dónde empieza la pista de audio del doblaje en el tiempo del subtítulo (0: van a la par)."""
    with open(src, "rb") as f:
        data, n = _srt_mapeado(f.read(), mapa, t0)
    with open(dst, "xb") as f:
        f.write(data)
    return n


def _srt_mapeado(data, mapa, t0=0.0):
    """ajustar_srt sobre los bytes del .srt: (bytes, líneas)."""
    def seg(h, m, s, ms):
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

    def fmt(t):
        h, r = divmod(int(round(t * 1000)), 3600000)
        m, r = divmod(r, 60000)
        return f"{h:02d}:{m:02d}:{r // 1000:02d},{r % 1000:03d}".encode()

    n = 0
    def rep(mo):
        nonlocal n
        n += 1
        g = mo.groups()
        return fmt(mapear(seg(*g[:4]) - t0, mapa)) + g[4] + fmt(mapear(seg(*g[5:]) - t0, mapa))

    return SRT_T.sub(rep, data), n


ASS_T = re.compile(rb"^((?:Dialogue|Comment):[^,]*,)(\d+):(\d\d):(\d\d)\.(\d\d),(\d+):(\d\d):(\d\d)\.(\d\d),", re.M)


def ajustar_ass(src, dst, mapa, t0=0.0):
    """Como ajustar_srt, para ASS/SSA (tiempos H:MM:SS.cc); estilos y posiciones quedan intactos."""
    with open(src, "rb") as f:
        data, n = _ass_mapeado(f.read(), mapa, t0)
    with open(dst, "xb") as f:
        f.write(data)
    return n


def ass_tiempo(t):
    """H:MM:SS.cc de un ASS/SSA."""
    h, r = divmod(int(round(max(0.0, t) * 100)), 360000)
    m, r = divmod(r, 6000)
    return f"{h}:{m:02d}:{r // 100:02d}.{r % 100:02d}".encode()


def _ass_mapeado(data, mapa, t0=0.0):
    """ajustar_ass sobre los bytes del .ass: (bytes, líneas)."""
    def seg(h, m, s, cs):
        return int(h) * 3600 + int(m) * 60 + int(s) + int(cs) / 100

    n = 0
    def rep(mo):
        nonlocal n
        n += 1
        g = mo.groups()
        return (g[0] + ass_tiempo(mapear(seg(*g[1:5]) - t0, mapa)) + b","
                + ass_tiempo(mapear(seg(*g[5:9]) - t0, mapa)) + b",")

    return ASS_T.sub(rep, data), n


# subtítulos de texto que se pueden reajustar (extensión con la que se guardan); los de imagen (PGS, VobSub,
# DVB) no: se avisa y se dejan fuera
SUB_TEXTO = {"subrip": ".srt", "srt": ".srt", "mov_text": ".srt", "webvtt": ".srt", "text": ".srt",
             "ass": ".ass", "ssa": ".ass"}


def pistas_sub_doblaje(path):
    """Pistas de subtítulos del doblaje: [dict(n, index, codec, idioma, titulo, pred, forz, ext)]; ext None = imagen."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries",
                        "stream=index,codec_name:stream_tags=language,title:stream_disposition=default,forced",
                        "-of", "json", path], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       **SIN_VENTANA)
    out = []
    for n, s in enumerate(json.loads(r.stdout or "{}").get("streams", []), 1):
        tags, disp = s.get("tags") or {}, s.get("disposition") or {}
        idioma = next((v for k, v in tags.items() if k.lower() == "language"), "")
        titulo = next((v for k, v in tags.items() if k.lower() == "title"), "")
        out.append(dict(n=n, index=s["index"], codec=s.get("codec_name", "?"), idioma=idioma_valido(idioma),
                        titulo=titulo, pred=bool(disp.get("default")), forz=bool(disp.get("forced")),
                        ext=SUB_TEXTO.get(s.get("codec_name"))))
    return out


def describir_sub(s):
    return (s["codec"] + (f" [{s['idioma']}]" if s["idioma"] else "") + (f" «{s['titulo']}»" if s["titulo"] else "")
            + (" forzado" if s["forz"] else "") + (" predeterminado" if s["pred"] else ""))


def ruta_sub_doblaje(out_path, s):
    return f"{os.path.splitext(out_path)[0]}_sub{s['n']}{s['ext']}"


def ajustar_subs_doblaje(es_path, t_audio, mapa, out_path, p=print):
    """Las pistas de subtítulos de texto que trae el doblaje, con los mismos cortes que el audio, junto al audio
    sincronizado (_sub1.srt, _sub2.ass...). Las que ya existan se dejan (quizá corregidas a mano).
    Devuelve cuántas pistas de texto tiene el doblaje."""
    pendientes, _, n = preparar_subs_doblaje(es_path, t_audio, mapa, out_path, p)
    escribir_pendientes(pendientes, p)
    return n


def preparar_subs_doblaje(es_path, t_audio, mapa, out_path, p=print, refs=None, duracion=None):
    """Como ajustar_subs_doblaje, sin escribir nada: ([(ruta, bytes, línea del informe)], avisos, pistas de texto).
    Con refs (curvas de voz) se comprueba para qué versión está hecha cada pista: dentro del doblaje casi siempre es
    para él, pero un remux puede traer las de otra edición; y se corrigen sus erratas."""
    n, pendientes, avisos = 0, [], []
    for s in pistas_sub_doblaje(es_path):
        cab = f"Subtítulo del doblaje {s['n']}: {describir_sub(s)}"
        if not s["ext"]:
            p(f"{cab}: es de imagen y no se puede ajustar; se deja fuera")
            continue
        n += 1
        ruta = ruta_sub_doblaje(out_path, s)
        if os.path.exists(ruta):
            p(f"{cab}: ya existe {ruta}; se usa ese")
            continue
        with tempfile.TemporaryDirectory(prefix="subs_") as tmp:
            bruto = os.path.join(tmp, "sub" + s["ext"])
            # -copyts: los tiempos del contenedor, los mismos con los que va el audio (se resta su inicio)
            r = subprocess.run(["ffmpeg", "-v", "error", "-copyts", "-i", es_path, "-map", f"0:{s['index']}", "-c:s",
                                "copy" if s["codec"] == "ass" else ("ass" if s["ext"] == ".ass" else "srt"), bruto],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
            if r.returncode != 0 or not os.path.exists(bruto):
                p(f"{cab}: no se ha podido extraer ({' '.join(r.stderr.strip().splitlines()[-1:])[:150]})")
                continue
            datos, lineas, informe, av = preparar_subtitulo(bruto, mapa, refs, t_audio, "doblaje",
                                                            f"subtítulo del doblaje {s['n']}", duracion=duracion)
        for x in informe:
            p(f"Subtítulos: {x}")
        avisos += av
        pendientes.append((ruta, datos, f"{cab}: {lineas} líneas ajustadas -> {ruta}"))
    return pendientes, avisos, n


def escribir_pendientes(pendientes, p=print):
    """Escribe los subtítulos ya preparados (sin pisar ninguno que exista) y lo dice en el informe."""
    for ruta, datos, linea in pendientes:
        with open(ruta, "xb") as f:
            f.write(datos)
        p(linea)


def codificacion_texto(ruta):
    """UTF-8 o, si no lo es, Windows-1252 (los .srt en castellano de internet suelen venir así)."""
    try:
        with open(ruta, "rb") as f:
            f.read().decode("utf-8")
        return "UTF-8"
    except UnicodeDecodeError:
        return "windows-1252"


def subs_para_muxear(es_path, out_path, idioma, pistas=None, titulo=""):
    """Subtítulos ya ajustados que acompañan al audio sincronizado, en el orden en que se muxean: los que traía el
    doblaje (con su idioma, título y marcas) y el .srt suelto que se le dio (idioma y título del muxeado: titulo, el
    de la pista de audio; hasta la 1.4.34 iba sin título y había que ponérselo a mano)."""
    try:
        pistas = pistas_sub_doblaje(es_path) if pistas is None else pistas
    except Exception:
        pistas = []
    out = []
    for s in pistas:
        ruta = ruta_sub_doblaje(out_path, s) if s["ext"] else None
        if ruta and os.path.exists(ruta):
            out.append(dict(ruta=ruta, idioma=s["idioma"] or idioma, titulo=s["titulo"], pred=s["pred"],
                            forz=s["forz"], cod=codificacion_texto(ruta)))
    suelto = os.path.splitext(out_path)[0] + ".srt"
    if os.path.exists(suelto):
        out.append(dict(ruta=suelto, idioma=idioma, titulo=titulo, pred=False, forz=False,
                        cod=codificacion_texto(suelto)))
    return out


def sin_copia_subs(rutas, mkv):
    """Los subtítulos ajustados ya van dentro del vídeo muxeado: no se deja copia aparte (lo pidió el usuario,
    18-10-2026). Solo si el vídeo existe. Los forzados del OCR no pasan por aquí: se quedan, porque son los que se
    corrigen a mano antes de volver a muxear. Devuelve la línea para el informe (o ninguna).
    Con --solo-video no se borra aquí: lo hace finalizar_solo_video después de verificar el MKV."""
    if SOLO_VIDEO or not mkv or not os.path.exists(mkv):
        return []
    borrados = []
    for ruta in rutas:
        try:
            os.remove(ruta)
            borrados.append(os.path.basename(ruta))
        except OSError:
            pass
    if not borrados:
        return []
    linea = "Subtítulos ya muxeados en el vídeo; no se deja copia aparte: " + ", ".join(borrados)
    print(linea)
    return [linea]


def srt_tiempo(t):
    h, r = divmod(int(round(max(0.0, t) * 1000)), 3600000)
    m, r = divmod(r, 60000)
    return f"{h:02d}:{m:02d}:{r // 1000:02d},{r % 1000:03d}"


# ---------------------------------------------------------------- subtítulos de cualquier versión
# Un subtítulo puede estar hecho para el doblaje, para el original o para otra versión (otra velocidad, otro desfase,
# otro montaje), y traer erratas en los tiempos. Se averigua comparando cuándo hay un subtítulo en pantalla con cuándo
# se habla (el ritmo de las sílabas en la banda de la voz), en el doblaje y en el original, como se hizo a mano con los
# de Godzilla (Roku frente al DVD), que quedaron perfectos. El .srt que acompañaba al remux de Trailer Park Boys 1x01
# iba 17,3 s tarde: estaba hecho para otra edición.

FR_VOZ = 100            # muestras por segundo de las curvas de voz y de subtítulos
SUB_IDENTIDAD = 0.3     # s: un desfase menor no se toca (el subtítulo suele adelantarse un poco a la voz)
SUB_VENTANA, SUB_PASO, SUB_BUSCA = 60, 60, 45   # s: ventanas del subtítulo, su paso y la búsqueda alrededor del global
# sin solaparse: dos ventanas que comparten subtítulos coinciden por casualidad, y con 90 s cada 45 el .srt de otro
# episodio pasaba por «otra versión» (4 de 9 en cadena); así, 0 de 8
SUB_MIN_CADENA = 3      # ventanas en el mismo desfase que su vecina (±0,3 s) para fiarse, y al menos el 40 %
SUB_PEN = 1.0           # coste de cambiar de desfase entre subtítulos seguidos (en voz cubierta)
SUB_MIN_TRAMO = 4       # subtítulos de un tramo de otro desfase (con menos, al vecino)
# s que puede pisar un subtítulo al anterior al cambiar a un desfase menor: más, y saldría antes que él (el diálogo
# de otra versión va en el mismo orden; solo puede tener metraje de más entre dos subtítulos)
SUB_TOL_ORDEN = 0.2
SUB_MEJORA_TRAMO = 0.1  # encaje (correlación) que tiene que ganar un tramo con el desfase de un vecino para unirse a él
SUB_EMPATE_TRAMOS = 0.005   # encaje que tiene que ganar una conversión con más tramos a otra con menos (1.4.34)
SUB_PREFERIDA = 0.8     # la voz preferida (medir_subtitulo) se usa si encaja al menos así frente a la mejor (1.4.34)
SUB_BLOQUE_MIN = 1.0    # s de solape con el vecino a partir de los cuales se busca un bloque desplazado
SUB_BORDE_MEJORA = 0.05     # parecido que tiene que ganar una ventana del borde saliéndose de la voz (ventanas_sub)
RE_SUB_COLOCADO = re.compile(rb"\{\\(an?\d|pos|move)")    # subtítulo colocado en pantalla: un cartel, solapa a propósito


def curva_voz(x, fs=AR):
    """Cuánto se habla en cada instante (FR_VOZ por segundo, de 0 a 1,5): la energía de la banda de la voz (300-3400
    Hz) y, de ella, su modulación al ritmo de las sílabas (2-8 Hz), que la música y los efectos apenas tienen. x: mono."""
    F = fs // FR_VOZ
    n = len(x) // F * F
    if n < 10 * fs:
        return np.zeros(n // F, np.float32)
    sos, e = butter(4, [300, 3400], btype="band", fs=fs, output="sos"), []
    zi = np.zeros((sos.shape[0], 2))
    for i in range(0, n, F * 100000):           # por bloques: una película entera filtrada de una vez no cabe
        y, zi = sosfilt(sos, np.asarray(x[i:min(i + F * 100000, n)], np.float64), zi=zi)
        e.append((y.reshape(-1, F) ** 2).mean(1))
    e = np.concatenate(e)
    le = np.log10(e + np.percentile(e, 20) + 1e-12)     # con ese piso, en los silencios el logaritmo no baila
    v = gaussian_filter1d(np.abs(sosfiltfilt(butter(2, [2, 8], btype="band", fs=FR_VOZ, output="sos"), le)), 15)
    lo, hi = np.percentile(v, 10), np.percentile(v, 95)
    return np.clip((v - lo) / max(hi - lo, 1e-12), 0, 1.5).astype(np.float32)


def voz_referencia(x, t0, escala=1.0):
    """Curva de voz de una pista leída a AR Hz, con su eje: la muestra i es el instante t0 + i·escala/FR_VOZ de su
    contenedor (escala: el original ya leído acelerado a la velocidad del doblaje)."""
    return dict(v=curva_voz(x[:, 0] + x[:, 1] if x.ndim == 2 else x), t0=float(t0), escala=float(escala))


def a_muestras(ref, t):
    """Instantes del contenedor de ref -> posición (fraccionaria) en su curva de voz."""
    return (np.asarray(t, np.float64) - ref["t0"]) * FR_VOZ / ref["escala"]


def voz_media(ref, ini, fin):
    """Voz media de ref entre los instantes ini y fin (arrays); 0 fuera de la curva."""
    if "cs" not in ref:
        ref["cs"] = np.concatenate([[0.0], np.cumsum(ref["v"], dtype=np.float64)])
    n = len(ref["v"])
    i = np.clip(np.round(a_muestras(ref, ini)).astype(np.int64), 0, n)
    j = np.clip(np.round(a_muestras(ref, fin)).astype(np.int64), 0, n)
    return (ref["cs"][np.maximum(i, j)] - ref["cs"][i]) / np.maximum(j - i, 1)


def presencia_sub(iv, ref, a=1.0, b=0.0):
    """Curva de subtítulos sobre el eje de ref (1 = hay uno en pantalla), con sus tiempos llevados a a·t + b."""
    s = np.zeros(len(ref["v"]), np.float32)
    ii = np.clip(np.round(a_muestras(ref, a * iv[:, 0] + b)).astype(np.int64), 0, len(s))
    jj = np.clip(np.round(a_muestras(ref, a * iv[:, 1] + b)).astype(np.int64), 0, len(s))
    for i, j in zip(ii, jj):
        s[i:j] = 1
    return s


def ncc_media(a, b):
    """Como ncc_curve, quitando también la media de cada tramo de b (para curvas siempre positivas, como la de voz)."""
    a = a - a.mean()
    na, W = np.linalg.norm(a), len(a)
    if na < 1e-6 or len(b) < W:
        return None
    c = fftconvolve(b, a[::-1], mode="valid")
    b = b.astype(np.float64)
    s1, s2 = np.concatenate([[0.0], np.cumsum(b)]), np.concatenate([[0.0], np.cumsum(b * b)])
    var = (s2[W:] - s2[:-W]) - (s1[W:] - s1[:-W]) ** 2 / W
    return c / (na * np.sqrt(np.maximum(var, 1e-4 * W)))


def desfase_global_sub(iv, ref, a, max_s=900):
    """Desfase b (s) con el que la curva de subtítulos, a la velocidad a, mejor encaja con la de voz de ref en todo el
    episodio (hasta ±max_s), y su parecido."""
    s, v = presencia_sub(iv, ref, a), ref["v"]
    s0, v0 = s - s.mean(), v - v.mean()
    ns, nv = np.linalg.norm(s0), np.linalg.norm(v0)
    if ns < 1e-6 or nv < 1e-6:
        return 0.0, 0.0
    c = fftconvolve(v0, s0[::-1], mode="full")
    lags = np.arange(-len(s) + 1, len(v))
    c[np.abs(lags) > max_s * FR_VOZ / ref["escala"]] = -np.inf
    i = int(np.argmax(c))
    return lags[i] * ref["escala"] / FR_VOZ, float(c[i] / (ns * nv))


def ventanas_sub(iv, ref, a, b0, busca=SUB_BUSCA):
    """(instante en el tiempo del subtítulo, desfase b, parecido) de ventanas de SUB_VENTANA s cada SUB_PASO s, a la
    velocidad a, cada una buscada en ±busca s alrededor de b0; solo las que tienen bastantes subtítulos."""
    f = FR_VOZ / ref["escala"]
    s, v = presencia_sub(iv, ref, a, b0), ref["v"]
    W, P, B = int(SUB_VENTANA * f), int(SUB_PASO * f), int(busca * f)
    # junto al principio y al final, la búsqueda acababa en el borde de la voz: la primera ventana solo podía ir más
    # tarde que el global (1.4.26: con una escena de menos al minuto 1, su minuto se llevaba los 3 s del resto). Ahí
    # también se prueban las posiciones que se salen de la voz, hasta un cuarto de ventana, comparando solo lo que la
    # pisa (rellenar con silencio subía el parecido de lo que caía en él: -4,67 en vez de -4,37 s)
    E = W // 4

    def pearson(x, y):
        x, y = x - x.mean(), y - y.mean()
        n = float(np.sqrt((x * x).sum() * (y * y).sum()))
        return float((x * y).sum() / n) if n > 1e-9 else -1.0
    out = []
    for w0 in range(0, max(len(s) - W, 0) + 1, P):
        win = s[w0:w0 + W]
        if win.sum() < 8 * f or int((np.diff(win) > 0).sum()) < 4:
            continue
        lo, hi = max(0, w0 - B), min(len(v), w0 + W + B)
        c = ncc_media(win, v[lo:hi])
        if c is None or not len(c):
            continue
        i = int(np.argmax(c))
        mejor, pos = float(c[i]), lo + i              # (pos: dónde empieza la ventana en la voz)
        # (comparando menos, el parecido sube algo por casualidad: lo de fuera tiene que ganar con claridad; con una
        # escena de menos al minuto 1 ganaba por 0,19, y en un trozo bien colocado, por 0,01)
        dentro = mejor + SUB_BORDE_MEJORA
        for p in range(max(w0 - B, -E), min(0, len(v) - W + 1)):            # saliéndose por el principio
            cp = pearson(win[-p:], v[:W + p])
            if cp > max(mejor, dentro):
                mejor, pos = cp, p
        for p in range(max(len(v) - W + 1, 0), min(w0 + B, len(v) - W + E) + 1):   # ...y por el final
            cp = pearson(win[:len(v) - p], v[p:])
            if cp > max(mejor, dentro):
                mejor, pos = cp, p
        out.append(((ref["t0"] + (w0 + W / 2) / f - b0) / a, b0 + (pos - w0) / f, mejor))
    return out


def en_cadena(bs, tol=0.3):
    """Ventanas cuyo desfase está a <= tol del de su vecina: una casualidad no se repite en la siguiente."""
    ok = np.zeros(len(bs), bool)
    for i in range(len(bs) - 1):
        if abs(bs[i] - bs[i + 1]) <= tol:
            ok[i] = ok[i + 1] = True
    return ok


def medir_subtitulo(iv, refs, preferida=None):
    """Con qué voz encaja un subtítulo (iv: sus intervalos en orden, en su propio tiempo): para cada referencia de refs
    ({"doblaje": ref, "original": ref}) y cada velocidad (la misma o una conversión habitual), las ventanas que caen en
    el mismo desfase que su vecina. Si una referencia encaja a la misma velocidad y sin desfase (hecho para ella), esa;
    si no, la que más encaje (a igualdad, el original, que es la imagen que se ve). preferida: la clave de refs que se
    usa si encaja al menos SUB_PREFERIDA de lo que encaja la mejor (1.4.34, «solo subtítulos» con la pista
    predeterminada: con una RAW con voz rusa en off, la rusa encajaba algo más que la castellana y el subtítulo
    quedaba donde entra la voz en off, 0,13 s tarde). Devuelve dict(ref, a, ventanas, cadena, n, suma, identidad) o
    None si no encaja con claridad con ninguna."""
    res = []
    for nombre, ref in refs.items():
        if ref is None or len(ref["v"]) < 60 * FR_VOZ:
            continue
        for a in [Fraction(1)] + VELOCIDADES:
            b0, _ = desfase_global_sub(iv, ref, float(a))
            w = ventanas_sub(iv, ref, float(a), b0)
            cad = en_cadena([b for _, b, _ in w])
            if cad.sum() >= SUB_MIN_CADENA and cad.sum() >= 0.4 * len(w):
                res.append(dict(ref=nombre, a=a, ventanas=w, cadena=cad, n=int(cad.sum()), total=len(w),
                                suma=float(sum(c for (_, _, c), o in zip(w, cad) if o))))
    if not res:
        return None
    propias = [r for r in res if preferida is not None and r["ref"] == preferida]
    if propias and max(r["suma"] for r in propias) >= SUB_PREFERIDA * max(r["suma"] for r in res):
        res = propias

    def identidad(r):
        """A la misma velocidad y la mayoría de las ventanas (todas, no solo las de la cadena: una velocidad a un 0,1 %
        encadena más con una deriva lenta) sin desfase. Por casualidad no pasa: en otro episodio se van a decenas de s."""
        bs = np.abs([b for _, b, _ in r["ventanas"]])
        cerca = bs[bs <= 1.5 * SUB_IDENTIDAD]
        return (r["a"] == 1 and len(cerca) >= SUB_MIN_CADENA and len(cerca) >= 0.6 * len(bs)
                and np.median(cerca) <= SUB_IDENTIDAD)

    tope = max(r["suma"] for r in res)
    ident = [r for r in res if r["suma"] >= 0.5 * tope and identidad(r)]
    r = (max(ident, key=lambda r: r["suma"]) if ident
         else max(res, key=lambda r: r["suma"] * (1.05 if r["ref"] == "original" else 1.0)))
    r["identidad"] = bool(ident)
    r["sin_desfase"] = int((np.abs([b for _, b, _ in r["ventanas"]]) <= 1.5 * SUB_IDENTIDAD).sum())
    # las otras velocidades con la misma referencia que también encajan: entre dos parecidas (25/24 y 25/23,976, a un
    # 0,1 %) las ventanas no distinguen bien, y se decide luego con el subtítulo entero (tramos_subtitulo)
    r["alternativas"] = [x for x in res if x is not r and x["ref"] == r["ref"] and x["suma"] >= 0.6 * r["suma"]]
    return r


def agrupar(x, tol):
    """Valores que se repiten (al menos dos a <= tol), de más a menos repetidos: la mediana de cada grupo."""
    x, out = np.asarray(x, np.float64), []
    for xi in sorted(x, key=lambda xi: -int(np.sum(np.abs(x - xi) <= tol))):
        g = x[np.abs(x - xi) <= tol]
        if len(g) >= 2 and all(abs(np.median(g) - c) > tol for c in out):
            out.append(float(np.median(g)))
    return out


def encaje(ref, ini, fin, margen=5.0):
    """Parecido (correlación) entre la curva de los subtítulos ini-fin (instantes de ref) y la de voz, en la zona que
    cubren con `margen` s a cada lado: con qué se comparan dos formas de colocarlos."""
    if not len(ini):
        return -1.0
    n = len(ref["v"])
    a = int(np.clip(np.floor(a_muestras(ref, ini.min() - margen)), 0, n))
    b = int(np.clip(np.ceil(a_muestras(ref, fin.max() + margen)), 0, n))
    if b - a < 10 * FR_VOZ:
        return -1.0
    s = np.zeros(b - a, np.float32)
    for i, j in zip(np.clip(np.round(a_muestras(ref, ini)).astype(np.int64) - a, 0, b - a),
                    np.clip(np.round(a_muestras(ref, fin)).astype(np.int64) - a, 0, b - a)):
        s[i:j] = 1
    y = ref["v"][a:b]
    return float(np.corrcoef(s, y)[0, 1]) if s.std() > 0 and y.std() > 0 else -1.0


def afinar_desfase(ref, ini, fin, rango=0.6, paso=0.02):
    """Lo que hay que mover (s) unos subtítulos ya colocados para que encajen mejor con la voz, en ±rango."""
    ds = np.arange(-rango, rango + paso / 2, paso)
    return float(ds[int(np.argmax([encaje(ref, ini + d, fin + d) for d in ds]))])


def tramos_subtitulo(iv, ref, r):
    """Cómo se lleva un subtítulo de otra versión al tiempo de ref: (a, desfase de cada subtítulo), con t_ref = a·t + L.
    Para la velocidad elegida y sus alternativas, los tramos (tramos_velocidad); se queda la que mejor encaja con la
    voz con el subtítulo entero (T3 fabricado, a 25/24: las ventanas preferían 25/23,976, a un 0,1 %, y quedaba a 63 ms
    de media y 177 de máximo; con el encaje de todo, 10 y 11 ms).
    (1.4.34, Roswell 1x01: un .srt de 23,976 en una RAW PAL con voz rusa en off) Entre las que encajan casi igual (a
    menos de SUB_EMPATE_TRAMOS de la mejor), la de menos tramos: 25/24 en 4 tramos encajaba 0,6033 y 25/23,976 de una
    pieza, 0,6032; ganaba la de los escalones, que imitaban la diferencia de velocidad y dentro de cada tramo se iban
    hasta 0,4 s de la voz castellana."""
    opciones = [tramos_velocidad(iv, ref, x) for x in [r] + r.get("alternativas", [])]
    puntos = [encaje(ref, o[0] * iv[:, 0] + o[1], o[0] * iv[:, 1] + o[1]) for o in opciones]
    tramos = [1 + int(np.sum(np.abs(np.diff(o[1])) >= 0.05)) for o in opciones]
    casi = [i for i in range(len(opciones)) if puntos[i] >= max(puntos) - SUB_EMPATE_TRAMOS]
    return opciones[min(casi, key=lambda i: (tramos[i], -puntos[i]))]


def tramos_velocidad(iv, ref, r):
    """tramos_subtitulo para una velocidad (la de r). Los desfases que se repiten (y quizá una deriva común) salen de
    las ventanas en cadena; cada subtítulo va al desfase con el que más voz cubre (Viterbi), sin cambiar por menos de
    SUB_MIN_TRAMO subtítulos; el desfase de cada tramo se afina con todos sus subtítulos. La deriva solo se queda si
    encaja mejor que sin ella (con dos tramos, una deriva casual de 600 ppm descolocaba el segundo 400 ms)."""
    pts = np.array([(t, b) for (t, b, _), o in zip(r["ventanas"], r["cadena"]) if o])
    t, b, k = pts[:, 0], pts[:, 1], 0.0
    # la primera y la última ventana, aunque no casen con su vecina, también proponen su desfase si encajan como las de
    # la cadena: un principio o un final de menos de dos ventanas con otro desfase (otra cabecera, otro avance) no
    # tiene vecina que lo repita, y se llevaba el desfase del resto (1.4.26: 3 s de más al minuto 1, el primer minuto
    # a -3 s). Cada subtítulo va luego al que más voz cubre, como con los demás
    c_cad = [c for (_, _, c), o in zip(r["ventanas"], r["cadena"]) if o]
    extremos = [(x, y) for i, ((x, y, c), o) in enumerate(zip(r["ventanas"], r["cadena"]))
                if i in (0, len(r["ventanas"]) - 1) and not o and c >= 0.8 * float(np.median(c_cad))]
    for _ in range(2):
        niveles = agrupar(b - k * t, 0.3) or [float(np.median(b - k * t))]
        d = np.abs((b - k * t)[:, None] - np.array(niveles)[None, :])
        lab = np.where(d.min(1) <= 0.3, d.argmin(1), -1)
        m = lab >= 0
        if m.sum() >= 4 and np.ptp(t[m]) >= 120:
            X = np.zeros((int(m.sum()), len(niveles) + 1))
            X[np.arange(int(m.sum())), lab[m]] = 1
            X[:, -1] = t[m]
            k = float(np.linalg.lstsq(X, b[m], rcond=None)[0][-1])
    opciones = [_tramos_con_deriva(iv, ref, float(r["a"]), 0.0, t, b, extremos)]
    if abs(k) * np.ptp(iv) >= 0.08:          # menos de 80 ms en todo el subtítulo: ni se prueba
        opciones.append(_tramos_con_deriva(iv, ref, float(r["a"]) + k, k, t, b, extremos))
    puntua = lambda o: encaje(ref, o[0] * iv[:, 0] + o[1], o[0] * iv[:, 1] + o[1])
    return max(opciones, key=lambda o: puntua(o) + (0.005 if o is opciones[0] else 0.0))


def _tramos_con_deriva(iv, ref, a, k, t, b, extremos=()):
    """tramos_subtitulo con una deriva k ya decidida (t, b: las ventanas en cadena; extremos: [(t, b)] de la primera y
    la última ventana fuera de la cadena, cuyo desfase también se prueba). Devuelve (a, L)."""
    niveles = agrupar(b - k * t, 0.3) or [float(np.median(b - k * t))]
    for x, y in extremos:
        if all(abs(y - k * x - n) > 0.3 for n in niveles):
            niveles.append(float(y - k * x))
    if len(niveles) == 1:
        L = np.full(len(iv), niveles[0])
        return a, L + afinar_desfase(ref, a * iv[:, 0] + L, a * iv[:, 1] + L)
    base = float(np.mean(ref["v"]))
    E = np.stack([voz_media(ref, a * iv[:, 0] + L, a * iv[:, 1] + L) - base for L in niveles], 1)
    n, S = E.shape
    niv = np.array(niveles)
    dp, bp, idx = E[0].copy(), np.zeros((n, S), np.int32), np.arange(S)
    # pasar a un desfase menor solo donde entre dos subtítulos cabe lo que se quita: si no, el subtítulo saldría antes
    # que el anterior (Black Mask, 01-11-2026: con diálogo casi continuo dos desfases cubrían voz igual y se alternaban
    # línea a línea; los subtítulos salían desordenados y solapados)
    for f in range(1, n):
        hueco = a * (iv[f, 0] - iv[f - 1, 1])
        cabe = niv[None, :] >= niv[:, None] - hueco - SUB_TOL_ORDEN       # [de, a]
        cand = np.where(cabe, dp[:, None] - SUB_PEN, -np.inf)
        cand[idx, idx] = dp                                                # seguir en el mismo no cuesta
        bp[f] = np.argmax(cand, 0)
        dp = cand[bp[f], idx] + E[f]
    camino = np.zeros(n, int); camino[-1] = int(np.argmax(dp))
    for f in range(n - 1, 0, -1):
        camino[f - 1] = bp[f, camino[f]]
    tramos, i0 = [], 0                       # [primero, último, nivel]
    for f in range(1, n + 1):
        if f == n or camino[f] != camino[f - 1]:
            tramos.append([i0, f - 1, int(camino[i0])]); i0 = f

    def huecos_para(c0, c1, d):
        """Subtítulos de c0 a c1 tras los que cabe bajar el desfase d (< 0) sin desordenar."""
        return [c for c in range(c0, c1 + 1) if a * (iv[c + 1, 0] - iv[c, 1]) >= -d - SUB_TOL_ORDEN]

    def cabe_junto(x, y):
        """¿Se puede pasar del tramo x al y (seguidos) sin que un subtítulo salga antes que el anterior?"""
        d = niveles[y[2]] - niveles[x[2]]
        return d >= -SUB_TOL_ORDEN or bool(huecos_para(x[0], y[1] - 1, d))

    def se_puede_unir(tramos, i, j):
        """¿Puede el tramo i pasar al desfase de su vecino j sin que un subtítulo salga antes que el anterior?"""
        unido = [min(tramos[j][0], tramos[i][0]), max(tramos[j][1], tramos[i][1]), tramos[j][2]]
        antes = tramos[min(i, j) - 1] if min(i, j) > 0 else None       # los que quedan pegados al unido
        despues = tramos[max(i, j) + 1] if max(i, j) + 1 < len(tramos) else None
        return (antes is None or cabe_junto(antes, unido)) and (despues is None or cabe_junto(unido, despues))

    def unir(tramos, i, j):
        """El tramo i pasa al desfase de su vecino j (y se juntan los seguidos que queden con el mismo)."""
        tramos[j][0], tramos[j][1] = min(tramos[j][0], tramos[i][0]), max(tramos[j][1], tramos[i][1])
        del tramos[i]
        unidos = [tramos[0]]
        for tr in tramos[1:]:
            if tr[2] == unidos[-1][2]:
                unidos[-1][1] = tr[1]
            else:
                unidos.append(tr)
        return unidos

    fijos = set()                            # tramos cortos que no se pueden unir a ningún vecino sin desordenar
    while len(tramos) > 1:                   # tramos de pocos subtítulos: al vecino
        libres = [i for i in range(len(tramos)) if (tramos[i][0], tramos[i][1]) not in fijos]
        if not libres:
            break
        i = min(libres, key=lambda i: tramos[i][1] - tramos[i][0])
        if tramos[i][1] - tramos[i][0] + 1 >= SUB_MIN_TRAMO:
            break
        vecinos = [j for j in (i - 1, i + 1) if 0 <= j < len(tramos) and se_puede_unir(tramos, i, j)]
        if not vecinos:
            fijos.add((tramos[i][0], tramos[i][1]))
            continue
        tramos = unir(tramos, i, max(vecinos, key=lambda j: tramos[j][1] - tramos[j][0]))
    # cada tramo, comprobado también con la forma de sus subtítulos (frases y pausas), no solo con la voz que cubren:
    # en una escena de acción hay voz (gritos, golpes) con cualquier desfase (Black Mask, 1:03:53: 8 líneas a -60,9 s
    # con encaje 0,05, frente a 0,38 con el desfase de sus vecinos)
    def encaje_con(tr, lv):
        sl = slice(tr[0], tr[1] + 1)
        return encaje(ref, a * iv[sl, 0] + niveles[lv], a * iv[sl, 1] + niveles[lv])

    cambiado = True
    while cambiado and len(tramos) > 1:
        cambiado = False
        for i, tr in enumerate(tramos):
            propio = encaje_con(tr, tr[2])
            mejor = max(((j, encaje_con(tr, tramos[j][2])) for j in (i - 1, i + 1) if 0 <= j < len(tramos)),
                        key=lambda x: x[1])
            if mejor[1] >= propio + SUB_MEJORA_TRAMO and se_puede_unir(tramos, i, mejor[0]):
                tramos = unir(tramos, i, mejor[0])
                cambiado = True
                break
    nivel = [niveles[lv] for _, _, lv in tramos]
    # dónde se cambia de desfase: si la otra versión tiene metraje de más ahí, entre dos subtítulos hay un hueco de al
    # menos lo que dura (T3 fabricado: Viterbi lo ponía 4 subtítulos tarde); si no, el corte que mejor encaja con la voz
    for q in range(len(tramos) - 1):
        frontera, d = tramos[q][1], nivel[q + 1] - nivel[q]
        cand = range(max(tramos[q][0], frontera - 8), min(tramos[q + 1][1] - 1, frontera + 8) + 1)
        huecos = huecos_para(cand.start, cand.stop - 1, d) if d < -0.3 else []
        if d < -0.3 and not huecos:          # más lejos, pero nunca desordenando
            huecos = huecos_para(tramos[q][0], tramos[q + 1][1] - 1, d)
        if huecos:
            nueva = min(huecos, key=lambda c: abs(c - frontera))
        else:
            zona = slice(max(0, frontera - 12), min(len(iv), frontera + 13))

            def puntua(c):
                L = np.where(np.arange(len(iv)) <= c, nivel[q], nivel[q + 1])[zona]
                return encaje(ref, a * iv[zona, 0] + L, a * iv[zona, 1] + L)

            nueva = max(cand, key=puntua) if len(cand) else frontera
        tramos[q][1], tramos[q + 1][0] = nueva, nueva + 1
    L = np.empty(len(iv))
    for (i0, i1, _), lv in zip(tramos, nivel):
        sl = slice(i0, i1 + 1)          # el desfase de cada tramo, afinado con todos sus subtítulos
        L[sl] = lv + afinar_desfase(ref, a * iv[sl, 0] + lv, a * iv[sl, 1] + lv)
    return a, L


def bloques_desplazados(ini, fin, ref, colocado=None):
    """Bloques de subtítulos seguidos desplazados respecto a sus vecinos (una errata en un trozo del archivo):
    [(primero, último, corrección en s, ¿lo confirma la voz?)]. Subtítulo a subtítulo la voz no lo dice (con diálogo
    seguido, moverlo dos segundos también cae sobre voz), pero un bloque desplazado deja huella en el propio archivo:
    un solape de más de SUB_BLOQUE_MIN s en un extremo y, en el otro, un hueco de al menos lo mismo. Entre los bloques
    posibles, el que mejor encaja con la voz (en un minuto alrededor), si no encaja claramente peor que como estaba: en
    algunos trozos la voz no distingue (Trailer Park Boys 1x01, 2:30-2:45) y la huella basta. ini, fin: los subtítulos
    ya en el tiempo de ref, en el orden del archivo, antes de recortar solapes. colocado: los que van colocados en
    pantalla (carteles), cuyos solapes son a propósito."""
    n = len(ini)
    huecos = ini[1:] - fin[:-1]
    g0 = float(np.clip(np.median(huecos[huecos > 0]) if (huecos > 0).any() else 0.1, 0.04, 0.5))
    colocado = np.zeros(n, bool) if colocado is None else colocado
    cand = []
    for k in range(n - 1):
        o = fin[k] - ini[k + 1]
        # a propósito: dos que empiezan a la vez, uno que cabe dentro del otro, un cartel colocado en pantalla. Si el
        # siguiente empieza antes que este, es justo lo que deja un bloque desplazado
        if (o < SUB_BLOQUE_MIN or abs(ini[k + 1] - ini[k]) < 0.3 or colocado[k] or colocado[k + 1]
                or (ini[k] <= ini[k + 1] and fin[k + 1] <= fin[k])):
            continue
        d = o + g0                       # lo que se ha movido el bloque
        # el bloque acaba en k y va d tarde: antes de su primero hay un hueco de al menos d (más la pausa que hubiera)
        cand += [(i, k, -d) for i in range(k - 1, max(0, k - 25), -1) if huecos[i - 1] >= d - 0.3]
        # el bloque empieza en k + 1 y va d pronto: después de su último hay un hueco de al menos d
        cand += [(k + 1, j, d) for j in range(k + 2, min(n - 1, k + 26)) if huecos[j] >= d - 0.3]
    por_solape = {}
    for i, j, d in cand:                 # de cada solape, el bloque que mejor encaja (a igualdad, el más corto)
        zona = (ini >= min(ini[i], ini[j]) - 30) & (fin <= max(fin[i], fin[j]) + 30)
        ini2, fin2 = ini.copy(), fin.copy()
        ini2[i:j + 1] += d
        fin2[i:j + 1] += d
        mejora = encaje(ref, ini2[zona], fin2[zona]) - encaje(ref, ini[zona], fin[zona])
        clave = j if d < 0 else i - 1    # el solape del que sale
        mejor = por_solape.get(clave)
        if mejora >= -0.02 and (mejor is None or (mejora, -(j - i)) > (mejor[0], -(mejor[2] - mejor[1]))):
            por_solape[clave] = (mejora, i, j, d)
    elegidos = []
    for mejora, i, j, d in sorted(por_solape.values(), reverse=True):    # sin que se pisen
        if all(j < i2 or i > j2 for i2, j2, _, _ in elegidos):
            elegidos.append((i, j, d, mejora > 0))
    return sorted(elegidos)


RE_SRT_LINEA = re.compile(rb"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})(.*)")


def leer_srt(data):
    """Las entradas de un .srt en el orden del archivo, [dict(s, e, cs, ce, resto, texto)], y su BOM. Aguanta saltos de
    línea raros (\\r\\r\\n de una doble conversión, como el de Trailer Park Boys), numeración que falte o esté mal y
    milisegundos con menos cifras. cs, ce: los campos (h, m, s, ms) tal cual, para arreglar una cifra equivocada."""
    bom = data[:3] if data.startswith(b"\xef\xbb\xbf") else b""
    lineas = data[len(bom):].replace(b"\r\r\n", b"\n").replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")
    seg = lambda h, m, s, ms: int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 10 ** len(ms)
    ents = []
    for ln in lineas:
        m = RE_SRT_LINEA.search(ln)
        if m:
            g = m.groups()
            if ents and ents[-1]["texto"] and ents[-1]["texto"][-1].strip().isdigit():
                ents[-1]["texto"].pop()         # el número de la entrada nueva
            ents.append(dict(s=seg(*g[0:4]), e=seg(*g[4:8]), cs=g[0:4], ce=g[4:8], resto=g[8].rstrip(), texto=[]))
        elif ents:
            ents[-1]["texto"].append(ln.rstrip(b"\r"))
    for e in ents:
        while e["texto"] and not e["texto"][-1].strip():
            e["texto"].pop()
        while e["texto"] and not e["texto"][0].strip():
            e["texto"].pop(0)
    return ents, bom


def tiempo_lectura(texto):
    """Lo que se tarda en leer un subtítulo (s): medio segundo más 15 letras por segundo, entre 0,8 y 7 s."""
    letras = len(re.sub(rb"<[^>]*>|\{[^}]*\}", b"", b" ".join(texto)).strip())
    return min(7.0, max(0.8, 0.5 + letras / 15))


def arreglo_de_cifra(campos, vecinos, lo, hi):
    """Un tiempo con una cifra equivocada (01:02:03 por 00:02:03; 00:12:03 por 00:02:03): el que sale poniéndole la
    hora y/o los minutos de un vecino, si cae entre lo y hi. Solo si hay uno. None si no."""
    h, m, s, ms = campos
    seg = lambda h, m: int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 10 ** len(ms)
    cand = {round(seg(h2, m2), 3) for vh, vm in vecinos for h2, m2 in ((vh, m), (h, vm), (vh, vm))}
    cand = [c for c in cand if lo <= c <= hi]
    return cand[0] if len(cand) == 1 else None


def corregir_erratas_srt(ents, notas=None):
    """Erratas de tiempos del propio .srt, en su propio tiempo (antes de llevarlo a ningún sitio): duplicados, tiempos
    muy fuera de orden (una cifra mal tecleada), inicio y final cambiados, duraciones imposibles o disparatadas y el
    orden. Los solapes y los subtítulos demasiado cortos van después (retocar_srt), cuando ya se han devuelto a su
    sitio los bloques desplazados, cuya huella es justo un solape; y se ordenan al final, porque un bloque desplazado
    solo va seguido en el orden del archivo. Devuelve (entradas en ese orden, {tipo de errata: cuántas})."""
    notas = {} if notas is None else notas
    nota = lambda k: notas.__setitem__(k, notas.get(k, 0) + 1)
    vistos, limpias = set(), []
    for e in ents:
        clave = (round(e["s"], 3), round(e["e"], 3), b"\n".join(e["texto"]))
        if clave in vistos:
            nota("duplicados")
            continue
        vistos.add(clave)
        limpias.append(e)
    ents = limpias
    for i, e in enumerate(ents):
        ant = ents[i - 1] if i > 0 else None
        sig = ents[i + 1] if i + 1 < len(ents) else None
        lo, hi = (ant["s"] if ant else 0.0), (sig["s"] if sig else float("inf"))
        if (ant and sig and lo > hi) or lo - 0.5 <= e["s"] <= hi + 0.5:
            continue
        # entradas cambiadas de sitio caen entre las de alrededor (aunque haya 22 s de pausa entre ellas: Trailer Park
        # Boys fabricado): eso lo arregla ordenar. Lejos de todas las de alrededor, entre dos vecinos que sí van en
        # orden, casi siempre es una cifra mal tecleada (una hora, unos minutos)
        cerca = [ents[j]["s"] for j in range(max(0, i - 4), min(len(ents), i + 5)) if j != i]
        if min(cerca) - 0.5 <= e["s"] <= max(cerca) + 0.5:
            continue
        vecinos = [(v["cs"][0], v["cs"][1]) for v in (ant, sig) if v]
        s2 = arreglo_de_cifra(e["cs"], vecinos, lo, hi if sig else lo + 3600)
        dur = e["e"] - e["s"]
        if s2 is None:              # se recoloca entre los dos, con su duración si cabe
            s2 = (ant["e"] + 0.1) if ant else max(0.0, hi - 2.0)
            if sig:
                s2 = min(s2, hi - 0.5)
            nota("fuera de orden recolocados")
        else:
            nota("tiempos con una cifra mal")
        # el final: el suyo si cuadra con el inicio arreglado; si no, con su duración (la misma errata en los dos)
        e["e"] = (e["e"] if 0 < e["e"] - s2 <= 15 else
                  s2 + (dur if 0 < dur <= 15 else tiempo_lectura(e["texto"])))
        e["s"] = s2
    for i, e in enumerate(ents):
        dur, lect = e["e"] - e["s"], tiempo_lectura(e["texto"])
        # un cartel colocado en pantalla puede durar lo que quiera (un rótulo que se queda en toda la escena)
        largo = dur > 15 and dur > 3 * lect and not RE_SUB_COLOCADO.search(b" ".join(e["texto"]))
        if dur > 0 and not largo:
            continue
        if -15 <= dur < 0:          # el final antes que el inicio: los dos cambiados de sitio
            e["s"], e["e"] = e["e"], e["s"]
            nota("con inicio y final cambiados")
            continue
        sig = next((x["s"] for x in ents[i + 1:] if x["s"] > e["s"]), float("inf"))
        e2 = arreglo_de_cifra(e["ce"], [(e["cs"][0], e["cs"][1])], e["s"] + 0.3, min(e["s"] + 15, sig + 0.5))
        e["e"] = e2 if e2 is not None else e["s"] + max(min(lect, sig - e["s"] - 0.04), 0.5)
        nota("duraciones imposibles" if dur <= 0 else "duraciones disparatadas")
    return ents, notas


def retocar_srt(ents, notas):
    """Lo último de las erratas, ya con los bloques en su sitio: solapes pequeños con el siguiente (los grandes se
    dejan: suelen ser a propósito, un cartel y un diálogo a la vez) y subtítulos demasiado cortos para leerlos."""
    nota = lambda k: notas.__setitem__(k, notas.get(k, 0) + 1)
    for a, b in zip(ents, ents[1:]):
        sol, dur = a["e"] - b["s"], a["e"] - a["s"]
        if 0 < sol <= min(1.0, 0.5 * dur) and b["s"] - a["s"] >= 0.3:
            a["e"] = max(b["s"] - 0.04, a["s"] + 0.2)
            nota("solapes")
    for i, e in enumerate(ents):
        if e["e"] - e["s"] < 0.3:
            sig = ents[i + 1]["s"] if i + 1 < len(ents) else float("inf")
            nuevo = min(e["s"] + tiempo_lectura(e["texto"]), sig - 0.04)
            if nuevo > e["e"] + 0.05:
                e["e"] = nuevo
                nota("demasiado cortos")
    return ents, notas


def escribir_srt(ents, bom=b""):
    """El .srt (bytes) con las entradas renumeradas, saltos de línea de Windows y el texto tal cual."""
    out = []
    for n, e in enumerate(ents, 1):
        out.append(b"%d\r\n%s --> %s%s\r\n%s\r\n" % (n, srt_tiempo(e["s"]).encode(), srt_tiempo(e["e"]).encode(),
                                                    e["resto"], b"\r\n".join(e["texto"])))
    return bom + b"\r\n".join(out)


def mismo_nombre(sub, video):
    """¿El subtítulo se llama como el vídeo (quizá con el idioma detrás: «x.es-es.srt»)?"""
    a, b = (os.path.splitext(os.path.basename(x))[0].lower() for x in (sub, video))
    return a == b or a.startswith(b + ".")


def preparar_subtitulo(src, mapa, refs, t_audio, defecto, nombre, datos=None, duracion=None, preferida=None):
    """Un subtítulo (.srt, o .ass si src termina así) llevado al tiempo del audio sincronizado, sin escribirlo. Con refs
    (curvas de voz del doblaje y del original) averigua para qué versión está hecho, corrige sus erratas y lo convierte;
    sin refs, se da por hecho que va con el doblaje (como antes). defecto: "doblaje" u "original", si no se puede saber.
    duracion: la del resultado (s), si se sabe: lo que caiga después tampoco está. preferida: la voz de refs que se
    prefiere si encaja casi como la mejor (medir_subtitulo).
    Devuelve (bytes, líneas, lo que se ha visto para el informe, avisos)."""
    if datos is None:
        with open(src, "rb") as f:
            datos = f.read()
    # en los avisos, «subtítulo Archivo.srt», pero no «subtítulo subtítulo del doblaje 1»
    quien = nombre if nombre.startswith("subtítulo") else f"subtítulo {nombre}"
    ass = src.lower().endswith((".ass", ".ssa"))
    if refs is None:
        datos, n = (_ass_mapeado if ass else _srt_mapeado)(datos, mapa, t_audio)
        return datos, n, [], []
    vel = Fraction(*mapa["vel"]) if mapa.get("vel") else Fraction(1)
    if ass:
        mos = list(ASS_T.finditer(datos))
        t = lambda g: int(g[0]) * 3600 + int(g[1]) * 60 + int(g[2]) + int(g[3]) / 100
        iv0 = np.array([(t(m.groups()[1:5]), t(m.groups()[5:9])) for m in mos]).reshape(-1, 2)
        ents, notas = None, {}
        colocado = np.array([bool(RE_SUB_COLOCADO.search(datos[m.end():datos.find(b"\n", m.end())]))
                             or not m.group(1).startswith(b"Dialogue") for m in mos], bool)
    else:
        ents, bom = leer_srt(datos)
        if not ents:                # otro formato (un WebVTT sin horas...): se deja como está, en vez de vaciarlo
            return datos, 0, [f"{nombre}: no se ha encontrado ningún tiempo de .srt; se deja como está"], [
                f"{quien}: no parece un .srt (no se ha encontrado ningún tiempo); se ha dejado como estaba"]
        ents, notas = corregir_erratas_srt(ents)
        iv0 = np.array([(e["s"], e["e"]) for e in ents]).reshape(-1, 2)
        colocado = np.array([bool(RE_SUB_COLOCADO.search(b" ".join(e["texto"]))) for e in ents], bool)
    # los carteles colocados en pantalla (y los comentarios de un ASS) no son voz: no cuentan para averiguar a qué
    # versión pertenece (un cartel de 15 s estropeaba una ventana), pero se llevan igual que los de alrededor
    usar = ~colocado if (~colocado).sum() >= 20 else np.ones(len(iv0), bool)
    orden = np.flatnonzero(usar)[np.argsort(iv0[usar, 0], kind="stable")]
    iv = iv0[orden]
    informe, avisos = [], []
    r = medir_subtitulo(iv, refs, preferida) if len(iv) >= 20 else None
    a, L = 1.0, np.zeros(len(iv))
    if r is None:
        donde = defecto
        informe.append(f"{nombre}: no se puede comprobar para qué versión está hecho (se parece poco a la voz); se trata "
                       f"como del {donde}")
        avisos.append(f"{quien}: no se ha podido comprobar para qué versión está hecho; se ha tratado como "
                      f"del {donde}, conviene comprobarlo")
    else:
        donde = r["ref"]
        if r["identidad"]:
            # hecho para él, pero quizá con trozos desplazados: Trailer Park Boys 2x02 encajaba sin desfase en 16 de 22
            # minutos y de 7:42 a 16:12 iba 0,4 s adelantado (el detector de voz decía lo mismo), y no se tocaba nada
            # (hasta la 1.4.25). Con los tramos de sus ventanas en cadena, lo que se aparta más de SUB_IDENTIDAD se
            # corrige y el resto se deja tal cual
            pts = np.array([(x, y) for (x, y, _), o in zip(r["ventanas"], r["cadena"]) if o]).reshape(-1, 2)
            _, L1 = _tramos_con_deriva(iv, refs[donde], 1.0, 0.0, pts[:, 0], pts[:, 1])
            L = np.where(np.abs(L1) > SUB_IDENTIDAD, L1, 0.0)
            movidos, i = [], 0
            while i < len(L):
                j = i
                while j + 1 < len(L) and L[j + 1] != 0 and L[i] != 0:
                    j += 1
                if L[i] != 0 and j - i + 1 >= SUB_MIN_TRAMO:
                    movidos.append((i, j))
                elif L[i] != 0:
                    L[i:j + 1] = 0.0            # (unos pocos sueltos: se quedan como estaban)
                i = j + 1
            informe.append(f"{nombre}: hecho para el {donde} (encaja con su voz sin desfase en {r['sin_desfase']} de "
                           f"{r['total']} minutos)" + ("" if not movidos else "; salvo " + ", ".join(
                               f"{mmss(iv[i, 0])}-{mmss(iv[j, 1])}, que iba {abs(float(np.median(L[i:j + 1]))):.2f} s "
                               f"{'adelantado' if np.median(L[i:j + 1]) > 0 else 'atrasado'}" for i, j in movidos)
                               + ": se corrige"))
            if movidos:
                avisos.append(f"{quien}: una parte iba desplazada (" + ", ".join(
                    f"{mmss(iv[i, 0])}-{mmss(iv[j, 1])}" for i, j in movidos) + "); se ha corregido")
        else:
            a, L = tramos_subtitulo(iv, refs[donde], r)
            vel_txt = ("a la misma velocidad" if abs(a - 1) < 5e-5 else
                       f"va un {abs(a - 1) * 100:.2f} % más {'rápida' if a > 1 else 'lenta'}")
            saltos = [i for i in range(1, len(L)) if abs(L[i] - L[i - 1]) >= 0.05]
            desf = (f"desfase {L[0]:+.2f} s" if not saltos else
                    f"{len(saltos) + 1} tramos, desfases de {L.min():+.2f} a {L.max():+.2f} s (cambia hacia "
                    + ", ".join(mmss(iv[i, 0]) for i in saltos[:6]) + (" ..." if len(saltos) > 6 else "") + ")")
            informe.append(f"{nombre}: hecho para otra versión; respecto al {donde}, {vel_txt}, {desf} ({r['n']} de "
                           f"{r['total']} minutos en el mismo desfase); se convierte")
            para = ("ni para este doblaje ni para el original" if set(refs) <= {"doblaje", "original"}
                    else "para este vídeo")
            avisos.append(f"{quien}: no estaba hecho {para} (otra versión); se ha convertido, conviene "
                          "comprobarlo")
    Lf = np.empty(len(iv0))             # el desfase de cada subtítulo, en el orden del archivo
    Lf[orden] = L
    fuera = np.flatnonzero(~usar)       # los que no han contado: el del subtítulo más cercano en el tiempo
    if len(fuera) and len(iv):
        cerca = np.clip(np.searchsorted(iv[:, 0], iv0[fuera, 0]), 0, len(iv) - 1)
        Lf[fuera] = L[cerca]
    if r is not None and not ass:
        # bloques desplazados: en el orden del archivo, donde van seguidos (ordenados por tiempo, los vecinos que no
        # se movieron se meten entre ellos). En un ASS los solapes son normales (capas, carteles): ahí no se buscan
        for i, j, d, voz in bloques_desplazados(a * iv0[:, 0] + Lf, a * iv0[:, 1] + Lf, refs[donde], colocado):
            Lf[i:j + 1] += d
            informe.append(f"{nombre}: {j - i + 1} subtítulos seguidos ({mmss(iv0[i, 0])}-{mmss(iv0[j, 1])}) iban "
                           f"{-d:+.2f} s desplazados respecto a los de alrededor: se devuelven a su sitio"
                           + ("" if voz else " (por la huella que dejaban; la voz ahí no lo distingue)"))
            if not voz:
                avisos.append(f"{quien}: {mmss(iv0[i, 0])}-{mmss(iv0[j, 1])} devueltos a su sitio solo por "
                              "la huella que dejaban en el archivo, conviene comprobarlo")
    final = ((lambda x: mapear(x - t_audio, mapa)) if donde == "doblaje" else (lambda x: max(0.0, x / float(vel))))
    nuevo = np.array([(final(a * s + l), final(a * e + l)) for (s, e), l in zip(iv0, Lf)]).reshape(-1, 2)
    if duracion:
        # lo de después del final del resultado tampoco está, como lo de antes del principio (Black Mask: el final
        # de la otra versión y su crédito, dos minutos después del final del vídeo, alargaban el .mkv)
        nuevo = np.minimum(nuevo, duracion)
    if ass:
        cuenta = iter(range(len(mos)))

        def rep(m):
            i = next(cuenta)
            return m.group(1) + ass_tiempo(nuevo[i, 0]) + b"," + ass_tiempo(nuevo[i, 1]) + b","

        return ASS_T.sub(rep, datos), len(mos), informe, avisos
    quedan = []
    for e, (s, f) in zip(ents, nuevo):
        if f - s >= 0.05:            # un subtítulo de un trozo que se ha quitado queda en nada: fuera
            e["s"], e["e"] = s, f
            quedan.append(e)
    if any(x["s"] > y["s"] for x, y in zip(quedan, quedan[1:])):
        notas["fuera de orden (ordenados)"] = sum(x["s"] > y["s"] for x, y in zip(quedan, quedan[1:]))
        quedan.sort(key=lambda e: e["s"])
    if len(quedan) < len(ents):
        informe.append(f"{nombre}: {len(ents) - len(quedan)} subtítulos caen en trozos que no están en el resultado; "
                       "se quitan")
    retocar_srt(quedan, notas)
    if notas:
        informe.append(f"{nombre}: erratas del archivo corregidas: "
                       + ", ".join(f"{v} {k}" for k, v in notas.items()))
    if b"\r\r\n" in datos:
        informe.append(f"{nombre}: saltos de línea mal formados (\\r\\r\\n): se escriben bien")
    return escribir_srt(quedan, bom), len(quedan), informe, avisos


def ruta_subs_solo(video, idioma="es-ES", carpeta=None):
    """Subtítulo corregido del modo «solo subtítulos»: junto al vídeo o en `carpeta` (si ya hay uno con la etiqueta
    de antes, «[spa]», ese: lo ya hecho se reconoce)."""
    base = os.path.splitext(os.path.basename(video))[0]
    ruta = os.path.join(carpeta or os.path.dirname(video), f"{base}_[{idioma}]_SUBS_SYNC.srt")
    viejo = os.path.join(os.path.dirname(ruta), f"{base}_[spa]_SUBS_SYNC.srt")
    return viejo if not os.path.exists(ruta) and os.path.exists(viejo) else ruta


def audio_predeterminado(path):
    """Índice (de ffprobe) de la pista de audio predeterminada, la que suena al abrir el vídeo, o None si no se
    distingue (ninguna o todas marcadas)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                        "stream=index:stream_disposition=default", "-of", "json", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
    st = json.loads(r.stdout or "{}").get("streams") or []
    pred = [s["index"] for s in st if (s.get("disposition") or {}).get("default")]
    return pred[0] if pred and len(pred) < len(st) else None


def sincronizar_subtitulos(video, sub_path, out_path, p=print):
    """Modo «solo subtítulos»: el vídeo ya está hecho, con su audio (un final ya muxeado), y se le ajusta un subtítulo.
    Se compara con la voz del propio vídeo (con la pista predeterminada, o la primera, y con la primera en otro
    idioma: la doblada y la versión original van con la misma imagen), se corrigen sus erratas y, si estaba hecho para
    otra versión, su desfase, velocidad o montaje; se guarda en out_path con su informe al lado. Devuelve los avisos.
    (1.4.34) La voz de la predeterminada (en los finales, el castellano) se prefiere si encaja casi como la otra: con
    una RAW con voz rusa en off, la rusa encajaba algo más y el subtítulo quedaba 0,13 s tarde del castellano."""
    log = []

    def p2(msg=""):
        p(msg)
        log.append(msg)

    p2(linea_version())
    p2(f"Vídeo: {os.path.basename(video)}")
    p2(f"Subtítulo: {os.path.basename(sub_path)}")
    pistas = pistas_audio(video)
    if not pistas:
        raise RuntimeError("el vídeo no tiene audio con el que comparar el subtítulo")
    pred = audio_predeterminado(video)
    base = next((s for s in pistas if s["index"] == pred), pistas[0])
    elegidas = [base] + [s for s in pistas if s is not base and idioma_pista(s) != idioma_pista(base)][:1]
    clave = lambda s: f"vídeo ({idioma_iso(idioma_pista(s)) or 'pista ' + str(s['index'])})"
    refs = {}
    for s in elegidas:
        refs[clave(s)] = voz_referencia(cargar(video, s, AR, 2), max(0.0, float(s.get("start_time") or 0)))
    preferida = clave(base) if pred is not None and len(refs) > 1 else None
    p2("Se compara con la voz de: " + ", ".join(k[len("vídeo ("):-1] + (" (la predeterminada: se prefiere si encaja "
                                                                        "casi igual)" if k == preferida else "")
                                                for k in refs))
    mapa = dict(pre=0.0, k=0.0, L=[0.0], inicios=[0.0], fines=[1e12], vel=[1, 1])     # el vídeo tal cual
    # si no se puede comprobar, se deja como está (en el tiempo del vídeo)
    fin_video = max(r["t0"] + len(r["v"]) * r["escala"] / FR_VOZ for r in refs.values())
    datos, n, informe, avisos = preparar_subtitulo(sub_path, mapa, refs, 0.0, next(iter(refs)),
                                                   os.path.basename(sub_path), duracion=fin_video, preferida=preferida)
    for x in informe:
        p2(f"Subtítulos: {x}")
    p2("Avisos: " + ("ninguno" if not avisos else ""))
    for a in avisos:
        p2(f"  - {aviso_claro(a)}")
    with open(out_path, "xb") as f:
        f.write(datos)
    p2(f"Subtítulos: {n} líneas ajustadas -> {out_path}")
    with open(os.path.splitext(out_path)[0] + "_informe.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    return avisos


def muxear_subtitulo(video, srt, mkv, idioma="es-ES", titulo="Castellano", p=print):
    """MKV nuevo con el vídeo tal cual (todas sus pistas) y el subtítulo añadido detrás de los que ya tuviera, sin
    marcarlo como predeterminado. El vídeo de partida no se toca nunca. Devuelve la línea del informe."""
    if os.path.exists(mkv):
        linea = f"Ya existe el vídeo muxeado, no se toca: {mkv}"
        p(linea)
        return linea
    cod, mkvmerge = codificacion_texto(srt), ruta_mkvmerge()
    if mkvmerge:
        r = subprocess.run([mkvmerge, "-o", mkv, video, "--language", f"0:{idioma}", "--track-name", f"0:{titulo}",
                            "--default-track-flag", "0:no", "--sub-charset", f"0:{cod}", srt],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
        if r.returncode >= 2:           # 1 = terminó con advertencias
            borrar_si_existe(mkv)
            raise RuntimeError("mkvmerge falló: " + " ".join((r.stdout or r.stderr).strip().splitlines()[-2:]))
        etiqueta, con = idioma, "mkvmerge"
    else:
        etiqueta = (LEGADO.get(idioma.split("-")[0].lower(), idioma[:3].lower())
                    if "-" in idioma or len(idioma) == 2 else idioma)
        n = len(pistas_sub_doblaje(video))      # el nuevo va detrás de los que ya tenga
        r = subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", video, "-sub_charenc", cod, "-i", srt, "-map", "0",
                            "-map", "1:s:0", "-c", "copy", f"-metadata:s:s:{n}", f"language={etiqueta}",
                            f"-metadata:s:s:{n}", f"title={titulo}", f"-disposition:s:{n}", "0", mkv],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
        if r.returncode != 0:
            borrar_si_existe(mkv)
            raise RuntimeError("ffmpeg falló al muxear: " + " ".join(r.stderr.strip().splitlines()[-2:]))
        con = f"ffmpeg; sin MKVToolNix el idioma queda «{etiqueta}» en vez de «{idioma}»"
    linea = (f"Muxeado: {mkv} (primer audio sin tocar; subtítulo {etiqueta} «{titulo}» añadido detrás de los que "
             f"tuviera; con {con})")
    p(linea)
    return linea


# ---------------------------------------------------------------- forzados quemados en la imagen
# Algunos doblajes (emisiones de TV) traen los forzados (carteles, canciones) quemados en la imagen. Se buscan
# en la parte de abajo: letra blanca con borde negro que se queda quieta mientras el fondo cambia. Se leen
# con el OCR de Windows y pasan a un .srt con los mismos cortes que el audio.
# Crash Canyon 1x01 (MTV, 720x400): 49 forzados en ~40 s, a la vez que su cambio de plano; los carteles en
# mayúsculas sin errores, alguna palabra de las canciones en cursiva mal leída.

FZ_FRANJA = 0.55                 # se busca de esta altura hacia abajo
FZ_CLARO, FZ_OSCURO = 205, 90    # luma de la letra (blanca) y de su borde (negro)
FZ_NEUTRO = 10                   # la letra es blanca sin color: el crema de un cartel dibujado no vale
FZ_PASO = 5                      # se mira 1 de cada 5 fotogramas; los cambios se afinan al fotograma
FZ_ALTO = 576                    # los vídeos más altos se reducen a esta altura (sobra para leer)
FZ_ESCALA, FZ_MARGEN = 3, 20     # ampliación y margen blanco de las imágenes que lee el OCR
RE_PTS = re.compile(rb"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:\s*(-?[\d.]+)")
_NEUTRO = np.zeros(256, bool)
_NEUTRO[128 - FZ_NEUTRO:128 + FZ_NEUTRO + 1] = True
# también letra amarilla con borde oscuro (Jeff y unos aliens, Comedy Central: Y ~206 con p10 ~177, U 39-86,
# V 125-132): menos clara que la blanca, así que lleva su propio umbral de luma. El margen de color es estrecho: con
# V hasta 165 entraban la piel, los beis y los naranjas de los dibujos (223 tramos falsos en un episodio, y los
# subtítulos de las escenas con esos colores se perdían entre ellos)
FZ_CLARO_AM = 165
_AM_U = np.arange(256) <= 95
_AM_V = (np.arange(256) >= 120) & (np.arange(256) <= 138)


def _cerca(m, eje, r):
    """True donde hay un True a menos de r píxeles antes y también después, a lo largo del eje."""
    a, d = np.zeros_like(m), np.zeros_like(m)
    for k in range(1, r + 1):
        if eje == 1:
            a[:, k:] |= m[:, :-k]; d[:, :-k] |= m[:, k:]
        else:
            a[k:] |= m[:-k]; d[:-k] |= m[k:]
    return a & d


def _iou(a, b):
    u = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / u if u else 0.0


# Una sola lectura del vídeo del doblaje para los cambios de plano y los forzados quemados (pedido del usuario,
# 27-11-2026): con «Leer los forzados de la imagen», escanear_quemados volvía a decodificar el doblaje entero después de
# cortes_video, y decodificar es casi todo lo que tarda (el doblaje HEVC 1080p del Hulk 1x02, unos 9 min en su PC). Con
# la CPU (con la GPU los dos reducían la imagen de otra forma), cortes_video lo hace en un solo ffmpeg con la imagen
# repartida (los mismos filtros de cada uno: sale lo mismo) y lo de los forzados se queda en _QUEMADOS para cuando se
# piden; si algo falla así, cada uno por su lado, como antes
_PEDIR_QUEMADOS = set()             # doblajes (ruta absoluta) cuyos forzados quemados se van a pedir
_QUEMADOS = {}                      # (ruta absoluta, pista) -> lo de escanear_quemados ya leído con los cambios de plano


def franja_quemados(path, idx):
    """El tamaño al que se mira el vídeo para los forzados quemados (W, H), dónde empieza la franja de abajo (Y0) y
    su alto (BH), y el filtro de ffmpeg que la saca (vf)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", str(idx), "-show_entries",
                        "stream=width,height", "-of", "json", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", check=True, **SIN_VENTANA)
    s = json.loads(r.stdout)["streams"][0]
    f = min(1.0, FZ_ALTO / s["height"])
    W, H = int(s["width"] * f) // 4 * 4, int(s["height"] * f) // 4 * 4
    Y0 = int(H * FZ_FRANJA) // 4 * 4
    BH = H - Y0
    vf = SIN_COLOR + (f"scale={W}:{H}:flags=area," if f < 1 else "") + f"crop={W}:{BH}:0:{Y0},format=yuv420p,showinfo"
    return W, H, Y0, BH, vf


def escanear_quemados(path, idx, deco="cpu", p=print, proc=None):
    """Tramos de la franja inferior con texto quemado. Devuelve ([dict(t0, t1, img, off)], ancho, alto):
    tiempos del contenedor; img, la letra en negro sobre blanco y ampliada; off, su esquina en el fotograma.
    deco: con qué se decodifica (clave de DECODIFICADORES); si la GPU falla, se usa la CPU. proc: el ffmpeg que ya está
    sacando la franja (vf de franja_quemados) por su salida, en vez de lanzar uno (cortes_y_quemados). Si ya se
    buscaron con los cambios de plano (_QUEMADOS), lo de entonces."""
    if proc is None and (os.path.abspath(path), idx) in _QUEMADOS:
        p("  (ya buscados al leer los cambios de plano: el vídeo no se vuelve a leer)")
        return _QUEMADOS.pop((os.path.abspath(path), idx))
    W, H, Y0, BH, vf = franja_quemados(path, idx)
    esc = H / 400
    R = int(np.clip(round(5 * esc), 3, 8))          # grosor máximo del trazo, a cada lado
    c_min = int(150 * esc * esc)                    # píxeles de letra para que cuente como texto

    def rasgos(fr):
        """Píxeles de letra: claros, blancos sin color o amarillos, y con negro a los dos lados a menos de R (trazo
        fino con borde). Devuelve (letra, (blanco, amarillo)), los colores a media resolución, como el croma."""
        y, u, v = fr
        neu = _NEUTRO[u] & _NEUTRO[v]
        ama = _AM_U[u] & _AM_V[v]
        umbral = np.where(ama, FZ_CLARO_AM, FZ_CLARO).astype(np.uint8)
        claro = ((y.reshape(BH // 2, 2, W // 2, 2) >= umbral[:, None, :, None])
                 & (neu | ama)[:, None, :, None]).reshape(BH, W)
        osc = y <= FZ_OSCURO
        return claro & (_cerca(osc, 1, R) | _cerca(osc, 0, R)), (neu, ama)

    def reducir(t):
        return t[::2, ::2] | t[1::2, 1::2]

    def encaja(fr, ref):
        t = rasgos(fr)[0]
        return np.count_nonzero(t) >= c_min and _iou(reducir(t), ref) >= 0.5

    def imagen(ev):
        """Imagen limpia del texto: (imagen, esquina, color) o None si no parece un subtítulo. Un subtítulo es de un
        solo color: se prueba primero amarillo (un color tan concreto, centrado y en bloque, es el subtítulo) y si
        no, blanco. Decidirlo por el número de píxeles fallaba: lo blanco del dibujo (un plano con líneas, camisas)
        superaba a la letra amarilla y el subtítulo se perdía; y juntos, el texto en inglés del propio dibujo se
        colaba como una línea ilegible («1 o N ortTV IT 011FU O | PRIMER CONTACTO...»)."""
        nmin = max(1, 0.7 * ev["n"])
        neu = (ev["neu"] >= nmin).repeat(2, 0).repeat(2, 1)
        ama = (ev["ama"] >= nmin).repeat(2, 0).repeat(2, 1)
        # la luma de la letra: el mínimo de los fotogramas mirados o, con 5 o más, el percentil 20. Con el mínimo, un
        # fotograma del fundido de entrada (la letra medio transparente) borraba las letras finas: «T es a ens
        # cayeron del elo» en vez de «Tres aliens cayeron del cielo»
        Y = ev["ymin"] if len(ev["ys"]) < 5 else np.percentile(np.stack(ev["ys"]), 20, axis=0)
        base = ev["tsum"] >= nmin
        for color, mascara, umbral in (("amarillo", ama, FZ_CLARO_AM), ("blanco", neu, FZ_CLARO)):
            r = componer(base & mascara & (Y >= umbral), Y, color == "amarillo")
            if r is not None:
                return r + (color,)
        return None

    def componer(est, Y, amarillo):
        """La imagen del bloque de texto de la máscara est (letra de un color), o None."""
        lab, nl = label(est, structure=np.ones((3, 3)))
        if nl == 0:
            return None
        vale = np.bincount(lab.ravel()) >= 4
        vale[0] = False
        est = vale[lab]
        if np.count_nonzero(est) < c_min * 0.5:
            return None
        # el bloque de texto: letras, palabras y líneas cercanas entre sí; lo que queda aparte y lejos (el «+18» o el
        # logo de la cadena, fijos en una esquina) no cuenta: descentraba la caja y el subtítulo se descartaba
        # (Jeff y unos aliens: las canciones de 7:17 y 9:17, con el «+18» abajo a la derecha)
        # (en vertical, hasta una línea de separación: con 0,05 se partían los subtítulos de dos líneas)
        # (un filtro de máximos rectangular, que es separable: con binary_dilation y ese rectángulo se iba el 80 % del
        # tiempo de la lectura de forzados, 7 min por episodio 720p)
        juntos, nj = label(maximum_filter(est.view(np.uint8), size=(max(3, int(0.14 * BH)), max(3, int(0.04 * W)))))
        if nj > 1:
            est &= juntos == int(np.argmax(np.bincount(juntos[est], minlength=nj + 1)[1:]) + 1)
        ys, xs = np.nonzero(est)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        if abs((x0 + x1) / 2 - W / 2) > 0.12 * W:      # los subtítulos van centrados
            return None
        # la letra entera: desde lo seguro crece solo por lo que siempre es claro; el borde negro la frena
        # en un rótulo amarillo los trazos finos (r, l, i en cursiva) mezclan su color con el borde y quedan más
        # oscuros: se deja crecer por lo bastante claro sin mirar el color (el borde negro sigue frenándolo)
        cand = Y >= (130 if amarillo else 180)
        g = est
        for _ in range(12):
            g2 = binary_dilation(g) & cand
            if np.array_equal(g2, g):
                break
            g = g2
        g = binary_dilation(g)
        m0, m1, n0, n1 = max(0, y0 - 8), min(BH, y1 + 9), max(0, x0 - 12), min(W, x1 + 13)
        v = np.clip((Y[m0:m1, n0:n1].astype(np.float32) - 100) / 100, 0, 1) * g[m0:m1, n0:n1]
        v = zoom(v, FZ_ESCALA, order=1)
        img = np.pad((255 * (1 - v)).clip(0, 255).astype(np.uint8), FZ_MARGEN, constant_values=255)
        return img, (int(n0), int(m0 + Y0))

    NY, NC = W * BH, (W // 2) * (BH // 2)
    TAM = NY + 2 * NC

    def pasada(entrada, proc=None):
        """Lee el vídeo una vez (entrada: opciones de decodificación; o proc, el ffmpeg ya lanzado). Devuelve (tramos
        brutos, tiempos, fotogramas)."""
        if proc is None:
            proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-nostats", "-v", "info"] + entrada
                                    + ["-copyts", "-i", path, "-map", f"0:{idx}", "-an", "-sn", "-dn", "-fps_mode",
                                       "passthrough", "-vf", vf, "-f", "rawvideo", "-"],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, **SIN_VENTANA)
        pts = []
        # (con la GPU, vigilado: si se cuelga, se cierra y se prueba con la CPU; VigiaGPU)
        vigia = VigiaGPU(proc) if "-hwaccel" in entrada else None

        def leer_tiempos():
            for ln in proc.stderr:
                if vigia is not None:
                    vigia.latido()
                m = RE_PTS.search(ln)
                if m:
                    pts.append(float(m[1]))
        hilo = threading.Thread(target=leer_tiempos, daemon=True)
        hilo.start()
        buf = deque(maxlen=FZ_PASO)     # los últimos fotogramas, para afinar dónde empieza o acaba un texto
        brutos, ev, i, fin_ant = [], None, 0, 0

        def cerrar(ev):
            img = imagen(ev)
            if img is not None:
                brutos.append((ev["i0"], ev["i1"], img[0], img[1], img[2]))
        try:
            while True:
                b = proc.stdout.read(TAM)
                if len(b) < TAM:
                    break
                if vigia is not None:
                    vigia.latido()
                a = np.frombuffer(b, np.uint8)
                fr = (a[:NY].reshape(BH, W), a[NY:NY + NC].reshape(BH // 2, W // 2),
                      a[NY + NC:].reshape(BH // 2, W // 2))
                buf.append((i, fr))
                if i % FZ_PASO == 0:
                    t, (neu, ama) = rasgos(fr)
                    m = reducir(t)
                    hay = np.count_nonzero(t) >= c_min
                    sigue = ev is not None and hay and _iou(m, ev["ref"]) >= 0.5
                    if ev is not None and not sigue:
                        # acaba entre el fotograma mirado antes y este: en el primero que ya no encaja
                        fin = i
                        for j, f2 in list(buf)[:-1]:
                            if j >= ev["i1"] and not encaja(f2, ev["ref"]):
                                fin = j
                                break
                        ev["i1"] = fin_ant = fin
                        cerrar(ev)
                        ev = None
                    if hay and ev is None:
                        ini = i
                        for j, f2 in reversed(list(buf)[:-1]):
                            if j < fin_ant or not encaja(f2, m):
                                break
                            ini = j
                        ev = dict(i0=ini, n=0, ymin=fr[0].copy(), tsum=np.zeros((BH, W), np.uint16),
                                  neu=np.zeros(neu.shape, np.uint16), ama=np.zeros(ama.shape, np.uint16), ys=[],
                                  ref=m)
                    if ev is not None:
                        ev["n"] += 1
                        np.minimum(ev["ymin"], fr[0], out=ev["ymin"])
                        ev["tsum"] += t
                        ev["neu"] += neu        # en cuántos fotogramas mirados es blanco o amarillo
                        ev["ama"] += ama
                        ev["ys"].append(fr[0].copy())
                        if len(ev["ys"]) > 40:      # un rótulo largo: con uno de cada dos basta
                            ev["ys"] = ev["ys"][::2]
                        ev["i1"] = i + 1
                i += 1
        finally:
            proc.stdout.close()
            proc.wait()
            hilo.join(5)
            if vigia is not None:
                vigia.parar()
        if ev is not None:
            cerrar(ev)
        return brutos, pts, i

    # con GPU solo se decodifica allí (la franja se recorta en la CPU: los píxeles son los mismos)
    esperados = fotogramas_esperados(path, idx) if deco not in (None, "cpu") and proc is None else None
    for nombre, entrada, _ in intentos_decodificar(deco if proc is None else "cpu"):
        t_ini = time.time()
        brutos, pts, i = pasada(entrada, proc)
        if nombre == "CPU" or (i > 0 and (not esperados or i >= 0.97 * esperados)):
            break
        p(f"  No se ha podido decodificar con {nombre} ({i} fotogramas); se prueba de otra forma")
    if deco not in (None, "cpu") and proc is None:
        p(f"  Vídeo del doblaje decodificado con {nombre} en {time.time() - t_ini:.0f} s")
    if i == 0:
        raise RuntimeError(f"no se ha podido leer el vídeo de {os.path.basename(path)}")
    pts = np.sort(np.array(pts[:i], float))
    paso = float(np.median(np.diff(pts))) if len(pts) > 1 else 0.04
    tiempo = lambda k: float(pts[k]) if k < len(pts) else float((pts[-1] if len(pts) else 0) + (k - len(pts) + 1) * paso)
    tramos = [dict(t0=tiempo(i0), t1=tiempo(i1), img=img, off=off, color=color) for i0, i1, img, off, color in brutos
              if tiempo(i1) - tiempo(i0) >= 0.3]
    return tramos, W, H


def guardar_bmp(ruta, g):
    """Imagen en gris (uint8) como BMP de 24 bits, que el OCR de Windows lee sin más librerías."""
    h, w = g.shape
    fila = (w * 3 + 3) // 4 * 4
    datos = np.zeros((h, fila), np.uint8)
    datos[:, :w * 3] = np.repeat(g[::-1], 3, axis=1)
    cab = b"BM" + (54 + datos.size).to_bytes(4, "little") + bytes(4) + (54).to_bytes(4, "little")
    cab += (40).to_bytes(4, "little") + w.to_bytes(4, "little") + h.to_bytes(4, "little") + b"\1\0\x18\0"
    cab += bytes(4) + datos.size.to_bytes(4, "little") + (2835).to_bytes(4, "little") * 2 + bytes(8)
    with open(ruta, "wb") as f:
        f.write(cab + datos.tobytes())


# OCR de Windows (Windows.Media.Ocr) desde Windows PowerShell 5, que viene con Windows 10 y 11: nada que instalar.
# Primera línea de la salida: el idioma con el que se ha leído; después, por imagen, sus líneas con su caja.
OCR_PS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Esperar($op, [Type]$tipo) {
    $t = $asTask.MakeGenericMethod($tipo).Invoke($null, @($op)); $null = $t.Wait(-1); $t.Result
}
$motor = $null
if ([Windows.Globalization.Language]::IsWellFormed('__IDIOMA__')) {
    $motor = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('__IDIOMA__'))
}
if (-not $motor) { $motor = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
if (-not $motor) { throw 'el OCR de Windows no tiene ningún idioma instalado' }
$out = New-Object System.Collections.Generic.List[string]
$out.Add($motor.RecognizerLanguage.LanguageTag)
foreach ($ruta in [IO.File]::ReadAllLines('__LISTA__', [Text.Encoding]::UTF8)) {
    $f = Esperar ([Windows.Storage.StorageFile]::GetFileFromPathAsync($ruta)) ([Windows.Storage.StorageFile])
    $s = Esperar ($f.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $d = Esperar ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($s)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $b = Esperar ($d.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $r = Esperar ($motor.RecognizeAsync($b)) ([Windows.Media.Ocr.OcrResult])
    $lineas = @(foreach ($l in $r.Lines) {
        $x0 = 1e9; $y0 = 1e9; $x1 = -1e9; $y1 = -1e9
        foreach ($w in $l.Words) {
            $c = $w.BoundingRect
            $x0 = [Math]::Min($x0, $c.X); $y0 = [Math]::Min($y0, $c.Y)
            $x1 = [Math]::Max($x1, $c.X + $c.Width); $y1 = [Math]::Max($y1, $c.Y + $c.Height)
        }
        ,@($l.Text, [int]$x0, [int]$y0, [int]$x1, [int]$y1)
    })
    $out.Add((ConvertTo-Json -InputObject $lineas -Compress -Depth 3))
    $b.Dispose(); $s.Dispose()
}
[IO.File]::WriteAllLines('__SALIDA__', $out, (New-Object System.Text.UTF8Encoding $false))
"""


def ocr_windows(imagenes, idioma, carpeta):
    """Lee las imágenes con el OCR de Windows. Devuelve (idioma usado, [[(texto, x0, y0, x1, y1)] por imagen])."""
    if os.name != "nt":
        raise RuntimeError("el OCR de los forzados usa el de Windows")
    rutas = []
    for k, img in enumerate(imagenes):
        rutas.append(os.path.join(carpeta, f"{k:04d}.bmp"))
        guardar_bmp(rutas[-1], img)
    lista, salida = os.path.join(carpeta, "lista.txt"), os.path.join(carpeta, "ocr.txt")
    with open(lista, "w", encoding="utf-8") as f:
        f.write("\n".join(rutas))
    q = lambda s: s.replace("'", "''")
    script = OCR_PS.replace("__LISTA__", q(lista)).replace("__SALIDA__", q(salida)).replace("__IDIOMA__", q(idioma))
    ps = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "WindowsPowerShell", "v1.0",
                      "powershell.exe")
    r = subprocess.run([ps if os.path.isfile(ps) else "powershell.exe", "-NoProfile", "-NonInteractive",
                        "-EncodedCommand", base64.b64encode(script.encode("utf-16-le")).decode("ascii")],
                       capture_output=True, **SIN_VENTANA)
    if r.returncode != 0 or not os.path.exists(salida):
        try:
            err = (r.stderr or r.stdout).decode("oem", "replace")
        except LookupError:
            err = (r.stderr or r.stdout).decode("latin-1", "replace")
        linea = next((x.strip() for x in err.splitlines() if x.strip()), f"código {r.returncode}")
        raise RuntimeError(f"falló el OCR de Windows: {linea[:200]}")
    with open(salida, encoding="utf-8-sig") as f:
        filas = f.read().splitlines()
    return filas[0].strip(), [[tuple(l) for l in json.loads(x)] for x in filas[1:]]


def bloque_subtitulo(lineas, ancho):
    """Las líneas centradas de más abajo y seguidas: el subtítulo. Fuera el texto del propio dibujo."""
    cen = sorted((l for l in lineas if abs((l[1] + l[3]) / 2 - ancho / 2) <= 0.12 * ancho), key=lambda l: l[4])
    if not cen:
        return []
    bloque = [cen[-1]]
    for l in reversed(cen[:-1]):
        if bloque[-1][2] - l[4] > 0.8 * (bloque[-1][4] - bloque[-1][2]):
            break
        bloque.append(l)
    return bloque[::-1]


CORTAS = {"y", "a", "o", "e", "u", "de", "el", "la", "lo", "en", "un", "se", "me", "te", "le", "no", "si", "sí", "ya",
          "mi", "mí", "tu", "tú", "su", "es", "al", "ha", "he", "os", "ni", "eh", "ah", "oh", "ay", "yo", "va", "da",
          "di", "ve", "fe", "ti"}


def texto_valido(t):
    letras = sum(c.isalpha() for c in t)
    if not (letras >= 2 and letras >= 0.5 * sum(not c.isspace() for c in t)):
        return False
    # lecturas sin sentido (texto del propio dibujo, garabatos): varias «palabras» de una o dos letras que no son
    # palabras cortas del castellano, o con números («eunu TUE V 1»)
    pal = re.findall(r"\w+", t)
    raras = [w for w in pal if any(c.isdigit() for c in w) or (len(w) <= 2 and w.lower() not in CORTAS)]
    return len(raras) < max(2, 0.4 * len(pal))


RE_ABRE = re.compile(r"(^|[\s\"'(«])([iíìj|]{1,3})(\s?)(?=[A-ZÁÉÍÓÚÑ¿]|lJ)")
RE_RARO = re.compile(r"[@#$%^&*_=+{}\[\]|<>~`•€£§]|\b(?=\w*\d)(?=\w*[^\W\d_])\w+\b")
RE_MAYUS_L = re.compile(r"\b[A-ZÁÉÍÓÚÑÜl]*l[A-ZÁÉÍÓÚÑÜl]*\b")
# vocales que el castellano no usa: con circunflejo o tilde son la vocal sin más; con grave, la aguda
VOCALES_RARAS = str.maketrans("ÂÊÎÔÛÃÕâêîôûãõÀÈÌÒÙàèìòù", "AEIOUAOaeiouaoÁÉÍÓÚáéíóú")


def corregir_ocr(t, idioma):
    """Lo que el OCR confunde siempre en castellano: «¡» leído como i, el «!» que la cierra como ' / f l,
    la I como l en palabras en mayúsculas y letras sueltas en minúscula en un cartel todo en mayúsculas."""
    if idioma.lower().startswith("es"):
        t = t.translate(VOCALES_RARAS)
        t = RE_ABRE.sub(lambda m: m[1] + "¡" * len(m[2]), t).replace("¡lJ", "¡U")
        partes = re.split(r"(?=¡)", t)
        for k, s in enumerate(partes):
            if s.startswith("¡") and "!" not in s:
                partes[k] = re.sub(r"[’'/|fl1](\s*)$", r"!\1", s)
        t = "".join(partes)
        t = re.sub(r"(?<=\w)(,?)[.\-–—·•]{3}(?=\s|$)", r"\1...", t)        # «...» leído como «.--»
        lineas = []
        for x in t.split("\n"):
            x = RE_MAYUS_L.sub(lambda m: m[0].replace("l", "I") if sum(c.isupper() for c in m[0]) >= 2 else m[0], x)
            letras = [c for c in x if c.isalpha()]
            if len(letras) >= 4 and sum(c.isupper() for c in letras) >= 0.8 * len(letras):
                x = x.upper()
            lineas.append(x)
        t = "\n".join(lineas)
    return "\n".join(y for y in (re.sub(r"[ \t]+", " ", x).strip() for x in t.split("\n")) if y)


def forzados_quemados(es_path, t_audio, idioma="es-ES", deco="cpu", p=print):
    """Subtítulos quemados en la imagen del doblaje: ([(t0, t1, texto)] en el tiempo de su pista de audio,
    que empieza en t_audio dentro del contenedor; idioma con el que se han leído). (None, None) sin vídeo."""
    idx = pista_video(es_path)
    if idx is None:
        return None, None
    tramos, W, H = escanear_quemados(es_path, idx, deco, p)
    if not tramos:
        return [], idioma
    with tempfile.TemporaryDirectory(prefix="forzados_") as carpeta:
        usado, lecturas = ocr_windows([t["img"] for t in tramos], idioma, carpeta)
    ev = []
    for tr, lineas in zip(tramos, lecturas):
        ox, oy = tr["off"]
        cajas = [(tx, (a - FZ_MARGEN) / FZ_ESCALA + ox, (b - FZ_MARGEN) / FZ_ESCALA + oy,
                  (c - FZ_MARGEN) / FZ_ESCALA + ox, (d - FZ_MARGEN) / FZ_ESCALA + oy) for tx, a, b, c, d in lineas]
        bloque = bloque_subtitulo(cajas, W)
        if bloque:
            ev.append(dict(t0=tr["t0"] - t_audio, t1=tr["t1"] - t_audio, bloque=bloque, color=tr["color"],
                           texto=corregir_ocr("\n".join(l[0] for l in bloque), usado)))
    # el estilo de los subtítulos del episodio (altura de la línea y dónde acaban) deja fuera los rótulos de los
    # créditos y el texto suelto del dibujo. Manda el color con más subtítulos claros: los del otro color tienen que
    # parecerse a ellos (Jeff y unos aliens: todos amarillos; las letras blancas de una pantalla del dibujo, «Tur T»,
    # «OMMEN», iban a otra altura y con otra letra). Si manda el amarillo, sus rótulos pueden ir más arriba (la
    # traducción de un cartel: «INVASIÓN ALIENÍGENA», a media altura): un amarillo tan concreto ya es el subtítulo
    buenos = [e for e in ev if sum(c.isalpha() for c in e["texto"]) >= 6 and texto_valido(e["texto"])]
    colores = [e["color"] for e in buenos]
    manda = max(set(colores), key=colores.count) if colores else None
    buenos = [e for e in buenos if e["color"] == manda]
    if len(buenos) >= 3:
        fondo = float(np.median([e["bloque"][-1][4] for e in buenos]))
        alto = float(np.median([l[4] - l[2] for e in buenos for l in e["bloque"]]))
        letra = lambda e: all(0.6 * alto <= l[4] - l[2] <= 1.6 * alto for l in e["bloque"])
        sitio = lambda e: fondo - 1.5 * alto <= e["bloque"][-1][4] <= fondo + alto
        estilo = lambda e: letra(e) and (sitio(e) or (e["color"] == manda == "amarillo"))
    else:
        estilo = lambda e: e["bloque"][-1][4] >= 0.75 * H
    subs = []
    for e in ev:
        if not (texto_valido(e["texto"]) and estilo(e)):
            continue
        # el mismo texto partido en dos (cambia el fondo por debajo): uno solo
        if subs and e["t0"] - subs[-1][1] <= 0.25 and \
                difflib.SequenceMatcher(None, subs[-1][2], e["texto"]).ratio() >= 0.85:
            a = subs[-1]
            subs[-1] = (a[0], e["t1"], a[2] if a[1] - a[0] >= e["t1"] - e["t0"] else e["texto"])
        else:
            subs.append((e["t0"], e["t1"], e["texto"]))
    return subs, usado


def ruta_forzados(out_path):
    return os.path.splitext(out_path)[0] + "_forzados.srt"


def generar_forzados(es_path, t_audio, mapa, out_path, idioma="es-ES", p=print, deco="cpu"):
    """Lee los forzados quemados del doblaje y los guarda en _forzados.srt con los mismos cortes que el audio.
    Si ya existe (quizá corregido a mano), se deja. Devuelve (ruta o None, avisos)."""
    ruta = ruta_forzados(out_path)
    if os.path.exists(ruta):
        p(f"Forzados: ya existe {ruta}; se usa ese")
        return ruta, []
    p("Buscando subtítulos quemados en la imagen del doblaje (forzados)...")
    try:
        subs, usado = forzados_quemados(es_path, t_audio, idioma, deco, p)
    except Exception as e:
        p(f"Forzados: no se han podido leer ({e})")
        return None, [f"forzados: no se han podido leer ({e})"]
    if subs is None:
        p("Forzados: el doblaje no es un vídeo; no hay subtítulos quemados que leer")
        return None, []
    subs = [(mapear(a, mapa), mapear(b, mapa), tx) for a, b, tx in subs]
    subs = [s for s in subs if s[1] - s[0] >= 0.2]          # lo que cae en un trozo recortado se va
    if not subs:
        p("Forzados: no hay subtítulos quemados en la imagen del doblaje")
        return None, []
    with open(ruta, "x", encoding="utf-8-sig", newline="\r\n") as f:
        for n, (a, b, tx) in enumerate(subs, 1):
            f.write(f"{n}\n{srt_tiempo(a)} --> {srt_tiempo(b)}\n{tx}\n\n")
    p(f"Forzados quemados: {len(subs)} subtítulos leídos con OCR ({usado}) -> {ruta}")
    avisos = []
    if usado.split("-")[0].lower() != idioma.split("-")[0].lower():
        avisos.append(f"forzados: el OCR de Windows no tiene el idioma {idioma}; se han leído con {usado}")
    raros = 0
    for a, b, tx in subs:
        raro = bool(RE_RARO.search(tx))
        raros += raro
        p(f"Forzado {mmss(a):>9}-{mmss(b)}  {tx.replace(chr(10), ' | ')}" + ("   <- revisar" if raro else ""))
    if raros:
        avisos.append(f"forzados: {raros} con caracteres raros del OCR, conviene revisarlos en el .srt")
    return ruta, avisos


UNION_LADO = 3.0        # s a cada lado de una unión que se escuchan con Whisper (revisar_uniones)
UNION_PEGADA = 0.15     # s: la última palabra de un lado acaba (y la primera del otro empieza) así de cerca: voz pegada


def _whisper_listo(p, que):
    try:
        import faster_whisper  # noqa: F401
        return True
    except Exception:
        p(f"{que}: no está faster-whisper (pip install faster-whisper); se hace sin él")
        return False


def a_16k(x, fs):
    """Audio (mono o con canales) a fs -> mono float32 a 16 kHz, lo que escucha Whisper."""
    x = np.asarray(x, np.float32)
    x = x.mean(1) if x.ndim > 1 else x
    g = int(np.gcd(16000, int(fs)))
    return resample_poly(x, 16000 // g, int(fs) // g).astype(np.float32)


def palabras_doblaje(es, fs, idioma, p=print, modelo="small"):
    """Las palabras del doblaje según Whisper (small; CONFIRMAR_MODELO para confirmar), para colocar los recortes donde
    acaban las frases: función (desde, hasta) -> [(palabra, inicio, fin)] (s del doblaje), que guarda lo ya transcrito;
    o None sin Whisper."""
    if not _whisper_listo(p, "Cortes con Whisper"):
        return None
    lengua = (idioma or "es").split("-")[0].lower()
    hechos = {}

    def f(a, b):
        clave = (round(a, 2), round(b, 2))
        if clave not in hechos:
            i0, i1 = int(max(a, 0.0) * fs), int(min(b, len(es) / fs) * fs)
            a = i0 / fs             # (lo que se escucha empieza ahí: con a < 0, las palabras iban corridas)
            hechos[clave] = [(w, a + s, a + e) for w, s, e in
                             forzados_vo.palabras(a_16k(es[i0:i1], fs), lengua, modelo)] if i1 - i0 > fs // 2 else []
        return hechos[clave]
    return f


def voz_por_palabras(palabras):
    """Dónde se habla en el doblaje según Whisper, para montar (voz_dob): función (desde, hasta en s del doblaje,
    tramas) -> bool cada 10 ms, True en las palabras (con 0,1 s de margen). palabras: palabras_doblaje."""
    def f(a, b, n):
        v = np.zeros(max(int(n), 0), bool)
        if not len(v):
            return v
        for _, s, e in palabras(max(0.0, a - 2.0), b + 2.0):     # (con algo de contexto, Whisper oye mejor)
            i0, i1 = int((s - 0.1 - a) * 100), int(np.ceil((e + 0.1 - a) * 100))
            v[max(i0, 0):max(min(i1, len(v)), 0)] = True
        return v
    return f


def voz_por_palabras_audio(fs):
    """Dónde se habla en un trozo de audio (a fs) según Whisper, en su idioma (el que oiga), para montar (voz_ori):
    función (audio) -> bool cada 10 ms, True en las palabras (con 0,1 s de margen); y f.palabras(audio) -> sus palabras
    [(palabra, inicio, fin)] (s desde su principio), para ver dónde acaban sus frases (frase_de_palabras). Guarda lo ya
    escuchado (el montaje se rehace si su comprobación arregla algo: castellano_a_medias)."""
    hechos = {}

    def palabras_de(z):
        if len(z) // (fs // 100) < 50:
            return []
        clave = hashlib.md5(np.ascontiguousarray(z).tobytes()).hexdigest()
        if clave not in hechos:
            hechos[clave] = forzados_vo.palabras(a_16k(z, fs), None)
        return hechos[clave]

    def f(z):
        n = len(z) // (fs // 100)
        v = np.zeros(max(n, 0), bool)
        for _, s, e in palabras_de(z):
            v[max(int((s - 0.1) * 100), 0):max(min(int(np.ceil((e + 0.1) * 100)), n), 0)] = True
        return v
    f.palabras = palabras_de
    return f


def castellano_a_medias(piezas, dob, pausa_dob, dur, confirmar=None, dur_dob=np.inf):
    """Donde empieza o acaba cada trozo del doblaje en el resultado, lo que en el propio doblaje queda a media frase: una
    palabra partida o una frase que sigue al otro lado y no va ahí (corta_frase). En el resultado no se nota si al otro
    lado no hay voz (1x02, 24:24.84: tras la cortinilla, «...tados Unidos.», y la unión pasaba por buena). Sin los bordes
    que siguen al trozo de al lado también en el doblaje. piezas: [(desde, hasta, s del doblaje donde empieza o None)]
    (s del resultado, de montar); dob: palabras_doblaje; pausa_dob: función (s del doblaje) -> lo que dura ahí la pausa
    de la voz; dur: lo que dura el resultado; confirmar: palabras_doblaje con CONFIRMAR_MODELO, que vuelve a escuchar
    lo que dob da por partido (CONFIRMAR_LADO s a cada lado), o None; dur_dob: lo que dura el doblaje. Devuelve ([(t del
    resultado, s del doblaje, empieza, palabras de antes, de después, la partida o None, las palabras con las que se ha
    visto, (desde, hasta) de lo escuchado)], cuántos daba dob)."""
    bordes = [(a, s, True) for a, b, s in piezas if s is not None] + \
             [(b, s + b - a, False) for a, b, s in piezas if s is not None]
    malos, dudas = [], 0
    for t, s, empieza in sorted(bordes):
        if not 0.5 < t < dur - 0.5 or any(abs(t2 - t) < 0.05 and abs(s2 - s) < 0.05 and e2 != empieza
                                           for t2, s2, e2 in bordes):
            continue
        escuchado = (max(0.0, s - FRASE_CONTEXTO), s + FRASE_CONTEXTO)
        ws = dob(*escuchado)
        corta = corta_frase(ws, s, pausa_dob(s))
        if corta is None:
            continue
        dudas += 1
        if confirmar is not None:
            escuchado = (max(0.0, s - CONFIRMAR_LADO), s + CONFIRMAR_LADO)
            ws = confirmar(*escuchado)
            corta = corta_frase(ws, s, pausa_dob(s))
        if corta is not None:
            malos.append((t, s, empieza) + tuple(corta) + (ws, (escuchado[0], min(escuchado[1], dur_dob))))
    return malos, dudas


def texto_a_medias(malo):
    """Lo que se dice de un borde de castellano_a_medias."""
    t, s, empieza, antes, despues, partida, *_ = malo
    izq_t, der_t = " ".join(w for w, _, _ in antes[-5:]), " ".join(w for w, _, _ in despues[:5])
    que = (f"el castellano empieza a media frase («...{izq_t}» no va; sigue «{der_t}...»)" if empieza
           else f"el castellano acaba a media frase («...{izq_t}», y no va «{der_t}...»)")
    return que + (f", partiendo «{partida[0]}»" if partida else "")


# Autocomprobación de las uniones con el original (1.4.19). Hasta la 1.4.18 cada relleno iba a la lista de lo que hay
# que escuchar («conviene escuchar las uniones»): en una película, un centenar (Invasion, 1997: 95). Ahora, con Whisper,
# cada borde de un relleno junto al castellano se comprueba en el resultado y solo se pide escuchar lo que tenga algo,
# confirmado por dos medidas distintas (de 7 avisos de una sola medida, 6 eran falsos): el inglés cortado a media frase
# (la frase de Whisper sigue al otro lado y la voz del original, por su banda o su centro, no para en el borde), la
# frase inglesa sin voz que cabía (el castellano calla ahí según Whisper medium y según las pausas de su banda de voz)
# y un salto del nivel del fondo que el original no tiene ahí (con ventanas de dos largos). (Dos voces a la vez no
# hace falta mirarlo: dentro del relleno el castellano se quita, y solo van juntas en lo que va por debajo a propósito,
# SOLAPE_MAX como mucho)
UNION_VOZ_FUERA = 0.2        # s con voz del original (su banda o su centro) en lo que no se oye de la frase cortada...
UNION_VOZ_DENTRO = 1.0       # ...y voz en lo que se oye, a esto o menos del borde: la frase sigue de verdad al otro lado
UNION_FONDO = 6.0            # dB de salto del fondo en la unión que el original no tiene
UNION_FONDO_VENTANAS = (0.75, 1.5)      # s a cada lado (sin la voz) con que se mide el fondo
UNION_FONDO_SUENA = -50.0    # dB: con menos a un lado no suena nada ahí (el negro de un cambio de escena): no se mide


def medida_union(borde, hacia, t_dob, fs, out, x, x0, frases_x, voz_x, sin_voz, ov, d, pausas, plan=None, cabe=0.0,
                 habla_x=None, voz_cast=None):
    """Lo que se mide de un borde de relleno junto al castellano, ya montado, para autocomprobar_uniones. borde: muestra
    del resultado; hacia: +1 el principio del relleno, -1 el final; x: el original de alrededor, que empieza en la
    muestra x0 del resultado; frases_x (frases_de_palabras) y voz_x (mascara, 100 por segundo) en su tiempo; sin_voz:
    [(desde, hasta)] (s del resultado) de lo de este relleno que va sin voz; ov: s que van por debajo del castellano en
    este borde; d: s del doblaje en el borde (o None); pausas(desde, hasta): pausas_voz del doblaje; plan: lo que dijo el
    empalme (empalme_con_frases); cabe: s del trozo de castellano de al lado desde el borde. Para el fondo, la voz que
    no cuenta es la de las dos medidas: habla_x, dónde habla el original según Whisper (100 por segundo, en su tiempo),
    además de voz_x; voz_cast(desde, hasta): lo mismo del doblaje (voz_castellano, 100 por segundo), además de sus
    pausas."""
    t, tx, x_s = borde / fs, (borde - x0) / fs, x0 / fs
    H = fs // 100
    u = dict(t=t, hacia=hacia, t_dob=t_dob, d=d, ov=ov, sin_voz=list(sin_voz), plan=plan or "", frase=None,
             voz_sigue=False, fondo={}, cabia=[])
    f = next((f for f in frases_x if f[0] < tx - 0.1 and f[1] > tx + 0.1), None)
    if f is not None:
        u["frase"] = (x_s + f[0], x_s + f[1], f[2])
        if voz_x is not None:
            # (la frase sigue de verdad al otro lado: voz del original en lo que no se oye de ella, y en lo que se oye
            # cerca del borde; en la pausa de una coma también se corta: «What, | the outhouse?», Xena 6x10)
            vx_ = lambda a_, b_: int(np.asarray(voz_x[max(int(a_ * 100), 0):max(int(b_ * 100), 0)], bool).sum()) / 100
            fuera = (tx, f[1]) if hacia < 0 else (f[0], tx)
            dentro = (max(f[0], tx - UNION_VOZ_DENTRO), tx) if hacia < 0 else (tx, min(f[1], tx + UNION_VOZ_DENTRO))
            u["voz_sigue"] = vx_(*fuera) >= UNION_VOZ_FUERA and vx_(*dentro) >= 0.1
    # la frase que va sin voz en este borde: si fuera del relleno, en el castellano, cabía (sus pausas lo dicen)
    for z0, z1 in sin_voz:
        if not (abs(z1 - t) < 0.06 if hacia < 0 else abs(z0 - t) < 0.06) or u["frase"] is None or d is None:
            continue
        f0, f1, texto = u["frase"]
        extra = VOZ_MARGEN + EMPALME_HOLGURA
        largo = (f1 - t if hacia < 0 else t - f0) + extra
        if largo > cabe:
            continue                                    # (no cabía en el trozo de castellano de al lado)
        i0, i1 = (d, d + largo) if hacia < 0 else (d - largo, d)
        if any(q0 <= i0 + 0.05 and q1 >= i1 - 0.05 for q0, q1 in pausas(i0, i1)):
            u["cabia"].append((i0, i1, texto))
    # el fondo a cada lado (sin la voz de ninguno, ni lo que va sin voz o por debajo), en el resultado y en el original
    if d is None or ov > 0:
        return u
    vx = np.asarray(voz_x, bool) if voz_x is not None else np.zeros(0, bool)
    if habla_x is not None:
        hx = np.asarray(habla_x, bool)[:len(vx)]
        vx = vx.copy()
        vx[:len(hx)] |= hx

    def ext(tramas):
        i = (tramas - x0) // H
        return np.where((i >= 0) & (i < len(vx)), vx[np.clip(i, 0, max(len(vx) - 1, 0))] if len(vx) else False, False)

    # (aquí, los niveles cada 10 ms y la voz que ya se sabe; la del castellano según Whisper, solo del montaje que vale,
    # en autocomprobar_uniones: con cada vuelta de montar_comprobado se escucharía otra vez)
    Wm = max(UNION_FONDO_VENTANAS)
    n0, n1 = borde - int(round(Wm * fs)), borde + int(round(Wm * fs))
    if n0 < x0 or n1 > x0 + len(x) or n0 < 0 or n1 > len(out):
        return u
    m = (n1 - n0) // H
    tramas = n0 + np.arange(m) * H
    db_ = lambda z: 10 * np.log10(np.mean(np.asarray(z[:m * H], np.float64).reshape(m, H, -1) ** 2, axis=(1, 2)) + 1e-12)
    en_voz = ext(tramas)
    relleno = (tramas >= borde) == (hacia > 0)
    sv = np.array([any(z0 <= n / fs <= z1 for z0, z1 in sin_voz) for n in tramas], bool)
    c = d + (tramas - borde) / fs                       # (s del doblaje, del lado del castellano)
    q = pausas(float(c[0]), float(c[-1]) + 0.01)
    calla = np.array([any(q0 <= ci <= q1 for q0, q1 in q) for ci in c], bool)
    u["fondo"] = dict(k=int(round(Wm * 100)), res=db_(out[n0:n0 + m * H]), ori=db_(x[n0 - x0:n0 - x0 + m * H]),
                      voz_ori=en_voz, relleno=relleno, voz_res=np.where(relleno, en_voz | sv, ~calla),
                      cast=(float(c[0]), float(c[-1]) + 0.01), voz_cast=voz_cast)
    return u


def nivel_fondo(db, voz):
    """El nivel del fondo (mediana de las tramas sin voz) o None con menos de 20 tramas sin voz."""
    ok = ~np.asarray(voz, bool)
    return float(np.median(db[ok])) if ok.sum() >= 20 else None


def saltos_del_fondo(fd):
    """Lo que salta el fondo en la unión en el resultado menos lo que salta en el original (dB), con cada ventana de
    UNION_FONDO_VENTANAS; None en las que no se puede medir (poca cosa sin voz, o un lado sin sonido)."""
    voz_res, k = fd["voz_res"].copy(), fd["k"]
    if fd.get("voz_cast") is not None:         # (la voz castellana según Whisper, además de sus pausas)
        vc = np.asarray(fd["voz_cast"](*fd["cast"]), bool)[:len(voz_res)]
        voz_res[:len(vc)] |= vc & ~fd["relleno"][:len(vc)]
    out = []
    for W in UNION_FONDO_VENTANAS:
        n = int(round(W * 100))
        izq, der = slice(max(k - n, 0), k - 5), slice(k + 5, k + n)
        r = [nivel_fondo(fd["res"][s], voz_res[s]) for s in (izq, der)]
        o = [nivel_fondo(fd["ori"][s], fd["voz_ori"][s]) for s in (izq, der)]
        out.append(None if None in r or None in o or min(r) < UNION_FONDO_SUENA else (r[1] - r[0]) - (o[1] - o[0]))
    return out


def autocomprobar_uniones(registro, confirmar=None, p=print):
    """Lo de cada borde (medida_union) juzgado: [(s del resultado, qué tiene)] de los que conviene escuchar. Con
    confirmar (palabras_doblaje con CONFIRMAR_MODELO), lo que va sin voz y cabía según las pausas tiene que confirmarlo
    también Whisper (que el castellano no diga nada ahí)."""
    malos = []
    for u in registro:
        que = []
        f = u["frase"]
        if f is not None and u["voz_sigue"]:
            t = u["t"]
            dentro = (t, f[1]) if u["hacia"] > 0 else (f[0], t)
            fuera = (f[0], t) if u["hacia"] > 0 else (t, f[1])
            callado = all(any(z0 - 0.05 <= s <= z1 + 0.05 for z0, z1 in u["sin_voz"])
                          for s in np.arange(dentro[0] + 0.05, dentro[1] - 0.04, 0.1))
            if not callado and fuera[1] - fuera[0] > FRASE_COLA:
                que.append(f"el inglés se corta a media frase («{f[2][:60]}»)")
        for i0, i1, texto in u["cabia"]:
            if "dice lo mismo" in u["plan"]:
                continue                    # (va sin voz a propósito: el castellano dice justo eso)
            if confirmar is not None and any(e > i0 + 0.05 and s < i1 - 0.05
                                             for _, s, e in confirmar(max(0.0, i0 - 2.0), i1 + 2.0)):
                continue
            que.append(f"la frase inglesa «{texto[:60]}» va sin voz y cabía (el castellano calla ahí)")
        saltos = saltos_del_fondo(u["fondo"]) if u["fondo"] else [None]
        if None not in saltos and all(abs(s) >= UNION_FONDO for s in saltos) and len({s > 0 for s in saltos}) == 1:
            s = min(saltos, key=abs)
            que.append(f"el fondo {'sube' if s > 0 else 'baja'} {abs(s):.0f} dB de golpe y en el original no")
        if que:
            malos.append((u["t"], "; ".join(que)))
    return malos


def montar_comprobado(es, fs, k, L, cortes, en_len, pre, original, lienzo_, zonas, curva, puentes, palabras,
                      voz_original, voz_doblaje, forz_idioma, p, avisos, confirmar=None, voz_ori=None, traducir=None,
                      revisados=None):
    """El montaje (montar) y, con Whisper (palabras: palabras_doblaje), su comprobación antes de guardarlo: donde empieza
    o acaba cada trozo del doblaje, lo que en el propio doblaje queda a media frase (castellano_a_medias, confirmado con
    CONFIRMAR_MODELO) va con el audio original hasta donde acaba la frase (FRAGMENTO_MAX s como mucho) y se vuelve a
    montar; lo que no tiene arreglo se dice. (Antes lo decidían el recorte y el empalme cada uno con lo que oía Whisper
    small en su trozo, y la comprobación con el suyo: no coincidían, y de 7 avisos en 1x01 y 1x02 seis eran falsos.)
    lienzo_: lienzo(carpeta) o None; zonas: lo que va con el original (se le añade lo de la comprobación); voz_original,
    voz_doblaje: los de montar; avisos: lista a la que se añade lo que no tiene arreglo. confirmar, voz_ori, traducir:
    los de Whisper, o None (se hacen aquí: palabras_doblaje con CONFIRMAR_MODELO, voz_por_palabras_audio,
    traductor_doblaje). revisados: lista a la que se añaden (desde, hasta) (muestras del resultado) de los rellenos
    cuyas uniones con el castellano se han comprobado y están bien (autocomprobar_uniones): no hace falta escucharlos.
    Devuelve (out, colocación, rellenos, sin_voz, piezas), como montar."""
    if palabras:
        confirmar = confirmar or palabras_doblaje(es, fs, forz_idioma, p, CONFIRMAR_MODELO)
        voz_ori = voz_ori or voz_por_palabras_audio(fs)
        traducir = traducir or traductor_doblaje(es, fs, forz_idioma)
    else:
        confirmar = voz_ori = traducir = None
    pausa_dob = lambda s: max([b - a for a, b in pausas_voz(es, fs, s - 0.01, s + 0.01) if a <= s <= b] + [0.0])
    pausa_dob_entre = lambda a, b: sum(max(min(q1, b) - max(q0, a), 0.0) for q0, q1 in pausas_voz(es, fs, a, b))
    cuenta = []                 # (por vuelta: los que da small, los confirmados)
    arreglados, quedan = 0, []
    for vuelta in range(VUELTAS_MEDIA_FRASE + 1):
        sin_voz, piezas, dicho, repetidas, registro = [], [], [], [], []
        out, coloc, rellenos = montar(es, fs, k, L, cortes, en_len, pre, original, lienzo_,
                                      [(z["d0"], z["d1"], z["a"]) for z in zonas], curva, puentes,
                                      dicho.append if palabras else p, voz_original=voz_original,
                                      voz_doblaje=voz_doblaje, sin_voz=sin_voz, piezas=piezas,
                                      voz_dob=voz_por_palabras(palabras) if palabras else None, voz_ori=voz_ori,
                                      traducir=traducir, repetidas=repetidas,
                                      registro=registro if palabras and curva is None else None)
        if not palabras or curva is not None:
            break
        malos, dudas = castellano_a_medias(piezas, palabras, pausa_dob, len(out) / fs, confirmar, len(es) / fs)
        cuenta.append((dudas, len(malos)))
        nuevas, quedan = [], []
        for malo in malos:
            t, s, empieza, ws, escuchado = malo[0], malo[1], malo[2], malo[-2], malo[-1]
            tr = trozo_de_frase(ws, s, 1 if empieza else -1, pausa_dob_entre, escuchado)
            if tr is None or tr[1] - tr[0] > FRAGMENTO_MAX or vuelta == VUELTAS_MEDIA_FRASE or \
                    any(z["d0"] - 0.01 <= tr[0] and tr[1] <= z["d1"] + 0.01 for z in zonas):
                quedan.append(malo)
            else:
                nuevas.append((tr, malo))
        # un trozo corto de castellano sin voz entre dos rellenos (PUENTE_CALLA s o menos), también con el original:
        # la frase del original que lo cruza se oye entera (1x01, 32:17,3-32:18,7 del resultado: 1,45 s de pausa
        # castellana partían «I have now reached a point [...] any further in the direction I want to travel»)
        calla = []
        bordes_r = [(r0 / fs, r1 / fs) for _, r0, r1, _ in rellenos]
        habla = lambda ws_, d0_, d1_: any(e_ > d0_ + 0.1 and s_ < d1_ - 0.1 for _, s_, e_ in ws_)
        for a_p, b_p, s_p in piezas if vuelta < VUELTAS_MEDIA_FRASE else ():
            d0, d1 = (s_p, s_p + b_p - a_p) if s_p is not None else (0.0, 0.0)
            if s_p is None or b_p - a_p > PUENTE_CALLA or \
                    not any(abs(r1 - a_p) < 0.05 for _, r1 in bordes_r) or \
                    not any(abs(r0 - b_p) < 0.05 for r0, _ in bordes_r) or \
                    any(z["d0"] - 0.01 <= d0 and d1 <= z["d1"] + 0.01 for z in zonas) or \
                    habla(confirmar(max(0.0, d0 - 2.0), d1 + 2.0), d0, d1):
            # (sin voz según CONFIRMAR_MODELO, como lo de media frase: small alargaba «Ha» 0,8 s hacia atrás
            # dentro de la pausa, 32:12,67 del doblaje, y el puente no se hacía)
                continue
            calla.append((d0 - 0.001, d1 + 0.001, a_p))
        if not nuevas and not calla:
            break
        for (d0, d1), malo in nuevas:
            # (1 ms más allá del borde del trozo: justo en él, el redondeo a muestras dejaba un trozo vacío)
            d0, d1 = (d0 - 0.001, d1) if malo[2] else (d0, d1 + 0.001)
            porque = f"lo que queda de una frase donde {'empieza' if malo[2] else 'acaba'} un trozo del doblaje"
            zonas.append(dict(z0=0.0, z1=0.0, d0=d0, d1=d1, a=d0, b=d1, n=0, m=0, tipo="vo", porque=porque))
            p(f"Con el audio original: {mmss(d0)}-{mmss(d1)} del doblaje, {porque} ({mmss(malo[0])} del "
              f"resultado: {texto_a_medias(malo)})")
        for d0, d1, t_out in calla:
            porque = "un trozo corto del doblaje sin voz entre dos con el audio original"
            zonas.append(dict(z0=0.0, z1=0.0, d0=d0, d1=d1, a=d0, b=d1, n=0, m=0, tipo="vo", porque=porque))
            p(f"Con el audio original: {mmss(d0)}-{mmss(d1)} del doblaje, {porque} ({mmss(t_out)} del resultado)")
        arreglados += len(nuevas) + len(calla)
        # (el montaje de esta vuelta no sirve: fuera antes de hacer el siguiente, que un episodio es 1 GB)
        ruta_ = getattr(out, "filename", None)
        out = coloc = rellenos = None
        if ruta_:
            try:
                os.remove(ruta_)
            except OSError:
                pass
    for linea in dicho if palabras else ():
        p(linea)
    avisos += repetidas                 # (las del último montaje, el que vale)
    if palabras and curva is None:
        p(f"Castellano a media frase (donde empieza o acaba cada trozo, mirado en el doblaje): "
          f"{cuenta[0][0]} según Whisper small, {cuenta[0][1]} confirmados con {CONFIRMAR_MODELO}"
          + (f"; {arreglados} con el audio original hasta donde acaba la frase ({len(cuenta) - 1} montajes más)"
             if arreglados else "")
          + (f"; sin arreglo: {len(quedan)}" if quedan else ""))
        for malo in quedan:
            p(f"Unión {mmss(malo[0])}: {texto_a_medias(malo)}; no tiene arreglo con el original (lo que queda de "
              f"la frase pasa de {FRAGMENTO_MAX:.0f} s o no se ve dónde acaba): se queda en castellano")
            avisos.append(f"unión {mmss(malo[0])}: {texto_a_medias(malo)}; se queda en castellano, conviene escucharlo")
    if registro:
        # (las uniones con el original del montaje que vale: solo se pide escuchar lo que tenga algo)
        malos = autocomprobar_uniones(registro, confirmar, p)
        for t, que in malos:
            p(f"Unión {mmss(t)}: {que}")
            avisos.append(f"[revisar] unión {mmss(t)}: {que}" if "fondo" not in que or ";" in que else
                          f"unión {mmss(t)}: {que}; conviene escucharlo")
        # (y lo que ya se avisa en una unión —el castellano a media frase sin arreglo, una frase repetida— también
        # cuenta: ese relleno hay que escucharlo)
        # (las de «relleno», sin el retraso del principio; las de «unión», con él)
        otros = [_seg(m[2]) + (pre / fs if m[1] == "relleno" else 0.0) for a_ in avisos
                 for m in [re.match(r"(?:\[revisar\] )?(unión|relleno) (\d+:\d\d(?:\.\d+)?):", a_)] if m]
        n_bien = 0
        for _, a0, a1, _ in rellenos:
            bordes = [u for u in registro if a0 / fs - 0.01 <= u["t"] <= a1 / fs + 0.01]
            if bordes and not any(a0 / fs - 0.5 <= t <= a1 / fs + 0.5 for t, _ in malos) and \
                    not any(a0 / fs - 0.5 <= t <= a1 / fs + 0.5 for t in otros):
                n_bien += 1
                if revisados is not None:
                    revisados.append((a0, a1))
        n_m = len({round(t, 1) for t, _ in malos})
        p(f"Uniones con el original comprobadas: {len(registro)} (de {len(rellenos)} rellenos); "
          + (f"{n_m} para escuchar (arriba); " if n_m else "ninguna para escuchar; ")
          + f"{n_bien} relleno{'s' if n_bien != 1 else ''} sin nada que escuchar")
    return out, coloc, rellenos, sin_voz, piezas


def revisar_uniones(out_path, piezas, idioma, p=print, original=None, pre_s=0.0, rellenos=()):
    """La comprobación de los cortes en el resultado: cada unión (donde empieza o acaba un trozo del doblaje: con otro
    trozo, con el original o con el silencio) se escucha con Whisper, UNION_LADO s a cada lado y cada lado por separado
    (en un idioma, Whisper traduce lo que oye del otro). Si la voz sigue pegada a los dos lados (las palabras a menos de
    UNION_PEGADA s de la unión), es una frase partida o dos frases pegadas sin pausa (El último superviviente 1x01,
    21:03: «...puede salvarle la vida, que pueden ayudarnos como estas espadañas»): se dice con sus palabras. piezas:
    [(desde, hasta, s del doblaje donde empieza o None)] (s del resultado) de los trozos del doblaje. original: función
    () -> la pista original entera, mono a 16 kHz (desde su principio; en el resultado va pre_s s más tarde), para ver si
    un relleno empieza o acaba a media frase del original (lo que dice justo al otro lado de la unión). rellenos:
    [(desde, hasta)] (s del resultado) de lo que va con el original (un hueco de 0,1 s entre dos trozos va con el fondo
    del castellano). (Lo que queda a media frase mirado en el propio doblaje, al montar: castellano_a_medias.)
    Devuelve los avisos."""
    if not piezas or not _whisper_listo(p, "Uniones con Whisper"):
        return []
    lengua = (idioma or "es").split("-")[0].lower()
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", out_path, "-map", "0:a:0", "-ac", "1", "-ar",
                                      "16000", "-f", "f32le", "-"], capture_output=True, **SIN_VENTANA).stdout,
                      np.float32)
    dur = len(x) / 16000
    puntos = sorted({round(t, 2) for a, b, *_ in piezas for t in (a, b) if 0.5 < t < dur - 0.5})
    uniones = [t for n, t in enumerate(puntos) if n == 0 or t - puntos[n - 1] > 0.05]
    del_original = lambda t: any(a <= t <= b for a, b in rellenos)
    p(f"Uniones con Whisper: escuchando {len(uniones)} uniones del resultado ({UNION_LADO:.0f} s a cada lado)...")
    avisos, malas, medias = [], 0, 0
    xo = None                       # (el original entero a 16 kHz, si hace falta)
    for t in uniones:
        lados = []
        for a, b in ((t - UNION_LADO, t), (t, t + UNION_LADO)):
            trozo = x[int(max(a, 0) * 16000):int(min(b, dur) * 16000)]
            lados.append(forzados_vo.palabras(trozo, None if del_original((a + b) / 2) else lengua)
                         if len(trozo) > 8000 else [])
        izq, der = lados
        # un relleno con el original que empieza (o acaba) a media frase del original: lo que dice el original justo
        # al otro lado de la unión (lo que no se oye) sigue pegado a lo que sí se oye
        rel_der, rel_izq = del_original(t + 0.1), del_original(t - 0.1)
        cierra_ = lambda w: bool(re.search(r"[.?!]$", w)) and not w.endswith("...")
        # (lo que se oye del original llega hasta la unión y, si acaba en ella, sin cerrar la frase; y lo que no se oye
        # sigue a menos de FRASE_FIN_HUECO s: 1x02 9:29, «...to a river and» y 0,45 s después «back to civilization»)
        if original is not None and (rel_der and der and der[0][1] <= 2 * UNION_PEGADA or
                                     rel_izq and izq and UNION_LADO - izq[-1][2] <= 2 * UNION_PEGADA
                                     and not cierra_(izq[-1][0])):
            if xo is None:
                xo = original()
            a_o, b_o = (t - UNION_LADO, t) if rel_der else (t, t + UNION_LADO)
            fuera_o = xo[int(max(a_o - pre_s, 0) * 16000):int(max(b_o - pre_s, 0) * 16000)]
            po = forzados_vo.palabras(fuera_o, None) if len(fuera_o) > 8000 else []
            if po and (UNION_LADO - po[-1][2] <= FRASE_FIN_HUECO and not cierra_(po[-1][0]) if rel_der
                       else po[0][1] <= FRASE_FIN_HUECO):
                medias += 1
                oido = der[:6] if rel_der else izq[-6:]
                callado = po[-4:] if rel_der else po[:4]
                texto_o = " ".join(w for w, _, _ in oido)
                texto_c = " ".join(w for w, _, _ in callado)
                que = (f"el original empieza a media frase («{texto_c}» no se oye, sigue «{texto_o}...»)" if rel_der
                       else f"el original acaba a media frase («...{texto_o}», y no se oye «{texto_c}»)")
                p(f"Unión {mmss(t)}: {que}")
                avisos.append(f"[revisar] unión {mmss(t)}: {que}")
        if not izq or not der or UNION_LADO - izq[-1][2] > UNION_PEGADA or der[0][1] > UNION_PEGADA:
            continue
        # (con «...» o «…» Whisper marca lo que se queda a medias: no cierra la frase)
        cierra = bool(re.search(r"[.?!]$", izq[-1][0])) and not izq[-1][0].endswith("...")
        partida = not cierra or der[0][0][:1].islower()
        malas += 1
        texto = (f"«...{' '.join(w for w, _, _ in izq[-6:])}» | «{' '.join(w for w, _, _ in der[:6])}...»")
        que = "frase partida" if partida else "dos frases pegadas sin pausa"
        p(f"Unión {mmss(t)}: la voz sigue a los dos lados, {que}: {texto}")
        avisos.append(f"[revisar] unión {mmss(t)}: {que} {texto}")
    p(f"Uniones revisadas con Whisper: {len(uniones)}; " +
      (f"{malas} con la voz pegada a los dos lados (arriba)" if malas else "ninguna con la voz pegada a los dos lados")
      + (f"; {medias} con el original a media frase" if medias else ""))
    return avisos


def forzados_de_la_vo(out_path, rellenos, sin_voz, modelo, previo, con_ocr, p=print):
    """Los forzados de lo que va con el audio original (forzados_vo.crear): los rellenos [(desde, hasta)] (s del
    resultado), sin sus trozos sin voz, transcritos y traducidos en _forzados.srt, junto a los del OCR de esta misma vez.
    Uno de antes (previo: quizá corregido a mano) se deja. Devuelve los avisos."""
    ruta = ruta_forzados(out_path)
    if previo:
        if not con_ocr:             # (con el OCR, ya lo ha dicho generar_forzados)
            p(f"Forzados: ya existe {ruta}; se usa ese")
        return []
    trozos = []
    for a, b in rellenos:
        pos = a
        for x, y in sorted((max(a, x), min(b, y)) for x, y in sin_voz if min(b, y) > max(a, x)):
            if x > pos:
                trozos.append((pos, x))
            pos = max(pos, y)
        if b > pos:
            trozos.append((pos, b))
    if not trozos:
        p("Forzados de la VO: no va nada con el audio original")
        return []
    try:
        _, avisos = forzados_vo.crear(out_path, trozos, ruta, modelo, p, juntar=True)
    except Exception as e:
        avisos = [f"forzados de la VO: no se han podido hacer ({type(e).__name__}: {e})"]
    for a_ in avisos:
        p("Forzados de la VO: " + a_.split(": ", 1)[-1])
    return avisos


# ---------------------------------------------------------------- flujo principal

def mmss(t):
    t = round(float(t), 2)      # (sin redondear antes, 119,996 s salía «1:60.00»)
    if t < 0:                   # (-3,11 s salía «-1:56.89»: el resto de la división, del minuto de antes)
        return "-" + mmss(-t)
    return f"{int(t // 60)}:{t % 60:05.2f}"


PARECIDO_ORIGINAL = 0.8     # una pista que se parece tanto al original es la versión original
# la versión original por su idioma sirve de guía aunque se parezca poco (otro máster, en MP3: El increíble Hulk T3, el
# inglés de los AVI frente al Blu-ray, 0,37-0,74; el castellano, 0,04-0,31) si se parece al menos esto...
GUIA_IDIOMA_MIN = 0.3
GUIA_IDIOMA_MARGEN = 0.2    # ...y esto más que la doblada (con 0,5 y 0,1 se quedaban sin guía el 3x02, 3x03 y 3x05, y
                            # medidos con la imagen salían peor: el 3x02, 19 cortes y dos [revisar] frente a 13 y ninguno)
# con menos ventanas fiables que esto, y si los dos archivos son vídeos, se mide con los cambios de plano:
# Crash Canyon 1x01 (castellano MP3, ~3 % de ventanas) salía 68 ms desviado con audio y exacto con vídeo
AUDIO_FIABLE = 0.25


def parecido_pista(a, b):
    """Parecido (0-1) de una pista del doblaje con el original, para saber si es la versión original: la mejor
    correlación de ventanas de 20 s. Una deriva de reloj la baja (40 ppm son 0,8 ms en 20 s: la versión original de
    un doblaje fabricado daba 0,71 y parecía otra mezcla), así que, si no llega, se prueba también con el original
    estirado hasta ±300 ppm alrededor del desfase encontrado. Una mezcla distinta no sube: difiere en el diálogo."""
    lag, c = desfase_inicial(a, b)
    if c >= PARECIDO_ORIGINAL:
        return c
    W, S = 20 * AR, AR                  # ventana y búsqueda de ±1 s alrededor del desfase
    for t0 in (60, 180, 300, 420, 600):
        s = t0 * AR
        o = s + int(round(lag * AR)) - S
        if s + W > len(a) or o < 0:
            continue
        for d in np.arange(-300, 301, 20) * 1e-6:
            pos = o + np.arange(W + 2 * S) * (1 + d)
            if not d or pos[-1] >= len(b) - 1:
                continue
            i0 = int(pos[0])
            trozo = b[i0:int(pos[-1]) + 2]
            cc = ncc_curve(a[s:s + W], np.interp(pos - i0, np.arange(len(trozo)), trozo))
            if cc is not None:
                c = max(c, float(cc.max()))
        if c >= PARECIDO_ORIGINAL:
            break
    return c


# La guía se reconoce por sus diálogos (dialogos_iguales), que no dependen del máster ni de cómo esté la onda. Si son los del
# original y la onda apenas se parece, no es «otro máster»: le pasa algo, y se busca qué (enderezar_guia). Probado con el
# inglés de un episodio estropeado de 21 maneras (1.4.39): la onda fallaba con la polaridad invertida (0,45), un canal del
# revés (0,31), solo lo que no es voz (L-R, 0,31), un zumbido de 50 Hz (0,39) o una cinta que baila (0,36); los diálogos
# daban 0,91-1,00 en todas, y 0,40 el castellano. Bajar el mínimo de la onda (GUIA_IDIOMA_MIN, 1.4.30) solo lo tapaba
ONDA_GUIA = 0.4             # parecido de la onda (cuartil bajo de sus ventanas de diálogo) con el que se puede medir
ONDA_GUIA_GANA = 0.1        # lo que tiene que mejorar otra señal (del revés, un solo canal...) para medir con ella


def enderezar_guia(x, en_m, lugares):
    """La pista x (n, 2), con los mismos diálogos que el original, pero con la onda poco parecida: la señal suya que mejor
    encaja con en_m (el original en mono) en los lugares de dialogos_iguales [(muestra de x, la de en_m)], ±50 ms, con los dos
    signos. Devuelve (señal (n, 2), qué se le ha hecho o "", parecido de antes, parecido de ahora)."""
    W, B = 5 * AR, int(0.05 * AR)
    I, D = x[:, 0], x[:, 1]
    suma = I + D
    senales = [("", suma), ("solo su canal izquierdo", 2 * I), ("solo su canal derecho", 2 * D),
               ("la diferencia de sus canales (uno va al revés)", I - D)]
    senales.append(("sin sus graves (un zumbido)", sosfiltfilt(butter(4, 150, btype="high", fs=AR, output="sos"),
                                                                np.asarray(suma, np.float64)).astype(np.float32)))
    medidas = []
    for nombre, z in senales:
        bien, mal = [], []
        for s, o in lugares:
            if o - B < 0 or o + W + B > len(en_m) or s + W > len(z):
                continue
            c = ncc_curve(z[s:s + W], en_m[o - B:o + W + B])
            bien.append(float(c.max()) if c is not None else 0.0)
            mal.append(float(-c.min()) if c is not None else 0.0)
        if len(bien) < 10:
            return x, "", 0.0, 0.0
        medidas += [(float(np.percentile(bien, 25)), nombre, z, 1),
                    (float(np.percentile(mal, 25)), (nombre + ", " if nombre else "") + "con la onda al revés", z, -1)]
    antes = medidas[0][0]
    mejor = max(medidas, key=lambda m: m[0])
    if mejor[0] < antes + ONDA_GUIA_GANA:
        return x, "", antes, antes
    _, nombre, z, signo = mejor
    return (np.stack([z, z], axis=1) * (0.5 * signo)).astype(np.float32), nombre, antes, mejor[0]


CASTELLANO = re.compile(r"castellano|espa[ñn]a|spain|europe|es-es", re.I)
LATINO = re.compile(r"latin|latam|m[ée]xic|hispanoam|419", re.I)


def elegir_pistas(es_path, en8, pista=None, guia=None, p=print, audios=None, idioma_ori="", objetivo="spa",
                  con_envolvente=False):
    """Pista del doblaje que se sincroniza y, si el mismo archivo trae la versión original
    (p. ej. un ripeo dual), la pista que sirve de guía: se mide contra el original con mucha
    más precisión que la música y los efectos, y los cortes se aplican a la pista doblada,
    que va sincronizada con ella dentro del archivo. pista/guia: 1, 2...; guia=0 = sin guía.
    idioma_ori: el de la pista del original (ISO 639-2/B o ''); objetivo: el del muxeado (spa), que es el que
    se sincroniza si hay varias dobladas.
    con_envolvente: el doblaje tiene el tono corregido (detectar_velocidad): el parecido, con las envolventes, y
    la versión original solo se reconoce por el idioma (con la envolvente, una doblada con la misma música y efectos
    se parece casi tanto).
    Devuelve (pista doblada, pista guía o None, audio a 8 kHz con el que medir, avisos, otras pistas
    dobladas, que se sincronizan con los mismos cortes, la duración en s de la doblada, y si la guía se tiene que
    medir con la envolvente porque ninguna onda suya se parece a la del original, aunque los diálogos sean los mismos)."""
    st = pistas_audio(es_path)
    if not st:
        raise RuntimeError(f"no hay audio en {es_path}")
    for n in (pista, guia):
        if n and n > len(st):
            raise RuntimeError(f"{os.path.basename(es_path)} solo tiene {len(st)} pista(s) de audio")
    if len(st) == 1:
        x = audios[0] if audios else cargar(es_path, st[0], AR, 2)
        return st[0], None, x, [], [], len(x) / AR, False

    en_m = en8[:, 0] + en8[:, 1]
    audio = audios or [cargar(es_path, s, AR, 2) for s in st]      # ya cargadas al mirar la velocidad
    if con_envolvente:
        en_e = envolvente_ar(en_m)
        parecido = [parecido_pista(envolvente_ar(x[:, 0] + x[:, 1]), en_e) for x in audio]
    else:
        parecido = [parecido_pista(x[:, 0] + x[:, 1], en_m) for x in audio]
    idiomas = [idioma_iso(idioma_pista(s)) for s in st]
    def por_el_idioma(l):
        """¿Versión original, según su idioma? None si el idioma no lo dice. Una pista en otro idioma que el
        original es un doblaje aunque comparta con él la música y los efectos y se le parezca mucho (Barbie:
        castellano y portugués 5.1 a 0,98). «qaa» es la versión original en la TDT."""
        if l == "qaa":
            return True
        if l and idioma_ori:
            return l == idioma_ori
        if l and l == objetivo:
            return False
        return None

    por_idioma = [por_el_idioma(l) for l in idiomas]
    vo = [t if t is not None else c >= PARECIDO_ORIGINAL and not con_envolvente for t, c in zip(por_idioma, parecido)]
    if con_envolvente:
        # con la envolvente un doblaje con la misma música también se parece mucho, así que sin idioma que lo diga no
        # se daba nunca por versión original; pero si se parece casi igual y mucho más que la del idioma del doblaje,
        # lo es (La pelu del señor Pan 3x14: la inglesa sin idioma, 0,98; la castellana, 0,56)
        dobladas_idioma = [c for l, c in zip(idiomas, parecido) if l == objetivo]
        for i, (t, c) in enumerate(zip(por_idioma, parecido)):
            if t is None and dobladas_idioma and c >= ENV_MISMO_SONIDO and c >= max(dobladas_idioma) + 0.2:
                vo[i] = True
    # sin idioma que lo diga ni el parecido de la misma mezcla, la versión original se reconoce por sus diálogos: van
    # con los del original (dialogo_igual con las envolventes de la banda de la voz, que no dependen del máster ni del
    # MP3); los de un doblaje no, aunque comparta la música y los efectos. El increíble Hulk 3x03 en AVI sin idioma: el
    # inglés 0,96 y el castellano 0,35 (con su música 0,91 de parecido). Solo si lo cumple una sola, con margen; y
    # entonces las demás sin idioma no lo son, aunque su música las haga parecerse (1.4.39; el castellano del Hulk 2x06,
    # 0,84, salía como versión original: era la primera pista y se eligió de casualidad). También con idioma, si la
    # versión original se parece poco: sus diálogos dicen si es ella y le pasa algo a su onda (enderezar_guia)
    por_voz = [False] * len(st)
    sin_idioma = [i for i, t in enumerate(por_idioma) if t is None]
    dlg, lugares = None, []
    if sin_idioma or any((t or i + 1 == guia) and c < PARECIDO_ORIGINAL
                         for i, (t, c) in enumerate(zip(por_idioma, parecido))):
        en_e_voz = envolvente_ar(en_m)
        envs = [envolvente_ar(x[:, 0] + x[:, 1]) for x in audio]
        dlg = dialogos_iguales(envs, en_e_voz, int(np.argmax(parecido)), lugares)
        envs = en_e_voz = None
        altas = [i for i in sin_idioma if dlg[i] >= DIALOGO_IGUAL]
        if len(altas) == 1 and all(dlg[j] <= dlg[altas[0]] - VOZ_ORIGINAL_MARGEN for j in range(len(st)) if j != altas[0]):
            por_voz[altas[0]] = not vo[altas[0]]
            for i in sin_idioma:
                vo[i] = i == altas[0]
        p(f"Pistas {'sin idioma, ' if sin_idioma else ''}por sus diálogos (iguales a los del original): " + " · ".join(
            f"{i + 1}: {d:.2f}" for i, d in enumerate(dlg)))
    avisos = []
    p("Pistas del doblaje: " + " · ".join(
        f"{describir_pista(s)} (parecido al original {c:.2f}; "
        f"{'versión original' if v else 'doblada'}"
        f"{' por el idioma' if t is not None else ' por sus diálogos' if pv else ''})"
        for s, c, v, t, pv in zip(st, parecido, vo, por_idioma, por_voz)))
    if pista:
        ip = pista - 1
    else:
        otras = [i for i in range(len(st)) if not guia or i != guia - 1]
        dobladas = [i for i in otras if not vo[i]]
        # la del idioma del muxeado (y, entre varias en castellano, la que no diga latino)
        dobladas.sort(key=lambda i: (idiomas[i] != objetivo, bool(LATINO.search(pista_titulo(st[i]))),
                                     not CASTELLANO.search(pista_titulo(st[i]))))
        ip = dobladas[0] if dobladas else otras[0]
        # una etiqueta equivocada (la versión original marcada como castellano) no debe acabar muxeada como
        # castellano: si la elegida tiene los mismos diálogos que el original, las pistas se eligen por el audio
        # (con el tono corregido la onda no coincide nunca, ni con la versión original: se compara la envolvente)
        igual_a = ((lambda x: dialogo_igual(envolvente_ar(x[:, 0] + x[:, 1]), en_e)) if con_envolvente else
                   (lambda x: dialogo_igual(x[:, 0] + x[:, 1], en_m)))
        # (con los diálogos ya medidos y alguna pista que claramente no los tiene, ellos: la onda puede ir al revés)
        por_dlg = (dlg is not None and dlg[ip] >= DIALOGO_IGUAL
                   and min(dlg) <= dlg[ip] - VOZ_ORIGINAL_MARGEN)
        if not vo[ip] and (por_dlg or igual_a(audio[ip]) >= DIALOGO_IGUAL):
            igual = dlg if por_dlg else [igual_a(x) for x in audio]
            vo = [g >= DIALOGO_IGUAL for g in igual]
            p(f"Las etiquetas de idioma no cuadran con el audio: la pista {ip + 1} suena igual que el original "
              f"(diálogos iguales {igual[ip]:.2f}); se eligen las pistas por el audio: "
              + " · ".join(f"{i + 1}: {'versión original' if v else 'doblada'} ({g:.2f})"
                           for i, (v, g) in enumerate(zip(vo, igual))))
            por_idioma = [None] * len(st)
            dobladas = [i for i in otras if not vo[i]]
            malo = ip
            ip = dobladas[0] if dobladas else otras[0]
            avisos.append(f"las etiquetas de idioma del doblaje están mal: la pista {malo + 1} "
                          f"[{idiomas[malo] or 'sin idioma'}] es la versión original; se ha usado la pista {ip + 1} "
                          f"[{idiomas[ip] or 'sin idioma'}], que es la que suena distinta: conviene comprobarlo")
    if guia is not None and guia > 0:
        ig = guia - 1
    elif guia == 0:
        ig = None
    else:
        # la versión original que más se parezca: con el mismo montaje, aunque sea otra mezcla, se mide mejor que
        # con el doblaje (si se le parece claramente más)
        cand = [i for i in range(len(st)) if i != ip and vo[i] and (
            parecido[i] >= PARECIDO_ORIGINAL
            or (dlg is not None and dlg[i] >= DIALOGO_IGUAL and dlg[i] >= dlg[ip] + VOZ_ORIGINAL_MARGEN)
            or (por_idioma[i] and parecido[i] >= 0.5 and parecido[i] > parecido[ip] + 0.1)
            or ((por_idioma[i] or por_voz[i]) and parecido[i] >= GUIA_IDIOMA_MIN
                and parecido[i] >= parecido[ip] + GUIA_IDIOMA_MARGEN))]
        ig = max(cand, key=lambda i: parecido[i]) if cand else None
    if ig == ip:
        ig = None
    if vo[ip]:
        avisos.append(f"la pista {ip + 1} parece la versión original: ¿seguro que es la doblada?")
    # la guía con los mismos diálogos y otra onda: se endereza y, si no hay manera, se mide con su envolvente (1.4.39)
    guia_env = False
    if (ig is not None and not con_envolvente and dlg is not None and dlg[ig] >= DIALOGO_IGUAL
            and parecido[ig] < PARECIDO_ORIGINAL):
        audio[ig], como, antes, ahora = enderezar_guia(audio[ig], en_m, lugares)
        if como:
            p(f"Guía (pista {ig + 1}): los mismos diálogos que el original ({dlg[ig]:.2f}), pero su onda se parecía poco "
              f"({antes:.2f}); se mide con {'ella ' if como.startswith(('con', 'sin')) else ''}{como} ({ahora:.2f})")
        if ahora < ONDA_GUIA:
            guia_env = True
            motivo = (f"la onda de la pista {ig + 1} (la guía) no se parece a la del original ({ahora:.2f}) aunque los diálogos "
                      f"son los mismos ({dlg[ig]:.2f})")
            p(f"Guía: {motivo}; no va al revés, ni es cosa de un canal ni de un zumbido (¿una cinta cuya velocidad "
              "baila?): se mide con su envolvente")
    p(f"Se sincroniza la pista {ip + 1}" + (
        f"; guía: pista {ig + 1} (versión original, se mide con ella y se da por hecho que va "
        f"sincronizada con la {ip + 1} dentro del archivo)" if ig is not None else "; sin pista guía"))
    # las versiones originales no se repiten: ya van en el vídeo original
    otras = [st[i] for i in range(len(st)) if i not in (ip, ig) and not vo[i]]
    return (st[ip], (st[ig] if ig is not None else None), audio[ig if ig is not None else ip], avisos, otras,
            len(audio[ip]) / AR, guia_env)


DIALOGO_IGUAL = 0.8     # una pista con los diálogos tan iguales al original es la versión original
VOZ_ORIGINAL_MARGEN = 0.3   # sin idioma: lo que tienen que quedarse por debajo las demás para reconocerla por sus diálogos


def dialogo_igual(a, b):
    """Cuánto de la película suena igual que el original (0-1): el cuartil bajo de 40 ventanas de 5 s repartidas por
    toda ella. La versión original de la misma mezcla da ~1 en casi todas; un doblaje, aunque comparta la música y
    los efectos (y en ventanas de 20 s llegue a 0,98), baja donde hay diálogo. Un corte grande antes de una ventana
    la baja también: solo puede dar de menos, nunca confundir un doblaje con la versión original."""
    lag = int(round(desfase_inicial(a, b)[0] * AR))
    W, S = 5 * AR, 3 * AR
    cs = []
    for f in np.linspace(0.05, 0.95, 40):
        s = int(f * max(len(a) - W, 0))
        o = s + lag
        if o - S < 0 or o + W + S > len(b):
            continue
        c = ncc_curve(a[s:s + W], b[o - S:o + W + S])
        if c is not None and len(c):
            cs.append(float(c.max()))
    return float(np.percentile(cs, 25)) if len(cs) >= 10 else 0.0


def dialogos_iguales(envs, b, guia, lugares=None):
    """dialogo_igual de varias pistas del mismo archivo (envs: sus envolventes de la banda de la voz) frente al original
    b, siguiendo el desfase ventana a ventana con la que mejor encaja (empezando por guia, la que más se parece): las del
    mismo archivo van a la par, y con uno solo para todo el episodio lo que falta o sobra se va sumando y deja de caber en
    la búsqueda (El increíble Hulk 3x07: 7 s a lo largo del episodio; el inglés salía 0,43 frente a 0,97 siguiéndolo).
    lugares: lista a la que se añade dónde encaja la que mejor lo hace [(muestra de la pista, la de b)]."""
    W, S = 5 * AR, 3 * AR
    iniciales = [desfase_inicial(envs[guia], b)]
    if iniciales[0][1] < DIALOGO_IGUAL:     # (la de más parecido puede no ser la de los mismos diálogos)
        iniciales += [desfase_inicial(e_, b) for i, e_ in enumerate(envs) if i != guia]
    lag = int(round(max(iniciales, key=lambda x: x[1])[0] * AR))
    cs = [[] for _ in envs]
    for f in np.linspace(0.05, 0.95, 40):
        s = int(f * max(len(envs[guia]) - W, 0))
        o = s + lag
        if o - S < 0 or o + W + S > len(b):
            continue
        medidas = []
        for e_ in envs:
            c = ncc_curve(e_[s:s + W], b[o - S:o + W + S]) if s + W <= len(e_) else None
            medidas.append((float(c.max()), int(np.argmax(c)) - S) if c is not None and len(c) else (0.0, 0))
        for k, (v, _) in enumerate(medidas):
            cs[k].append(v)
        v, mueve = max(medidas, key=lambda m: m[0])
        if v >= 0.6:
            lag += mueve
            if lugares is not None:
                lugares.append((s, s + lag))
    return [float(np.percentile(c, 25)) if len(c) >= 10 else 0.0 for c in cs]


def pista_titulo(s):
    return next((v for k, v in (s.get("tags") or {}).items() if k.lower() == "title"), "")


PREGUNTA_SIN_CORTES = "PREGUNTA_SIN_CORTES: "      # la GUI la reconoce y contesta por la entrada estándar


def convertir_sin_cortes(sin_cortes, formato, st, p=print):
    """Sin cortes ni rellenos el doblaje puede ir tal cual: ¿se pasa al formato elegido? sin_cortes: "intacto",
    "convertir" o "preguntar" (en la GUI, una ventana; en una consola, aquí; sin nadie que conteste, intacto).
    Si ya va en ese formato no se pregunta: recodificarlo solo perdería calidad."""
    if formato == "original" or sin_cortes == "intacto" or st.get("codec_name") == formato:
        return False
    if sin_cortes == "convertir":
        return True
    actual = texto_formato(st.get("codec_name", "?"), int(st["bit_rate"]) if st.get("bit_rate") else None)
    if sys.stdin is None:
        return False
    if sys.stdin.isatty():
        r = input(f"No hay cortes: el castellano puede ir intacto ({actual}). ¿Convertirlo a "
                  f"{texto_formato(formato)}? [s/N] ")
    else:
        print(f"{PREGUNTA_SIN_CORTES}{actual}|{texto_formato(formato)}", flush=True)
        r = sys.stdin.readline()
    return r.strip().lower() in ("s", "si", "sí", "convertir")


def sincronizar(es_path, en_path, out_path, sub_path=None, pista=None, guia=None, pista_original=None,
                medir="auto", rellenar_original=True, forzados=False, forz_idioma="es-ES", decodificar="cpu",
                otras_pistas=True, formato="flac", sin_cortes="intacto", estirar_variable=False, correcciones=(),
                limpiar=False, canales="igual", kbps=None, forzados_vo=None, cortes_whisper=False,
                imagen_parcial=False):
    """medir: "audio", "video" (cambios de plano) o "auto" (audio y, si no coincide, vídeo).
    imagen_parcial: con guía, la imagen solo se lee donde hace falta (IMAGEN_PARCIAL_MARGEN, trozos_para_arbitrar).
    pista_original: 1, 2...; None = la versión original según los idiomas (elegir_original).
    rellenar_original: lo que le falte al doblaje (1 s o más) se rellena con el audio original.
    forz_idioma: el idioma del muxeado: el de los forzados y el de la pista que se sincroniza si hay varias dobladas.
    forzados: los subtítulos quemados en la imagen del doblaje se leen con OCR (idioma forz_idioma)
    y se guardan en _forzados.srt, con los mismos cortes.
    decodificar: con qué se decodifica el vídeo (clave de DECODIFICADORES; la CPU si la GPU falla).
    otras_pistas: las demás pistas dobladas del archivo (no las versiones originales) se sincronizan también,
    con los mismos cortes, en _pistaN_[idioma].
    estirar_variable: si la velocidad del doblaje varía (VHS), el castellano se estira siguiendo la del original en
    vez de cortarlo (opción del usuario para ese caso; solo los saltos de verdad se cortan).
    correcciones: ajustes a mano sobre lo medido (leer_correcciones), en tiempos del resultado.
    limpiar: la pista doblada se limpia del ruido de la cinta (limpiar_vhs) al cargarla para montarla; nunca va tal
    cual. Las demás pistas dobladas (otras_pistas) no se limpian.
    canales: "igual" (los del doblaje) o "2.0" (codificar). kbps: los del audio doblado (kbps_elegido) o None,
    automáticos. Pedidos y distintos de los del doblaje, se recodifica aunque no haya cortes (motivo_recodificar).
    forzados_vo: el modelo de Whisper («small», «medium») con el que lo que va con el audio original se transcribe y se
    traduce en _forzados.srt (forzados_de_la_vo), o None.
    cortes_whisper: los recortes van donde acaban las frases según Whisper (recortes_en_pausas) y cada unión del
    resultado se escucha con él (revisar_uniones).
    formato "original": cada pista se recodifica con sus propios parámetros (preparar_original); no admite canales
    ni kbps."""
    if formato == "original" and (canales != "igual" or kbps is not None):
        raise ValueError("El formato Original conserva los canales y el bitrate de cada pista.")
    log = []
    empezar_copia_informe(es_path)
    def p(msg=""):
        print(msg, flush=True); log.append(msg)
        anotar_copia_informe(msg)

    t_inicio = time.time()
    CRONO.clear()
    global RECORTE_ORIGINAL
    RECORTE_ORIGINAL = None             # (el recorte del original de otro episodio no vale: poner_recorte)
    p(linea_version())
    p(f"Doblaje : {os.path.basename(es_path)}")
    p(f"Original: {os.path.basename(en_path)}")
    objetivo = idioma_iso(forz_idioma) or "spa"
    if pista_original:
        st_en = probe_audio(en_path, pista_original - 1)
        p(f"Pista del original: {describir_pista(st_en)} (elegida a mano)")
    else:
        st_en = elegir_original(en_path, es_path, objetivo, p)
    pre_s = max(0.0, float(st_en.get("start_time") or 0))
    pistas_es = pistas_audio(es_path)
    con_envolvente = False  # el doblaje tiene el tono corregido: se mide con envolvente_ar (detectar_velocidad)
    # (con el detector de voz de Whisper, el original también en mono a 16 kHz, de la misma lectura: comprobar_voces)
    voz16 = None
    if importlib.util.find_spec("faster_whisper") is not None:
        carpeta_voz = tempfile.mkdtemp(prefix="voz16_")
        _TEMPORALES.append(carpeta_voz)         # (se borra al acabar: borrar_pendientes)
        voz16 = os.path.join(carpeta_voz, "original.f32")
    if medir == "video":
        en8 = cargar(en_path, st_en, AR, 2, voz16)
        vel, audios8 = None, None
    else:
        # el original y las pistas del doblaje se leen a la vez
        en8, audios_es = en_paralelo(lambda f: f(), [lambda: cargar(en_path, st_en, AR, 2, voz16),
                                                      lambda: [cargar(es_path, s, AR, 2) for s in pistas_es]])
        # si el doblaje va a otra velocidad, todo se mide con el original llevado a la del doblaje
        vel, audios8, con_envolvente = detectar_velocidad(es_path, en_path, en8, pistas_es, p, audios_es)
        del audios_es
    if vel and vel != 1:
        en8 = acelerar(en8, vel)
        pre_s /= float(vel)
    v_en8 = vel if vel and vel != 1 else Fraction(1)        # a qué velocidad queda en8 (desfase_imagen_sonido)
    en_len = len(en8) / AR
    st_es, st_guia, es8, avisos_pistas, otras, dur_es, guia_env = elegir_pistas(
        es_path, en8, pista, guia, p, audios8, idioma_iso(idioma_pista(st_en)), objetivo, con_envolvente)
    # (con_envolvente: con qué se mide la guía o, sin ella, el doblaje; tono_corregido: el castellano frente al original)
    tono_corregido, con_envolvente = con_envolvente, con_envolvente or guia_env
    # con guía, la pista doblada y las demás dobladas en mono a AR (ya leídas): para contrastarlas con el original
    # (contrastar_doblada), que no se da por hecho que vayan a la par de la guía
    mono8 = {}
    if audios8:
        usar = ({st_es["index"]} if st_guia is not None else set()) | (
            {s["index"] for s in otras} if otras_pistas else set())
        for s_, x_ in zip(pistas_es, audios8):
            if s_["index"] in usar:
                mono8[s_["index"]] = (x_[:, 0] + x_[:, 1]).astype(np.float32)
    del audios8
    if st_guia is not None:
        # dentro del archivo, la guía puede empezar en otro momento que la doblada (un retraso puesto con mkvmerge por
        # quien sincronizó el dual): el reproductor las alinea con él, pero cada pista se lee desde su primera muestra
        # y se perdía (el castellano salía desplazado justo eso, y la verificación, hecha con la guía, no lo veía).
        # La guía se lleva al tiempo de la doblada. Un inicio negativo es el retardo de codificación de un Opus o un AAC
        # que ya se descarta al decodificar: su primera muestra suena en 0 (como en el original, pre_s)
        inicio = lambda s: max(0.0, float(s.get("start_time") or 0))
        d = inicio(st_guia) - inicio(st_es)
        n = int(round(d * AR))
        if n:
            es8 = np.concatenate([np.zeros((n, es8.shape[1]), np.float32), es8]) if n > 0 else es8[-n:]
            p(f"La guía empieza {abs(d) * 1000:.0f} ms {'después' if d > 0 else 'antes'} que la pista doblada "
              "dentro del archivo: se tiene en cuenta")
    if not otras_pistas:
        otras = []
    # subtítulos: para saber para qué versión está hecho cada uno, cuándo se habla en el doblaje y en el original (la
    # guía va en el tiempo del doblaje; el original quizá leído ya acelerado a su velocidad). Solo si hay subtítulos
    t_audio = float(st_es.get("start_time") or 0)
    voces = None
    if sub_path or any(s["ext"] for s in pistas_sub_doblaje(es_path)):
        voces = dict(doblaje=voz_referencia(es8, t_audio),
                     original=voz_referencia(en8, max(0.0, float(st_en.get("start_time") or 0)),
                                             float(vel) if vel and vel != 1 else 1.0))

    # los cambios de plano, en segundo plano mientras se mide el audio, si van a hacer falta (LecturaPrevia: con
    # prioridad baja). Con una guía no: si encaja en todo el episodio no se leen los vídeos (GUIA_SIN_IMAGEN, elegido por
    # el usuario el 27-10-2026), y eso no se sabe hasta medirla
    if medir != "audio" and pista_video(es_path) is not None and pista_video(en_path) is not None:
        # (con forzados quemados y la CPU, en la misma lectura del vídeo del doblaje: cortes_y_quemados)
        if forzados and decodificar in (None, "cpu") and not any(s["ext"] for s in pistas_sub_doblaje(es_path)):
            _PEDIR_QUEMADOS.add(os.path.abspath(es_path))
        if st_guia is None:
            empezar_lectura_previa(es_path, en_path, st_es, st_en, decodificar, p)
    video = medir == "video"
    if not video:
        lat = lambda z: z[:, 0] - z[:, 1]
        mono = lambda z: z[:, 0] + z[:, 1]
        rel = lambda z: np.sqrt((lat(z) ** 2).mean() / max((mono(z) ** 2).mean(), 1e-12))
        # por debajo de ~0,1 la lateral de una pista casi mono es ruido de codificación y no correlaciona
        estereo = min(rel(es8), rel(en8))
        lateral = estereo > 0.1
        # con el tono corregido, la envolvente (envolvente_ar): la onda no coincide nunca
        ana = envolvente_ar if con_envolvente else (lambda x: x)
        a, b = (ana(lat(es8)), ana(lat(en8))) if lateral else (ana(mono(es8)), ana(mono(en8)))
        mezcla, nombre = None, "lateral L-R (sin diálogo)" if lateral else "mono (mezcla casi mono)"
        if lateral:
            # la lateral es la señal de un doblaje frente a su original (otro diálogo; la música y los efectos van a los
            # lados), pero con el mismo sonido (una guía) la mezcla también encaja, y si la lateral de un archivo está
            # estropeada solo encaja la mezcla (La pelu del señor Pan 3x02: guía en AAC con el tono corregido, su
            # lateral 0,31 con la envolvente y la mezcla 0,97; con la lateral se daba por «otro sonido» y se medía con
            # la imagen). Unas ventanas de cada una lo dicen; la lateral, también invertida (canales cambiados)
            mezcla = ana(mono(es8)), ana(mono(en8))
            parecido = lambda x, y: float(np.median([c for _, c in ventanas_desfase(x, y, 150)] or [0.0]))
            m_mezcla, m_lat = parecido(*mezcla), max(parecido(a, b), parecido(-a, b))
            if m_mezcla >= (ENV_CONFIRMADA if con_envolvente else 0.5) and m_mezcla >= m_lat + 0.2:
                lateral, (a, b) = False, mezcla
                nombre = (f"mezcla L+R (encaja mucho mejor que la lateral: {m_mezcla:.2f} frente a {m_lat:.2f}; "
                          "una lateral estropeada o el mismo sonido)")
        p(f"Señal de análisis: {nombre}"
          f" [lateral/mono {estereo:.2f}]" + (", su envolvente (la onda del doblaje no coincide con la del original)"
                                              if con_envolvente else ""))

        signo = 1               # -1: lateral invertida (canales izquierdo y derecho cambiados en uno de los archivos)
        invertida = lambda: p("Señal de análisis: lateral invertida (uno de los dos archivos tiene los canales "
                              "izquierdo y derecho cambiados)")
        lag0, sc0 = desfase_inicial(a, b, primero=True)
        if lateral:
            # con los canales cambiados en uno de los dos archivos la lateral va con el signo al revés: la correlación
            # de verdad sale negativa y lo que se ve es un lóbulo de al lado, flojo, unos ms desplazado y el mismo en
            # todas las ventanas, así que también parece coherente (Buzz 1x01 fabricado así: +6 ms con 0,23, y la
            # invertida 0,9 en 0 ms). Se prueba siempre invertida y se queda la que encaje claramente mejor
            lag2, sc2 = desfase_inicial(-a, b, primero=True)
            if sc2 >= 0.4 and sc2 >= sc0 + 0.2:
                signo, a, lag0, sc0 = -1, -a, lag2, sc2
                invertida()
        if sc0 < 0.4:
            # parecido flojo: si varias ventanas separadas caen en el mismo desfase, ese es (Buzz 1x06: 0,2-0,3 en
            # +1,01 s una y otra vez; el mejor pico suelto podía ser una casualidad)
            n, media, Lc = coherencia(ventanas_desfase(a, b, 150))
            if lateral and signo == 1:
                # las dos flojas: la invertida, si es coherente y bastante mejor (o la normal no lo es)
                n2, media2, Lc2 = coherencia(ventanas_desfase(-a, b, 150))
                vale = n >= 2 and media >= 0.15
                if n2 >= 2 and media2 >= 0.15 and (media2 >= media + 0.1 if vale else (n2, media2) > (n, media)):
                    signo, a, n, media, Lc = -1, -a, n2, media2, Lc2
                    invertida()
            if n >= 2 and media >= 0.15:
                lag0, sc0 = Lc, media
        p(f"Desfase inicial aprox.: {lag0 * 1000:+.0f} ms (confianza {sc0:.2f})")
        con_video = medir == "auto" and pista_video(es_path) is not None and pista_video(en_path) is not None
        # la envolvente solo es precisa con el mismo sonido (una guía, la misma mezcla: 0,98-0,99); con otra mezcla el
        # diálogo también la mueve (Kojak 4x24 latino: mediana 0,53, y diez saltos de ida y vuelta de 0,18 s que no
        # estaban); la imagen, siguiendo luego al sonido por trozos, lo midió limpio. Con unas pocas ventanas se sabe,
        # sin seguir todo el audio (en una película eran minutos)
        # Con una guía (la versión original) se sigue todo el audio y decide envolvente_precisa: una guía con otra
        # codificación da 0,85-0,94 y el desfase igual de estable (La pelu del señor Pan 3x14: mediana 0,89 en las 5
        # ventanas, ±2 ms en todo el episodio; con el 0,9 de las ventanas se medía con la imagen, a 17 ms)
        muestra = ([c for _, c in ventanas_desfase(a, b, 150)] if con_envolvente and con_video and st_guia is None
                   else [])
        otro_sonido = bool(muestra) and float(np.median(muestra)) < ENV_MISMO_SONIDO
        if otro_sonido:
            pts = np.zeros((0, 3))
        elif lateral:           # el lateral y la mezcla, a la vez
            pts = np.concatenate(en_paralelo(lambda xy: seguir(xy[0], xy[1], lag0), [(a, b), mezcla]))
        else:
            pts = seguir(a, b, lag0)
        # (la mezcla, en una película cientos de MB, se suelta después de viterbi, que también la usa)
        fiable = float((pts[:, 2] > 0.4).mean()) if len(pts) else 0.0
        # ventanas flojas (>= 0,2) que caen en un desfase que se repite (buscar_niveles: 5 en un minuto) también valen:
        # una casualidad no repite el desfase minuto a minuto (Buzz 1x06: solo el 5 % pasaba de 0,4, pero las demás
        # daban +1,01 s una y otra vez; medido con la imagen salía 210 ms desplazado y el usuario lo notó)
        niv0 = buscar_niveles(pts, 0.0) if len(pts) else []
        coherentes = float(np.mean([s >= 0.2 and any(abs(l - n) <= 0.03 for n in niv0)
                                    for _, l, s in pts])) if niv0 else 0.0
        if not otro_sonido:
            p(f"Coincidencias del audio con el original: {fiable:.0%} de las ventanas"
              + (f" ({coherentes:.0%} contando las flojas que caen en el mismo desfase)" if coherentes > fiable else ""))
        fiable = max(fiable, coherentes)
        if otro_sonido:
            p(f"Con la envolvente el audio se parece al original, pero no es el mismo sonido (parecido mediano "
              f"{float(np.median(muestra)):.2f}): se mide con los cambios de plano del vídeo, y luego se sigue al sonido")
            video = True
        elif fiable < 0.03 and not con_video:
            raise RuntimeError("apenas hay coincidencias entre las pistas: ¿es el mismo episodio?"
                               + ("" if medir == "audio" else " (y no hay vídeo en los dos archivos para medir con él)"))
        elif con_video and fiable < AUDIO_FIABLE:
            p("El audio del doblaje apenas se parece al del original (otra mezcla de música o risas): "
              "se mide con los cambios de plano del vídeo" if fiable < 0.03 else
              "El audio del doblaje coincide poco con el original: se mide con los cambios de plano del vídeo, "
              "que en este caso es más fiable")
            video = True
        elif con_video and con_envolvente and not envolvente_precisa(pts):
            p(f"Con la envolvente el audio se parece al original en el {fiable:.0%} de las ventanas, pero no es el mismo "
              f"sonido (parecido mediano {float(np.median(pts[:, 2])):.2f}): se mide con los cambios de plano del vídeo, "
              "y luego se sigue al sonido")
            video = True

    CRONO["audio"] = time.time() - t_inicio     # (leer los audios, la velocidad y, si se ha hecho, la medida con él)
    musica = []
    zonas = []              # trozos con otro montaje en el doblaje (medir_video/sin_encaje): van con el original
    zonas_ajenas = []       # lo que el original no tiene, resúmenes y avances (repeticiones_en_audio): s del doblaje
    dudosas = None          # con velocidad variable (medir_deriva): trechos que la imagen no deja comprobar; se avisa
    curva = None            # con velocidad variable y estirar_variable: el desfase continuo con que se estira
    voz8 = None             # con la imagen, el doblaje a AR en mono: para ver si su sonido va desfasado de su imagen
    avisos_sonido = []      # si ese desfase cambia a lo largo del episodio (seguir_al_sonido)
    empalmes_img = []       # con la imagen, los empalmes a mitad de plano (empalmes_con_imagen)
    if video:
        mezcla = None
        voz8 = es8.mean(1).astype(np.float32)
        del es8
        p("Señal de análisis: vídeo (cambios de plano)")
        v_previa = vel if vel and vel != 1 else Fraction(1)
        segs, k, L, cambios, vel_v, pts, zonas, dudosas, curva, avisos_v, empalmes_img = medir_video(
            es_path, en_path, st_es, st_en, p, decodificar, v_previa if v_previa != 1 else None, estirar_variable)
        if vel_v != v_previa:       # la velocidad (o lo que se suma a la del audio) la han dado los cambios de plano
            en_len /= float(vel_v / v_previa)
            pre_s /= float(vel_v / v_previa)
        vel = vel_v
        # (con el castellano estirado los saltos ya son de 0,1 s o más, y el reajuste no sabría de la curva)
        segs2, L2 = sin_microexcursiones(segs, L) if curva is None else (segs, L)
        if len(L2) < len(L):
            # sin esos tramos, la deriva y los desfases se vuelven a ajustar con todos los cambios de plano (quedarse
            # con el desfase del primero dejaba el resto a 8-11 ms: 232, 225 y 221 ms en Godzilla 1x09)
            ev_, ref_ = cambios[0][cambios[1] > 0.3], cambios[2][cambios[3] > 0.15]
            k, L, _n = ajustar(puntos_video(ev_, ref_, k, segs2), segs2, k, margen=0.0)
            segs = segs2
            for sg, Li in zip(segs, L):
                sg[2] = Li
    else:
        k, vetados = 0.0, []
        for it in range(8):
            niveles = [n for n in buscar_niveles(pts, k) if all(abs(n - v) > 0.1 for v in vetados)]
            if not niveles:
                # ningún desfase coherente (un audio degenerado, como un tono puro): sin esto viterbi se caía. La
                # primera vez, el desfase inicial; después, lo de la vuelta anterior (idea de Lowitle, v1.0.1)
                if it:
                    break
                niveles = [lag0]
            segs = viterbi(a, b, niveles, k, mezcla=mezcla if lateral else None)
            k, L, npts = ajustar(pts, segs, k)
            for sg, Li in zip(segs, L):
                sg[2] = Li
            segs = fusionar_iguales(segs)
            k, L, npts = ajustar(pts, segs, k)
            exc = excursiones([sg[:2] + [Li] for sg, Li in zip(segs, L)])
            if exc:                         # se repite sin esos niveles
                vetados += [e[3] for e in exc]
                musica += exc
            elif it >= 1:
                break
        mezcla = None
    entre_video = {}        # saltos que ha puesto la imagen donde el audio no encontraba nada: se cortan entre cortes
    avisos_imagen = avisos_v if video else []   # donde la imagen no coincide con lo medido (doble medida o revisión)
    doble = not video and medir != "audio" and pista_video(es_path) is not None and pista_video(en_path) is not None
    # (los cambios de plano leídos y a qué velocidad, o si no se han leído porque la guía encajaba en todo: los pide
    # después el contraste para confirmar lo que corrija con pocas ventanas; arbitrar_con_imagen)
    imagen_saltada, cv_leidos = False, None
    if doble and st_guia is not None:
        # con una guía que encaja en todo el episodio la imagen no tiene trozos que medir (los huecos del audio) y no
        # puede corregir al audio, que es más preciso (redondea al fotograma); leer los dos vídeos era más de la mitad
        # del tiempo (La pelu del señor Pan 3x02: 1 min 5 s de 2 min 20 s). Elegido por el usuario, 27-10-2026
        cubierto = float((pts[:, 2] > 0.4).mean()) if len(pts) else 0.0
        huecos_g = huecos_audio(pts, dur_es)
        if cubierto >= GUIA_SIN_IMAGEN and not huecos_g:
            p(f"Comprobación con la imagen: no hace falta (la guía encaja en el {cubierto:.0%} del episodio, sin "
              f"trozos de {MIN_HUECO_AUDIO:.0f} s sin coincidencias); no se leen los vídeos")
            doble, imagen_saltada = False, True
        elif imagen_parcial and cubierto >= GUIA_SIN_IMAGEN:
            # (--imagen-parcial) la imagen solo mide los huecos de la guía, con margen; el resto no se repasa con ella
            doble, imagen_saltada = False, True
            vel_p = vel or Fraction(1)
            segs = [sg[:2] + [Li] for sg, Li in zip(segs, L)]
            dob_p = juntar_trozos([(a - IMAGEN_PARCIAL_MARGEN, b + IMAGEN_PARCIAL_MARGEN) for a, b in huecos_g],
                                  dur_es)
            p(f"Imagen solo donde hace falta: la guía encaja en el {cubierto:.0%} del episodio; se leen sus "
              f"{len(huecos_g)} trozo(s) sin coincidencias con {IMAGEN_PARCIAL_MARGEN:.0f} s a cada lado, sin repasar "
              "el resto con la imagen")
            ori_p = trozos_del_original(dob_p, desfases_en([sg[0] for sg in segs], [sg[1] for sg in segs], L), vel_p,
                                        en_len * float(vel_p), max(b - a for a, b in huecos_g))
            tmp_mini = tempfile.mkdtemp(prefix="miniaturas_")
            try:
                mini = (os.path.join(tmp_mini, "doblaje.gris"), os.path.join(tmp_mini, "original.gris"))
                cv_p = cortes_de_los_dos(es_path, en_path, st_es, st_en, vel_p, p, decodificar, mini,
                                         trozos=(dob_p, ori_p))
                if cv_p is not None:
                    segs, entre_video = completar_con_video(segs, k, pts, dur_es, p, cv_p)
                    md, mo = leer_miniaturas(mini[0]), leer_miniaturas(mini[1])
                    if md and mo and entre_video:
                        # los saltos de los huecos en su punto, plano a plano y fotograma a fotograma, como con la
                        # imagen entera (salto_plano_a_plano); antes, si el doblaje es un recorte del original, con los
                        # fotogramas de los trozos leídos (la calibración, la de los saltos)
                        imagen = (md, (mo[0] / float(vel_p), mo[1]))
                        c_p = float(np.median([v[3] for v in entre_video.values() if len(v) > 3] or [0.0]))
                        poner_recorte(imagen, [[max(a, sg[0]), min(b, sg[1]), sg[2] - c_p] for a, b in dob_p
                                               for sg in segs if min(b, sg[1]) - max(a, sg[0]) > 3.0], k, p)
                        segs, entre_video = salto_plano_a_plano(segs, entre_video, k, cv_p, imagen, dur_es, p)
                    md = mo = imagen = None         # (sueltan los archivos para poder borrarlos)
                    L = [sg[2] for sg in segs]
            finally:
                borrar_temporal(tmp_mini)
            cv_p = None
    if doble:
        # doble medida: también con la imagen. Mide los trozos donde el audio no encuentra nada y comprueba el resto,
        # con los cambios de plano y con el contenido de la imagen (revisar_con_imagen, como al medir con la imagen:
        # pedido del usuario, 21-10-2026)
        tmp_mini = tempfile.mkdtemp(prefix="miniaturas_")
        try:
            mini = (os.path.join(tmp_mini, "doblaje.gris"), os.path.join(tmp_mini, "original.gris"))
            cv = cortes_de_los_dos(es_path, en_path, st_es, st_en, vel or Fraction(1), p, decodificar, mini)
            if cv is not None:
                cv_leidos = (cv, vel or Fraction(1))
                segs = [sg[:2] + [Li] for sg, Li in zip(segs, L)]
                segs, entre_video = completar_con_video(segs, k, pts, dur_es, p, cv)
                avisos_imagen, c_img, niveles_img = comprobar_con_imagen(segs, k, pts, cv, p)
                md, mo = leer_miniaturas(mini[0]), leer_miniaturas(mini[1])
                if md and mo and c_img is not None:
                    # (con los tramos medidos con el audio; su imagen va a su desfase menos c_img)
                    poner_recorte((md, (mo[0] / float(vel or 1), mo[1])), [[a_, b_, Lg - c_img] for a_, b_, Lg in segs],
                                  k, p)
                    segs, entre_video, mas = revisar_audio_con_imagen(
                        segs, entre_video, k, pts, cv, c_img, (md, (mo[0] / float(vel or 1), mo[1])), p, niveles_img,
                        voces=lambda: (mono(es8), mono(en8)))
                    avisos_imagen += mas
                    # los saltos que la imagen pone entre dos cambios de plano, en su punto si lo tienen (antes de
                    # buscar escenas en otro orden: sus bordes no pisan lo de al lado, y lo de al lado tiene que estar ya
                    # en su sitio; con un salto aún en medio de su trozo, una escena salía 1,5 s más corta)
                    segs, entre_video = salto_plano_a_plano(segs, entre_video, k, cv,
                                                            (md, (mo[0] / float(vel or 1), mo[1])), dur_es, p)
                    # escenas en otro orden: el audio solo coloca en orden (bloques_en_audio)
                    segs, entre_video, mas = bloques_en_audio(segs, entre_video, k, cv, c_img,
                                                              (md, (mo[0] / float(vel or 1), mo[1])), a, b, p)
                    avisos_imagen += mas
                    # lo que el doblaje tiene dos veces (un avance antes de la pausa): repeticiones_en_audio
                    segs, entre_video, mas = repeticiones_en_audio(segs, entre_video, k, cv, c_img,
                                                                   (md, (mo[0] / float(vel or 1), mo[1])), a, b, p,
                                                                   zonas_ajenas)
                    avisos_imagen += mas
                    # lo que no está en el original al principio o al final del doblaje, sin tramo al otro lado
                    # (repeticiones_en_audio): no se coloca, y su sitio va con el original (al montar, el primer tramo
                    # empieza en el 0 del doblaje y el último acaba en su final: lo de fuera solo lo quitan las zonas)
                    for z0, z1 in zonas_ajenas:
                        if z1 <= segs[0][0] + 1e-6 or z0 >= segs[-1][1] - 1e-6:
                            d1 = min(z1, dur_es)
                            zonas.append(dict(z0=0.0, z1=0.0, d0=z0, d1=d1, a=z0, b=d1, n=0, m=0, tipo="ajeno"))
                md = mo = None              # (sueltan los archivos para poder borrarlos)
                L = [sg[2] for sg in segs]
        finally:
            borrar_temporal(tmp_mini)
    terminar_lectura_previa(p)      # (si la imagen no ha hecho falta, la lectura en segundo plano se para aquí)
    # las frases junto a un salto que solo la voz de la guía pone en su sitio (frases_junto_a_saltos): sus dos cortes,
    # ahí mismo; lo que dejan y lo que en la junta no es de ningún sitio, con el original
    fijos_t = []
    if not video and st_guia is not None and len(L) > 1:
        cv_j = cv if doble else None
        segs, entre_video, fuera_j, fijos_t, mas = frases_junto_a_saltos(
            [sg[:2] + [Li] for sg, Li in zip(segs, L)], entre_video, k, a, b, MonoAlCortar(es8), MonoAlCortar(en8),
            cv_j, (c_img or 0.0) if cv_j is not None else 0.0, p, mono8.get(st_es["index"]))
        L = [sg[2] for sg in segs]
        for d0, d1 in fuera_j:
            zonas.append(dict(z0=0.0, z1=0.0, d0=d0, d1=d1, a=d0, b=d1, n=0, m=0, tipo="junta"))
        avisos_imagen += mas
    vel = vel or Fraction(1)
    p(f"Deriva de velocidad: {round(k * 1e6, 1) + 0.0:+.1f} ppm "      # + 0.0: sin "-0.0"
      f"({round(k * en_len * 1000) + 0:+d} ms en todo el episodio)")

    fs = int(st_es["sample_rate"]); ch = int(st_es["channels"])
    # el doblaje a calidad completa solo hace falta si hay cortes o rellenos (sin ellos se copia tal cual); si es
    # grande (una película 5.1), se trabaja en disco
    tmp = carpeta_temporal(dur_es * fs * ch * 4)
    avisos_limpieza = []

    def cargar_es():
        """El doblaje a calidad completa; con limpiar, sin el ruido de la cinta: se limpia por trozos, y si es grande
        (una película) lo leído y lo limpio van en disco, como el montaje."""
        if not limpiar:
            return cargar_pista(es_path, st_es, fs, ch, tmp)
        x, av = limpiar_vhs.limpiar(cargar_pista(es_path, st_es, fs, ch, tmp), fs, p=p, lienzo=lienzo(tmp),
                                    avance=lambda s: print(s, flush=True))
        avisos_limpieza.extend(av)
        return x
    es = db = None
    if len(L) > 1:
        es = cargar_es()
        db = niveles_db(es, fs)
    # (en un bloque en otro orden no sobra nada: el corte no tiene que dejar sitio a ningún recorte)
    saltos = [salto_a_cortar(segs, L, dur_es, i) for i in range(len(L) - 1)]
    if video:       # entre el último cambio de plano de un tramo y el primero del siguiente
        cortes = [punto_entre(db, s0[1], s1[0], saltos[i]) for i, (s0, s1) in enumerate(zip(segs, segs[1:]))]
    else:           # los saltos que ha puesto la imagen (completar_con_video), también entre cambios de plano
        cortes = [punto_entre(db, entre_video[i][0], entre_video[i][1], saltos[i]) if i in entre_video
                  else punto_silencio(db, sg[1]) for i, sg in enumerate(segs[:-1])]
        for i, v in entre_video.items():
            if len(v) > 4:          # un salto en su punto (salto_plano_a_plano): ahí (lo pone la imagen: no se mueve)
                cortes[i] = dict(corte_exacto(db, v[0]), firme=True)
        for i, sg in enumerate(segs[:-1]):
            if i not in entre_video and saltos[i] is not None and saltos[i] < 0:
                # (el recorte, en el silencio a ±2,5 s del salto medido: recortes_en_pausas no lo lleva más lejos)
                cortes[i]["entre"] = (sg[1] - 2.5 + saltos[i] / 2, sg[1] + 2.5 - saltos[i] / 2)
    reordenados = {i for i in range(len(L) - 1) if saltos[i] is None}
    if rellenar_original or reordenados:
        # donde al doblaje le falta metraje y se va a rellenar con el original, el corte va justo en
        # el empalme: en un silencio cercano, ese trozo sonaría fuera de sitio o repetido. Entre dos bloques en otro
        # orden, igual: lo que quede del lado equivocado sonaría en otra escena
        for i in range(len(cortes)):
            if curva is not None:           # empalme_video no sabe de la curva
                continue
            if i not in reordenados and (not rellenar_original or L[i + 1] - L[i] < UMBRAL_ORIGINAL):
                continue
            firme = True    # (lo pone la imagen: empalmes_en_frases no lo mueve)
            if video:       # (en un cambio de plano que el original tiene a los dos lados, o a mitad de plano)
                t = empalme_video(cambios, k, L[i], L[i + 1], segs[i][1], segs[i + 1][0])
                if t is None:
                    t = empalme_de(empalmes_img, segs[i][1], segs[i + 1][0], L[i], L[i + 1])
                    if t is not None:
                        p(f"Empalme {mmss(t)} del doblaje: a mitad de plano, fotograma a fotograma con la imagen")
            elif i in entre_video and len(entre_video[i]) > 4:
                continue                    # (ya va en su punto)
            elif i in entre_video:
                t = empalme_video(entre_video[i][2], k, L[i], L[i + 1], entre_video[i][0], entre_video[i][1])
            else:               # con la lateral, también con la mezcla (afinar_salto)
                t = afinar_salto(a, b, segs[i][1], L[i], L[i + 1], k, (es8, en8, ana) if lateral else None)
                firme = False
            if t is not None:
                cortes[i] = dict(corte_exacto(db, t), firme=firme)
    for i, c in enumerate(cortes):      # (lo que es un bloque en otro orden lo decide esto, no los cortes: es_reordenado)
        c["reordenado"] = i in reordenados
    for i, sg in enumerate(segs[:-1]):      # (los de una frase colocada con la voz: ahí mismo, que nada los mueva)
        if any(abs(sg[1] - t) < 1e-9 for t in fijos_t):
            cortes[i]["fijo"] = True

    # el castellano no se estira nunca (decisión del usuario): si va a otra velocidad que el original, aunque sea
    # poco (23,976 frente a 24 son 1000 ppm, 3,6 s por hora), se adapta el original, como con el PAL. Una deriva
    # que en todo el episodio no llega a DERIVA_REPARTIR_MS no merece tocar nada: se reparte entre los tramos. Si el
    # original ya se adapta a otra velocidad, lo que quede se mete también en ella, que no cuesta nada (una velocidad
    # medida con los cambios de plano queda a unos 8 ppm: precisión de fotograma)
    f, vel_medida = Fraction(1), vel
    if abs(k) * en_len * 1000 > DERIVA_REPARTIR_MS or vel != 1:
        nueva = velocidad_final(vel * Fraction(1 + k), en_len)
        f, vel = nueva / vel, nueva
    resto = (1 + k) / float(f) - 1
    referencia_fijar_velocidad(vel)     # con --mantener-original, la velocidad que se deshace en el doblaje
    bordes = [0.0] + [c["c"] for c in cortes] + [dur_es]
    if curva is None:
        L = [Li / float(f) + resto * (bordes[i] + bordes[i + 1]) / 2 for i, Li in enumerate(L)]
    else:                   # castellano estirado: lo que quede de la velocidad va en la curva, no por tramos
        L = [Li / float(f) for Li in L]
        curva = np.column_stack([curva[:, 0], curva[:, 1] / float(f) + resto * curva[:, 0]])
    for z in zonas:         # en el tiempo del resultado (el original a su velocidad final), dentro del episodio
        z["z0"], z["z1"] = max(0.0, z["z0"] / float(f)), min(en_len / float(f), z["z1"] / float(f))
        z["d1"] = min(z["d1"], dur_es)
    # (lo que no se coloca es lo del doblaje; su sitio en el resultado, el que quede sin castellano: con bloques en otro
    # orden no es el que dicen los tramos de al lado)
    zonas = [z for z in zonas if z["d1"] - z["d0"] >= 1.0 or z.get("tipo") in ("sin_sitio", "resto", "junta")]
    if f != 1:
        # todo lo medido en el tiempo del original pasa a su nueva velocidad
        en_len /= float(f)
        pre_s /= float(f)
        if video:
            cambios = cambios[:2] + (cambios[2] / float(f), cambios[3])
        else:
            b = acelerar(b, f)
        pts = np.asarray(pts).reshape(-1, 3)
        pts = np.column_stack([pts[:, 0], (pts[:, 0] + pts[:, 1]) / float(f) - pts[:, 0], pts[:, 2]])
        cual = "afinada con la deriva" if vel_medida != 1 else "por la deriva"
        p(f"Velocidad ({cual}): {texto_velocidad(vel, es_path, en_path)}; se adapta el original al doblaje"
          if vel != 1 else f"Velocidad ({cual}): al final, la misma que el original")
    if round(abs(resto) * en_len * 1000) and curva is None:
        err = max(abs(resto) * (y - x) / 2 for x, y in zip(bordes, bordes[1:])) * 1000
        p(f"Deriva{' que queda' if f != 1 else ''}: {resto * en_len * 1000:+.0f} ms en todo el episodio; se "
          f"reparte entre los tramos, sin estirar el castellano (como mucho ±{err:.0f} ms)")
    if curva is not None:
        # cuánto se acelera (+) o se frena (-) el castellano al estirarlo, a lo largo del episodio
        cambio = -np.diff(curva[:, 1]) / np.diff(curva[:, 0]) * 100
        pct = lambda x: f"{x:+.1f}".replace(".", ",")
        n = len(L) - 1
        p(f"Velocidad variable: el castellano se estira siguiendo la del original (entre {pct(cambio.min())} % y "
          f"{pct(cambio.max())} %, de media {pct(float(np.mean(cambio)))} %)"
          + (f" y se cortan {n} salto{'s' if n > 1 else ''}" if n else ", sin cortes") + "; el original no se toca")
    k = 0.0
    L_medido, cortes_medidos = list(L), list(cortes)       # para comprobarlo con la imagen, que no ve lo de a mano
    # con guía: ¿la pista doblada va de verdad a la par de ella? Se contrasta con el original (contrastar_doblada)
    contraste = y8 = x_contraste = None     # x_contraste: la pista doblada en mono a AR con que se ha contrastado
    y_golpes = None         # (el original remuestreado, para las subidas de energía del contraste: senales_contraste)
    fijos_img = []          # trozos (s del doblaje) que ha colocado la imagen (arbitrar_con_imagen)
    L_base, cortes_base = list(L), list(cortes)             # (las demás pistas dobladas se contrastan desde lo medido)
    ref_contraste, estricto = "la guía", False
    avisos_contraste = []
    de_otro_sitio = None    # los trozos que no encajan donde están y sí en otro sitio, sin mover (repasar_trozos)
    sy_montado = None       # las señales del original para comprobar el castellano montado (senales_montado)
    juntados = 0            # cortes de menos por la tolerancia (juntar_trozos_cerca)
    movidas_voz = []        # trozos colocados con las voces (contrastar_voces), en s del doblaje

    def dame_db():
        nonlocal es, db
        if db is None:
            es = cargar_es()
            db = niveles_db(es, fs)
        return db

    def original_contraste():
        """El original en mono a AR, a la velocidad del resultado. Con el tono corregido, la onda del doblaje no se
        parece a la del original remuestreado, pero en los graves sí a la del original acelerado sin cambiar el tono
        (como al comparar la imagen con el sonido; si no se parece, el contraste lo dice y no toca nada); atempo lo
        retrasa unos ms, y la guía se ha colocado contra el remuestreado: se descuenta (sin_retardo). Deja en y_golpes
        el remuestreado."""
        nonlocal y_golpes
        y = cargar_sin_tono(en_path, st_en, AR, vel) if tono_corregido else None
        y_res = en8.mean(1).astype(np.float32)
        if vel != v_en8:
            y_res = acelerar(y_res, vel / v_en8)
        y_golpes = y_res
        return y_res if y is None else sin_retardo(y, y_res)

    if st_es["index"] in mono8 and not video and curva is None:
        t_c = time.time()
        y8, x_contraste = original_contraste(), mono8[st_es["index"]]
        L, cortes, contraste = contrastar_doblada(x_contraste, y8, L, cortes, dur_es, dame_db, tono_corregido,
                                                  y_golpes=y_golpes)
        for linea in texto_contraste(contraste):
            p(linea)
        if contraste["estado"] == "corregido" and st_guia is not None and medir != "audio" and \
                any(x[3] < CONTRASTE_FIRME and abs(x[2]) >= CONTRASTE_MIN for x in contraste["partes"]) and \
                (cv_leidos is not None or (imagen_saltada and pista_video(es_path) is not None
                                           and pista_video(en_path) is not None)):
            # lo corregido con pocas ventanas, frente a la imagen del doblaje (arbitrar_con_imagen); los cambios de
            # plano del original, a la velocidad final (si ya se leyeron, con la de entonces)
            if cv_leidos is not None:
                (tm_a, sm_a, te_a, se_a), vel_a = cv_leidos
                cv_a = (tm_a, sm_a, te_a * float(vel_a) / float(vel), se_a)
            else:
                p("Contraste con la imagen: lo corregido con pocas ventanas se comprueba con la imagen del doblaje")
                # (--imagen-parcial: solo esos trozos y un poco de los firmes de al lado; trozos_para_arbitrar)
                trozos_a = (trozos_para_arbitrar(L, cortes, contraste, dur_es, vel, en_len * float(vel))
                            if imagen_parcial else None)
                cv_a = cortes_de_los_dos(es_path, en_path, st_es, st_en, vel, p, decodificar, trozos=trozos_a)
            if cv_a is not None:
                L, cortes, fijos_img, av_img = arbitrar_con_imagen(L, cortes, contraste, dur_es, cv_a, p,
                                                                   (x_contraste, y_golpes))
                avisos_contraste += av_img
            else:
                avisos_contraste += avisos_poca_medida(contraste["partes"])
            cv_a = None
        elif contraste["estado"] == "corregido":
            # (sin imagen con que comprobarlo: un doblaje sin vídeo, o medido solo con el audio)
            avisos_contraste += avisos_poca_medida(contraste["partes"])
        if contraste["estado"] == "corregido":
            ds = [abs(x[2]) for x in contraste["partes"]]
            avisos_contraste.append(f"el castellano no iba a la par de la guía dentro del doblaje (hasta {max(ds) * 1000:.0f}"
                                    " ms según el trozo); se ha corregido por trozos contrastándolo con el original")
            avisos_contraste += avisos_dudas(contraste)
        elif contraste["estado"] == "sin_medida":
            avisos_contraste.append("no se ha podido comprobar que el castellano vaya a la par de la guía dentro del "
                                    "doblaje (se parece demasiado poco al original): se ha dado por hecho")
        if contraste["estado"] != "sin_medida":
            # (lo que el contraste ha dejado desplazado, se ve montándolo: repasar_contraste; lo que ha colocado la
            # imagen, no)
            L, lineas_rep = repasar_contraste(x_contraste, y8, L, cortes, en_len, contraste["envolvente"], fijos_img,
                                               y_golpes)
            for linea in lineas_rep:
                p(linea)
        CRONO["contraste"] = time.time() - t_c
    if voz8 is not None:
        # medido con la imagen: ¿el sonido del doblaje va desfasado de su imagen? (desfase_imagen_sonido)
        en8m = en8.mean(1).astype(np.float32)
        if vel != v_en8:
            en8m = acelerar(en8m, vel / v_en8)
        ini_, fin_ = limites(cortes, L, dur_es)
        desf_ = lambda i: (lambda t: L[i] + (float(deriva_en(t, curva)) if curva is not None else 0.0))
        tramos_av = [(a_, b_, desf_(i)) for i, (a_, b_) in enumerate(zip(ini_, fin_))]
        if abs(vel - 1) > 0.01:
            # los DVD PAL suelen traer el audio con el tono corregido (sin el 4 % de más del vídeo acelerado), y con el
            # original remuestreado apenas se parecía (Kojak 4x24: 104 ventanas encajaban al final frente a 464): se
            # prueba también el original acelerado sin cambiar el tono (en la banda grave de estas ventanas, la onda
            # de dos aceleraciones hechas por separado sí se parece)
            otro = cargar_sin_tono(en_path, st_en, AR, vel)
            if otro is not None and (len(ventanas_sonido(voz8, otro, tramos_av))
                                     > 1.2 * len(ventanas_sonido(voz8, en8m, tramos_av))):
                p("Para comparar el sonido con su imagen: el audio del doblaje tiene el tono corregido (como en muchos "
                  "DVD PAL); se compara con el original acelerado sin cambiar el tono")
                en8m = otro
            otro = None
        av = desfase_imagen_sonido(voz8, en8m, tramos_av)
        seguido = None
        if curva is None and dudosas is None:      # (velocidad fija: con la variable, los tramos son de segundos)
            v_av = ventanas_sonido(voz8, en8m, tramos_av, *VENTANA_AV_TRAMO)
            if len(v_av) >= MIN_AV_TRAMO * SOLAPE_AV_TRAMO:
                if db is None:
                    es = cargar_es()
                    db = niveles_db(es, fs)
                seguido = seguir_al_sonido(v_av, L, cortes, db, dur_es, p)
        voz_c, voz8, en8m = voz8, None, None
        if seguido:
            L, cortes, partes_av, comun = seguido
            pct = lambda d: f"{abs(d) * 1000:.0f} ms {'tarde' if d < 0 else 'adelantado'}"
            p(f"Desfase entre la imagen y el sonido del propio doblaje: no es el mismo en todo el episodio (de "
              f"{min(x[2] for x in partes_av) * 1000:+.0f} a {max(x[2] for x in partes_av) * 1000:+.0f} ms); se sigue al "
              f"sonido en cada trozo, con cortes en los silencios:")
            for a_, b_, d, n in partes_av:
                p(f"  {mmss(a_):>9}-{mmss(b_)} del doblaje: su sonido va {pct(d)} respecto a su imagen ({n} ventanas)")
            if comun is not None:
                p(f"  lo que no se puede medir va con el más repetido ({pct(comun)})")
            avisos_sonido.append("el sonido del doblaje no va igual de desfasado de su imagen en todo el episodio (lo "
                                 "suelen tener los audios puestos a mano sobre otro vídeo); se ha seguido al sonido por "
                                 "trozos, conviene comprobarlo")
        elif av and abs(av[0]) >= MIN_AV:
            L = [x + av[0] for x in L]
            p(f"Desfase entre la imagen y el sonido del propio doblaje: su sonido va {abs(av[0]) * 1000:.0f} ms "
              f"{'tarde' if av[0] < 0 else 'adelantado'} respecto a su imagen (lo dicen {av[1]} de las {av[2]} "
              "ventanas en que los dos audios se parecen algo); se corrige")
        # lo de seguir al sonido solo ve partes que se apartan 0,2 s o más (con la banda grave y ventanas de 6 s no da
        # para menos), y en Diagnóstico asesinato se notaban 100-180 ms: el contraste, más fino, lo mira también aquí,
        # estricto (otra mezcla: menos que compartir; lo que no mida, donde lo pone la imagen)
        if curva is None and dudosas is None:
            t_c = time.time()
            x_contraste = mono8.get(st_es["index"], voz_c)
            y8 = original_contraste()
            # el principio y el final, con la onda: suele ser la misma música (extremos_por_sonido)
            L, cortes, extremos = extremos_por_sonido(x_contraste, y8, L, cortes, dur_es, dame_db)
            for lado, a_, b_, d, n in extremos:
                cuanto = f"{abs(d):.2f}".replace(".", ",")
                p(f"{lado} del doblaje ({mmss(a_)}-{mmss(b_)}): su sonido es el mismo que el del original (la misma "
                  f"música), que lo tiene {cuanto} s {'antes' if d < 0 else 'después'} de donde lo ponía la imagen "
                  f"({n} ventanas seguidas); va con él")
                avisos_contraste.append(f"{lado.lower()} del doblaje ({mmss(a_)}-{mmss(b_)}) colocado con su sonido, "
                                        f"{cuanto} s respecto a la imagen; conviene escucharlo")
            L_base, cortes_base = list(L), list(cortes)
            ref_contraste, estricto = "su imagen", True
            L, cortes, contraste = contrastar_doblada(x_contraste, y8, L, cortes, dur_es, dame_db, tono_corregido,
                                                      estricto=True, y_golpes=y_golpes)
            for linea in texto_contraste(contraste, ref="su imagen"):
                p(linea)
            if contraste["estado"] == "corregido":
                ds = [abs(x[2]) for x in contraste["partes"]]
                avisos_contraste.append(f"el sonido del doblaje no iba a la par de su imagen en algunos trozos (hasta "
                                        f"{max(ds) * 1000:.0f} ms); se ha corregido por trozos contrastándolo con el "
                                        "original")
                avisos_contraste += avisos_dudas(contraste)
            # donde la onda no ha medido nada, con las voces (contrastar_voces); donde los cambios de plano no encajan
            # con lo medido (como en la verificación con la imagen), buscando más lejos
            ini_m, fin_m = limites(cortes_medidos, L_medido, dur_es)
            distintas = [(d0, d1) for d0, d1, *_ in verificar_video(
                cambios, dict(pre=0.0, k=0.0, L=L_medido, inicios=ini_m, fines=fin_m), ini_m, fin_m,
                [(z["d0"], z["d1"]) for z in zonas])["sueltos"]]
            # (los golpes de los efectos, ya aquí: las voces no corrigen donde ellos dicen otra cosa; VOZ_CONTRA_GOLPES)
            gx16 = senal_golpes(cargar(es_path, st_es, GOLPES_FS, 1)[:, 0], GOLPES_FS)
            gy16 = senal_golpes(acelerar(cargar(en_path, st_en, GOLPES_FS, 1)[:, 0], vel), GOLPES_FS)
            contra_g, inestables_v, solas_v = [], [], []
            L, cortes, movidas, nuevos_v, sin_voz = contrastar_voces(
                x_contraste, y8, L, cortes, dur_es, dame_db,
                contraste.get("apoyos", []) + [(a_, b_) for _, a_, b_, _, _ in extremos], distintas,
                cambios[0][cambios[1] > 0.5], golpes=lambda d0, d1, Li: golpes_en(gx16, gy16, d0, d1, Li),
                contra=contra_g, inestables=inestables_v, solas=solas_v)
            for a_, b_, d in solas_v:
                p(f"Contraste con las voces: {mmss(a_)}-{mmss(b_)} del doblaje, las voces decían {d * 1000:+.0f} ms, "
                  f"pero nada más lo confirma y es menos de lo que una voz doblada se aparta de la original "
                  f"({CONTRASTE_VOZ_SOLA * 1000:.0f} ms): no se toca")
            movidas_voz = movidas
            for a_, b_, d in sin_voz:
                p(f"Contraste con las voces: {mmss(a_)}-{mmss(b_)} del doblaje, la mezcla decía {d * 1000:+.0f} ms, "
                  "pero la voz sola no lo sostiene (manda la música o lo que no es voz): no se toca")
            for a_, b_, d, g in contra_g:
                p(f"Contraste con las voces: {mmss(a_)}-{mmss(b_)} del doblaje, las voces decían {d * 1000:+.0f} ms, "
                  f"pero los golpes de los efectos dicen {g * 1000:+.0f} ms: no se toca")
            for a_, b_, d in inestables_v:
                p(f"Contraste con las voces: {mmss(a_)}-{mmss(b_)} del doblaje, las voces decían {d * 1000:+.0f} ms, "
                  "pero con las ventanas corridas media ventana no lo dicen: no se toca")
            if movidas:
                pct = lambda d: f"{abs(d) * 1000:.0f} ms {'tarde' if d < 0 else 'adelantado'}"
                p("Contraste con las voces, donde no hay sonido en común (los actores de doblaje siguen los labios: "
                  "la voz castellana cae donde la del original): se corrige" + (
                      f", con {nuevos_v} corte{'s' if nuevos_v != 1 else ''} nuevo{'s' if nuevos_v != 1 else ''} en "
                      "sus silencios" if nuevos_v else "") + ":")
                for a_, b_, d, n in movidas:
                    p(f"  {mmss(a_):>9}-{mmss(b_)} del doblaje: iba {pct(d)} respecto a su imagen ({n} medidas)")
                avisos_contraste.append(f"el sonido del doblaje no iba a la par de su imagen en trozos sin sonido en común "
                                        f"con el original (hasta {max(abs(m[2]) for m in movidas) * 1000:.0f} ms); se "
                                        "ha corregido con las voces, conviene comprobarlo")
            # y al final, los golpes de los efectos, que no se dejan llevar por la música (contrastar_golpes)
            L, cortes, movidas_g, nuevos_g = contrastar_golpes(None, None, L, cortes, dur_es, dame_db,
                                                               [(a_, b_) for _, a_, b_, _, _ in extremos], GOLPES_FS,
                                                               senales=(gx16, gy16))
            gx16 = gy16 = None
            if movidas_g:
                pct = lambda d: f"{abs(d) * 1000:.0f} ms {'tarde' if d < 0 else 'adelantado'}"
                p(f"Contraste con los golpes (disparos, impactos: los efectos, que el doblaje comparte con el original): "
                  f"se corrige, con {nuevos_g} cortes nuevos en sus silencios:")
                for a_, b_, d, n in movidas_g:
                    p(f"  {mmss(a_):>9}-{mmss(b_)} del doblaje: iba {pct(d)} ({n} ventanas)")
                avisos_contraste.append(f"el sonido del doblaje iba descolocado en algunos trozos según los golpes de los "
                                        f"efectos (hasta {max(abs(m[2]) for m in movidas_g) * 1000:.0f} ms); se ha "
                                        "corregido, conviene comprobarlo")
            CRONO["contraste"] = time.time() - t_c
        voz_c = None
    # lo que, montado, es de otro sitio del original (repasar_trozos) o sigue fuera del suyo en un trecho corto
    # (repasar_trechos)
    if contraste is not None and contraste["estado"] != "sin_medida" and y_golpes is not None and curva is None:
        t_c = time.time()
        L, cortes, lineas_rep, movidos, de_otro_sitio = repasar_trozos(x_contraste, y_golpes, L, cortes, dur_es, en_len, dame_db())
        for linea in lineas_rep:
            p(linea)
        for a_, b_, d in movidos:
            cuanto = f"{abs(d):.1f}".replace(".", ",")
            avisos_contraste.append(f"{mmss(a_)}-{mmss(b_)}: el castellano iba {cuanto} s "
                                    f"{'adelantado' if d > 0 else 'tarde'} dentro del doblaje (descolocado, no es otra "
                                    "mezcla) y se ha llevado a su sitio; conviene escucharlo")
        sy_montado = senales_montado(y_golpes)
        L, cortes, lineas_rep = quitar_rachas(x_contraste, sy_montado, L, cortes, dur_es)
        for linea in lineas_rep:
            p(linea)
        L, cortes, lineas_rep = repasar_trechos(x_contraste, y_golpes, L, cortes, dur_es, en_len, dame_db(), sy_montado)
        for linea in lineas_rep:
            p(linea)
        if contraste["estado"] == "corregido":
            L, cortes, juntados = quitar_cortes_de_mas(x_contraste, sy_montado, L, cortes, dur_es, en_len)
            if juntados:
                p(f"Menos cortes: {juntados} de los {len(cortes) + juntados} eran por diferencias que no se notan; esos trozos van "
                  f"juntos, ninguno a más de {TOLERANCIA_TROZOS * 1000:.0f} ms de su sitio")
        CRONO["contraste"] = CRONO.get("contraste", 0.0) + time.time() - t_c
    if correcciones:        # a mano, sobre lo medido (leer_correcciones); los cortes nuevos, en un silencio
        if db is None:
            es = cargar_es()
            db = niveles_db(es, fs)
        L, cortes = aplicar_correcciones(leer_correcciones(correcciones) if isinstance(correcciones, str)
                                         else correcciones, L, cortes, db, dur_es, p, curva, escala_final())
    # los rodeos de desfase con la voz seguida, sin cortar (excursiones_con_voz; no con correcciones a mano: mandan ellas)
    if curva is None and len(cortes) >= 2 and not correcciones:
        if es is None:
            es = cargar_es()
        if db is None:
            db = niveles_db(es, fs)
        cortes, L, rodeos = excursiones_con_voz(es, fs, cortes, L, dur_es, db)
        for d0, d1, Ls, La, Lb in rodeos:
            lejos = max(abs(x - La) for x in Ls)
            coma = lambda v, f_: format(v, f_).replace(".", ",")
            p(f"Rodeo de desfase con la voz seguida: {mmss(d0)}-{mmss(d1)} del doblaje iba a "
              f"{'; '.join(coma(x, '+.2f') for x in Ls)} s y vuelve a {coma(Lb, '+.2f')} (antes {coma(La, '+.2f')}); "
              f"sus cortes partían frases: va seguido, con la imagen hasta {coma(lejos, '.1f')} s desplazada ahí")
            avisos_contraste.append(f"{mmss(d0)}-{mmss(d1)} del doblaje: rodeo de desfase sin cortar (la voz no para); "
                                    f"la imagen va hasta {coma(lejos, '.1f')} s desplazada ahí, conviene verlo")
    inicio = L[0] + (float(deriva_en(0.0, curva)) if curva is not None else 0.0)     # desfase al principio
    # con la velocidad variable (y sin estirar), el hueco de un corte que inserta se tapa alargando lo de alrededor, y
    # lo que se quita y no cabe en una pausa se acorta: en 16:05 de Ninja Sasuke 2, 0,9 s donde lo más flojo era la voz
    # a -11 dB (una pausa de verdad está cerca del fondo de ruido del doblaje: su soplido, a -29 dB)
    piso = float(np.percentile(db, 5)) if db is not None and len(db) else -120.0
    con_puente = lambda i, d: (0 < d < UMBRAL_ORIGINAL
                               or (-MIN_ORIGINAL < d < 0 and (cortes[i]["q1"] - cortes[i]["q0"] < -d
                                                              or cortes[i]["suelo"] > piso + 6)))
    puentes = ([i for i in range(len(cortes)) if con_puente(i, L[i + 1] - L[i])]
               if dudosas is not None and curva is None else [])
    # las frases, enteras: los recortes con sus dos bordes en pausas de la voz, y lo que no se coloca, desde el final de
    # la frase que lo cruza hasta el principio de la siguiente (recortes_en_pausas, bordes_de_zonas)
    palabras = None                 # (con --cortes-whisper: las palabras del doblaje, palabras_doblaje)
    if curva is None and (cortes or zonas):
        if es is None:
            es = cargar_es()
        if db is None:
            db = niveles_db(es, fs)
        palabras = palabras_doblaje(es, fs, forz_idioma, p) if cortes_whisper else None
        # (las señales de análisis, para empalmes_en_frases, antes de que los bucles de aquí usen «a»; con la imagen, el
        # sonido no encaja con el original y no dice nada)
        senales_ab = (a, b) if not video else (None, None)
        for i, de, a, como in recortes_en_pausas(es, fs, cortes, L, dur_es, db, set(puentes), palabras, zonas_ajenas):
            p(f"Recorte del corte {mmss(de)}: a {mmss(a)}, con sus dos bordes en pausas de la voz (antes partía "
              f"una frase; {como})")
        for de, a in bordes_de_zonas(es, fs, zonas, L, cortes, dur_es, k):
            p(f"Lo que no se coloca {'empieza' if a > de else 'acaba'} en {mmss(a)} del doblaje y no en {mmss(de)}: "
              f"ahí {'acaba' if a > de else 'empieza'} la frase")
        # (los cortes que no quitan nada —donde al doblaje le falta metraje, o un bloque va en otro orden— se quedan
        # donde se miden; solo se llevan al borde de la frase castellana que los cruce si el sonido no dice a qué lado va
        # lo de entre los dos sitios, y nunca los que pone la imagen: empalmes_en_frases)
        for i, de, a_ in empalmes_en_frases(es, fs, cortes, L, dur_es, k, set(puentes),
                                            centro=not video and lateral and ch == 2, palabras=palabras,
                                            senales=senales_ab):
            p(f"Empalme del corte {mmss(de)}: a {mmss(a_)}, donde {'acaba' if a_ > de else 'empieza'} la frase (el "
              "sonido no dice a qué lado va lo de entre los dos sitios)")
        # lo que no tiene remedio (recortes_en_pausas, con Whisper): con el audio original, como lo que no se coloca
        for c in cortes:
            for d0, d1, porque in c.pop("vo", ()):
                zonas.append(dict(z0=0.0, z1=0.0, d0=d0, d1=d1, a=d0, b=d1, n=0, m=0, tipo="vo", porque=porque))
                p(f"Con el audio original: {mmss(d0)}-{mmss(d1)} del doblaje, {porque}")

    pre = int(round(pre_s * fs))
    # lo que le falte al doblaje se rellena con la pista original (convertida a su formato)
    original = (lambda tramos: cargar_tramos(en_path, st_en, fs, ch, tramos, vel)) if rellenar_original else None
    ext = os.path.splitext(out_path)[1].lower()
    hueco = (rellenar_original and (inicio >= UMBRAL_ORIGINAL or en_len - inicio - dur_es >= UMBRAL_ORIGINAL)
             or bool(zonas))
    # el formato: el de la extensión si se ha pedido un .ac3/.eac3; si no, el elegido (FLAC de serie)
    if formato != "original":
        formato = {".ac3": "ac3", ".eac3": "eac3"}.get(ext, formato if formato in FORMATOS else "flac")
    # estirado o limpio nunca va tal cual; con la referencia fija y otra velocidad, tampoco
    tal_cual = (len(L) == 1 and not hueco and ext == ".mka" and curva is None and not limpiar
                and not referencia_requiere_cambio())
    # canales o kb/s pedidos que no son los suyos: se recodifica sin preguntar (intacto no puede cambiarlos)
    pedido = motivo_recodificar(canales, kbps, formato, st_es, es_path) if tal_cual and formato != "original" else None
    convertir = tal_cual and (bool(pedido) or convertir_sin_cortes(sin_cortes, formato, st_es, p))
    planes_originales = {}          # formato «Original»: el plan de cada pista (preparar_original)
    sin_voz, piezas = [], []        # (los trozos de los rellenos que van sin voz; dónde va cada trozo del doblaje)
    revisados = []                  # (los rellenos con sus uniones comprobadas y bien: autocomprobar_uniones)
    if tal_cual and not convertir:
        out, coloc, rellenos = None, [(L[0], L[0] + dur_es)], []     # va tal cual: no hay nada que montar
    else:
        if formato == "original":
            # antes de montar: si el codificador no puede conservar alguna pista, se sabe ya y no tras el montaje
            for s in [st_es] + list(otras):
                ruta = out_path if s["index"] == st_es["index"] else ruta_pista_extra(out_path, s)
                if not os.path.exists(ruta):
                    planes_originales[s["index"]] = preparar_original(es_path, s, ruta, p)
        if es is None:
            es = cargar_es()
        # con Whisper, el montaje se comprueba antes de guardarlo: donde empieza o acaba cada trozo del doblaje, lo que
        # en el propio doblaje queda a media frase (castellano_a_medias, confirmado con CONFIRMAR_MODELO) va con el
        # audio original hasta donde acaba la frase (FRAGMENTO_MAX s como mucho) y se vuelve a montar; lo que no tiene
        # arreglo se dice. (Antes lo decidían el recorte y el empalme cada uno con lo que oía Whisper small en su trozo,
        # y la comprobación con el suyo: no coincidían, y de 7 avisos en 1x01 y 1x02 seis eran falsos)
        out, coloc, rellenos, sin_voz, piezas = montar_comprobado(
            es, fs, k, L, cortes, en_len, pre, original, lienzo(tmp), zonas, curva, puentes, palabras,
            "centro" if lateral_util(en8) else "banda",
            # (la lateral del doblaje sin diálogo solo se sabe si se ha medido con ella)
            "centro" if not video and lateral and ch == 2 else "banda", forz_idioma, p, avisos_contraste,
            revisados=revisados)

    p("")
    # (con bloques en otro orden o el principio del doblaje sin usar, lo primero del resultado puede no ser el principio
    # del doblaje: se dice dónde empieza el castellano)
    primero = min((a0 for a0, a1 in coloc if a1 > a0), default=inicio) if coloc else inicio
    if any(z["d0"] <= 0.0 for z in zonas) or (coloc and abs(primero - coloc[0][0]) > 1e-6):
        p(f"Inicio: el castellano empieza en {mmss(max(primero, 0.0))} del resultado; antes, "
          + ("el audio original" if rellenar_original else "silencio"))
    else:
        p(f"Inicio: {'recortados' if inicio < 0 else 'añadidos'} {abs(inicio) * 1000:.0f} ms")
    avisos = list(avisos_pistas) + avisos_imagen + avisos_sonido + avisos_contraste + avisos_limpieza
    for z in zonas:
        con = "el audio original" if rellenar_original else "silencio (sin relleno con el original)"
        if z.get("tipo") in ("ajeno", "junta"):  # (repeticiones_en_audio, frases_junto_a_saltos: ya se ha dicho)
            continue
        if z.get("tipo") == "vo":               # (recortes_en_pausas: ya se ha dicho)
            avisos.append(f"{mmss(z['a'])}-{mmss(z['b'])} del doblaje: {z['porque']}; va con {con}, conviene "
                          "comprobarlo")
        elif z.get("tipo") == "sin_sitio":      # (bordes_con_imagen: ya se ha dicho al medir)
            if z.get("en_orden"):               # (lo que la RAW no tiene, entre dos tramos en orden: nada que revisar)
                continue
            avisos.append(f"{mmss(z['a'])}-{mmss(z['b'])} del doblaje: entre dos bloques en otro orden, no va con la "
                          "imagen de ninguno de los dos y no se usa; conviene comprobarlo")
        elif z.get("tipo") == "resto":         # (piezas_por_imagen: ya se ha dicho al medir)
            avisos.append(f"{mmss(z['a'])}-{mmss(z['b'])} del doblaje: ni sus cambios de plano ni su imagen van con el "
                          "original donde iría, y no se usa; conviene comprobarlo")
        elif z["z1"] - z["z0"] >= 1.0:
            p(f"Montaje distinto {mmss(z['z0'])}-{mmss(z['z1'])}: va con {con}; en el doblaje ({mmss(z['a'])}-"
              f"{mmss(z['b'])}) la escena está montada de otra forma y solo encajan {z['m']} de sus {z['n']} cambios "
              "de plano")
            avisos.append(f"{mmss(z['z0'])}-{mmss(z['z1'])}: el doblaje tiene ahí otro montaje (otro resumen, otra "
                          f"edición); va con {con}, conviene comprobarlo")
        else:
            p(f"Montaje distinto en el doblaje ({mmss(z['a'])}-{mmss(z['b'])}): la escena está montada de otra forma y "
              f"solo encajan {z['m']} de sus {z['n']} cambios de plano; no se usa (lo que quede sin castellano en el "
              f"resultado va con {con})")
            avisos.append(f"{mmss(z['a'])}-{mmss(z['b'])} del doblaje: tiene otro montaje (otro resumen, otra edición) "
                          "y no se usa; conviene comprobarlo")
    for d0, d1, desvio in dudosas or []:
        if desvio is None:
            avisos.append(f"{mmss(d0)}-{mmss(d1)} del doblaje: la imagen no deja comprobar ahí la sincronía (fundidos, "
                          "destellos o algún plano montado de otra forma); va con el desfase de al lado, conviene "
                          "escucharlo")
        else:
            avisos.append(f"{mmss(d0)}-{mmss(d1)} del doblaje: corregido con el contenido de la imagen ("
                          f"{desvio[0] * 1000:+.0f} a {desvio[1] * 1000:+.0f} ms; los cambios de plano no bastaban), "
                          "conviene escucharlo")
    inicios_, fines_ = limites(cortes, L, dur_es)
    otro_orden = fuera_de_orden(L, inicios_)
    sin_silencio = []
    for i, c in enumerate(cortes):
        d = L[i + 1] - L[i]
        tipo = "silencio digital" if c["suelo"] < -90 else ("cortinilla" if c["suelo"] < -40 else "cambio de escena sin negro")
        if c.get("exacto"):
            tipo = "empalme con lo que falta"
        if c.get("desplazado"):     # (trozos_lejos: donde salta el castellano dentro del propio doblaje)
            tipo = "donde el castellano salta dentro del doblaje"
        if i in puentes:            # no se repite ni se corta nada: da igual que no haya silencio
            tipo = "se alarga lo de alrededor, sin repetir" if d > 0 else "se acorta lo de alrededor, sin cortar"
        if c.get("manual"):
            tipo = f"corrección a mano; {tipo}"
        if i in otro_orden:
            # un bloque en otro orden: lo que sigue va en otra parte del resultado (es_reordenado: no se quita nada)
            sobra = sobra_en_corte(cortes, L, dur_es, i)
            p(f"Corte {mmss(c['c']):>9}  bloque en otro orden: lo que sigue va en {mmss(otro_orden[i])} del original"
              + (f" (se quitan {sobra * 1000:.0f} ms)" if sobra > 0 else "") + f"  [{tipo}, suelo {c['suelo']:.0f} dB]")
            if c["suelo"] >= -40 and not c.get("exacto"):
                sin_silencio.append(mmss(c["c"]))
            continue
        extra = ""
        if i in puentes:
            pass
        elif recorte_desplazado(cortes, L, dur_es, i, fines_):
            extra = f"  <- no cabe centrado: se quita desde {mmss(fines_[i])}"
            avisos.append(f"corte {mmss(c['c'])}: el recorte de {-d:.1f} s no cabe centrado en el corte, "
                          f"conviene escucharlo")
        elif d < 0 and (c["q1"] - c["q0"]) < -d:
            if db is not None and not recorte_se_oye(c, db, fines_[i], inicios_[i + 1]):
                extra = f"  (pasa del silencio, pero lo que quita de más no llega a {CASI_SILENCIO:.0f} dB)"
            else:
                extra = "  <- se recorta más de lo que dura el silencio"
                avisos.append(f"corte {mmss(c['c'])}: recorte fuera del silencio")
        if c["suelo"] >= -40 and not c.get("exacto") and i not in puentes:
            sin_silencio.append(mmss(c["c"]))
        p(f"Corte {mmss(c['c']):>9}  {'inserta' if d >= 0 else 'recorta'} {abs(d) * 1000:6.0f} ms  "
          f"[{tipo}, suelo {c['suelo']:.0f} dB]{extra}")
    # muchos (un doblaje de VHS con velocidad variable: decenas de cortes pequeños con música o ruido de fondo
    # continuo): un solo aviso; la lista de cortes ya dice cuáles
    if len(sin_silencio) > 10:
        avisos.append(f"{len(sin_silencio)} cortes sin silencio claro (de {sin_silencio[0].strip()} a "
                      f"{sin_silencio[-1].strip()}, en la lista de cortes): conviene escuchar alguno")
    else:
        avisos += [f"corte {t}: sin silencio claro, conviene escucharlo" for t in sin_silencio]
    for t0, t1, d, _ in musica:
        p(f"Sin corte {mmss(t0):>9}-{mmss(t1)}  la música del doblaje va {d:+.1f} s desplazada; "
          f"el diálogo sigue en su sitio")
        avisos.append(f"{mmss(t0)}-{mmss(t1)}: música desplazada {d:+.1f} s en el doblaje, no se corta; conviene escucharlo")
    for t_dob, a0, a1, gdb in rellenos:
        o0, o1 = (a0 - pre) / fs, (a1 - pre) / fs
        bien = (a0, a1) in revisados
        p(f"Relleno {mmss(t_dob):>9}  {(a1 - a0) / fs * 1000:6.0f} ms  con el audio original "
          f"({mmss(o0)}-{mmss(o1)} del original, {gdb:+.1f} dB)" + ("; uniones comprobadas, bien" if bien else ""))
        if not bien:        # (lo comprobado y bien no hace falta escucharlo: autocomprobar_uniones)
            avisos.append(f"relleno {mmss(o0)}-{mmss(o1)}: {o1 - o0:.1f} s con el audio original, "
                          f"conviene escuchar las uniones")
    p(f"Final: longitud ajustada a la del original ({en_len:.3f} s)")
    p(f"Retraso de la pista original aplicado al principio: {pre_s * 1000:.0f} ms (muxear con delay 0)")

    inicios, fines = limites(cortes, L, dur_es)
    mapa = dict(pre=pre / fs, k=k, L=L, inicios=inicios, fines=fines, vel=[vel.numerator, vel.denominator])
    if curva is not None:       # castellano estirado: mapear() sigue la curva (desfase continuo cada segundo)
        mapa["curva"] = [[round(float(a), 3), round(float(b), 4)] for a, b in curva]
    subs_dob = pistas_sub_doblaje(es_path)
    forz_previo = os.path.exists(ruta_forzados(out_path))      # (de antes, quizá corregido a mano: se deja)
    if forzados:
        if any(s["ext"] for s in subs_dob):
            p("Forzados: el doblaje ya trae subtítulos; no se leen con OCR")
        else:
            avisos += generar_forzados(es_path, float(st_es.get("start_time") or 0), mapa, out_path, forz_idioma,
                                       p, decodificar)[1]
    if video:
        # los cambios de plano del doblaje, llevados con el mapa final, frente a los del original
        # con lo medido: con las correcciones a mano, la imagen daría su ajuste como desfase en todos los tramos
        ini_m, fin_m = limites(cortes_medidos, L_medido, dur_es)
        v = verificar_video(cambios, dict(mapa, L=L_medido, inicios=ini_m, fines=fin_m), ini_m, fin_m,
                            [(z["d0"], z["d1"]) for z in zonas])
        desf_m = lambda t, i: L_medido[i] + (float(deriva_en(t, curva)) if curva is not None else 0.0)
        lugar_v = [(a + desf_m(a, i), b + desf_m(b, i)) for i, (a, b) in enumerate(zip(ini_m, fin_m))]
    else:
        # la señal con la que se ha medido (la guía o el propio doblaje, a 8 kHz), montada con los mismos cortes
        pre8 = int(round(pre_s * AR))
        g_out, lugar_v, _ = montar(es8, AR, k, L_medido, cortes_medidos, en_len, pre8)
        v = verificar(g_out, AR, pre8, b, lateral * signo, lugar_v,
                      [((a0 - pre) / fs, (a1 - pre) / fs) for _, a0, a1, _ in rellenos],
                      envolvente_ar if con_envolvente else None,
                      trozos_mezcla_original(en8, f, ana) if lateral else None)
        # sin guía, esa verificación es con la misma señal con que se ha medido: el doblaje se guarda para
        # verificarlo también con el contraste, que es otra medida (ventanas de 15 s, la mezcla y los graves)
        x_sin_guia = es8.sum(1).astype(np.float32) if st_guia is None and curva is None else None
        del g_out, es8
    # con guía, la verificación con la guía no dice nada de la pista doblada (la guía se mide consigo misma): también
    # con la propia pista doblada, montada como va a quedar, frente al original
    vc = None
    excl_rellenos = [((a0 - pre) / fs, (a1 - pre) / fs) for _, a0, a1, _ in rellenos]
    if contraste is not None and contraste["estado"] != "sin_medida":
        t_c = time.time()
        vc = verificar_contraste(x_contraste, y8, L, cortes, en_len, excl_rellenos, contraste["envolvente"], y_golpes)
        CRONO["contraste"] = CRONO.get("contraste", 0.0) + time.time() - t_c
    elif not video and x_sin_guia is not None:
        # (Diagnóstico asesinato 6x09 solo con el castellano, 9 % de ventanas que se parecen: su verificación decía 4,6
        # ms y una medida aparte, 21; no se corrige nada con esto, se dice y se avisa si un tramo pasa de 25 ms)
        t_c = time.time()
        y_ver = original_contraste()
        vc = verificar_contraste(x_sin_guia, y_ver, L, cortes, en_len, excl_rellenos, con_envolvente, y_golpes)
        y_ver = None
        CRONO["contraste"] = CRONO.get("contraste", 0.0) + time.time() - t_c
    # y todo el castellano montado, trecho a trecho, tenga quien lo tenga colocado (comprobar_montado)
    montado, x_mont = None, x_contraste if x_contraste is not None else (None if video else x_sin_guia)
    if x_mont is not None and y_golpes is not None and curva is None:
        t_c = time.time()
        z_mont = montar(x_mont.reshape(-1, 1), AR, 0.0, L, cortes, en_len, 0)[0][:, 0]
        montado = comprobar_montado(z_mont, sy_montado or y_golpes, excl_rellenos)
        if de_otro_sitio is None:       # (si no se ha mirado ya antes de montar)
            de_otro_sitio = buscar_trozos(z_mont, y_golpes, excl_rellenos)
        z_mont = None
        CRONO["contraste"] = CRONO.get("contraste", 0.0) + time.time() - t_c
    x_mont = None
    # voz contra voz en todo el resultado: donde el original habla y el castellano calla, y al revés (comprobar_voces).
    # Con el castellano tal cual (sin montar: un solo desfase), su pista leída a 16 kHz con ese desfase (hasta la 1.4.25
    # no se comprobaba: un trozo que la medida no viera pasaba sin aviso). Con el castellano estirado por la velocidad
    # variable, también (1.4.26, caso variable_estirada: el montaje ya va en el tiempo del resultado, como sin estirar)
    if voz16 is None:
        p("Voz contra voz: sin faster-whisper (su detector de voz) no se comprueba")
    else:
        t_c = time.time()
        voces_mal = (comprobar_voces(out, fs, pre, voz16, vel, en_len, excl_rellenos) if out is not None else
                     comprobar_voces_intacto(es_path, st_es, L[0], tmp, voz16, vel, en_len))
        CRONO["contraste"] = CRONO.get("contraste", 0.0) + time.time() - t_c
        if voces_mal is None:
            p("Voz contra voz: no se ha podido comprobar (sin la pista original a 16 kHz)")
        elif not voces_mal:
            p("Voz contra voz: sin avisos (donde habla el original habla el castellano, y al revés)")
        for _, _, texto in voces_mal or ():
            p(f"Voz contra voz: {texto}")
            avisos.append(f"{texto}; conviene comprobarlo")
    x_sin_guia = None
    # una medida disparatada no se guarda (película en la que el seguimiento se perdió y encajó cortes al azar:
    # 42 tramos con desfases de horas y casi todo relleno en inglés)
    problemas = []
    if video and v.get("total") and v["n"] < 0.3 * v["total"]:
        problemas.append(f"tras el montaje solo encajan {v['n']} de {v['total']} cambios de plano del doblaje")
    relleno_s = sum((a1 - a0) / fs for _, a0, a1, _ in rellenos)
    if relleno_s > 0.5 * en_len:
        problemas.append(f"{relleno_s / 60:.0f} de sus {en_len / 60:.0f} minutos serían audio del original")
    if problemas:
        diag = escribir_diagnostico(out_path, log, L, pts, video)
        raise RuntimeError("la medida no es fiable (" + "; ".join(problemas) + "), así que no se guarda nada. "
                           "¿Son el mismo montaje? Diagnóstico: " + diag)
    # de otro montaje: se guarda, pero se dice (la GUI lo enseña en una ventana al acabar la tanda) y va el primero
    montaje = otro_montaje(L_medido, dur_es)
    if montaje:
        vueltas, n_saltos = montaje
        quitado = sum(max(0.0, b - a) for a, b in zip(fines[:-1], inicios[1:]))      # (lo que de verdad se quita)
        p(f"Otro montaje: el desfase va y vuelve {vueltas} veces (saltos de {SALTO_MONTAJE:.0f} s o más: {n_saltos}); "
          f"van {duracion(relleno_s)} con el audio original y se quitan {duracion(quitado)} de castellano")
        avisos.insert(0, "[revisar] El doblaje parece de otro montaje de la película (escenas con planos que duran "
                         "distinto que en el original): el castellano no puede ir a la par en todo el vídeo; lo mejor es "
                         "buscar un doblaje del mismo montaje que el original")
    # subtítulos: para qué versión está hecho cada uno, sus erratas y su conversión. Se preparan aquí para que sus
    # avisos salgan con los demás, y se escriben al final, con el audio ya guardado
    subs_pendientes = []
    if sub_path:
        p("")
        sub_out = os.path.splitext(out_path)[0] + os.path.splitext(sub_path)[1]
        # si no se puede comprobar: el del original si se llama como él (la GUI lo coge sola así); si no, del doblaje
        defecto = "original" if mismo_nombre(sub_path, en_path) and not mismo_nombre(sub_path, es_path) else "doblaje"
        datos, n, informe, av = preparar_subtitulo(sub_path, mapa, voces, t_audio, defecto, os.path.basename(sub_path),
                                                   duracion=en_len)
        for x in informe:
            p(f"Subtítulos: {x}")
        avisos += av
        subs_pendientes.append((sub_out, datos, f"Subtítulos: {n} líneas ajustadas -> {sub_out}"))
    if subs_dob:
        pend, av, _ = preparar_subs_doblaje(es_path, t_audio, mapa, out_path, p, voces, duracion=en_len)
        subs_pendientes += pend
        avisos += av
    p("")
    if v["n"]:
        con = " (con el vídeo)" if video else (" (con la pista guía)" if st_guia else "")
        p(f"Verificación{con}: mediana {v['p50']:.1f} ms, p90 {v['p90']:.1f} ms "
          + (f"({v['n']} de {v['total']} cambios de plano encajan)" if video else
             f"({v['n']} de {v['total']} ventanas encajan en su sitio)"))
        if not video and v["n"] < max(10, 0.15 * v["total"]):
            # con audio flojo la cifra sale de unas pocas ventanas: que no parezca más de lo que es
            p(f"  (solo {v['n']} de {v['total']} ventanas se parecen lo bastante al original para comprobarlo: es una "
              "cifra orientativa)")
    elif not video:
        p("Verificación: ninguna ventana se parece lo bastante al original para comprobarlo (el audio del doblaje se "
          "parece poco)")
    if vc is not None:
        if vc["n"]:
            p(f"Verificación (con el castellano): mediana {vc['p50']:.1f} ms, p90 {vc['p90']:.1f} ms ({vc['n']} de "
              f"{vc['total']} ventanas encajan: su música y sus efectos frente a los del original, ya montado)")
        else:
            p("Verificación (con el castellano): ninguna ventana se parece lo bastante al original para comprobarlo")
    # con velocidad variable cada tramo admite ±TOL_DERIVA por diseño: avisar a partir de 25 ms sería avisar de todo.
    # Medido con la imagen, la precisión es un fotograma: 37-40 ms a 25 fps eran el redondeo (Kojak 4x24, «tramo 2:
    # desfase residual +37 ms», y el episodio estaba bien); se avisa a partir de un fotograma y 10 ms
    if dudosas is not None:
        residuo_max = TOL_DERIVA * 1000
    elif video:
        residuo_max = max(25.0, 1000 / float(fps_video(es_path) or 25) + 10)
    else:
        residuo_max = 25
    for i, (n, med) in enumerate(v["por_seg"]):
        if med is not None and n >= 3 and abs(med) > residuo_max:
            avisos.append(f"tramo {i + 1} ({mmss(lugar_v[i][0])}-{mmss(lugar_v[i][1])}): desfase residual {med:+.0f} ms")
    # (con los trozos juntados, cada uno puede quedar a TOLERANCIA_TROZOS: no se avisa de lo que se ha dejado a propósito)
    residuo_c = max(residuo_max, TOLERANCIA_TROZOS * 1000 + 10) if juntados else residuo_max
    residuos = []           # (desde, hasta, ms) ya avisados por tramos, para no repetirlos (comprobar_montado)
    for a0, a1, med, n, seguro in residuos_por_tramos(vc, L, montado, residuo_c, fijos_img) if vc else []:
        como = f"{abs(med):.0f} ms {'adelantado' if med > 0 else 'tarde'}"
        if not seguro:
            p(f"  {mmss(a0)}-{mmss(a1)}: {n} ventanas dicen que el castellano va {como}, pero son pocas y la comprobación "
              "de todo lo montado no lo ve: no se avisa")
            continue
        avisos.append(f"{mmss(a0)}-{mmss(a1)}: el castellano queda {como} del original (desfase residual, contrastado con "
                      "él)")
        residuos.append((a0, a1, med))
    # trechos que tras el montaje no encajan en su sitio pero sí más lejos (la guía o el propio doblaje, como se haya
    # medido; y el castellano, si se ha contrastado)
    if montado is not None:
        cuanto_m = f"{montado['minutos']} de {montado['de']} minutos con sonido en común"
        if montado["minutos"] < MONTADO_MINUTOS * montado["de"] or not montado["n"]:
            p("Comprobación del castellano montado: comparte demasiado poco sonido con el original para comprobarlo "
              f"({cuanto_m})")
        elif not montado["trechos"]:
            # (con algún tramo por revisar, no se dice que todo está en su sitio: el Hulk 2x12 lo decía a la vez que avisaba
            # de 169 y 240 ms; 1.4.39)
            quedan = len(residuos) + len(de_otro_sitio or ())
            p("Comprobación del castellano montado: en su sitio en "
              + (f"lo que se puede medir salvo {quedan} trecho(s), en los avisos" if quedan else
                 "todo lo que se puede medir") + f" ({cuanto_m}, {montado['n']} ventanas)")
        else:
            p(f"Comprobación del castellano montado: {len(montado['trechos'])} trecho(s) fuera de su sitio ({cuanto_m}, "
              f"{montado['n']} ventanas):")
        for a0, a1, d, n in montado["trechos"]:
            p(f"  {mmss(a0)}-{mmss(a1)} del resultado: {abs(d):.0f} ms {'adelantado' if d > 0 else 'tarde'} ({n} ventanas)")
            # (si ya lo dice el aviso de un tramo que lo cubre casi entero, hacia el mismo lado, no se repite)
            if not any(min(a1, b1) - max(a0, b0) >= 0.8 * (a1 - a0) and d * m > 0 for b0, b1, m in residuos):
                avisos.append(f"{mmss(a0)}-{mmss(a1)}: el castellano queda {abs(d):.0f} ms "
                              f"{'adelantado' if d > 0 else 'tarde'} del original (desfase residual, contrastado con él)")
        if montado["sin_medida"]:
            p("  sin sonido en común para comprobarlo: " + ", ".join(f"{mmss(a0)}-{mmss(a1)}"
                                                                      for a0, a1 in montado["sin_medida"]))
    for a0, a1, d, n in de_otro_sitio or ():
        # (negativo: en el original suena antes, así que el castellano va tarde)
        p(f"Trozo de otro sitio: {mmss(a0)}-{mmss(a1)} del resultado encaja {abs(d):.2f} s "
          f"{'después' if d > 0 else 'antes'} ({n} ventanas seguidas) y no se ha movido")
        avisos.append(f"{mmss(a0)}-{mmss(a1)}: el castellano queda {abs(d) * 1000:.0f} ms "
                      f"{'adelantado' if d > 0 else 'tarde'} del original (desfase residual, contrastado con él)")
    avisos += avisos_descolocados(v.get("descolocados", []), "de la guía" if st_guia else "del doblaje")
    avisos += avisos_descolocados(vc.get("descolocados", []) if vc else [])
    avisos += avisos_empalmes(v.get("empalmes", []), "de la guía" if st_guia else "del doblaje")
    for d0, d1, a_, b_, n in v.get("sueltos", []):
        if any(z0 < d1 and d0 < z1 for z0, z1, desvio in dudosas or [] if desvio is None):
            continue            # (ya avisado: la imagen no deja comprobar ahí la sincronía)
        if any(m0 < d1 and d0 < m1 for m0, m1, *_ in movidas_voz):
            avisos.append(f"{mmss(a_)}-{mmss(b_)}: {n} cambios de plano seguidos del doblaje no encajan con el original "
                          "(ahí está montado de otra forma, con planos recortados); se ha colocado siguiendo las voces, "
                          "conviene comprobarlo")
        else:
            avisos.append(f"{mmss(a_)}-{mmss(b_)}: {n} cambios de plano seguidos del doblaje no encajan con el original; "
                          "puede estar descolocado, conviene comprobarlo")

    # sin cortes ni rellenos, el doblaje va tal cual (sin recodificar: no pierde nada), solo con su desfase, salvo
    # que se haya pedido pasarlo al formato elegido; si hay que editarlo, en ese formato (FLAC de serie: el usuario
    # trabaja así). Su velocidad no se toca nunca: la deriva ya la ha absorbido el original o se ha repartido
    motivos =[x for x, c in (("hay cortes", len(L) > 1), ("se rellena con el original", bool(rellenos)),
                             ("convertido a petición; no había cortes", convertir and not pedido),
                             (f"{pedido}; no había cortes", bool(pedido)),
                             ("se estira por la velocidad variable", curva is not None),
                             ("se limpia el ruido VHS", limpiar),
                             ("el castellano se adapta al original fijo", referencia_requiere_cambio())) if c]
    intacto = not motivos and ext == ".mka"
    if intacto:
        copiar_intacto(es_path, st_es, pre_s + L[0], out_path)
        p(f"Audio doblado: intacto, sin recodificar (no hay cortes); va con {round((pre_s + L[0]) * 1000) + 0:+d} ms "
          f"de desfase")
    else:
        layout = st_es.get("channel_layout") or {1: "mono", 2: "stereo", 6: "5.1"}.get(ch, f"{ch}c")
        if formato == "original":
            bitrate = codificar_original(out, planes_originales[st_es["index"]], out_path, p)
            cambio_canales = ""
        else:
            # los kb/s pedidos o, en el mismo formato y canales que el doblaje, los suyos (medidos si el MKV no los
            # apunta)
            bitrate = bitrate_salida(formato, st_es, es_path, canales, kbps)
            cambio_canales = codificar(out, fs, layout, formato, bitrate, out_path, canales)
        p(f"Audio doblado: en {texto_formato(st_es['codec_name'] if formato == 'original' else formato, bitrate)}"
          + (f", {cambio_canales}" if cambio_canales else "")
          + " (" + (", ".join(motivos) if motivos else "el archivo de salida no es .mka") + ")")
    p(f"Guardado: {out_path}")
    if cortes_whisper:
        # (la pista original, para ver si un relleno empieza o acaba a media frase: solo a la misma velocidad)
        ori16 = (lambda: np.frombuffer(subprocess.run(
            ["ffmpeg", "-v", "error", "-i", en_path, "-map", f"0:{st_en['index']}", "-ac", "1", "-ar", "16000", "-f",
             "f32le", "-"], capture_output=True, **SIN_VENTANA).stdout, np.float32)) if vel == 1 else None
        avisos += revisar_uniones(out_path, piezas, forz_idioma, p, ori16, pre_s,
                                  [(a0 / fs, a1 / fs) for _, a0, a1, _ in rellenos])
    if forzados_vo:
        avisos += forzados_de_la_vo(out_path, [(a0 / fs, a1 / fs) for _, a0, a1, _ in rellenos], sin_voz,
                                    forzados_vo, forz_previo, forzados, p)
    # (al final, con lo de todas las comprobaciones: hasta la 1.4.18 iba antes de guardar el audio, y lo de las uniones
    # con Whisper y los forzados de la VO no salía en esta lista, la que leen la ventana —«N a revisar»— y la lista de
    # saltos para VLC)
    # (1.4.26) con sus datos, para la lista de saltos para VLC y las pruebas; y la lista de verdad, en palabras
    # sencillas y con los minutos del vídeo final (aviso_claro)
    marca = lambda a: para_revisar(a) or a.startswith("[revisar] ")
    ordenados = [a for a in avisos if marca(a)] + [a for a in avisos if not marca(a)]
    if ordenados:
        p("Detalle de los avisos:")
    for a_ in ordenados:
        p(f"    · {'[revisar] ' if marca(a_) and not a_.startswith('[revisar] ') else ''}{a_}")
    p("Avisos: " + ("ninguno" if not avisos else ""))
    for a_ in ordenados:
        p(f"  - {'[revisar] ' if marca(a_) else ''}{aviso_claro(a_.removeprefix('[revisar] '), mapa, escala_final())}")
    p(f"Tiempo: {texto_tiempo(time.time() - t_inicio)}")
    out = es = None                 # una película 5.1 son varios GB por pista: de una en una
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    if otras:
        for s in otras:
            ruta = ruta_pista_extra(out_path, s)
            if os.path.exists(ruta):
                p(f"Pista del doblaje {describir_pista(s)}: ya existe {ruta}; se deja")
                continue
            p(f"Sincronizando también la pista {describir_pista(s)} del doblaje...")
            try:
                L_s, cortes_s = L, cortes
                if contraste is not None and s["index"] in mono8:
                    # tampoco se da por hecho que esta vaya a la par de la guía: su propio contraste, desde lo medido
                    # con la guía, y los cortes nuevos en sus silencios (a AR basta para encontrarlos)
                    d_n = int(round((float(s.get("start_time") or 0) - float(st_es.get("start_time") or 0)) * AR))
                    x_s = mono8[s["index"]]
                    x_s = np.concatenate([np.zeros(d_n, np.float32), x_s]) if d_n > 0 else x_s[-d_n:]
                    db_s = niveles_db(x_s.reshape(-1, 1), AR)
                    L_s, cortes_s, inf_s = contrastar_doblada(x_s, y8, L_base, cortes_base, dur_es, lambda: db_s,
                                                              tono_corregido, estricto, y_golpes)
                    for linea in texto_contraste(inf_s, f"de la pista {describir_pista(s)}", ref_contraste):
                        p(linea)
                    for a_ in avisos_dudas(inf_s, f"de la pista {describir_pista(s)}") + \
                            (avisos_poca_medida(inf_s["partes"], f"la pista {describir_pista(s)}")
                             if inf_s["estado"] == "corregido" and not estricto else []):
                        p(f"  - {a_}")
                    if correcciones:
                        L_s, cortes_s = aplicar_correcciones(leer_correcciones(correcciones)
                                                             if isinstance(correcciones, str) else correcciones,
                                                             L_s, cortes_s, db_s, dur_es, lambda *a, **kw: None, curva,
                                                             escala_final())
                    x_s = db_s = None
                br, cambio_canales = sincronizar_otra_pista(es_path, s, st_es, en_path, st_en, k, L_s, cortes_s, en_len,
                                                    pre_s, rellenar_original, ruta, vel, intacto and len(L_s) == 1,
                                                    formato, curva, puentes, canales, kbps,
                                                    plan_original=planes_originales.get(s["index"]), p=p)
                formato_s = s["codec_name"] if formato == "original" else formato
                p(f"Pista del doblaje {describir_pista(s)}: sincronizada con los mismos cortes -> {ruta}"
                  + (" (intacta)" if br is False else f" ({texto_formato(formato_s, br)}"
                     + (f", {cambio_canales}" if cambio_canales else "") + ")"))
            except Exception as e:
                borrar_si_existe(ruta)
                avisos.append(f"pista {s['_n']}: no se ha podido sincronizar ({e})")
                p(f"Pista del doblaje {describir_pista(s)}: no se ha podido sincronizar ({e})")

    escribir_pendientes(subs_pendientes, p)
    # el mapa permite ajustar más subtítulos de este episodio aunque se borre el audio
    p("Mapa: " + json.dumps(mapa))
    with open(os.path.splitext(out_path)[0] + "_informe.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    return avisos


def escribir_diagnostico(out_path, log, L, pts, video):
    """Cuando la medida no es fiable: el registro, los desfases de cada tramo y el seguimiento completo
    (tiempo del doblaje, desfase, confianza), para estudiar el caso sin tener los archivos."""
    ruta = os.path.splitext(out_path)[0] + "_diagnostico.txt"
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n\n")
        f.write(f"Tramos: {len(L)}; desfases (s): " + ", ".join(f"{x:+.3f}" for x in L) + "\n\n")
        f.write(f"Seguimiento ({'cambios de plano' if video else 'audio'}): t_doblaje_s desfase_s confianza\n")
        for t, lag, c in np.asarray(pts).reshape(-1, 3):
            f.write(f"{t:9.2f} {lag:+10.3f} {c:.3f}\n")
    return ruta


def base_salida(es_path):
    return re.split(r"_track\d+", os.path.splitext(os.path.basename(es_path))[0])[0]


def nombre_salida(es_path, idioma, ext):
    """«..._[es-ES]_SYNC.mka» (el idioma, el del castellano: el del muxeado). Hasta el 21-10-2026 era
    «..._[spa]_SYNC_ENG»: el ENG confundía (el original no siempre es inglés) y la etiqueta se ponía aparte."""
    return os.path.join(os.path.dirname(es_path), f"{base_salida(es_path)}_[{idioma}]_SYNC.{ext}")


DERIVA_REPARTIR_MS = 20     # una deriva menor en todo el episodio se reparte (±10 ms) sin cambiar velocidades


def ruta_salida(es_path, idioma="es-ES", carpeta=None, pista=None):
    """Audio sincronizado, en .mka: la pista del doblaje tal cual si no hay cortes, o en FLAC; junto al doblaje
    o en `carpeta`. Si ya hay uno de antes, se devuelve ese: con otra extensión (.flac, .ac3, .eac3) o con el nombre
    antiguo («..._[spa]_SYNC_ENG»), para que lo ya hecho se reconozca (no se repite, y «solo muxear» lo encuentra)."""
    ruta = nombre_salida(es_path, idioma, "mka")
    if carpeta:
        ruta = os.path.join(carpeta, os.path.basename(ruta))
    if os.path.exists(ruta):
        return ruta
    sitio, base = os.path.dirname(ruta), base_salida(es_path)
    for etiqueta in dict.fromkeys([idioma, idioma_iso(idioma) or "spa", "spa"]):
        for fin in ("_SYNC", "_SYNC_ENG"):
            for ext in ("mka", "flac", "ac3", "eac3"):
                vieja = os.path.join(sitio, f"{base}_[{etiqueta}]{fin}.{ext}")
                if os.path.exists(vieja):
                    return vieja
    return ruta


def copiar_intacto(path, st, inicio, ruta):
    """La pista st de path sin recodificar, en un .mka, con su primera muestra en `inicio` s (negativo: se
    quita lo que sobra del principio, por paquetes enteros)."""
    with tempfile.TemporaryDirectory(prefix="intacto_") as tmp:
        bruto = os.path.join(tmp, "pista.mka")
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-map", f"0:{st['index']}", "-c", "copy", bruto],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
        if r.returncode != 0:
            raise RuntimeError("no se ha podido copiar la pista: " + " ".join(r.stderr.strip().splitlines()[-1:]))
        s0 = float(probe_audio(bruto).get("start_time") or 0)
        mkvmerge = ruta_mkvmerge()
        if mkvmerge:
            r = subprocess.run([mkvmerge, "-q", "-o", ruta, "--sync", f"0:{round((inicio - s0) * 1000)}", bruto],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
            if r.returncode >= 2:
                borrar_si_existe(ruta)
                raise RuntimeError("mkvmerge falló: " + " ".join((r.stdout or r.stderr).strip().splitlines()[-1:]))
        else:
            d = inicio - s0
            r = subprocess.run(["ffmpeg", "-v", "error", "-n"] + (["-itsoffset", f"{d:.3f}"] if d >= 0 else
                                                                   ["-ss", f"{-d:.3f}"]) + ["-i", bruto, "-c", "copy", ruta],
                               capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
            if r.returncode != 0:
                borrar_si_existe(ruta)
                raise RuntimeError("ffmpeg falló: " + " ".join(r.stderr.strip().splitlines()[-1:]))


def idioma_pista(s):
    return idioma_valido(next((v for k, v in (s.get("tags") or {}).items() if k.lower() == "language"), ""))


def ruta_pista_extra(out_path, s):
    """Otra pista doblada del mismo archivo, junto a la principal: ..._SYNC_pista3_[cat].mka (tal cual si
    no hay cortes, o en FLAC)."""
    idioma = idioma_pista(s)
    return f"{os.path.splitext(out_path)[0]}_pista{s['_n']}" + (f"_[{idioma}]" if idioma else "") + ".mka"


def sincronizar_otra_pista(es_path, s, st_ref, en_path, st_en, k, L, cortes, en_len, pre_s, rellenar, ruta,
                           vel=Fraction(1), intacto=False, formato="flac", curva=None, puentes=(), canales="igual",
                           kbps=None, plan_original=None, p=print):
    """Otra pista doblada del mismo archivo con los mismos cortes que la principal (van a la par dentro del
    archivo; si empieza en otro momento, se alinea con ella). Lo que le falte, del original, como a la principal.
    intacto: la principal va sin recodificar (no hay cortes): esta también, con su mismo desfase, salvo que se hayan
    pedido canales o kb/s que no son los suyos (motivo_recodificar). Si no, en `formato`, `canales` y `kbps`, como la
    principal. curva: estirada como la principal (velocidad variable).
    formato "original": con sus propios parámetros (plan_original, o se prepara aquí).
    Devuelve (bitrate con que se ha codificado (None en FLAC; False si va intacta), cambio de canales)."""
    contexto = _REFERENCIA.get()
    if contexto is not None:            # --mantener-original: esta pista también va al reloj del original
        contexto["audios"].add(_ruta_normal(ruta))
    d_s = float(s.get("start_time") or 0) - float(st_ref.get("start_time") or 0)
    codec = {".ac3": "ac3", ".eac3": "eac3"}.get(os.path.splitext(ruta)[1].lower(), formato)
    if intacto and (formato == "original" or not motivo_recodificar(canales, kbps, codec, s, es_path)):
        copiar_intacto(es_path, s, pre_s + L[0] + d_s, ruta)
        return False, ""
    fs, ch = int(s["sample_rate"]), int(s["channels"])
    tmp = carpeta_temporal(en_len * fs * ch * 4)
    x = out = None
    try:
        x = cargar_pista(es_path, s, fs, ch, tmp, int(round(d_s * fs)))
        original = (lambda tramos: cargar_tramos(en_path, st_en, fs, ch, tramos, vel)) if rellenar else None
        out = montar(x, fs, k, L, cortes, en_len, int(round(pre_s * fs)), original, lienzo(tmp), curva=curva,
                     puentes=puentes)[0]
        x = None
        layout = s.get("channel_layout") or {1: "mono", 2: "stereo", 6: "5.1"}.get(ch, f"{ch}c")
        if formato == "original":
            plan = plan_original or preparar_original(es_path, s, ruta, p)
            return codificar_original(out, plan, ruta, p), ""
        bitrate = bitrate_salida(codec, s, es_path, canales, kbps)
        cambio = codificar(out, fs, layout, codec, bitrate, ruta, canales)
        return bitrate, cambio
    finally:
        x = out = None
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def audios_para_muxear(es_path, out_path):
    """Las otras pistas del doblaje ya sincronizadas (en el orden del archivo), con su idioma y título."""
    try:
        pistas = pistas_audio(es_path)
    except Exception:
        return []
    out = []
    for s in pistas:
        ruta = ruta_pista_extra(out_path, s)
        if os.path.exists(ruta) and os.path.normcase(ruta) != os.path.normcase(out_path):
            titulo = next((v for k, v in (s.get("tags") or {}).items() if k.lower() == "title"), "")
            out.append(dict(ruta=ruta, idioma=idioma_pista(s), titulo=titulo))
    return out


# ---------------------------------------------------------------- muxear en el vídeo original

# código ISO 639-2 para cuando no hay mkvmerge (ffmpeg no escribe la etiqueta IETF, p. ej. es-ES)
LEGADO = {"es": "spa", "en": "eng", "ca": "cat", "gl": "glg", "eu": "baq", "fr": "fre", "de": "ger",
          "it": "ita", "pt": "por", "ja": "jpn"}


def ruta_mkvmerge():
    """mkvmerge del PATH o de la instalación normal de MKVToolNix (no siempre se añade al PATH)."""
    for c in (shutil.which("mkvmerge"),
              os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "MKVToolNix", "mkvmerge.exe"),
              os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "MKVToolNix", "mkvmerge.exe")):
        if c and os.path.isfile(c):
            return c
    return None


RE_EPISODIO = re.compile(r"[Ss](\d{1,2})[ ._-]?[Ee](\d{1,3})|(?<!\d)(\d{1,2})x(\d{1,3})(?!\d)")


def titulo_contenedor(path):
    """Título del archivo (el que muestran los reproductores), o "" si no tiene."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
    tags = (json.loads(r.stdout or "{}").get("format") or {}).get("tags") or {}
    return next((str(v).strip() for k, v in tags.items() if k.lower() == "title"), "")


def limpiar_nombre(texto, exige_ep):
    """Lo que va detrás de 2x03 / S02E03, sin [etiquetas] ni separadores. Sin 2x03 en el texto
    solo vale si exige_ep es falso (un título que ya es solo el nombre)."""
    t = texto.replace("_", " ")
    if " " not in t:
        t = t.replace(".", " ")         # nombres con puntos en vez de espacios
    m = RE_EPISODIO.search(t)
    if m:
        t = t[m.end():]
    elif exige_ep:
        return ""
    t = re.sub(r"\[[^\]]*\][^\W\d_]{0,2}(?![^\W_])|\{[^}]*\}", " ", t)     # [TDTrip]l -> ""
    t = re.sub(r"\s+", " ", t).strip(" -–_.,")
    m = ETIQUETA_RIP.search(t)              # "... El golpe DVDRipSpanish English DivX" -> "... El golpe"
    if m:
        t = t[:m.start()].rstrip(" -–_.,")
    while (m := BASURA_FINAL.search(t)):                                   # "... dual esp ale", "... 720p"
        t = t[:m.start()].rstrip(" -–_.,")
    return t if re.search(r"[^\W\d_]", t) else ""


# restos habituales al final de los nombres de archivo que no son parte del título del episodio
BASURA_FINAL = re.compile(r"(?i)[\s(-]+(tdt ?rip|tdt|dvd ?rip|hdtv|web(-?dl|rip)?|low|dual|vose?|esp|spa|cast|eng|"
                          r"ale|ger|ingl[eé]s|\d{3,4}[pi]|[xh] ?26[45]|xvid|divx|aac|ac3|mp3|rip)\)?$")
# una etiqueta de ripeo pegada a otras («DVDRipSpanish English DivXcifirip tusseries», El increíble Hulk 3x04 y 3x06,
# 14-12-2026: salían en el nombre del vídeo final): de la primera en adelante, todo fuera (no solo lo del final)
ETIQUETA_RIP = re.compile(r"(?i)(?:^|[\s(-])(?:dvd ?rip|dvd\+?dvb|bd ?rip|br ?rip|tdt ?rip|web ?rip|web-dl|hdtv|"
                          r"xvid|divx)\w*(?:\W.*)?$")


def nombre_episodio(es_path):
    """Nombre del episodio: del título del castellano si lo tiene; si no, de su nombre de archivo."""
    return (limpiar_nombre(titulo_contenedor(es_path), False)
            or limpiar_nombre(os.path.splitext(os.path.basename(es_path))[0], True))


def expandir_plantilla(plantilla, ep, nombre):
    """{ep} = 1x03, {sxe} = S01E03, {temporada} = 1, {episodio} = 03, {nombre} = nombre del episodio."""
    valores = {"ep": f"{ep[0]}x{ep[1]:02d}" if ep else "", "sxe": f"S{ep[0]:02d}E{ep[1]:02d}" if ep else "",
               "temporada": str(ep[0]) if ep else "", "episodio": f"{ep[1]:02d}" if ep else "", "nombre": nombre or ""}
    s = re.sub(r"\{(ep|sxe|temporada|episodio|nombre)\}", lambda m: valores[m[1]], plantilla)
    s = re.sub(r'""|“”|\(\s*\)', "", s)          # comillas o paréntesis que se han quedado vacíos
    return re.sub(r"\s+", " ", s).strip()


def nombre_valido(texto):
    """El texto como nombre de archivo de Windows."""
    t = texto.replace(":", " -")
    t = re.sub(r'[<>"/\\|?*\x00-\x1f]', "", t)
    return re.sub(r"\s+", " ", t).strip(" .")[:200]


def ruta_mux(en_path, carpeta=None, titulo="Castellano", nombre=None):
    """MKV final: `nombre` o el del original, en .mkv, junto al original o en `carpeta`. Nunca es el
    propio original: si lo fuera (el original ya es un .mkv en esa carpeta) se añade « [título]»."""
    base = (nombre_valido(nombre) if nombre else "") or os.path.splitext(os.path.basename(en_path))[0]
    ruta = os.path.join(carpeta or os.path.dirname(en_path), base + ".mkv")
    if os.path.normcase(os.path.abspath(ruta)) == os.path.normcase(os.path.abspath(en_path)):
        limpio = re.sub(r'[<>:"/\\|?*]', "", titulo)
        ruta = os.path.join(os.path.dirname(ruta), f"{base} [{limpio}].mkv")
    return ruta


def muxear(en_path, audio_path, mkv_path, idioma="es-ES", titulo="Castellano", p=print, titulo_video=None,
           forzados=None, forz_titulo="Forzados", subtitulos=(), audios=(), vel=Fraction(1)):
    """Mete el audio sincronizado en el vídeo original como primera pista de audio y predeterminada,
    con idioma y título; el resto de pistas se copian tal cual y dejan de ser predeterminadas.
    titulo_video: título del archivo nuevo (None = el que tenga el original).
    forzados: .srt que va como primer subtítulo, forzado y predeterminado, con el mismo idioma (y el único
    predeterminado: los del doblaje dejan de serlo).
    subtitulos: los del doblaje ya ajustados (subs_para_muxear), detrás, con su idioma, título y marcas.
    Si alguno de los nuevos es predeterminado, los subtítulos del original dejan de serlo.
    audios: las otras pistas dobladas ya sincronizadas (audios_para_muxear), detrás de la principal y antes
    de las del original, con su idioma y título, sin ser predeterminadas.
    vel: velocidad del doblaje frente al original (mapa["vel"]); si no es 1, el original se adapta: el vídeo
    cambia de fps sin recodificar, sus subtítulos y capítulos se reescalan y sus audios se aceleran (en AC3).
    Devuelve la línea para el informe."""
    subtitulos, audios, vel = list(subtitulos), list(audios), Fraction(vel)
    pred_nuevo = bool(forzados) or any(s["pred"] for s in subtitulos)
    if not os.path.exists(en_path):
        raise RuntimeError(f"ya no existe el original {en_path}")
    if pista_video(en_path) is None:
        raise RuntimeError("el original no tiene vídeo")
    if os.path.exists(mkv_path):
        raise RuntimeError(f"ya existe {mkv_path}")
    p(f"Muxeando en {os.path.basename(mkv_path)}...")
    mkvmerge = ruta_mkvmerge()
    if vel != 1 and not mkvmerge:
        raise RuntimeError("para adaptar la velocidad del original hace falta MKVToolNix (mkvmerge)")
    tmp = tempfile.mkdtemp(prefix="muxeado_") if vel != 1 else None
    try:
        return _muxear(en_path, audio_path, mkv_path, idioma, titulo, p, titulo_video, forzados, forz_titulo,
                       subtitulos, audios, vel, pred_nuevo, mkvmerge, tmp)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


def audios_acelerados(en_path, pistas, vel, carpeta, p=print):
    """Los audios del original a la velocidad del doblaje (más rápidos y agudos, como una emisión PAL), en AC3:
    al usuario le da igual su calidad y así es rápido. Devuelve [(pista de mkvmerge, archivo, retraso en ms)]."""
    st = {s["index"]: s for s in pistas_audio(en_path)}
    out = []
    for t in pistas:
        if t["type"] != "audio":
            continue
        s = st.get(t["id"]) or {}
        sr = int(s.get("sample_rate") or t["properties"].get("audio_sampling_frequency") or 48000)
        ch = min(int(t["properties"].get("audio_channels") or s.get("channels") or 2), 6)
        ruta = os.path.join(carpeta, f"audio{t['id']}.ac3")
        p(f"  Acelerando el audio {t['id']} del original ({ch} canales)...")
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", en_path, "-map", f"0:{t['id']}", "-af",
                            HUECOS + "," + filtro_velocidad(sr, vel, sr), "-ac", str(ch),
                            "-c:a", "ac3", "-b:a", "448k" if ch > 2 else "192k", ruta],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
        if r.returncode != 0:
            raise RuntimeError("no se ha podido acelerar un audio del original: "
                               + " ".join(r.stderr.strip().splitlines()[-1:]))
        # donde empezaba, a la nueva velocidad, menos las 256 muestras que adelanta el codificador AC3
        retraso = round((float(s.get("start_time") or 0) / float(vel) - 256 / sr) * 1000)
        out.append((t, ruta, retraso))
    return out


def _muxear(en_path, audio_path, mkv_path, idioma, titulo, p, titulo_video, forzados, forz_titulo, subtitulos,
            audios, vel, pred_nuevo, mkvmerge, tmp):
    if mkvmerge:
        r = subprocess.run([mkvmerge, "-J", en_path], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", **SIN_VENTANA)
        pistas = json.loads(r.stdout or "{}").get("tracks") or []
        if not pistas:
            raise RuntimeError(f"mkvmerge no reconoce {os.path.basename(en_path)}")
        acelerados = audios_acelerados(en_path, pistas, vel, tmp, p) if vel != 1 else []
        variable = vel != 1 and fps_variable(en_path)
        n_forz = 2 + len(audios) + len(acelerados)      # números de archivo: forzados y primer subtítulo
        primero = n_forz + (1 if forzados else 0)
        cmd = [mkvmerge, "-o", mkv_path] + (["--title", titulo_video] if titulo_video else [])
        for t in pistas:
            if t["type"] == "audio" or (pred_nuevo and t["type"] == "subtitles"):
                cmd += ["--default-track-flag", f"{t['id']}:no"]
        fps_nuevo = None
        if vel != 1:
            # el original, a la velocidad del doblaje: el vídeo cambia de fps sin recodificar; sus subtítulos y
            # capítulos se reescalan; sus audios se sustituyen por los acelerados
            cmd += ["--no-audio", "--chapter-sync", f"0,{vel.denominator}/{vel.numerator}"]
            # con fps variable no se puede fijar una duración de fotograma: se reescalan sus marcas de tiempo, que
            # conservan las diferencias entre fotogramas
            fps = None if variable else fps_video(en_path)
            for t in pistas:
                if t["type"] == "video" and fps:
                    fps_nuevo = fps * vel
                    cmd += ["--default-duration", f"{t['id']}:{fps_nuevo.numerator}/{fps_nuevo.denominator}p",
                            "--fix-bitstream-timing-information", f"{t['id']}:1"]
                elif t["type"] in ("video", "subtitles"):
                    cmd += ["--sync", f"{t['id']}:0,{vel.denominator}/{vel.numerator}"]
        cmd += [en_path, "--language", f"0:{idioma}", "--track-name", f"0:{titulo}",
                "--default-track-flag", "0:yes", audio_path]
        for a in audios:
            cmd += ((["--language", f"0:{a['idioma']}"] if a["idioma"] else [])
                    + (["--track-name", f"0:{a['titulo']}"] if a["titulo"] else [])
                    + ["--default-track-flag", "0:no", a["ruta"]])
        for t, ruta, retraso in acelerados:
            pr = t["properties"]
            leng = pr.get("language_ietf") or pr.get("language")
            cmd += ((["--language", f"0:{leng}"] if leng and leng != "und" else [])
                    + (["--track-name", f"0:{pr['track_name']}"] if pr.get("track_name") else [])
                    + ["--default-track-flag", "0:no", "--sync", f"0:{retraso}", ruta])
        if forzados:
            cmd += ["--language", f"0:{idioma}", "--track-name", f"0:{forz_titulo}", "--forced-display-flag", "0:yes",
                    "--default-track-flag", "0:yes", "--sub-charset", "0:UTF-8", forzados]
        for s in subtitulos:
            si = lambda x: "yes" if x else "no"
            # (con forzados, ellos son el único predeterminado: el del doblaje que ya lo era también salía marcado, y
            # el reproductor elegía ese; El increíble Hulk 1x02, 1.4.23)
            cmd += (["--language", f"0:{s['idioma']}"] + (["--track-name", f"0:{s['titulo']}"] if s["titulo"] else [])
                    + ["--default-track-flag", f"0:{si(s['pred'] and not forzados)}",
                       "--forced-display-flag", f"0:{si(s['forz'])}"]
                    + (["--sub-charset", f"0:{s['cod']}"] if s["ruta"].lower().endswith(".srt") else []) + [s["ruta"]])
        tipo = lambda *ts: [f"0:{t['id']}" for t in pistas if t["type"] in ts]
        audios_orig = ([f"{2 + len(audios) + k}:0" for k in range(len(acelerados))] if vel != 1
                       else tipo("audio"))
        orden = (tipo("video") + ["1:0"] + [f"{2 + k}:0" for k in range(len(audios))] + audios_orig
                 + ([f"{n_forz}:0"] if forzados else [])
                 + [f"{primero + k}:0" for k in range(len(subtitulos))] + tipo("subtitles")
                 + [f"0:{t['id']}" for t in pistas if t["type"] not in ("video", "audio", "subtitles")])
        cmd += ["--track-order", ",".join(orden)]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
        if r.returncode >= 2:           # 1 = terminó con advertencias
            borrar_si_existe(mkv_path)
            raise RuntimeError("mkvmerge falló: " + " ".join((r.stdout or r.stderr).strip().splitlines()[-2:]))
        etiqueta, con = idioma, "mkvmerge"
    else:
        legado = lambda x: LEGADO.get(x.split("-")[0].lower(), x[:3].lower()) if "-" in x or len(x) == 2 else x
        etiqueta = legado(idioma)
        n_forz = 2 + len(audios)                        # números de archivo: forzados y primer subtítulo
        primero = n_forz + (1 if forzados else 0)
        cmd = ["ffmpeg", "-v", "error", "-n", "-i", en_path, "-i", audio_path]
        cmd += [x for a in audios for x in ("-i", a["ruta"])] + (["-i", forzados] if forzados else [])
        for s in subtitulos:
            cmd += (["-sub_charenc", s["cod"]] if s["ruta"].lower().endswith(".srt") else []) + ["-i", s["ruta"]]
        cmd += ["-map", "0:v", "-map", "1:a:0"] + [x for k in range(len(audios)) for x in ("-map", f"{2 + k}:a:0")]
        cmd += ["-map", "0:a?"] + (["-map", f"{n_forz}:s:0"] if forzados else [])
        cmd += [x for k in range(len(subtitulos)) for x in ("-map", f"{primero + k}:s:0")]
        cmd += ["-map", "0:s?", "-map", "0:t?", "-c", "copy",
                "-disposition:v:0", "default", "-disposition:a", "0", "-disposition:a:0", "default",
                "-metadata:s:a:0", f"language={etiqueta}", "-metadata:s:a:0", f"title={titulo}"]
        for k, a in enumerate(audios, 1):
            cmd += ([f"-metadata:s:a:{k}", f"language={legado(a['idioma'])}"] if a["idioma"] else [])
            cmd += [f"-metadata:s:a:{k}", f"title={a['titulo']}"] if a["titulo"] else []
        if pred_nuevo:
            cmd += ["-disposition:s", "0"]
        if forzados:
            cmd += ["-disposition:s:0", "default+forced",
                    "-metadata:s:s:0", f"language={etiqueta}", "-metadata:s:s:0", f"title={forz_titulo}"]
        for k, s in enumerate(subtitulos, 1 if forzados else 0):
            marcas = "+".join(x for x, v in (("default", s["pred"] and not forzados), ("forced", s["forz"])) if v) or "0"
            cmd += [f"-disposition:s:{k}", marcas, f"-metadata:s:s:{k}", f"language={legado(s['idioma'])}"]
            cmd += [f"-metadata:s:s:{k}", f"title={s['titulo']}"] if s["titulo"] else []
        cmd += (["-metadata", f"title={titulo_video}"] if titulo_video else []) + [mkv_path]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
        if r.returncode != 0:
            borrar_si_existe(mkv_path)
            raise RuntimeError("ffmpeg falló al muxear: " + " ".join(r.stderr.strip().splitlines()[-2:]))
        con = f"ffmpeg; sin MKVToolNix el idioma queda «{etiqueta}» en vez de «{idioma}»"
    extra = ""
    if vel != 1:
        extra += ("; original adaptado a la velocidad del doblaje"
                  + (f" (vídeo a {float(fps_nuevo):.3f} fps sin recodificar" if fps_nuevo else
                     " (vídeo de fps variable, marcas de tiempo reescaladas sin recodificar" if mkvmerge and variable
                     else " (")
                  + ", sus audios acelerados en AC3)")
    extra += f"; {len(audios)} audio(s) más del doblaje" if audios else ""
    extra += f"; forzados {etiqueta} «{forz_titulo}»" if forzados else ""
    extra += f"; {len(subtitulos)} subtítulo(s) del doblaje" if subtitulos else ""
    extra += f"; título del vídeo «{titulo_video}»" if titulo_video else ""
    linea = f"Muxeado: {mkv_path} (primer audio y predeterminado: {etiqueta} «{titulo}»{extra}; con {con})"
    p(linea)
    return linea


def leer_mapa(salida):
    """El mapa de cortes que guardó el informe del audio sincronizado, o None."""
    informe = os.path.splitext(salida)[0] + "_informe.txt"
    if not os.path.exists(informe):
        return None
    with open(informe, encoding="utf-8") as f:
        return next((json.loads(x[6:]) for x in reversed(f.read().splitlines()) if x.startswith("Mapa: ")), None)


def velocidad_del_mapa(mapa):
    return Fraction(*mapa["vel"]) if mapa and mapa.get("vel") else Fraction(1)


# Lista de saltos para VLC (1.4.18; el usuario revisa con VLC y escuchar todo el episodio es «muy tedioso»): los puntos
# que el informe pide escuchar, en una lista de reproducción («... - revisar.xspf» junto al vídeo) con una entrada por
# punto, de REVISAR_ANTES s antes a REVISAR_DESPUES s después: dándole a reproducir, VLC los pone seguidos. Primero los
# «[revisar]» (⚠) y luego el resto, cada uno por su minuto. Sale del propio informe (sus avisos y el mapa de cortes):
# lo que va en tiempo del doblaje («corte 2:05.87», «... del doblaje») se pasa al del resultado con mapear()
REVISAR_ANTES = 4.0
REVISAR_DESPUES = 8.0
REVISAR_RELLENO = 20.0      # s: un relleno así de corto, una entrada que lo cubre entero; uno más largo, dos (sus uniones)


def _seg(mmss_):
    m, s = mmss_.split(":")
    return int(m) * 60 + float(s)


def puntos_a_revisar(informe):
    """[(desde, hasta en s del resultado, texto, es de «[revisar]»)] de los avisos del informe (ruta) que dicen dónde
    escuchar, en el orden de la lista; [] si no hay informe o mapa."""
    try:
        lineas = open(informe, encoding="utf-8").read().splitlines()
    except OSError:
        return []
    mapa = next((json.loads(x[6:]) for x in reversed(lineas) if x.startswith("Mapa: ")), None)
    # (con la referencia fija, el mapa ya es el del vídeo final, pero lo que el informe da «del resultado» es del montaje,
    # al ritmo del doblaje: se lleva al vídeo final con su velocidad; escala_final)
    esc = (float(Fraction(*mapa["velocidad_doblaje"])) if mapa and mapa.get("referencia_fija")
           and mapa.get("velocidad_doblaje") else 1.0)
    # (desde la 1.4.26 los avisos con sus datos van en «Detalle de los avisos:», y «Avisos:» en palabras sencillas;
    # en un informe de antes, la lista de siempre)
    detalle = [n for n, x in enumerate(lineas) if x.startswith("Detalle de los avisos:")]
    avisos = detalle or [n for n, x in enumerate(lineas) if x.startswith("Avisos: ")]
    sangria = "    · " if detalle else "  - "
    if not mapa or not avisos:
        return []
    t_ = r"(\d+:\d\d(?:\.\d+)?)"
    puntos = []
    for x in lineas[avisos[-1] + 1:]:
        if not x.startswith(sangria):
            break
        aviso = x[len(sangria):]
        revisar = aviso.startswith("[revisar] ")
        cuerpo = aviso[len("[revisar] "):] if revisar else aviso
        # (lo que sobra en una lista para escuchar)
        texto = re.sub(r"[,;] conviene (escucharlo|escuchar las uniones|comprobarlo)$", "", cuerpo)
        m = re.match(rf"relleno {t_}-{t_}: ([\d.]+) s con el audio original", cuerpo)    # (s del resultado)
        if m:
            o0, o1, que = _seg(m[1]) * esc, _seg(m[2]) * esc, f"relleno de {m[3].replace('.', ',')} s con el audio original"
            puntos += ([(o0, o1, que, revisar)] if o1 - o0 <= REVISAR_RELLENO else
                       [(o0, o0, "principio del " + que, revisar), (o1, o1, "final del " + que, revisar)])
            continue
        m = re.match(rf"(?:unión|relleno) {t_}: ", cuerpo) or re.match(rf"{t_}-{t_}: el castellano queda", cuerpo)
        if m:                                                    # (s del resultado)
            puntos.append((_seg(m[1]) * esc, _seg(m[1]) * esc, texto, revisar))
            continue
        m = re.match(rf"corte {t_}: (.*)", texto)                # (s del doblaje)
        if m:
            t = mapear(_seg(m[1]), mapa)
            puntos.append((t, t, "corte: " + m[2], revisar))
            continue
        m = re.match(rf"{t_}-{t_} del doblaje:", cuerpo)
        if m:
            t = mapear(_seg(m[1]), mapa)
            puntos.append((t, t, texto, revisar))
            continue
        # (1.4.35) cualquier otro aviso con minutos, cada uno en su reloj (DEL_DOBLAJE): hasta la 1.4.34 se quedaban
        # fuera los de música desplazada, los principios y finales colocados con su sonido, las correcciones, los
        # tramos con desfase residual, los subtítulos devueltos... aunque pidieran escucharlos
        tramo = tramo_del_aviso(cuerpo, mapa, esc)
        if tramo is None:
            continue
        o0, o1 = tramo
        if re.match(r"\d+ cortes sin silencio claro", cuerpo):      # (el primero; la lista de cortes dice el resto)
            puntos.append((o0, o0, texto, revisar))
        else:
            puntos += ([(o0, o1, texto, revisar)] if o1 - o0 <= REVISAR_RELLENO else
                       [(o0, o0, "principio: " + texto, revisar), (o1, o1, "final: " + texto, revisar)])
    # (1.4.35) los trozos que se han movido al contrastar (con el original, con las voces, con los golpes): su aviso es
    # uno solo y sin minutos («... en algunos trozos ...; conviene comprobarlo»), y los trozos van en el informe,
    # «  a-b del doblaje: iba N ms tarde (...)». Los «a la par» no se han movido
    for x in lineas:
        m = re.match(rf"\s+{_T}-{_T} del doblaje: iba (\d+ ms (?:tarde|adelantado).*)$", x)
        if m:
            o0, o1 = mapear(_s(m[1]), mapa), mapear(_s(m[2]), mapa)
            que = "trozo corregido: iba " + m[3]
            puntos += ([(o0, o1, que, False)] if o1 - o0 <= REVISAR_RELLENO else
                       [(o0, o0, "principio del " + que, False), (o1, o1, "final del " + que, False)])
    return sorted(puntos, key=lambda q: (not q[3], q[0]))


def tramo_del_aviso(aviso, mapa, esc=1.0):
    """(desde, hasta) en s del vídeo final del primer trozo (o minuto) que nombra el aviso, o None si no nombra ninguno.
    Los del doblaje (DEL_DOBLAJE) se llevan con el mapa del informe (con la referencia fija, ya el del vídeo final); los
    demás, del resultado, con esc (escala_final), como en puntos_a_revisar."""
    for patron in DEL_DOBLAJE:
        m = patron.search(aviso)
        if m:
            t = [mapear(_s(g), mapa) for g in m.groups() if g]
            return t[0], max(t)
    m = re.search(rf"{_T}-{_T}|(?<![\d:.]){_T}(?!\d)", aviso)
    if not m:
        return None
    return (_s(m[1]) * esc, _s(m[2]) * esc) if m[1] is not None else (_s(m[3]) * esc, _s(m[3]) * esc)


def tramos_de_escucha(puntos):
    """Las entradas de la lista: [(desde, hasta, textos, es de «[revisar]», s del primer punto)], de REVISAR_ANTES s antes
    a REVISAR_DESPUES después de cada punto; los que se solapan (del mismo grupo), en una."""
    out = []
    for t0, t1, texto, revisar in puntos:
        a, b = max(0.0, t0 - REVISAR_ANTES), t1 + REVISAR_DESPUES
        if out and out[-1][3] == revisar and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
            if texto not in out[-1][2]:
                out[-1][2].append(texto)
        else:
            out.append([a, b, [texto], revisar, t0])
    return out


def lista_para_vlc(informe, video, p=print):
    """La lista de saltos (puntos_a_revisar) para el vídeo (o el audio, si no se ha muxeado), junto a él; si no hay nada
    que escuchar, ninguna (y se quita una vieja). Devuelve la línea para el informe, o None."""
    from html import escape
    from urllib.parse import quote
    ruta = os.path.splitext(video)[0] + " - revisar.xspf"
    puntos = puntos_a_revisar(informe)
    if not puntos:
        borrar_si_existe(ruta)
        return None
    sitio = quote(os.path.basename(video))      # (junto a la lista: VLC lo busca en su carpeta)
    pistas = []
    for n, (desde, hasta, textos, revisar, t) in enumerate(tramos_de_escucha(puntos)):
        titulo = " | ".join(textos)
        titulo = titulo if len(titulo) <= 150 else titulo[:147].rstrip() + "..."
        pistas.append(
            f"    <track>\n      <location>{sitio}</location>\n"
            f"      <title>{escape(('⚠ ' if revisar else '') + mmss(t) + ' · ' + titulo)}</title>\n"
            f'      <extension application="http://www.videolan.org/vlc/playlist/0">\n'
            f"        <vlc:id>{n}</vlc:id>\n        <vlc:option>start-time={desde:.2f}</vlc:option>\n"
            f"        <vlc:option>stop-time={hasta:.2f}</vlc:option>\n      </extension>\n    </track>")
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<playlist xmlns="http://xspf.org/ns/0/" '
           'xmlns:vlc="http://www.videolan.org/vlc/playlist/ns/0/" version="1">\n'
           f"  <title>{escape('Revisar: ' + os.path.splitext(os.path.basename(video))[0])}</title>\n"
           "  <trackList>\n" + "\n".join(pistas) + "\n  </trackList>\n</playlist>\n")
    try:
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(xml)
    except OSError as e:
        p(f"Lista para VLC: no se ha podido guardar ({e})")
        return None
    n_rev = sum(1 for q in puntos if q[3])
    linea = (f"Para escuchar: {len(pistas)} trozo{'s' if len(pistas) != 1 else ''} ({len(puntos)} punto"
             f"{'s' if len(puntos) != 1 else ''}" + (f", {n_rev} a revisar" if n_rev else "")
             + f"); lista para VLC: {ruta}")
    p(linea)
    return linea


def borrar_si_existe(ruta):
    try:
        os.remove(ruta)
    except OSError:
        pass


def episodio(nombre):
    """(temporada, episodio) del nombre de un archivo: S01E03 o 1x03. Si no lleva ninguno, el último número suelto
    como episodio de la temporada 1 (numeración absoluta: «Goleadores 01», «Moero! Top Striker 02»; antes todos se
    quedaban sin episodio y en la misma fila), sin contar lo que va entre corchetes o paréntesis (grupo, año),
    resoluciones, códecs ni canales; o None."""
    m = re.search(r"[Ss](\d{1,2})[ ._-]?[Ee](\d{1,3})", nombre) or re.search(r"(?<!\d)(\d{1,2})x(\d{1,3})(?!\d)", nombre)
    if m:
        return int(m[1]), int(m[2])
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", os.path.splitext(nombre)[0])
    t = re.sub(r"(?i)\d{3,4}[pi]\b|\b[xh]\.?26[45]\b|\d+ ?bits?\b|\d\.\d\b", " ", t)
    nums = re.findall(r"(?<![^\W_])(\d{1,3})(?![^\W_])", t)
    return (1, int(nums[-1])) if nums else None


# ---------------------------------------------------------------- referencia fija: sincronizar y muxear

def _subtitulos_de_la_salida(valores):
    """Los subtítulos auxiliares que sincronizar deja junto a la salida: también van al reloj del original."""
    salida, fuente = valores["out_path"], valores["es_path"]
    rutas = []
    if valores.get("sub_path"):
        rutas.append(os.path.splitext(salida)[0] + os.path.splitext(valores["sub_path"])[1])
    rutas += [ruta_sub_doblaje(salida, s) for s in pistas_sub_doblaje(fuente) if s["ext"]]
    if valores.get("forzados") or valores.get("forzados_vo"):
        rutas.append(ruta_forzados(salida))
    return list(dict.fromkeys(rutas))


def _con_referencia_fija(funcion):
    """sincronizar con --mantener-original: el doblaje, sus pistas y sus subtítulos van al reloj del original y el
    mapa del informe lo dice (velocidad 1: al muxear, el original no se toca)."""
    firma = inspect.signature(funcion)

    @functools.wraps(funcion)
    def envoltorio(*args, mantener_original=None, **kwargs):
        if not (MANTENER_ORIGINAL if mantener_original is None else mantener_original):
            return funcion(*args, **kwargs)
        valores = firma.bind(*args, **kwargs)
        valores.apply_defaults()
        valores = valores.arguments
        salida = valores["out_path"]
        rutas_subs = _subtitulos_de_la_salida(valores)
        contexto = dict(factor=Fraction(1), audios={_ruta_normal(salida)}, convertidos=set(), subs_convertidos=set(),
                        subs_existentes=[s for s in rutas_subs if os.path.exists(s)])
        token = _REFERENCIA.set(contexto)
        try:
            resultado = funcion(*args, **kwargs)
            mapa = leer_mapa(salida)
            if not mapa:
                raise RuntimeError("Referencia fija: falta el mapa del audio; no se puede confirmar su reloj.")
            factor = contexto["factor"]
            if factor != velocidad_del_mapa(mapa):
                raise RuntimeError("Referencia fija: la medida y el mapa no utilizan la misma velocidad.")
            if factor != 1 and _ruta_normal(salida) not in contexto["convertidos"]:
                raise RuntimeError("Referencia fija: no se ha adaptado la pista principal; no se muxea.")
            if factor != 1:
                for ruta in rutas_subs:
                    if ruta not in contexto["subs_convertidos"]:
                        escalar_subtitulo(ruta, factor)
            nuevo = mapa_al_original(mapa, factor)
            marca = (MARCA_REFERENCIA + "vídeo y pistas originales intactos; factor de duración del doblaje "
                     + str(factor) + ".")
            informe = os.path.splitext(salida)[0] + "_informe.txt"
            with open(informe, encoding="utf-8") as f:
                lineas = [x for x in f.read().splitlines()
                          if not x.startswith(("Mapa: ", MARCA_REFERENCIA, MARCA_TIEMPOS))]
            # (lo que el informe da «del resultado» es del montaje, al ritmo del doblaje; lo de «Avisos:» y la lista para
            # VLC ya va con los minutos del vídeo final: escala_final)
            nota = (MARCA_TIEMPOS + "los «del resultado» de las líneas de la medida son los del montaje; en el vídeo final "
                    f"van por {float(factor):.4f} (un {abs(float(factor) - 1) * 100:.2f} % "
                    + ("más tarde" if factor > 1 else "antes") + "). Los de «Avisos:» y la lista para VLC ya son los del "
                    "vídeo final.").replace(".", ",", 2) if factor != 1 else None
            lineas += [marca] + ([nota] if nota else []) + ["Mapa: " + json.dumps(nuevo)]
            with open(informe, "w", encoding="utf-8") as f:
                f.write("\n".join(lineas) + "\n")
            print(marca, flush=True)
            if nota:
                print(nota, flush=True)
            print("Mapa: " + json.dumps(nuevo), flush=True)
            return resultado
        finally:
            _REFERENCIA.reset(token)
    return envoltorio


def _forzados_al_original(funcion):
    @functools.wraps(funcion)
    def envoltorio(out_path, rellenos, sin_voz, modelo, previo, con_ocr, p=print):
        if not referencia_requiere_cambio() or previo:
            return funcion(out_path, rellenos, sin_voz, modelo, previo, con_ocr, p)
        contexto = _REFERENCIA.get()
        factor = float(contexto["factor"])
        ruta = ruta_forzados(out_path)
        # el OCR se hizo antes de recodificar; Whisper lee el audio final, ya en el reloj del original
        escalar_subtitulo(ruta, factor)
        contexto["subs_convertidos"].add(ruta)
        return funcion(out_path, [(a * factor, b * factor) for a, b in rellenos],
                       [(a * factor, b * factor) for a, b in sin_voz], modelo, previo, con_ocr, p)
    return envoltorio


def _uniones_al_original(funcion):
    @functools.wraps(funcion)
    def envoltorio(out_path, piezas, idioma, p=print, original=None, pre_s=0.0, rellenos=()):
        if referencia_requiere_cambio():
            factor = float(_REFERENCIA.get()["factor"])
            piezas = [(a * factor, b * factor) for a, b in piezas]
            rellenos = [(a * factor, b * factor) for a, b in rellenos]
            pre_s *= factor
        return funcion(out_path, piezas, idioma, p, original, pre_s, rellenos)
    return envoltorio


def _muxear_con_referencia_fija(funcion):
    firma = inspect.signature(funcion)

    @functools.wraps(funcion)
    def envoltorio(*args, **kwargs):
        if MANTENER_ORIGINAL:
            v = firma.bind(*args, **kwargs)
            v.apply_defaults()
            v = v.arguments
            if velocidad_del_mapa(leer_mapa(v["audio_path"])) != 1 or Fraction(v["vel"]) != 1:
                raise RuntimeError("Referencia fija: este audio se calculó para adaptar el vídeo. Vuelve a "
                                   "sincronizarlo (con «Sobrescribir resultados») para rehacerlo con el original fijo.")
        return funcion(*args, **kwargs)
    return envoltorio


def _con_lectura_previa(funcion):
    """sincronizar: lo que se lee en segundo plano (LecturaPrevia) no sigue después, ni si algo falla; y las carpetas
    temporales que no se pudieron borrar durante el análisis se borran al acabar (borrar_pendientes)."""
    @functools.wraps(funcion)
    def envoltorio(*args, **kwargs):
        try:
            return funcion(*args, **kwargs)
        finally:
            terminar_lectura_previa()
            _PEDIR_QUEMADOS.clear()
            _QUEMADOS.clear()
            borrar_pendientes()
    return envoltorio


sincronizar = _con_referencia_fija(_con_lectura_previa(sincronizar))
forzados_de_la_vo = _forzados_al_original(forzados_de_la_vo)
revisar_uniones = _uniones_al_original(revisar_uniones)
muxear = _muxear_con_referencia_fija(muxear)


# ---------------------------------------------------------------- --solo-video

SOLO_VIDEO = False      # --solo-video: los auxiliares se borran en finalizar_solo_video, tras verificar el MKV


def finalizar_solo_video(mkv, salida, referencia, audios=(), subtitulos=(), fuentes=(), p=print):
    """Verificar el nuevo MKV y retirar exclusivamente sus auxiliares, nunca las entradas ni otros trabajos.
    audios/subtitulos son las rutas exactas que se han añadido en este muxeado; sin glob ni borrados de carpetas.
    Un error de verificación conserva todos los auxiliares. Un error de borrado se avisa sin invalidar el vídeo.
    Devuelve los que se han conservado."""
    def inventario(ruta):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                            "stream=codec_type,codec_name:stream_disposition=attached_pic", "-of", "json", ruta],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", **SIN_VENTANA)
        if r.returncode != 0:
            raise RuntimeError("no se puede verificar " + ruta + ": " + r.stderr.strip()[-300:])
        try:
            return json.loads(r.stdout)["streams"]
        except (ValueError, KeyError) as e:
            raise RuntimeError("FFprobe no ha devuelto las pistas de " + ruta) from e

    def contar(pistas, tipo):
        return sum(s.get("codec_type") == tipo for s in pistas)

    audios, subtitulos = list(audios), list(subtitulos)
    final, original = inventario(mkv), inventario(referencia)
    if not any(s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic") for s in final):
        raise RuntimeError("el MKV final no tiene vídeo; se conservan los archivos auxiliares")
    for tipo, nuevas in (("audio", audios), ("subtitle", subtitulos)):
        esperadas = contar(original, tipo) + len(nuevas)
        if contar(final, tipo) != esperadas:
            raise RuntimeError(f"el MKV final tiene {contar(final, tipo)} pistas de {tipo}, se esperaban {esperadas}; "
                               "se conservan los archivos auxiliares")
    normalizar = lambda ruta: os.path.normcase(os.path.realpath(os.path.abspath(ruta)))
    protegidas = {normalizar(r) for r in [mkv, referencia, *fuentes] if r}
    base = os.path.splitext(os.path.abspath(salida))[0]
    carpeta = normalizar(os.path.dirname(base))
    nombre = os.path.basename(base)
    auxiliares = list(dict.fromkeys([salida, *audios, *subtitulos, base + "_informe.txt"]))
    pendientes, eliminados = [], 0
    for ruta in auxiliares:
        if not os.path.lexists(ruta):
            continue
        real = normalizar(ruta)
        archivo = os.path.basename(os.path.abspath(ruta))
        sufijo = archivo[len(nombre):]
        # solo lo que este trabajo crea con el nombre de su salida, en su misma carpeta
        permitido = (os.path.abspath(ruta) == os.path.abspath(salida) or sufijo in ("_informe.txt", "_forzados.srt")
                     or re.fullmatch(r"_sub\d+\.(srt|ass)", sufijo)
                     or re.fullmatch(r"_pista\d+(?:_\[[\w-]+\])?\.mka", sufijo)
                     or sufijo in (".srt", ".ass", ".ssa"))
        permitido = permitido and archivo.startswith(nombre)
        if (not permitido or normalizar(os.path.dirname(os.path.abspath(ruta))) != carpeta or real in protegidas
                or os.path.islink(ruta) or not os.path.isfile(ruta)):
            pendientes.append(ruta)
            p(f"Aviso: archivo conservado por protección de entradas o de ruta: {ruta}")
            continue
        try:
            os.remove(ruta)
            eliminados += 1
        except OSError as e:
            pendientes.append(ruta)
            p(f"Aviso: no se ha podido borrar el auxiliar {ruta}: {e}")
    p(f"Limpieza: {eliminados} archivo(s) auxiliar(es) eliminado(s).")
    p(f"Vídeo final verificado: {mkv}")
    return pendientes


def main():
    ap = argparse.ArgumentParser(description="Sincroniza un doblaje con la pista original usando música y efectos.")
    ap.add_argument("doblaje", nargs="?")
    ap.add_argument("original", nargs="?")
    ap.add_argument("-o", "--salida")
    ap.add_argument("--subs", help="subtítulo .srt del doblaje, del original o de otra versión (se averigua con la voz); "
                                   "se corrigen sus erratas de tiempos y se lleva al audio sincronizado")
    ap.add_argument("--solo-subs", metavar="VIDEO",
                    help="solo subtítulos: ajusta el de --subs a un vídeo ya hecho (con su audio, p. ej. el final ya "
                         "muxeado), comparándolo con su voz; con --muxear, además, en un MKV nuevo (el vídeo no se toca)")
    ap.add_argument("--lote", nargs=2, metavar=("CARPETA_DOBLAJES", "CARPETA_ORIGINALES"),
                    help="los .srt con el mismo nombre que cada MKV se ajustan también")
    ap.add_argument("--idioma", default=None,
                    help="etiqueta del nombre del audio sincronizado (…_[es-ES]_SYNC.mka); por defecto, --mux-idioma")
    ap.add_argument("--formato", choices=("flac", "aac", "ac3", "opus", "original"), default="flac",
                    help="formato del audio doblado cuando hay que recodificarlo (cortes o rellenos); por defecto flac. "
                         "Los kb/s, automáticos (los del doblaje si ya iba en ese formato) salvo que se pidan con --kbps. "
                         "original: cada pista con sus propios parámetros (códec, frecuencia, canales, perfil, bits y "
                         "bitrate); lo que no se pueda conservar da error")
    ap.add_argument("--canales", choices=CANALES_SALIDA, default="igual",
                    help="canales del audio doblado: los suyos (igual, por defecto) o 2.0 (un mono va igual a los dos "
                         "lados; un 5.1 se mezcla a estéreo); con 2.0 se recodifica aunque no haya cortes")
    ap.add_argument("--kbps", type=int, default=None,
                    help="kb/s del audio doblado en AAC, AC3 u Opus (se lleva al admitido más cercano); por defecto, "
                         "automáticos. Si no son los que ya tiene, se recodifica aunque no haya cortes")
    ap.add_argument("--sin-cortes", choices=("intacto", "convertir", "preguntar"), default="intacto",
                    help="sin cortes ni rellenos, el doblaje puede ir tal cual: dejarlo intacto (por defecto), "
                         "convertirlo al formato elegido o preguntar cada vez")
    ap.add_argument("--pista", type=int, help="pista de audio del doblaje que se sincroniza (1, 2...); por defecto se detecta")
    ap.add_argument("--guia", type=int, help="pista del archivo del doblaje en versión original, para medir con ella "
                                             "(0 = ninguna); por defecto se detecta")
    ap.add_argument("--pista-original", type=int,
                    help="pista de audio del original con la que se mide (1, 2...); por defecto, si trae varias, la "
                         "del idioma que también está en el doblaje (su versión original) o, si no se sabe, la 1")
    ap.add_argument("--medir", choices=("auto", "audio", "video"), default="auto",
                    help="con qué se mide: audio (música y efectos), video (cambios de plano) o auto "
                         "(audio y, si el doblaje lleva otra mezcla, vídeo)")
    ap.add_argument("--correcciones", default="",
                    help="ajustes a mano del castellano en ms, en todo el episodio o entre dos tiempos del vídeo final "
                         "(mm:ss), separados con ';': p. ej. \"-100; 15:44-16:09 +700\" (+ lo retrasa, - lo adelanta)")
    ap.add_argument("--estirar-variable", action="store_true",
                    help="si la velocidad del doblaje varía (VHS), estirar el castellano siguiendo la del original en "
                         "vez de cortarlo (solo los saltos de verdad se cortan; el original no se toca)")
    ap.add_argument("--imagen-parcial", action="store_true",
                    help="con guía, leer la imagen solo donde hace falta (los trozos sin coincidencias del audio y lo "
                         "que el contraste mide con pocas ventanas), no los dos vídeos enteros: mucho más rápido con un "
                         "vídeo pesado, pero sin repasar el resto del episodio con la imagen")
    ap.add_argument("--limpiar", action="store_true",
                    help="quita el ruido de la cinta de la pista doblada (VHS: continua, cortes de la captura, "
                         "chasquidos, zumbido y siseo) antes de montarla; tarda unos minutos")
    ap.add_argument("--sin-relleno-original", action="store_true",
                    help="no rellenar con el audio original lo que le falte al doblaje (queda en silencio o con "
                         "el ruido de fondo del doblaje)")
    ap.add_argument("--muxear", nargs="?", const="", metavar="MKV",
                    help="mete el audio sincronizado en el vídeo original como primera pista de audio y "
                         "predeterminada; sin ruta, se crea junto al original con su nombre en .mkv")
    ap.add_argument("--solo-muxear", action="store_true",
                    help="no sincroniza: muxea el audio ya sincronizado (el de -o o el nombre por defecto)")
    ap.add_argument("--mux-idioma", default="es-ES", help="idioma de la pista muxeada (por defecto es-ES)")
    ap.add_argument("--mux-titulo", default="Castellano", help="título de la pista muxeada (por defecto Castellano)")
    ap.add_argument("--plantilla", help="nombre y título del vídeo muxeado, p. ej. \"Serie (1995) {ep} {nombre} [Dual]\"; "
                                        "{ep} = 1x03, {temporada}, {episodio} = 03, {nombre} = nombre del episodio "
                                        "(del título del castellano o de su nombre de archivo)")
    ap.add_argument("--titulo-video", help="título del vídeo muxeado tal cual (por defecto: el de la plantilla o, "
                                           "sin plantilla, el del castellano si lo tiene)")
    ap.add_argument("--forzados", action="store_true",
                    help="lee con el OCR de Windows los subtítulos quemados en la imagen del doblaje y los guarda "
                         "en _forzados.srt con los mismos cortes; al muxear van como subtítulo forzado")
    ap.add_argument("--forzados-vo", nargs="?", const=forzados_vo.WHISPER, choices=("small", "medium"),
                    help="lo que va con el audio original y lleva voz se transcribe con Whisper (medium de serie; small, "
                         "unas 3 veces más rápido) y se traduce al castellano en _forzados.srt; al muxear va como "
                         "subtítulo forzado (forzados_vo.py; hace falta faster-whisper y sentencepiece)")
    ap.add_argument("--cortes-whisper", action="store_true",
                    help="los recortes van donde acaban las frases según Whisper (small) y cada unión del resultado se "
                         "escucha con él, cada lado por separado; avisa de las frases partidas (unos minutos más por "
                         "episodio; hace falta faster-whisper)")
    ap.add_argument("--forz-titulo", default="Forzados", help="título de la pista de forzados (por defecto Forzados)")
    ap.add_argument("--solo-pista-principal", action="store_true",
                    help="no sincronizar las demás pistas dobladas del doblaje (por defecto se sincronizan todas "
                         "menos las versiones originales, con los mismos cortes, y se muxean detrás de la principal)")
    ap.add_argument("--decodificar", choices=list(DECODIFICADORES), default="cpu",
                    help="con qué se decodifica el vídeo al medir con los cambios de plano o leer forzados: "
                         + ", ".join(f"{k} = {v[0]}" for k, v in DECODIFICADORES.items())
                         + ". Si la GPU falla, se usa la CPU (por defecto: cpu)")
    ap.add_argument("--solo-video", action="store_true",
                    help="con --muxear: verificar el MKV final y después borrar los auxiliares de este trabajo (el audio "
                         "sincronizado, sus pistas, subtítulos e informe); nunca las entradas. Si la verificación falla, "
                         "se conservan; si el MKV ya existe, no se toca")
    ap.add_argument("--mantener-original", action="store_true",
                    help="conservar el vídeo y las pistas del original (sus fps) y llevar el doblaje y sus subtítulos "
                         "a su reloj, en vez de adaptar el original al doblaje")
    args = ap.parse_args()
    viejo = numpy_viejo() or scipy_mediana_rota()   # (antes de nada: con ellos, la tanda se perdería o saldría mal)
    if viejo:
        print(f"ERROR: {viejo}")
        sys.exit(1)
    global MANTENER_ORIGINAL, SOLO_VIDEO
    MANTENER_ORIGINAL, SOLO_VIDEO = args.mantener_original, args.solo_video
    n_viejas, mb_viejas = limpiar_temporales_viejos()   # (lo que dejaron versiones anteriores o un proceso cortado)
    if n_viejas:
        print(f"Temporales de análisis anteriores borrados: {n_viejas} carpeta(s), {mb_viejas:.0f} MB")
    # análisis en marcha: el actualizador no cambia el programa mientras tanto (si no está o falla, da igual)
    try:
        import actualizador
        args.en_marcha = actualizador.registrar_instancia(os.path.dirname(os.path.abspath(__file__)), "motor", True)
    except Exception:
        args.en_marcha = None
    args.idioma = args.idioma or args.mux_idioma or "es-ES"
    if args.solo_muxear and args.muxear is None:
        args.muxear = ""
    try:
        correcciones = leer_correcciones(args.correcciones)
    except ValueError as e:
        ap.error(f"--correcciones: {e}")
    if args.solo_subs:
        if not args.subs:
            ap.error("--solo-subs necesita el subtítulo en --subs")
        salida = args.salida or ruta_subs_solo(args.solo_subs, args.idioma)
        mkv = (args.muxear or ruta_mux(args.solo_subs, titulo="con subtítulos")) if args.muxear is not None else None
        # hecho: el subtítulo o, si se muxea, el vídeo con él (al muxear no se deja copia del subtítulo)
        hecho = next((x for x in (salida, mkv) if x and os.path.exists(x)), None)
        if hecho:
            print(f"Ya existe, lo salto: {hecho}")
            return
        try:
            sincronizar_subtitulos(args.solo_subs, args.subs, salida)
        except Exception as e:
            import traceback
            aqui = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == os.path.abspath(__file__)]
            donde = f"  [{aqui[-1].name}, línea {aqui[-1].lineno}]" if aqui and not isinstance(e, RuntimeError) else ""
            print(f"ERROR: {e}{donde}")
            return
        if mkv:
            lineas = []
            try:
                lineas = [muxear_subtitulo(args.solo_subs, salida, mkv, args.mux_idioma, args.mux_titulo)]
                lineas += sin_copia_subs([salida], mkv)
            except Exception as e:
                lineas = [f"No se pudo muxear: {e}"]
                print(lineas[0])
            with open(os.path.splitext(salida)[0] + "_informe.txt", "a", encoding="utf-8") as f:
                f.write("".join(x + "\n" for x in lineas))
            if args.solo_video and any(x.startswith("Muxeado:") for x in lineas):
                try:
                    finalizar_solo_video(mkv, salida, args.solo_subs, subtitulos=[salida], fuentes=[args.subs])
                except Exception as e:
                    print(f"Aviso: no se limpian los auxiliares: {e}")
        return

    trabajos = []
    if args.lote:
        dob, ori = args.lote
        originales = {episodio(os.path.basename(f)): f for f in glob.glob(os.path.join(ori, "*.mkv"))}
        for f in sorted(glob.glob(os.path.join(dob, "*"))):
            if not f.lower().endswith(AUDIO_EXT) or "_SYNC" in f:
                continue
            ep = episodio(os.path.basename(f))
            if ep in originales:
                srt = os.path.splitext(originales[ep])[0] + ".srt"
                trabajos.append((f, originales[ep], None, srt if os.path.exists(srt) else None))
            else:
                print(f"Sin original para {os.path.basename(f)}")
    elif args.doblaje and args.original:
        trabajos.append((args.doblaje, args.original, args.salida, args.subs))
    else:
        ap.error("indica DOBLAJE ORIGINAL o --lote")

    def mux(es_path, en_path, salida):
        """Muxea si se pidió y aún no existe; lo apunta en el informe. Un fallo aquí no invalida el audio."""
        if args.muxear is None:
            return ""
        try:
            nombre = None
            if args.plantilla:
                ep = episodio(os.path.basename(es_path)) or episodio(os.path.basename(en_path))
                nombre = expandir_plantilla(args.plantilla, ep, nombre_episodio(es_path))
            # sin plantilla ni título explícito se copia el del castellano o, si no tiene, el del original
            # (mkvmerge no pasa solo el título de un .avi)
            titulo_video = (args.titulo_video or nombre or titulo_contenedor(es_path)
                            or titulo_contenedor(en_path) or None)
            mkv = (args.muxear if args.muxear and len(trabajos) == 1
                   else ruta_mux(en_path, titulo=args.mux_titulo, nombre=nombre))
            if os.path.exists(mkv):
                print(f"Ya existe el vídeo muxeado, no se toca: {mkv}")
                return ", vídeo muxeado ya existía"
            forz = ruta_forzados(salida) if (args.forzados or args.forzados_vo) and \
                os.path.exists(ruta_forzados(salida)) else None
            subs = subs_para_muxear(es_path, salida, args.mux_idioma, titulo=args.mux_titulo)
            audios = [] if args.solo_pista_principal else audios_para_muxear(es_path, salida)
            linea = muxear(en_path, salida, mkv, args.mux_idioma, args.mux_titulo, titulo_video=titulo_video,
                           forzados=forz, forz_titulo=args.forz_titulo, subtitulos=subs, audios=audios,
                           vel=velocidad_del_mapa(leer_mapa(salida)))
        except Exception as e:
            print(f"No se pudo muxear: {e}")
            return f", SIN muxear ({e})"
        anotar(salida, [linea] + sin_copia_subs([s["ruta"] for s in subs], mkv))
        lista = lista_para_vlc(os.path.splitext(salida)[0] + "_informe.txt", mkv)
        if lista:
            anotar(salida, [lista])
        if args.solo_video:
            try:
                finalizar_solo_video(mkv, salida, en_path, audios=[salida] + [a["ruta"] for a in audios],
                                     subtitulos=[s["ruta"] for s in subs] + ([forz] if forz else []),
                                     fuentes=[es_path, en_path, args.subs])
            except Exception as e:
                print(f"Aviso: no se limpian los auxiliares: {e}")
        return ", muxeado"

    escritos = set()        # informes hechos en esta ejecución: ya dicen su versión en la primera línea

    def anotar(salida, lineas):
        informe = os.path.splitext(salida)[0] + "_informe.txt"
        if os.path.exists(informe):
            if informe not in escritos:     # (el de otra ejecución, quizá con otra versión: lo que se añade dice la suya)
                lineas = [linea_version("añadido") + ":"] + list(lineas)
                escritos.add(informe)
            with open(informe, "a", encoding="utf-8") as f:
                f.write("".join(x + "\n" for x in lineas))
            for x in lineas:
                anotar_copia_informe(x)

    def subtitulos_aparte(es_path, salida):
        """Audio ya sincronizado: los subtítulos del doblaje que falten (y, si no trae, los forzados con OCR)
        se sacan con el mapa de cortes que guardó su informe."""
        pistas = pistas_sub_doblaje(es_path)
        faltan = [s for s in pistas if s["ext"] and not os.path.exists(ruta_sub_doblaje(salida, s))]
        ocr = args.forzados and not any(s["ext"] for s in pistas) and not os.path.exists(ruta_forzados(salida))
        if not faltan and not ocr:
            return
        mapa = leer_mapa(salida)
        if not mapa:
            print("Subtítulos: no se pueden ajustar sin el informe del audio sincronizado (lleva el mapa de cortes)")
            return
        lineas = []
        def p(msg=""):
            print(msg, flush=True); lineas.append(msg)
        t_audio = float(probe_audio(es_path, (args.pista or 1) - 1).get("start_time") or 0)
        if faltan:
            ajustar_subs_doblaje(es_path, t_audio, mapa, salida, p)
        if ocr:
            for a in generar_forzados(es_path, t_audio, mapa, salida, args.mux_idioma, p, args.decodificar)[1]:
                p(f"Aviso: {a}")
        anotar(salida, lineas)

    resumen = []
    for es_path, en_path, salida, sub in trabajos:
        salida = salida or ruta_salida(es_path, args.idioma, pista=args.pista)
        print("\n" + "=" * 78)
        if args.solo_video and args.muxear is not None:
            # con --solo-video los auxiliares ya no están: lo que dice que el trabajo está hecho es el MKV final
            nombre = None
            if args.plantilla:
                ep = episodio(os.path.basename(es_path)) or episodio(os.path.basename(en_path))
                nombre = expandir_plantilla(args.plantilla, ep, nombre_episodio(es_path))
            destino = (args.muxear if args.muxear and len(trabajos) == 1
                       else ruta_mux(en_path, titulo=args.mux_titulo, nombre=nombre))
            if os.path.exists(destino):
                print(f"Ya existe el vídeo muxeado, no se toca: {destino}")
                resumen.append((es_path, "vídeo muxeado ya existía"))
                continue
        existe = [x for x in (salida, sub and os.path.splitext(salida)[0] + os.path.splitext(sub)[1])
                  if x and os.path.exists(x)]
        if args.solo_muxear:
            if not os.path.exists(salida):
                print(f"ERROR: no existe el audio sincronizado {salida}"); resumen.append((es_path, "ERROR")); continue
            if args.muxear is not None and leer_mapa(salida) is None:
                # el informe guarda la velocidad y los cortes: sin él se muxearía sin adaptar el original, desfasado
                print("ERROR: falta el informe del audio sincronizado (..._informe.txt), que guarda la velocidad y "
                      "los cortes; sin él no se sabe si hay que adaptar el original. Vuelve a sincronizar.")
                resumen.append((es_path, "ERROR: falta el informe")); continue
            if sub and not os.path.exists(os.path.splitext(salida)[0] + os.path.splitext(sub)[1]):
                # al muxear no se deja copia del subtítulo ajustado; rehacerlo con el mapa daría por hecho que va con
                # el doblaje (sin las voces no se sabe para qué versión estaba hecho)
                print("Aviso: el subtítulo ajustado ya no está (al muxear no se deja copia): este vídeo irá sin él; "
                      "para meterlo, vuelve a sincronizar")
            subtitulos_aparte(es_path, salida)
            resumen.append((es_path, "audio ya sincronizado" + mux(es_path, en_path, salida))); continue
        if existe:
            print(f"Ya existe, lo salto: {existe[0]}"); resumen.append((es_path, "ya existía")); continue
        t_trabajo = time.time()
        try:
            avisos = sincronizar(es_path, en_path, salida, sub, args.pista, args.guia, args.pista_original,
                                 args.medir, not args.sin_relleno_original, args.forzados, args.mux_idioma,
                                 args.decodificar, not args.solo_pista_principal, args.formato, args.sin_cortes,
                                 args.estirar_variable, correcciones, limpiar=args.limpiar, canales=args.canales,
                                 kbps=args.kbps, forzados_vo=args.forzados_vo, cortes_whisper=args.cortes_whisper,
                                 imagen_parcial=args.imagen_parcial)
            escritos.add(os.path.splitext(salida)[0] + "_informe.txt")
            hecho_mux = mux(es_path, en_path, salida)
            if args.muxear is None:         # (sin muxear, la lista de saltos con el audio sincronizado)
                lista = lista_para_vlc(os.path.splitext(salida)[0] + "_informe.txt", salida)
                if lista:
                    anotar(salida, [lista])
            resumen.append((es_path, ("OK" if not avisos else f"OK con {len(avisos)} aviso(s)") + hecho_mux))
            if hecho_mux == ", muxeado":
                linea = f"Tiempo total, con el muxeado: {duracion(time.time() - t_trabajo)}"
                print(linea)
                anotar(salida, [linea])
            if args.muxear is None and velocidad_del_mapa(leer_mapa(salida)) != 1:
                aviso = ("Aviso: el doblaje va a otra velocidad y este audio cuadra con el original ADAPTADO a ella, "
                         "que solo se crea al muxear con este programa (--muxear o la casilla de la GUI; como el "
                         "audio ya existe, solo muxea). Metido a mano en el original tal cual NO cuadra.")
                print(aviso)
                anotar(salida, [aviso])
        except Exception as e:
            # dónde ha fallado (función y línea de este script), para poder arreglarlo a partir del informe
            import traceback
            aqui = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == os.path.abspath(__file__)]
            donde = f"  [{aqui[-1].name}, línea {aqui[-1].lineno}]" if aqui and not isinstance(e, RuntimeError) else ""
            print(f"ERROR: {e}{donde}"); resumen.append((es_path, f"ERROR: {e}"))
            tiempo = f"Tiempo hasta el error: {texto_tiempo(time.time() - t_trabajo)}"
            print(tiempo)
            anotar_copia_informe(f"ERROR: {e}{donde}")
            anotar_copia_informe(tiempo)
        _COPIA_INFORME[0] = None
    if len(trabajos) > 1:
        print("\n" + "=" * 78 + "\nResumen:")
        for f, r in resumen:
            print(f"  {os.path.basename(f)}: {r}")


if __name__ == "__main__":
    main()

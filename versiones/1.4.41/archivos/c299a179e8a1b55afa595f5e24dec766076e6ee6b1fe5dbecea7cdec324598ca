"""Batería de pruebas del sincronizador, con la respuesta conocida: cada caso se fabrica a partir de vídeos cortos (los
de la carpeta de pruebas), se sincroniza con sincronizar_doblaje.py tal cual y se compara su informe con lo que tiene
que salir. Se pasa después de cada cambio del programa: si algo que funcionaba se rompe, sale FALLO.
Pedido del usuario (21-10-2026): «la robustez para no romper lo que ya funcionaba».

Uso:  python probar_sincronizador.py [--carpeta CARPETA] [--solo caso1,caso2] [--conservar]
      python probar_sincronizador.py --sin-videos
La carpeta de los vídeos de prueba se indica con --carpeta o con la variable de entorno SYNC_MASTER_PRUEBAS (no se
reparten: son los del autor). Sin ella, --sin-videos pasa solo las pruebas sueltas (funciones del motor, sin fabricar
nada; las que necesitan un vídeo se saltan). Tarda unos minutos (vídeos de 1-4 min en SD). Los archivos fabricados van
a una carpeta temporal que se borra al final (con --conservar se deja, para mirar un fallo). Termina con código 1 si
algún caso falla."""
import argparse, ast, builtins, contextlib, io, json, os, re, shutil, subprocess, sys, tempfile, time

VERSION = '1.4.41'
AQUI = os.path.dirname(os.path.abspath(__file__))
os.environ["SYNC_MASTER_INFORMES"] = ""       # (las pruebas no dejan copias de sus informes)
MOTOR = os.path.join(AQUI, "sincronizar_doblaje.py")
CARPETA = os.environ.get("SYNC_MASTER_PRUEBAS") or None     # (la de los vídeos de prueba; o --carpeta)
BASE = "TVE 1 (Continuidad).mp4"            # 3:41, 640x480, 25 fps
CORTO = "Cocodrilos al rescate.mp4"         # 1:00
COLOR = "Motorratones de Marte.mp4"         # 1:01, 1080p HEVC con datos de color mal puestos («trc:reserved»)
OTRO_DIALOGO = "Vaya Semanita - El Katxi - MARTÍN DE IDIAZABAL (480p, h264, youtube).mp4"     # 5:06, otras voces
FONDO = [CORTO, "El locomundo de Tex Avery.mp4", COLOR, "Intro motorratones.mp4"]           # 4:08 seguidos
PAL = 1001 / 960
CON_OTRO_MONTAJE = {"otro_montaje"}         # los casos en los que el aviso de otro montaje tiene que salir


def ffmpeg(*args):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *args], capture_output=True, text=True,
                       errors="replace")
    if r.returncode:
        raise RuntimeError(f"ffmpeg: {r.stderr.strip()[-300:]}")


def hablar_en_ingles(wav, texto):
    """El texto dicho por una voz inglesa de Windows (la de serie, Zira) en wav; RuntimeError si no hay ninguna."""
    orden = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
             "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'en-*' } | "
             "Select-Object -First 1; if (-not $v) { exit 3 }; $s.SelectVoice($v.VoiceInfo.Name); "
             f"$s.SetOutputToWaveFile('{wav}'); $s.Speak('{texto}'); $s.Dispose()")
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", orden], capture_output=True,
                       text=True, errors="replace")
    if r.returncode or not os.path.exists(wav):
        raise RuntimeError("no hay una voz inglesa de Windows para fabricar la prueba" if r.returncode == 3 else
                           f"la voz de Windows ha fallado: {r.stderr.strip()[-200:]}")


def hablar_en_castellano(wav, texto):
    """El texto dicho por una voz castellana de Windows (Helena) en wav; RuntimeError si no hay ninguna."""
    orden = ("Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
             "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'es-*' } | "
             "Select-Object -First 1; if (-not $v) { exit 3 }; $s.SelectVoice($v.VoiceInfo.Name); "
             f"$s.SetOutputToWaveFile('{wav}'); $s.Speak('{texto}'); $s.Dispose()")
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", orden], capture_output=True,
                       text=True, errors="replace")
    if r.returncode or not os.path.exists(wav):
        raise RuntimeError("no hay una voz castellana de Windows para fabricar la prueba" if r.returncode == 3 else
                           f"la voz de Windows ha fallado: {r.stderr.strip()[-200:]}")


def voz_del_wav(wav):
    """(desde, hasta) en s de lo que suena en un wav de 16 bits (la voz de Windows deja silencio a los lados)."""
    import array, wave
    with wave.open(wav, "rb") as w:
        sr_, ch_, n_ = w.getframerate(), w.getnchannels(), w.getnframes()
        x = array.array("h", w.readframes(n_))
    umbral = 0.02 * 32768
    suena = [i for i in range(0, len(x), ch_ * 80) if abs(x[i]) > umbral]
    return (suena[0] / ch_ / sr_, suena[-1] / ch_ / sr_) if suena else (0.0, n_ / sr_)


def tasa(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    return int(r.stdout.strip() or 48000)


def segundos(mmss):
    m, s = mmss.split(":")
    return int(m) * 60 + float(s)


def leer(texto):
    """Lo que interesa del informe (o de la salida, si no hay informe): error, inicio (ms, negativo si se recorta),
    cortes [(s, ms con signo)], velocidad, verificación, avisos (los de la lista «Avisos:», en palabras sencillas desde
    la 1.4.26) y detalle (los mismos con sus datos, de «Detalle de los avisos:»)."""
    r = dict(texto=texto, error=None, inicio=None, cortes=[], velocidad="", verif=None, avisos=[], detalle=[])
    en_avisos = en_detalle = False
    for linea in texto.splitlines():
        if linea.startswith("Detalle de los avisos:"):
            en_detalle = True
            continue
        if en_detalle and linea.startswith("    · "):
            r["detalle"].append(linea[6:])
            continue
        en_detalle = False
        if linea.startswith("ERROR"):
            r["error"] = linea
        elif (m := re.match(r"^Inicio: (recortados|añadidos) (\d+) ms", linea)):
            r["inicio"] = int(m[2]) * (-1 if m[1] == "recortados" else 1)
        elif (m := re.match(r"^Corte\s+(\S+)\s+(inserta|recorta)\s+(\d+) ms", linea)):
            r["cortes"].append((segundos(m[1]), int(m[3]) * (-1 if m[2] == "recorta" else 1)))
        elif linea.startswith("Velocidad"):
            r["velocidad"] += linea + "\n"
        elif (m := re.match(r"^Verificación(?! \(con el castellano\)).*(?:desviación típica|mediana) ([\d.]+) ms, "
                            r"p90 ([\d.]+) ms", linea)):
            r["verif"] = (float(m[1]), float(m[2]))
        elif linea.startswith("Avisos:"):
            en_avisos = True
        elif en_avisos and linea.startswith("  - "):
            r["avisos"].append(linea[4:])
        else:
            en_avisos = False
    r["revisar"] = [a for a in r["avisos"] if a.startswith("[revisar] ")]
    return r


# --- comprobaciones (cada una devuelve una lista de fallos, vacía si todo va bien)
def sin_error(r):
    return [f"error: {r['error']}"] if r["error"] else []


def inicio(ms, tol):
    return lambda r: [] if r["inicio"] is not None and abs(r["inicio"] - ms) <= tol else \
        [f"inicio {r['inicio']} ms, se esperaba {ms:+d} ±{tol}"]


def cortes(n):
    return lambda r: [] if len(r["cortes"]) == n else [f"{len(r['cortes'])} cortes {r['cortes']}, se esperaban {n}"]


def un_corte(ms, tol, desde, hasta):
    def f(r):
        if len(r["cortes"]) != 1:
            return [f"{len(r['cortes'])} cortes {r['cortes']}, se esperaba uno de {ms:+d} ms"]
        t, d = r["cortes"][0]
        return ([] if abs(d - ms) <= tol else [f"el corte es de {d:+d} ms, se esperaba {ms:+d} ±{tol}"]) + \
               ([] if desde <= t <= hasta else [f"el corte va en {t:.2f} s, se esperaba entre {desde} y {hasta}"])
    return f


def contiene(texto, donde="texto"):
    return lambda r: [] if texto in r[donde] else [f"falta «{texto}»"]


def no_contiene(texto):
    return lambda r: [f"sale «{texto}»"] if texto in r["texto"] else []


def avisa_descolocada(d, tol=0.5):
    """Que voz contra voz avise de una frase descolocada unos d s (±tol)."""
    return lambda r: [] if any((m := re.search(r"puede ir descolocado ([+-][\d.]+) s", a)) and abs(float(m[1]) - d)
                               <= tol for a in r["detalle"]) else \
        [f"no avisa de una frase descolocada {d:+.1f} s; avisos: {r['detalle']}"]


def nada_que_revisar(r):
    return [f"avisa «{a}»" for a in r["revisar"]]


def verificacion(max_ms):
    return lambda r: [] if r["verif"] and r["verif"][0] <= max_ms else [f"verificación {r['verif']}, máx. {max_ms} ms"]


def error_con(texto):
    return lambda r: [] if r["error"] and texto in r["error"] else [f"se esperaba el error «{texto}», salió {r['error']}"]


def verif_castellano(max_ms):
    """La verificación con la propia pista doblada (con guía, 1.4.4): su p90, como mucho max_ms."""
    def f(r):
        m = re.search(r"Verificación \(con el castellano\): mediana ([\d.]+) ms, p90 ([\d.]+) ms", r["texto"])
        return [] if m and float(m[2]) <= max_ms else \
            [f"verificación con el castellano: {m[0] if m else 'no sale'}; se esperaba p90 <= {max_ms} ms"]
    return f


def correccion_sugerida(desde, hasta, ms, tol_ms):
    """Un aviso de trozo descolocado con su corrección a mano: que cubra desde-hasta (s, con 3 s de margen) y mueva ms."""
    def f(r):
        for m in re.finditer(r"la corrección a mano sería «(\d+):(\d\d)-(\d+):(\d\d) ([+-]\d+)»", r["texto"]):
            a, b = int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4])
            if a <= desde + 3 and b >= hasta - 3 and a >= desde - 3 and b <= hasta + 3 and abs(int(m[5]) - ms) <= tol_ms:
                return []
        return [f"no sale la corrección de {desde}-{hasta} s ({ms:+d} ms)"]
    return f


def cortes_en(esperados, tol_ms, tol_s):
    """Los cortes [(s del doblaje, ms con signo)], en ese orden."""
    def f(r):
        if len(r["cortes"]) != len(esperados):
            return [f"{len(r['cortes'])} cortes {r['cortes']}, se esperaban {esperados}"]
        return [f"corte en {t:.2f} s de {d:+d} ms, se esperaba en {te} s de {de:+d} ms"
                for (t, d), (te, de) in zip(r["cortes"], esperados) if abs(d - de) > tol_ms or abs(t - te) > tol_s]
    return f


def empalme_en(te, de, tol_ms, tol_s, mover=1.55):
    """El empalme de un relleno de de ms en te ±tol_s s del doblaje: ahí el corte, o (1.4.12: las frases enteras, también
    las castellanas que cruzan un empalme) el corte a menos de `mover` s y el informe diciendo que el empalme estaba ahí
    («Empalme del corte m:ss.cc: a ...»)."""
    def f(r):
        for t, d in r["cortes"]:
            if abs(d - de) > tol_ms:
                continue
            if abs(t - te) <= tol_s:
                return []
            for m in re.finditer(r"^Empalme del corte (\d+):([\d.]+): a (\d+):([\d.]+),", r["texto"], re.M):
                antes, ahora = int(m[1]) * 60 + float(m[2]), int(m[3]) * 60 + float(m[4])
                if abs(antes - te) <= tol_s and abs(ahora - t) < 0.02 and abs(t - te) <= mover:
                    return []
        return [f"no hay un relleno de {de:+d} ms empalmado en {te} ±{tol_s} s; cortes: {r['cortes']}"]
    return f


def corte_cerca(te, de, tol_ms, tol_s):
    """Que haya un corte de de ms (con signo) a te ±tol_s s del doblaje (para casos con cortes de tolerancias distintas:
    un recorte va al silencio más cercano, un relleno justo al empalme)."""
    return lambda r: [] if any(abs(d - de) <= tol_ms and abs(t - te) <= tol_s for t, d in r["cortes"]) else \
        [f"no hay un corte de {de:+d} ms en {te} ±{tol_s} s; cortes: {r['cortes']}"]


# --- los casos: (nombre, qué comprueba, cómo se fabrica el doblaje -> (doblaje, original), comprobaciones)
def casos(c, tmp):
    base, corto, color = (os.path.join(c, x) for x in (BASE, CORTO, COLOR))
    sr = tasa(base)
    t = lambda nombre: os.path.join(tmp, nombre)

    def limpio():
        ffmpeg("-i", base, "-map", "0:a:0", "-ac", "2", "-c:a", "flac", t("limpio.mka"))
        return t("limpio.mka"), base

    def limpio_vhs():
        ffmpeg("-i", base, "-map", "0:a:0", "-ac", "2", "-c:a", "flac", t("limpio_vhs.mka"))
        return t("limpio_vhs.mka"), base, ["--limpiar"]

    def desfase():
        ffmpeg("-i", base, "-map", "0:a:0", "-ac", "2", "-af", "adelay=1500|1500", "-c:a", "flac", t("desfase.mka"))
        return t("desfase.mka"), base

    def descolocada_tal_cual():
        # (1.4.26; voz contra voz no se hacía con el castellano tal cual, sin montar) lo de desfase con una frase del
        # locutor (1:42,8-1:46,1) cambiada por el silencio de 8 s antes, como en El increíble Hulk 1x02 (dos frases 8 s
        # antes y, donde se dicen, el silencio del fundido): 4 s cambiados no mueven la medida y va tal cual
        ffmpeg("-i", base, "-filter_complex",
               "[0:a]asplit=5[a][b][c][d][e];[a]atrim=0:94.5,asetpts=N/SR/TB[a1];[b]atrim=102.5:106.5,asetpts=N/SR/TB[b1];"
               "[c]atrim=98.5:102.5,asetpts=N/SR/TB[c1];[d]atrim=94.5:98.5,asetpts=N/SR/TB[d1];"
               "[e]atrim=106.5,asetpts=N/SR/TB[e1];[a1][b1][c1][d1][e1]concat=n=5:v=0:a=1,adelay=1500|1500[o]",
               "-map", "[o]", "-ac", "2", "-c:a", "flac", t("descolocada.mka"))
        return t("descolocada.mka"), base

    def sobra():
        ffmpeg("-i", base, "-filter_complex", "[0:a]atrim=0:60,asetpts=PTS-STARTPTS[a1];[0:a]atrim=58,"
               "asetpts=PTS-STARTPTS[a2];[a1][a2]concat=n=2:v=0:a=1[a]", "-map", "[a]", "-ac", "2", "-c:a", "flac",
               t("sobra.mka"))
        return t("sobra.mka"), base

    def falta():
        ffmpeg("-i", base, "-filter_complex", "[0:a]atrim=0:90,asetpts=PTS-STARTPTS[a1];[0:a]atrim=91,"
               "asetpts=PTS-STARTPTS[a2];[a1][a2]concat=n=2:v=0:a=1[a]", "-map", "[a]", "-ac", "2", "-c:a", "flac",
               t("falta.mka"))
        return t("falta.mka"), base

    def otro_montaje():
        # (1.4.29; Sissi 3: DVD-Rip con el castellano frente a un Blu-ray de otro montaje, con planos que duran distinto
        # en uno y otro, en los dos sentidos) a la RAW le faltan 3 s en seis sitios y al doblaje otros 3 s en otros seis,
        # entre los de la RAW: el desfase va y vuelve once veces. Como allí, el sonido del doblaje no se parece (aquí,
        # ruido) y se mide con la imagen (con el mismo sonido, eran «música desplazada» y no saltos). Se avisa
        def quitando(huecos):
            b = [0.0] + [x for h in huecos for x in (h, h + 3.0)]
            return [(b[i], b[i + 1] if i + 1 < len(b) else None) for i in range(0, len(b), 2)]

        def filtro(trozos, audio):
            f = []
            for i, (a, b) in enumerate(trozos):
                hasta = f":{b}" if b is not None else ""
                f.append(f"[0:v]trim={a}{hasta},setpts=PTS-STARTPTS[v{i}]")
                if audio:
                    f.append(f"[0:a]atrim={a}{hasta},asetpts=N/SR/TB[a{i}]")
            entradas = "".join(f"[v{i}][a{i}]" if audio else f"[v{i}]" for i in range(len(trozos)))
            return ";".join(f) + f";{entradas}concat=n={len(trozos)}:v=1:a={int(audio)}" + ("[v][a]" if audio else "[v]")

        ffmpeg("-i", base, "-filter_complex", filtro(quitando([10, 44, 78, 112, 146, 180]), True), "-map", "[v]",
               "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-c:a", "flac",
               t("otro_montaje_raw.mkv"))
        ffmpeg("-i", base, "-f", "lavfi", "-i", "anoisesrc=d=230:c=pink:r=48000", "-filter_complex",
               filtro(quitando([27, 61, 95, 129, 163, 197]), False), "-map", "[v]", "-map", "1:a:0", "-c:v", "libx264",
               "-preset", "ultrafast", "-crf", "23", "-c:a", "aac", "-shortest", t("otro_montaje.mp4"))
        return t("otro_montaje.mp4"), t("otro_montaje_raw.mkv")

    def pal():
        ffmpeg("-i", base, "-map", "0:a:0", "-ac", "2", "-af", f"asetrate={sr}*1001/960,aresample={sr}", "-c:a", "flac",
               t("pal.mka"))
        return t("pal.mka"), base

    def otra_mezcla_24():
        # (1.4.11, repaso de puntos débiles; la guía de otra mezcla de Top Dog, B): 7,5 min (TVE y el principio de Vaya
        # Semanita), el doblaje a 24 frente a 23,976 y «otra mezcla» (la misma energía en cada frecuencia con la fase al
        # azar: la onda no se parece y la envolvente sí). La 1.4.10 solo probaba la envolvente en PAL y, a la misma
        # velocidad, las ventanas de los minutos 1 a 7 se separan 120 ms cada dos: «¿es el mismo episodio?»
        ffmpeg("-i", base, "-i", os.path.join(c, OTRO_DIALOGO), "-filter_complex",
               "[0:a]aresample=48000,aformat=channel_layouts=stereo[a0];[1:a]atrim=0:230,aresample=48000,"
               "aformat=channel_layouts=stereo[a1];[a0][a1]concat=n=2:v=0:a=1,asetpts=N/SR/TB[o]", "-map", "[o]",
               "-c:a", "flac", "-metadata:s:a:0", "language=eng", t("otra_mezcla_original.mka"))
        ffmpeg("-i", t("otra_mezcla_original.mka"), "-af", "asetrate=48000*1001/1000,aresample=48000,afftfilt="
               "real='hypot(re,im)*cos(random(0)*2*PI)':imag='hypot(re,im)*sin(random(0)*2*PI)':win_size=2048",
               "-c:a", "flac", "-metadata:s:a:0", "language=spa", t("otra_mezcla_24.mka"))
        return t("otra_mezcla_24.mka"), t("otra_mezcla_original.mka")

    def pal_tono():
        ffmpeg("-i", base, "-map", "0:a:0", "-ac", "2", "-af", f"atempo={PAL:.10f}", "-c:a", "flac", t("pal_tono.mka"))
        return t("pal_tono.mka"), base

    def corto_pal():
        ffmpeg("-i", corto, "-map", "0:a:0", "-ac", "2", "-af",
               f"asetrate={tasa(corto)}*1001/960,aresample={tasa(corto)}", "-c:a", "flac", t("corto_pal.mka"))
        return t("corto_pal.mka"), corto

    def imagen_desplazada():
        ffmpeg("-itsoffset", "0.5", "-i", base, "-i", base, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy",
               t("imagen_desplazada.mkv"))
        return t("imagen_desplazada.mkv"), base

    def escena_movida_audio():
        # (1.4.12; El último superviviente / Man vs. Wild 1x02: una escena que el doblaje pone 3 minutos antes, medida con
        # el audio, se quitaba como castellano que sobraba y su sitio iba con el original) la escena de 2:30-2:45 de TVE,
        # imagen y sonido, puesta en el 0:40. Va por el audio (el mismo sonido); tiene que volver a su sitio entera
        ffmpeg("-i", base, "-filter_complex",
               "[0:v]trim=0:40,setpts=PTS-STARTPTS[v1];[0:v]trim=150:165,setpts=PTS-STARTPTS[v2];"
               "[0:v]trim=40:150,setpts=PTS-STARTPTS[v3];[0:v]trim=165,setpts=PTS-STARTPTS[v4];"
               "[v1][v2][v3][v4]concat=n=4:v=1:a=0[v];[0:a]atrim=0:40,asetpts=N/SR/TB[a1];"
               "[0:a]atrim=150:165,asetpts=N/SR/TB[a2];[0:a]atrim=40:150,asetpts=N/SR/TB[a3];"
               "[0:a]atrim=165,asetpts=N/SR/TB[a4];[a1][a2][a3][a4]concat=n=4:v=0:a=1[a]",
               "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-c:a", "flac",
               t("escena_movida.mkv"))
        return t("escena_movida.mkv"), base

    def con_imagen():
        ffmpeg("-i", base, "-f", "lavfi", "-i", "anoisesrc=d=230:c=pink:r=48000", "-filter_complex",
               "[0:v]trim=0:63,setpts=PTS-STARTPTS[v1];[0:v]trim=60,setpts=PTS-STARTPTS[v2];[v1][v2]concat=n=2:v=1:a=0[v]",
               "-map", "[v]", "-map", "1:a:0", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-c:a", "aac",
               "-shortest", t("con_imagen.mp4"))
        return t("con_imagen.mp4"), base

    def color_raro():
        ffmpeg("-i", color, "-f", "lavfi", "-i", "anoisesrc=d=70:c=pink:r=48000", "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "copy", "-c:a", "aac", "-shortest", t("color.mkv"))
        return t("color.mkv"), color

    def destellos():
        # 15 s de destellos al principio (imagen normal e invertida cada 0,16 s, como la cabecera de Becker), en la
        # RAW y en el doblaje; al doblaje le faltan sus primeros 1,5 s (hay que añadírselos) y su audio no se parece
        # (se mide con la imagen)
        ffmpeg("-i", base, "-vf", r"negate=enable='lt(mod(t\,0.32)\,0.16)*lt(t\,15)'", "-c:v", "libx264",
               "-preset", "ultrafast", "-crf", "23", "-c:a", "copy", t("destellos_raw.mp4"))
        ffmpeg("-ss", "1.5", "-i", t("destellos_raw.mp4"), "-f", "lavfi", "-i", "anoisesrc=d=230:c=pink:r=48000",
               "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-c:a", "aac",
               "-shortest", t("destellos.mp4"))
        return t("destellos.mp4"), t("destellos_raw.mp4")

    def lateral_rota():
        # La pelu del señor Pan 3x02 (27-10-2026): la guía, en AAC y con el tono corregido, tenía la lateral (L-R)
        # estropeada y la mezcla intacta; el programa miraba solo la lateral, daba el sonido por «otro» y medía con la
        # imagen. Aquí, en la RAW y en el doblaje, la lateral es ruido (distinto en cada uno) y la mezcla, el sonido;
        # el del doblaje, además, estirado y vuelto a encoger (la onda no coincide: hace falta la envolvente)
        lado = lambda semilla: (f"anoisesrc=d=230:c=pink:r={sr}:a=0.2:s={semilla}[n];[m][n]amerge=inputs=2,"
                                "pan=stereo|c0=0.6*c0+c1|c1=0.6*c0-c1[a]")
        ffmpeg("-i", base, "-filter_complex", "[0:a]pan=mono|c0=0.5*c0+0.5*c1[m];" + lado(1), "-map", "0:v:0",
               "-map", "[a]", "-c:v", "copy", "-c:a", "flac", "-shortest", t("lateral_rota_raw.mkv"))
        ffmpeg("-i", base, "-filter_complex", f"[0:a]atempo={PAL:.10f},atempo={1 / PAL:.10f},"
               "pan=mono|c0=0.5*c0+0.5*c1[m];" + lado(2), "-map", "0:v:0", "-map", "[a]", "-c:v", "copy",
               "-c:a", "flac", "-shortest", t("lateral_rota.mkv"))
        return t("lateral_rota.mkv"), t("lateral_rota_raw.mkv")

    def guia_sin_imagen():
        # un doblaje con imagen, su castellano (aquí ruido) y la guía inglesa, que es el audio de la RAW: con la guía
        # encajando en todo el episodio no se leen los vídeos (27-10-2026; antes, más de la mitad del tiempo)
        ffmpeg("-i", base, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-metadata:s:a:0", "language=eng",
               t("guia_raw.mkv"))
        ffmpeg("-i", base, "-f", "lavfi", "-i", f"anoisesrc=d=230:c=pink:r={sr}:a=0.1", "-map", "0:v:0", "-map", "1:a:0",
               "-map", "0:a:0", "-c:v", "copy", "-c:a:0", "flac", "-c:a:1", "copy", "-metadata:s:a:0", "language=spa",
               "-metadata:s:a:1", "language=eng", "-shortest", t("guia.mkv"))
        return t("guia.mkv"), t("guia_raw.mkv")

    def guia_con_hueco(parcial=False):
        # (1.4.36, --imagen-parcial) la guía (el audio de la RAW) encaja en el 96 % del episodio, pero 22 s suyos (5:19-5:41
        # del doblaje) son ruido y al doblaje le faltan ahí 4 s de la RAW (5:30-5:34): ese trozo se mide con la imagen.
        # La RAW es la base seguida de otro vídeo (8:47: con la base repetida, el desfase inicial podría encajar en la
        # copia equivocada). Con --imagen-parcial solo se leen ese trozo y su margen, y el salto sale donde con los
        # vídeos enteros
        raw, dob = t("guia_hueco_raw.mkv"), t("guia_hueco.mkv")
        if not os.path.exists(dob):
            ffmpeg("-i", base, "-i", os.path.join(c, OTRO_DIALOGO), "-filter_complex",
                   "[0:v]scale=640:480,setsar=1,fps=25[v0];[1:v]scale=640:480,setsar=1,fps=25[v1];"
                   f"[0:a]aformat=sample_rates={sr}:channel_layouts=stereo[a0];"
                   f"[1:a]aformat=sample_rates={sr}:channel_layouts=stereo[a1];"
                   "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]", "-map", "[v]", "-map", "[a]", "-c:v", "libx264",
                   "-preset", "ultrafast", "-crf", "23", "-c:a", "flac", "-metadata:s:a:0", "language=eng", raw)
            ffmpeg("-i", raw, "-f", "lavfi", "-i", f"anoisesrc=d=600:c=pink:r={sr}:a=0.1", "-f", "lavfi", "-i",
                   f"anoisesrc=d=22:c=white:r={sr}:a=0.3:s=5", "-filter_complex",
                   "[0:v]trim=0:330,setpts=PTS-STARTPTS[v1];[0:v]trim=334,setpts=PTS-STARTPTS[v2];"
                   "[v1][v2]concat=n=2:v=1:a=0[v];[0:a]atrim=0:319,asetpts=N/SR/TB[g1];"
                   "[2:a]aformat=channel_layouts=stereo,asetpts=N/SR/TB[g2];[0:a]atrim=345,asetpts=N/SR/TB[g3];"
                   "[g1][g2][g3]concat=n=3:v=0:a=1[g];[1:a]aformat=channel_layouts=stereo[cas]",
                   "-map", "[v]", "-map", "[cas]", "-map", "[g]", "-c:v", "libx264", "-preset", "ultrafast", "-crf",
                   "23", "-c:a", "flac", "-metadata:s:a:0", "language=spa", "-metadata:s:a:1", "language=eng",
                   "-shortest", dob)
        return (dob, raw, ["--imagen-parcial"]) if parcial else (dob, raw)

    def guia_sin_idioma():
        # La pelu del señor Pan 3x14: la guía (el audio de la RAW, con el tono corregido) sin idioma y un castellano;
        # con la envolvente, una pista sin idioma no se daba nunca por versión original (y se medía con la imagen)
        ffmpeg("-i", base, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-metadata:s:a:0", "language=eng",
               t("guia_sin_idioma_raw.mkv"))
        ffmpeg("-i", base, "-f", "lavfi", "-i", f"anoisesrc=d=230:c=pink:r={sr}:a=0.1", "-filter_complex",
               f"[0:a]atempo={PAL:.10f},atempo={1 / PAL:.10f}[g]", "-map", "0:v:0", "-map", "1:a:0", "-map", "[g]",
               "-c:v", "copy", "-c:a", "flac", "-metadata:s:a:0", "language=spa", "-metadata:s:a:1", "language=und",
               "-shortest", t("guia_sin_idioma.mkv"))
        return t("guia_sin_idioma.mkv"), t("guia_sin_idioma_raw.mkv")

    def etiquetas_cambiadas():
        # la versión original (con el tono corregido) etiquetada «spa» y el doblaje (aquí ruido) «eng»: con la onda no se
        # veía que la «castellana» tiene los diálogos del original, y se habría muxeado inglés como castellano
        ffmpeg("-i", base, "-f", "lavfi", "-i", f"anoisesrc=d=230:c=pink:r={sr}:a=0.1", "-filter_complex",
               f"[0:a]atempo={PAL:.10f},atempo={1 / PAL:.10f}[g]", "-map", "0:v:0", "-map", "[g]", "-map", "1:a:0",
               "-c:v", "copy", "-c:a", "flac", "-metadata:s:a:0", "language=spa", "-metadata:s:a:1", "language=eng",
               "-shortest", t("etiquetas_cambiadas.mkv"))
        ffmpeg("-i", base, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-metadata:s:a:0", "language=eng",
               t("etiquetas_cambiadas_raw.mkv"))
        return t("etiquetas_cambiadas.mkv"), t("etiquetas_cambiadas_raw.mkv")

    def ruido():
        ffmpeg("-f", "lavfi", "-i", "anoisesrc=d=221:c=pink:r=48000", "-ac", "2", "-c:a", "flac", t("ruido.mka"))
        return t("ruido.mka"), base

    def desfasada_de_la_guia():
        # Diagnóstico asesinato S06 (02-11-2026): dentro del doblaje el castellano no iba a la par de la guía (de 0 a 180
        # ms, distinto en cada trozo) y, con la verificación hecha con la guía, salía «0,0 ms». Aquí el castellano (los
        # graves del audio de la RAW, con otra «voz» encima) va 150 ms tarde entre 1:00 y 2:30, con silencios en los dos
        # empalmes; la guía, a la par
        ffmpeg("-i", base, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-metadata:s:a:0", "language=eng",
               t("desf_raw.mkv"))
        ffmpeg("-i", base, "-f", "lavfi", "-i", f"anoisesrc=d=230:c=white:r={sr}:a=0.3:s=7", "-filter_complex",
               "[0:a]aformat=channel_layouts=stereo,lowpass=f=300,lowpass=f=300,asplit=3[a][b][c];"
               "[a]atrim=0:60,asetpts=PTS-STARTPTS[a1];[b]atrim=59.85:149.85,asetpts=PTS-STARTPTS[b1];"
               "[c]atrim=150,asetpts=PTS-STARTPTS[c1];[a1][b1][c1]concat=n=3:v=0:a=1[me];"
               "[1:a]bandpass=f=1200:width_type=h:w=2000,aformat=channel_layouts=stereo[v];"
               "[me][v]amix=inputs=2:normalize=0:duration=first,"
               "volume=0:enable='between(t,59.6,60.4)+between(t,149.6,150.4)'[cas]",
               "-map", "0:v:0", "-map", "[cas]", "-map", "0:a:0", "-c:v", "copy", "-c:a:0", "flac", "-c:a:1", "copy",
               "-metadata:s:a:0", "language=spa", "-metadata:s:a:1", "language=eng", "-shortest", t("desf.mkv"))
        return t("desf.mkv"), t("desf_raw.mkv")

    def trozo_corto_descolocado():
        # 8 s (1:40-1:48) puestos 1,5 s fuera de su sitio: demasiado corto para ser un desfase de la medida (pide unos
        # 10 s), así que se monta con el de al lado; la verificación solo contaba lo que encaja y salía bien. Ahora lo
        # busca más lejos y avisa, con la corrección a mano que lo arreglaría (1.4.5)
        ffmpeg("-i", base, "-filter_complex", "[0:a]asplit=3[a][b][c];[a]atrim=0:100,asetpts=PTS-STARTPTS[a1];"
               "[b]atrim=101.5:109.5,asetpts=PTS-STARTPTS[b1];[c]atrim=108,asetpts=PTS-STARTPTS[c1];"
               "[a1][b1][c1]concat=n=3:v=0:a=1[a]", "-map", "[a]", "-ac", "2", "-c:a", "flac", t("descolocado.mka"))
        return t("descolocado.mka"), base

    def sonido_desfasado_por_trozos():
        # medido con la imagen (aquí, a la fuerza): el sonido del doblaje va 120 ms tarde de su imagen entre 1:00 y 2:30.
        # Seguir al sonido solo ve partes de 0,2 s o más; el contraste lo corrige (1.4.5)
        ffmpeg("-i", base, "-f", "lavfi", "-i", f"anoisesrc=d=230:c=white:r={sr}:a=0.3:s=7", "-filter_complex",
               "[0:a]aformat=channel_layouts=stereo,lowpass=f=300,lowpass=f=300,asplit=3[a][b][c];"
               "[a]atrim=0:60,asetpts=PTS-STARTPTS[a1];[b]atrim=59.88:149.88,asetpts=PTS-STARTPTS[b1];"
               "[c]atrim=150,asetpts=PTS-STARTPTS[c1];[a1][b1][c1]concat=n=3:v=0:a=1[me];"
               "[1:a]bandpass=f=1200:width_type=h:w=2000,aformat=channel_layouts=stereo[v];"
               "[me][v]amix=inputs=2:normalize=0:duration=first,"
               "volume=0:enable='between(t,59.6,60.4)+between(t,149.6,150.4)'[cas]",
               "-map", "0:v:0", "-map", "[cas]", "-c:v", "copy", "-c:a", "flac", "-metadata:s:a:0", "language=spa",
               "-shortest", t("sonido_trozos.mkv"))
        return t("sonido_trozos.mkv"), base, ["--medir", "video"]

    def desfasada_tono():
        # lo mismo en un DVD PAL con el tono corregido (como La pelu del señor Pan): castellano y guía acelerados sin
        # cambiar el tono; la onda no coincide con el original y se contrasta con la envolvente de los graves
        desfasada_de_la_guia()
        ffmpeg("-i", t("desf.mkv"), "-filter_complex", f"[0:a:0]atempo={PAL:.10f}[c];[0:a:1]atempo={PAL:.10f}[g]",
               "-map", "[c]", "-map", "[g]", "-c:a", "flac", "-metadata:s:a:0", "language=spa",
               "-metadata:s:a:1", "language=eng", t("desf_tono.mka"))
        return t("desf_tono.mka"), t("desf_raw.mkv")

    def empalme_en_mono():
        # One Piece 1x01 de Netflix (04-11-2026, prueba de un compañero del usuario): la escena de después de la
        # cortinilla iba en mono; con la lateral, que ahí calla, el empalme del relleno caía 1 s tarde, ese segundo de
        # ambiente sonaba dos veces y la música de la cortinilla entraba a medias. Aquí, un original con lateral de
        # verdad (otro vídeo en ella) y 6 s en mono justo después de un hueco de 10 s que le falta al doblaje
        # (1:30-1:40); el doblaje, con un ruido lateral muy bajo que no es el del original (como el de un códec). Con la
        # 1.4.5 el corte iba en 1:35,40 y la verificación decía «0,0 ms»
        ffmpeg("-i", base, "-stream_loop", "-1", "-i", corto, "-filter_complex",
               f"[0:a]pan=mono|c0=0.5*c0+0.5*c1[m];[1:a]aresample={sr},pan=mono|c0=0.5*c0+0.5*c1,volume=0.7,"
               "volume=0:enable='between(t,100,106)'[s];[m][s]amerge=inputs=2,pan=stereo|c0=c0+c1|c1=c0-c1[a]",
               "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-c:a", "flac", "-shortest", t("mono_raw.mkv"))
        ffmpeg("-i", t("mono_raw.mkv"), "-f", "lavfi", "-i", f"anoisesrc=d=230:c=white:r={sr}:a=0.0001:s=3",
               "-filter_complex", "[0:a]asplit=2[a][b];[a]atrim=0:90,asetpts=PTS-STARTPTS[a1];[b]atrim=100,"
               "asetpts=PTS-STARTPTS[b1];[a1][b1]concat=n=2:v=0:a=1[d];[d][1:a]amerge=inputs=2,"
               "pan=stereo|c0=c0+c2|c1=c1-c2[a]", "-map", "[a]", "-c:a", "flac", "-shortest", t("mono.mka"))
        return t("mono.mka"), t("mono_raw.mkv")

    def estereo_otro_dialogo():
        # Lo de casi todos los doblajes de verdad (05-11-2026, tras la 1.4.6): estéreo con la misma música y efectos en
        # los dos y el diálogo en el centro, cada uno en su idioma. La lateral (L-R) lleva solo el fondo y encaja; la
        # mezcla (L+R) lleva el diálogo, distinto, y encaja poco. Los demás casos se fabrican con audios casi mono y se
        # miden con la mezcla, así que este es el que comprueba que medir también con la mezcla (1.4.6) no mueve nada
        # donde la lateral suena. Fondo: cuatro vídeos seguidos (sin bucles, que darían coincidencias cada vuelta), en
        # la lateral y algo en el centro. Al doblaje le sobran 2 s en el 1:00 y le faltan 8 s del 2:30 del original.
        # (asetpts=N/SR/TB: tiempos seguidos; sin él el doblaje salía con un salto de 40 ms en sus primeros paquetes, que
        # el motor lee como un reproductor, como un hueco, y el informe daba «recortados 40 ms»)
        fondo = [os.path.join(c, x) for x in FONDO]
        mezcla = "".join(f"[{i + 1}:a]aresample={sr},pan=mono|c0=0.5*c0+0.5*c1[f{i}];" for i in range(len(fondo))) + \
            "".join(f"[f{i}]" for i in range(len(fondo))) + f"concat=n={len(fondo)}:v=0:a=1[fondo];" + \
            f"[0:a]aresample={sr},pan=mono|c0=0.5*c0+0.5*c1[dlg];" + \
            "[dlg][fondo]amerge=inputs=2,pan=stereo|c0=0.6*c0+0.6*c1|c1=0.6*c0-0.2*c1,asetpts=N/SR/TB,atrim=0:221"
        entradas = [x for f in fondo for x in ("-i", f)]
        ffmpeg("-i", base, *entradas, "-filter_complex", mezcla + "[a]", "-map", "0:v:0", "-map", "[a]", "-c:v",
               "copy", "-c:a", "flac", "-shortest", t("dial_raw.mkv"))
        ffmpeg("-i", os.path.join(c, OTRO_DIALOGO), *entradas, "-filter_complex",
               mezcla + ",asplit=3[a][b][c];[a]atrim=0:60,asetpts=PTS-STARTPTS[a1];[b]atrim=58:150,asetpts=PTS-STARTPTS"
               "[b1];[c]atrim=158,asetpts=PTS-STARTPTS[c1];[a1][b1][c1]concat=n=3:v=0:a=1,asetpts=N/SR/TB[a]", "-map", "[a]",
               "-c:a", "flac", t("dial.mka"))
        return t("dial.mka"), t("dial_raw.mkv")

    def fondo_desplazado(nombre, voz_tambien, desplazado=True, callar=(), frases=False):
        # (1.4.12; El último superviviente / Man vs. Wild 1x02, 18-11-2026) en los primeros 2:33 del doblaje la música y
        # los efectos iban 2,35 y 1,43 s desplazados de su voz y de su imagen; medido con la lateral, el castellano salió
        # 2,35 s adelantado y sin su primera frase. Aquí, diálogo de verdad (Vaya Semanita) en el centro, con el tono
        # cambiado en el doblaje (otra voz, las frases a la par), y el fondo de estereo_otro_dialogo en la lateral; la
        # imagen, la de TVE en los dos. En el doblaje el fondo va 2 s tarde entre 0:02 y 1:10 (lo de 0:00-0:02, dos
        # veces). Con voz_tambien, la voz también: el sonido entero desplazado de su imagen, y ahí manda el audio
        fondo = [os.path.join(c, x) for x in FONDO]
        entradas = [x for f in fondo for x in ("-i", f)]
        f_ = "".join(f"[{i + 2}:a]aresample={sr},pan=mono|c0=0.5*c0+0.5*c1[f{i}];" for i in range(len(fondo))) + \
            "".join(f"[f{i}]" for i in range(len(fondo))) + f"concat=n={len(fondo)}:v=0:a=1,asetpts=N/SR/TB[fondo];"
        # (frases: la voz en frases de 3 s con 1,5 s de pausa, como una narración, en los dos; callar: trozos [(desde,
        # hasta)] sin la voz del doblaje)
        voz = lambda tono: (f"[1:a]aresample={sr},pan=mono|c0=0.5*c0+0.5*c1" +
                            (f",asetrate={sr}*1.06,aresample={sr},atempo={1 / 1.06:.6f}" if tono else "") +
                            ",atrim=0:221,asetpts=N/SR/TB" +
                            (r",volume=0:enable='gt(mod(t\,4.5)\,3)'" if frases else "") +
                            "".join(f",volume=0:enable='between(t,{c0},{c1})'" for c0, c1 in (callar if tono else ())) +
                            "[dlg];")
        raw = "frases_raw.mkv" if frases else "fondo_desplazado_raw.mkv"
        # (el fondo, en la lateral como en estereo_otro_dialogo, pero en el centro bajo, como en un doblaje de verdad: con
        # el 0,4 de aquel caso, la música de los dibujos tapaba la voz y voz_sonora marcaba el 2 % del tiempo, no el 23 %)
        formato = f"aformat=sample_fmts=fltp:sample_rates={sr}:channel_layouts=mono"
        mezclar = lambda d, f, o: (f"[{d}]{formato}[{d}_];[{f}]{formato}[{f}_];[{d}_][{f}_]amerge=inputs=2,"
                                   f"pan=stereo|c0=0.6*c0+0.45*c1|c1=0.6*c0-0.35*c1,atrim=0:221,asetpts=N/SR/TB[{o}]")
        desplazar = lambda x, o: (f"[{x}]asplit=3[{x}a][{x}b][{x}c];[{x}a]atrim=0:2,asetpts=N/SR/TB[{x}1];"
                                  f"[{x}b]atrim=0:68,asetpts=N/SR/TB[{x}2];[{x}c]atrim=70,asetpts=N/SR/TB[{x}3];"
                                  f"[{x}1][{x}2][{x}3]concat=n=3:v=0:a=1[{o}]")
        hecho = lambda filtro, salida: ffmpeg("-i", base, "-i", os.path.join(c, OTRO_DIALOGO), *entradas,
                                              "-filter_complex", filtro, "-map", "0:v:0", "-map", "[a]", "-c:v", "copy",
                                              "-c:a", "flac", "-shortest", salida)
        if not os.path.exists(t(raw)):
            hecho(f_ + voz(False) + mezclar("dlg", "fondo", "a"), t(raw))
        if not desplazado:          # (el doblaje sin desplazar nada: la misma mezcla con la voz en otro tono)
            hecho(f_ + voz(True) + mezclar("dlg", "fondo", "a"), t(nombre))
        elif voz_tambien:
            hecho(f_ + voz(True) + mezclar("dlg", "fondo", "m") + ";" + desplazar("m", "a"), t(nombre))
        else:
            hecho(f_ + voz(True) + desplazar("fondo", "fd") + ";" + mezclar("dlg", "fd", "a"), t(nombre))
        return t(nombre), t(raw)

    def hueco_imagen_desplazada():
        # (1.4.12; El último superviviente / Man vs. Wild 1x02, 8:57) un trozo sin coincidencias del audio se mide con la
        # imagen, pero su calibración solo admitía la imagen a menos de 80 ms del audio; allí iba 198 ms desplazada de su
        # sonido en todo el episodio, «la imagen no dice con claridad» y el salto se quedaba donde lo ponía el audio (5 s
        # antes, partiendo una frase). Aquí, 24 s de ruido en el sonido del doblaje (1:28-1:52), al doblaje le faltan 10 s
        # del original (1:40-1:50, cortados a mitad de plano) y su imagen va 0,2 s tarde en todo el vídeo: el trozo se
        # mide con los cambios de plano (con la calibración de antes, no), el salto va en el cambio de plano del montaje
        # (1:40,2 de su imagen, 1:40,0 de su sonido: la 1.4.11, tras corregirlo con el contenido de la imagen, cortaba en
        # 1:40,2) y en un solo corte (el audio ponía su salto en 1:28,4, antes de lo que pintaba la imagen, y quedaban 0,6 s
        # sueltos: dos cortes de más)
        ffmpeg("-i", base, "-f", "lavfi", "-i", f"anoisesrc=d=24:c=pink:r={sr}:a=0.3:s=11", "-filter_complex",
               "[0:v]trim=0:100,setpts=PTS-STARTPTS[v1];[0:v]trim=110,setpts=PTS-STARTPTS[v2];"
               "[v1][v2]concat=n=2:v=1:a=0[v];[0:a]atrim=0:88,asetpts=N/SR/TB[a1];"
               "[1:a]aformat=channel_layouts=stereo,asetpts=N/SR/TB[a2];[0:a]atrim=122,asetpts=N/SR/TB[a3];"
               "[a1][a2][a3]concat=n=3:v=0:a=1[a]", "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset",
               "ultrafast", "-crf", "23", "-c:a", "flac", t("hueco_a_la_par.mkv"))
        ffmpeg("-itsoffset", "0.2", "-i", t("hueco_a_la_par.mkv"), "-i", t("hueco_a_la_par.mkv"), "-map", "0:v:0",
               "-map", "1:a:0", "-c", "copy", t("hueco_desplazado.mkv"))
        return t("hueco_desplazado.mkv"), base

    def frase_en_relleno():
        # (1.4.12; El último superviviente 1x02, 9:10: el relleno con el original acababa con «I've abseiled into the...»
        # cortado contra el castellano; el usuario: «prefiero que no se corte la frase, en ambos idiomas, con preferencia
        # SIEMPRE en castellano») voz de verdad en los dos (Vaya Semanita en el centro, en frases de 3 s con 1,5 s de pausa;
        # en el doblaje, con otro tono) y el fondo en la lateral, como en fondo_desplazado; al doblaje, solo sonido, le
        # faltan 10 s en el 1:40, con frases que cruzan los dos empalmes (las de 1:39-1:42 y 1:48-1:51 del original). Con
        # el castellano hablando a los dos lados, lo del original que cruza cada borde del relleno va sin voz (su lateral)
        return falta_10s_en_1_40("frase_relleno")

    def falta_10s_en_1_40(nombre, callar=()):
        """El doblaje de frase_en_relleno (sin 1:40-1:50 del original), con la voz castellana callada en callar (s del
        original), y el original (frases_raw.mkv)."""
        _, raw = fondo_desplazado(nombre + "_base.mkv", False, False, callar, frases=True)
        ffmpeg("-i", t(nombre + "_base.mkv"), "-filter_complex",
               "[0:a]asplit=2[a][b];[a]atrim=0:100,asetpts=N/SR/TB[a1];[b]atrim=110,asetpts=N/SR/TB[b1];"
               "[a1][b1]concat=n=2:v=0:a=1,asetpts=N/SR/TB[o]", "-map", "[o]", "-c:a", "flac", t(nombre + ".mka"))
        return t(nombre + ".mka"), raw

    def frase_entera_relleno():
        # (1.4.12; El último superviviente 1x02, 9:29,8: el relleno acababa en «...to a river and», con el castellano
        # callado 7 s después; el usuario: «da tiempo de sobra para que diga la frase y lo empalmes con el castellano»)
        # lo de frase_en_relleno con la voz castellana callada a los dos lados del empalme (1:34,5-1:40 y 1:50-1:55,5 del
        # original): las dos frases del original que cruzan los bordes del relleno se oyen enteras (empieza antes y acaba
        # después, donde el castellano calla)
        return falta_10s_en_1_40("frase_entera_relleno", [(94.5, 100), (110, 115.5)])

    def forzados_de_la_vo():
        # (1.4.13) los forzados de lo que va en VO (--forzados-vo): al doblaje le faltan 10 s (1:40-1:50) en los que el
        # original dice una frase en inglés (la voz inglesa de Windows, con su sonido de fondo bajo); el relleno se
        # transcribe con Whisper y se traduce: un _forzados.srt con la frase en castellano en su sitio
        hablar_en_ingles(t("voz_en.wav"), "The river is far too deep to cross here. I will climb the hill and look "
                                          "for another way down.")
        ffmpeg("-i", base, "-i", t("voz_en.wav"), "-filter_complex",
               "[0:a]volume=0.15:enable='between(t,100,110)'[f];"
               f"[1:a]aresample={sr},aformat=channel_layouts=stereo,adelay=101500|101500,volume=2[v];"
               "[f][v]amix=inputs=2:normalize=0:duration=first[a]", "-map", "0:v:0", "-map", "[a]", "-c:v", "copy",
               "-c:a", "flac", "-shortest", t("vo_raw.mkv"))
        ffmpeg("-i", base, "-filter_complex", "[0:a]asplit=2[a][b];[a]atrim=0:100,asetpts=N/SR/TB[a1];"
               "[b]atrim=110,asetpts=N/SR/TB[b1];[a1][b1]concat=n=2:v=0:a=1[o]", "-map", "[o]", "-c:a", "flac",
               t("vo.mka"))
        return t("vo.mka"), t("vo_raw.mkv"), ["--forzados-vo", "small"]

    def empalme_ingles(nombre, castellano, hueco, segunda=None, fin_en=111.0, lateral=False):
        """(1.4.16; Invasion, 1997, Parte 2: 20 trozos de inglés «sin voz» y en los 20 la frase cabía antes de que hablara
        el castellano) al doblaje le faltan 10 s (1:40-1:50 del original); el original dice una frase en inglés (Zira) que
        cruza el final de ese hueco (acaba 1 s después) y el doblaje, una en castellano (Helena) que empieza `hueco` s
        después de donde acaba la inglesa en el resultado (negativo: antes). segunda: otra frase inglesa, 0,4 s después
        de la primera (la conversación sigue). Entre 1:35 y 1:58 del original, en vez del sonido de TVE (con su locutor,
        que Whisper oía aun bajado), el mismo ruido rosa en los dos: sin más voz cerca y con el corte medible. Con
        --cortes-whisper. fin_en: dónde acaba la frase inglesa (s del original; antes de 110, dentro del relleno).
        lateral: el fondo en la lateral y las voces en el centro (un estéreo de verdad: al original se le puede quitar
        la voz); si no, casi mono."""
        hablar_en_ingles(t("emp_en.wav"), "I think we should wait here until the storm has passed.")
        hablar_en_castellano(t(nombre + "_es.wav"), castellano)
        e0, e1 = voz_del_wav(t("emp_en.wav"))
        c0, _ = voz_del_wav(t(nombre + "_es.wav"))
        en_ms = int(round((fin_en - e1) * 1000))           # (la inglesa acaba en el 1:51 del original y del resultado)
        es_ms = int(round((fin_en + hueco - 10.0 - c0) * 1000))    # (en el tiempo del doblaje: 10 s menos)
        voz = f"aresample={sr},aformat=channel_layouts=stereo"
        fondo = (f"[0:a]aformat=channel_layouts=stereo,asplit=2[p0][q0];[p0]atrim=0:95,asetpts=N/SR/TB[p1];"
                 f"anoisesrc=d=23:c=pink:r={sr}:a=0.02:s=11,aformat=channel_layouts=stereo[ns];"
                 "[q0]atrim=118,asetpts=N/SR/TB[p3];[p1][ns][p3]concat=n=3:v=0:a=1"
                 + (",pan=stereo|c0=0.5*c0+0.5*c1|c1=-0.5*c0-0.5*c1" if lateral else ""))
        entradas = ["-i", base, "-i", t("emp_en.wav")]
        mezcla = f"{fondo}[f];[1:a]{voz},adelay={en_ms}|{en_ms},volume=2[v];"
        if segunda:
            hablar_en_ingles(t(nombre + "_en2.wav"), segunda)
            s0, _ = voz_del_wav(t(nombre + "_en2.wav"))
            en2_ms = int(round((111.4 - s0) * 1000))
            entradas += ["-i", t(nombre + "_en2.wav")]
            mezcla += (f"[2:a]{voz},adelay={en2_ms}|{en2_ms},volume=2[w];"
                       "[f][v][w]amix=inputs=3:normalize=0:duration=first[a]")
        else:
            mezcla += "[f][v]amix=inputs=2:normalize=0:duration=first[a]"
        ffmpeg(*entradas, "-filter_complex", mezcla, "-map", "0:v:0", "-map", "[a]", "-c:v", "copy",
               "-c:a", "flac", "-shortest", t(nombre + "_raw.mkv"))
        ffmpeg("-i", base, "-i", t(nombre + "_es.wav"), "-filter_complex",
               f"{fondo},asplit=2[a][b];[a]atrim=0:100,asetpts=N/SR/TB[a1];[b]atrim=110,asetpts=N/SR/TB[b1];"
               f"[a1][b1]concat=n=2:v=0:a=1[f];[1:a]{voz},adelay={es_ms}|{es_ms},volume=2[v];"
               "[f][v]amix=inputs=2:normalize=0:duration=first[o]", "-map", "[o]", "-c:a", "flac", t(nombre + ".mka"))
        return t(nombre + ".mka"), t(nombre + "_raw.mkv"), ["--cortes-whisper"]

    def forzados_traducidos(desde, hasta, palabras):
        """El _forzados.srt de forzados_de_la_vo: todos sus subtítulos entre desde y hasta (s) y, entre todos, las
        palabras (en minúscula)."""
        def f(r):
            ruta = t("forzados_vo_SYNC_forzados.srt")
            if not os.path.exists(ruta):
                return ["no sale el _forzados.srt"]
            texto_srt = open(ruta, encoding="utf-8-sig").read().replace("\r\n", "\n")
            subs = re.findall(r"(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)\n(.*?)\n\n", texto_srt, re.S)
            seg = lambda h, m, s, ms: int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
            fuera = [f"{seg(*x[:4]):.2f}-{seg(*x[4:8]):.2f}" for x in subs
                     if seg(*x[:4]) < desde or seg(*x[4:8]) > hasta]
            texto = " ".join(x[8] for x in subs).lower()
            faltan = [w for w in palabras if w not in texto]
            return ([f"subtítulos fuera de {desde}-{hasta} s: {fuera}"] if fuera else []) + \
                   ([f"no dice {faltan}: «{texto}»"] if faltan else []) + ([] if subs else ["el .srt está vacío"])
        return f

    def salida_estereo():
        # un castellano 5.1 en AC3 sin cortes: tal cual iría intacto, pero se ha pedido 2.0 a 224 kb/s (1.4.3)
        ffmpeg("-i", base, "-map", "0:a:0", "-ac", "6", "-c:a", "ac3", "-b:a", "448k", t("estereo.mka"))
        return t("estereo.mka"), base, ["--canales", "2.0", "--formato", "ac3", "--kbps", "224"]

    def salida_es(canales, codec, kbps):
        def f(r):
            ruta = t("salida_estereo_SYNC.mka")
            p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                "stream=codec_name,channels,bit_rate", "-of", "csv=p=0", ruta], capture_output=True,
                               text=True).stdout.strip()
            return [] if p == f"{codec},{canales},{kbps * 1000}" else [f"la salida es «{p}», se esperaba "
                                                                       f"{codec}, {canales} canales, {kbps} kb/s"]
        return f

    def rearmar(partes, salida, recorte=""):
        """Un vídeo con imagen y sonido hecho de trozos [(archivo, desde, hasta o None)] seguidos (a 640x480 y 25 fps,
        el sonido en FLAC estéreo a la tasa de la RAW), con los tiempos de cada archivo desde 0 (el vídeo base empieza en
        0,2 s) y, en el sonido, un ruido blanco de marca: así se distingue el doblaje colocado del relleno con el
        original (sin ella, un relleno con el original suena igual que el doblaje fabricado con su audio). recorte: un
        filtro crop de ffmpeg (con su coma) antes de escalar, como una emisión de TV que corta los bordes."""
        entradas = list(dict.fromkeys(e for e, _, _ in partes))
        f = ""
        for k, (e, a, b) in enumerate(partes):
            n = entradas.index(e)
            tr = f"start={a}" + (f":end={b}" if b is not None else "")
            f += (f"[{n}:v]setpts=PTS-STARTPTS,trim={tr},setpts=PTS-STARTPTS,{recorte}scale=640:480,setsar=1,fps=25,"
                  f"format=yuv420p[v{k}];[{n}:a]aresample={sr},asetpts=PTS-STARTPTS,atrim={tr},asetpts=PTS-STARTPTS,"
                  f"aformat=channel_layouts=stereo,volume=0.5[a{k}];")
        f += "".join(f"[v{k}][a{k}]" for k in range(len(partes))) + f"concat=n={len(partes)}:v=1:a=1[v][c];" + \
            f"anoisesrc=c=white:a=0.15:r={sr}:s=5,aformat=channel_layouts=stereo[r];" + \
            "[c][r]amix=inputs=2:normalize=0:duration=first[a]"
        ffmpeg(*[x for e in entradas for x in ("-i", e)], "-filter_complex", f, "-map", "[v]", "-map", "[a]",
               "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-c:a", "flac", salida)

    CAMBIADOS = [(base, 0, 60), (base, 90, 120), (base, 60, 90), (base, 120, None)]
    CABECERA = [(corto, 0, 12), (base, 30, 45), (base, 0, 30), (base, 45, None)]
    # (1.4.12) un avance antes de la pausa que solo tiene el doblaje: trozos de lo que viene después, con su imagen y su
    # sonido (El último superviviente / Man vs. Wild 1x02, 18-11-2026)
    AVANCE = [(base, 0, 90), (base, 120, 135), (base, 160, 175), (base, 90, None)]
    AVANCE_ESCENA = [(base, 0, 60), (base, 150, 180), (base, 60, None)]
    # (1.4.13) en medio, algo que el original no tiene, entre dos trozos que van en orden (El último superviviente 1x01)
    OTRO_EN_MEDIO = [(base, 0, 60), (corto, 0, 20), (base, 90, None)]

    def avance_doblaje():
        # medido con el audio, cada trozo del avance iba encima de su escena y, al volver el desfase atrás, el montaje
        # tomaba por castellano que sobraba el principio de la escena (en el episodio, 94 s quitados y 70 s del original
        # con su audio). Lo del avance no se coloca y la escena sale entera, con el doblaje. (Con trozos de 15 s el audio
        # no los coloca: el avance va con el tramo de antes y lo resuelve el recorte que no cabía en su hueco)
        rearmar(AVANCE, t("avance.mkv"))
        return t("avance.mkv"), base

    def avance_escena():
        # lo mismo con 30 s de una sola escena: el audio no los coloca (no busca tan lejos) y deja el borde del tramo 3,4 s
        # tarde; el recorte va justo en 1:00-1:30, con los bordes por el sonido (los dos trozos en el mismo sitio del
        # original, con imagen y sonido fabricados, en la prueba suelta «repeticiones»)
        rearmar(AVANCE_ESCENA, t("avance_escena.mkv"))
        return t("avance_escena.mkv"), base

    def cortes_whisper():
        # (1.4.13; El último superviviente 1x01, 21:03: el recorte quitaba de en medio de una frase a en medio de otra,
        # en respiros que la voz tomaba por pausas) lo de avance_escena con --cortes-whisper: tiene que salir igual y
        # con cada unión escuchada
        if not os.path.exists(t("avance_escena.mkv")):
            rearmar(AVANCE_ESCENA, t("avance_escena.mkv"))
        return t("avance_escena.mkv"), base, ["--cortes-whisper"]

    def bloques_cambiados():
        # Top Dog (15-11-2026): el doblaje tiene escenas en otro orden que el original, y hasta la 1.4.8 el bloque que
        # vuelve atrás se tomaba por castellano que sobra (se quitaban 401 s) y su sitio iba en inglés. Aquí, con su
        # imagen y su sonido, los trozos 1:00-1:30 y 1:30-2:00 del original cambiados de sitio; se mide con la imagen.
        # Tiene que salir todo con el doblaje, cada trozo en su sitio: los tres cortes como bloques en otro orden, sin
        # quitar ni añadir nada
        rearmar(CAMBIADOS, t("cambiados.mkv"))
        return t("cambiados.mkv"), base, ["--medir", "video"]

    def recorte_tv():
        # (1.4.13; El último superviviente 1x01: la emisión de TV corta arriba y abajo, el 86 % del alto del original)
        # lo de bloques_cambiados con la imagen del doblaje recortada así: se tiene que ver el recorte y comparar con el
        # original recortado igual, y salir lo mismo
        rearmar(CAMBIADOS, t("recorte_tv.mkv"), "crop=iw:ih*0.86,")
        return t("recorte_tv.mkv"), base, ["--medir", "video"]

    def cabecera_reeditada():
        # la cabecera de Top Dog: el doblaje empieza con algo que el original no tiene (sus propios créditos; aquí, 12 s
        # de otro vídeo) y luego trae los planos del principio en otro orden (aquí, 0:30-0:45 del original antes que
        # 0:00-0:30). Lo que no está en el original no se coloca (iba con el primer trozo, encima de otra escena) y el
        # resto va cada cosa en su sitio
        rearmar(CABECERA, t("cabecera.mkv"))
        return t("cabecera.mkv"), base, ["--medir", "video"]

    def otro_en_medio():
        # (1.4.13; El último superviviente 1x01, 18:06-18:32 del doblaje: la emisión de TV mete 26 s de unos rastreadores
        # con un portátil, que la versión original no tiene, en lugar de 32 s del original, entre dos trozos que van en
        # orden; iban con el de antes, con su castellano encima de otra escena) aquí, 20 s de otro vídeo en lugar de
        # 1:00-1:30 del original, medido con la imagen: lo de en medio no se coloca y su sitio va con el original
        rearmar(OTRO_EN_MEDIO, t("otro_en_medio.mkv"))
        return t("otro_en_medio.mkv"), base, ["--medir", "video"]

    def suena_como(nombre, doblaje, partes, minimo=0.95):
        """El audio sincronizado (nombre_SYNC.mka) es el doblaje fabricado (doblaje, hecho con rearmar de partes)
        colocado donde va cada trozo en el original (base), y el original donde el doblaje no lo tiene: en ventanas de
        1 s con sonido, la onda (a 8 kHz, en mono) se parece 0,9 o más con ±10 ms de margen en al menos `minimo` de
        ellas (con la marca del doblaje, un relleno con el original no llega)."""
        def f(r):
            if r["error"]:
                return []                       # (ya lo dice sin_error)
            import numpy as np
            dec = lambda ruta: np.frombuffer(subprocess.run(
                ["ffmpeg", "-v", "error", "-i", ruta, "-map", "0:a:0", "-ac", "1", "-ar", "8000", "-f", "f32le", "-"],
                capture_output=True).stdout, np.float32)
            x, y, z = dec(t(nombre + "_SYNC.mka")), dec(base).copy(), dec(t(doblaje))
            # (el resultado lleva delante el retraso de la pista del original: va a la par de su imagen)
            m = re.search(r"Retraso de la pista original aplicado al principio: (-?\d+) ms", r["texto"])
            x = x[int(round(int(m[1]) * 8)):] if m and int(m[1]) > 0 else x
            # lo que tiene que salir: el original, con lo del doblaje encima donde va cada trozo de base
            D = 0
            for e, a, b in partes:
                n = int(round((b - a) * 8000)) if b is not None else len(z) - D
                if e == base:
                    i0 = int(round(a * 8000))
                    k = min(n, len(y) - i0, len(z) - D)
                    y[i0:i0 + k] = z[D:D + k]
                D += n
            W, M, malas, total = 8000, 80, [], 0
            for i in range(M, min(len(x), len(y)) - W - M, W):
                a, b = x[i:i + W], y[i - M:i + W + M]
                if np.sqrt(np.mean(b[M:M + W] ** 2)) < 1e-3:
                    continue
                total += 1
                c = np.correlate(b, a, "valid") / (np.linalg.norm(a) * np.sqrt(np.convolve(b ** 2, np.ones(W), "valid"))
                                                   + 1e-9)
                if c.max() < 0.9:
                    malas.append(i / 8000)
            if not total or (total - len(malas)) / total < minimo:
                return [f"el resultado no es el doblaje colocado en su sitio en {len(malas)} de {total} s "
                        f"(desde {', '.join(f'{s:.0f}' for s in malas[:8])}{' ...' if len(malas) > 8 else ''} s)"]
            return []
        return f

    return [
        ("limpio", "el mismo audio: ni cortes ni nada que revisar", limpio,
         [sin_error, inicio(0, 5), cortes(0), verificacion(5), nada_que_revisar]),
        # (1.4.24, lo vio un compañero del usuario) con la limpieza del ruido VHS y sin cortes ni rellenos, el castellano
        # salía intacto, sin limpiar: la limpieza también obliga a recodificar
        ("limpiar_sin_cortes", "con la limpieza VHS y sin cortes, el castellano sale limpio, no intacto", limpio_vhs,
         [sin_error, cortes(0), contiene("se limpia el ruido VHS"), no_contiene("intacto, sin recodificar")]),
        ("desfase", "1,5 s tarde en todo el episodio", desfase,
         [sin_error, inicio(-1500, 10), cortes(0), nada_que_revisar, contiene("Voz contra voz: sin avisos")]),
        ("descolocada_tal_cual", "una frase 8 s antes (cambiada por el silencio de allí) con el castellano tal cual: "
         "voz contra voz avisa", descolocada_tal_cual,
         [sin_error, contiene("intacto, sin recodificar"), inicio(-1500, 10), cortes(0), avisa_descolocada(8.0)]),
        ("sobra_2s", "2 s repetidos en el 1:00: un recorte ahí", sobra,
         [sin_error, inicio(0, 10), un_corte(-2000, 40, 57, 63), nada_que_revisar]),
        # (el corte, justo en el empalme: hasta la 1.4.5 iba en 1:31,33 y se admitía de 1:28 a 1:32; 1 s sonaba dos
        # veces, y lo vio la comprobación de los empalmes)
        # (1.4.12: si una frase castellana cruza el empalme, el corte va donde empieza o acaba; aquí, 1:29,84, y el segundo
        # del original, media frase, en silencio: empalme_en)
        ("falta_1s", "le falta 1 s en el 1:30: un relleno ahí, con el corte en el empalme", falta,
         [sin_error, inicio(0, 10), cortes(1), empalme_en(90.0, 1000, 40, 0.15), nada_que_revisar]),
        ("otro_montaje", "a la RAW le faltan 3 s en seis sitios y al doblaje otros 3 s en otros seis: se sincroniza, "
                         "pero avisa (el primero) de que el doblaje es de otro montaje", otro_montaje,
         [sin_error, contiene("Otro montaje: el desfase va y vuelve"), contiene(" de castellano"),
          lambda r: [] if r["avisos"] and r["avisos"][0].startswith("[revisar] El doblaje parece de otro montaje") else
          [f"el primer aviso no es el de otro montaje: {r['avisos'][:2]}"]]),
        ("pal", "PAL, el tono subido", pal,
         [sin_error, contiene("4,3 %", "velocidad"), inicio(0, 15), cortes(0), nada_que_revisar]),
        ("pal_tono", "PAL con el tono corregido (se mide con la envolvente)", pal_tono,
         [sin_error, contiene("4,3 %", "velocidad"), contiene("tono corregido", "velocidad"), inicio(0, 25), cortes(0)]),
        ("otra_mezcla_24", "24 frente a 23,976 con otra mezcla (la onda no se parece): la velocidad, con la envolvente",
         otra_mezcla_24, [sin_error, contiene("0,1 %", "velocidad"), contiene("otra mezcla", "velocidad"), cortes(0),
                          nada_que_revisar]),
        ("corto_pal", "un vídeo de 1 min a velocidad PAL", corto_pal,
         [sin_error, contiene("4,3 %", "velocidad"), cortes(0)]),
        ("imagen_desplazada", "la imagen del doblaje 0,5 s desplazada de su sonido: se sigue al sonido", imagen_desplazada,
         [sin_error, contiene("imagen va +500 ms"), inicio(0, 5), cortes(0), nada_que_revisar]),
        ("escena_movida_audio", "medido con el audio, una escena puesta 1:50 antes vuelve a su sitio (sin quitarla ni "
                                "rellenar con el original)", escena_movida_audio,
         [sin_error, contiene("Escena en otro orden: 0:40"), contiene("va en 2:30"), cortes(0), verificacion(10)]),
        ("con_imagen", "sin audio que encaje: con la imagen, 3 s repetidos en el 1:03", con_imagen,
         [sin_error, contiene("Señal de análisis: vídeo"), un_corte(-3000, 80, 58, 68)]),
        ("color_raro", "un vídeo con los datos de color mal puestos se lee", color_raro,
         [sin_error, no_contiene("no se ha podido leer el vídeo"), contiene("Señal de análisis: vídeo")]),
        ("destellos", "15 s de destellos al principio: no cuentan, sin cortes ahí", destellos,
         [sin_error, contiene("Destellos"), inicio(1500, 60), cortes(0)]),
        ("lateral_rota", "la lateral de los dos audios estropeada y el mismo sonido: se mide con la mezcla, no con la "
                         "imagen", lateral_rota,
         [sin_error, contiene("Señal de análisis: mezcla L+R"), no_contiene("Señal de análisis: vídeo"), inicio(0, 25),
          cortes(0)]),
        ("guia_sin_imagen", "con una guía que encaja en todo el episodio no se leen los vídeos", guia_sin_imagen,
         [sin_error, contiene("guía: pista 2"), contiene("Comprobación con la imagen: no hace falta"),
          no_contiene("Leyendo los cambios de plano"), inicio(0, 5), cortes(0), no_contiene("NO va a la par")]),
        ("guia_con_hueco", "con la guía encajando en casi todo y 22 s sin coincidencias (al doblaje le faltan ahí 4 s), "
                           "ese trozo se mide con la imagen de los vídeos enteros", guia_con_hueco,
         [sin_error, contiene("guía: pista 2"), contiene("Leyendo los cambios de plano de los dos vídeos"),
          contiene("plano a plano con la imagen"), un_corte(4000, 60, 329.85, 330.15)]),
        ("guia_con_hueco_parcial", "lo mismo con --imagen-parcial: solo se lee ese trozo (con su margen) y el salto sale "
                                   "igual, plano a plano", lambda: guia_con_hueco(parcial=True),
         [sin_error, contiene("Imagen solo donde hace falta"), no_contiene("Leyendo los cambios de plano de los dos"),
          contiene("plano a plano con la imagen"), un_corte(4000, 60, 329.85, 330.15)]),
        ("guia_sin_idioma", "la guía sin idioma (y con el tono corregido) se reconoce por cómo suena", guia_sin_idioma,
         [sin_error, contiene("guía: pista 2"), no_contiene("Señal de análisis: vídeo"), inicio(0, 25), cortes(0),
          no_contiene("NO va a la par")]),
        ("etiquetas_cambiadas", "la versión original etiquetada como castellano: se ve por el audio", etiquetas_cambiadas,
         [sin_error, contiene("Las etiquetas de idioma no cuadran"), contiene("Se sincroniza la pista 2"),
          contiene("guía: pista 1"), inicio(0, 25), no_contiene("NO va a la par")]),
        ("desfasada_de_la_guia", "el castellano 150 ms tarde de su guía en un trozo: se contrasta con el original y se "
                                 "corrige, con los cortes en sus silencios", desfasada_de_la_guia,
         [sin_error, contiene("NO va a la par de la guía"), cortes_en([(60.0, -150), (150.0, 150)], 10, 1.0),
          verif_castellano(5), nada_que_revisar]),
        ("trozo_corto_descolocado", "8 s descolocados 1,5 s: la verificación lo ve y avisa con la corrección a mano",
         trozo_corto_descolocado,
         [sin_error, contiene("puede estar descolocado"), correccion_sugerida(100, 108, 1500, 40),
          contiene("ventanas encajan en su sitio")]),
        ("sonido_desfasado_por_trozos", "medido con la imagen, el sonido 120 ms tarde de ella en un trozo: el contraste "
                                        "lo corrige", sonido_desfasado_por_trozos,
         [sin_error, contiene("Señal de análisis: vídeo"), contiene("NO va a la par de su imagen"),
          cortes_en([(60.0, -120), (150.0, 120)], 15, 1.0), verif_castellano(5)]),
        ("desfasada_tono", "lo mismo con el tono corregido (PAL): se contrasta con la envolvente de los graves",
         desfasada_tono,
         [sin_error, contiene("NO va a la par de la guía"),
          cortes_en([(57.5, -144), (143.9, 144)], 10, 1.0), verif_castellano(5)]),
        ("empalme_en_mono", "un hueco de 10 s junto a una escena en mono (la lateral calla): el empalme del relleno se "
                            "busca también con la mezcla y va en su sitio", empalme_en_mono,
         [sin_error, contiene("Señal de análisis: lateral"), cortes(1), empalme_en(90.0, 10000, 40, 0.15),
          verificacion(5), nada_que_revisar]),
        ("estereo_otro_dialogo", "estéreo con la misma música y efectos y otro diálogo (un doblaje de verdad): se mide "
                                 "con la lateral, 2 s de más en el 1:00 y 8 s de menos en el 2:32, en su sitio",
         estereo_otro_dialogo,
         [sin_error, contiene("Señal de análisis: lateral"), inicio(0, 10), cortes(2), corte_cerca(60.0, -2000, 40, 3.0),
          corte_cerca(152.0, 8000, 40, 0.15), verificacion(5), nada_que_revisar]),
        ("musica_desplazada", "medido con el audio, la música y los efectos del doblaje 2 s desplazados de su voz y de su "
                              "imagen en un trozo: va con la voz, sin recortar el principio ni cortar",
         lambda: fondo_desplazado("musica_desplazada.mkv", False),
         [sin_error, contiene("Señal de análisis: lateral"), contiene("va con la imagen y la voz"), inicio(0, 50),
          cortes(0)]),
        ("sonido_desplazado", "lo contrario: el sonido entero del doblaje (la voz también) 2 s desplazado de su imagen en "
                              "un trozo: manda el audio", lambda: fondo_desplazado("sonido_desplazado.mkv", True),
         [sin_error, contiene("Señal de análisis: lateral"), no_contiene("va con la imagen y la voz"),
          contiene("se deja el del audio"), inicio(-2000, 40), corte_cerca(70.0, 2000, 40, 3.0)]),
        ("frase_en_relleno", "voz de verdad en los dos y 10 s de menos en el 1:40: el relleno, sin media frase del "
                             "original en sus bordes, y el corte sin partir la castellana", frase_en_relleno,
         [sin_error, contiene("Señal de análisis: lateral"), contiene("del original sin voz"),
          un_corte(10000, 40, 98.4, 101.6)]),
        ("frase_entera_relleno", "lo mismo con el castellano callado antes del empalme: la frase del original se oye "
                                 "entera, empezando el relleno antes", frase_entera_relleno,
         [sin_error, contiene("Señal de análisis: lateral"), contiene("se oye entera"), no_contiene("sin voz"),
          un_corte(10000, 40, 98.4, 101.6)]),
        ("forzados_vo", "10 s del original con una frase en inglés que no tiene el doblaje: con --forzados-vo, la "
                        "frase traducida en _forzados.srt, en su sitio", forzados_de_la_vo,
         [sin_error, un_corte(10000, 40, 99.6, 100.4), contiene("Forzados de la VO: "),
          contiene("subtítulos (Whisper small"), forzados_traducidos(100.0, 111.0, ["río", "colina"])]),
        ("empalme_cabe", "con Whisper, la frase inglesa que cruza el final del relleno acaba 0,7 s antes de que hable el "
                         "castellano: va entera (hasta la 1.4.15, sin voz: hacía falta 1 s más de silencio)",
         lambda: empalme_ingles("empalme_cabe", "Mañana saldremos temprano hacia el norte.", 0.7),
         [sin_error, un_corte(10000, 40, 99.6, 100.4), contiene("se oye entera"), no_contiene("sin voz")]),
        ("empalme_doblado", "lo mismo, pero el castellano dice justo después esa misma frase (su doblaje): no se alarga, "
                            "que se oiría dos veces",
         lambda: empalme_ingles("empalme_doblado", "Creo que deberíamos esperar aquí hasta que pase la tormenta.", 0.3),
         [sin_error, un_corte(10000, 40, 99.6, 100.4), contiene("dice lo mismo"), no_contiene("se oye entera")]),
        ("empalme_solape", "el castellano empieza 0,25 s antes de que acabe la frase inglesa: va entera, con su final por "
                           "debajo del castellano, bajando (el castellano en su sitio; el corte, donde empieza a hablar, "
                           "0,75 s después del hueco)",
         lambda: empalme_ingles("empalme_solape", "Mañana saldremos temprano hacia el norte.", -0.25),
         [sin_error, un_corte(10000, 40, 99.6, 100.8), contiene("por debajo del castellano"), no_contiene("sin voz")]),
        ("empalme_otra_frase", "la frase inglesa que cruza el final del relleno cabe, pero la siguiente («Yes, of course.») "
                               "acaba ya con el castellano hablando: solo va la primera; la otra no va por debajo (sería "
                               "la que dobla el castellano a la vez)",
         lambda: empalme_ingles("empalme_otra_frase", "Mañana saldremos temprano hacia el norte.", 0.7,
                                "Yes, of course."),
         [sin_error, un_corte(10000, 40, 99.6, 100.4), contiene("se oye entera"), no_contiene("frase más"),
          no_contiene("por debajo del castellano"), no_contiene("sin voz")]),
        ("empalme_repetido", "la frase inglesa acaba dentro del relleno, 1 s antes de que el castellano diga lo mismo "
                             "(su doblaje): va sin voz (su lateral), que se oiría dos veces (Invasion, 1997, Parte 2, "
                             "37:28)",
         lambda: empalme_ingles("empalme_repetido", "Creo que deberíamos esperar aquí hasta que pase la tormenta.", 1.0,
                                fin_en=109.4, lateral=True),
         [sin_error, un_corte(10000, 40, 99.6, 100.4), contiene("se oiría dos veces"),
          contiene("repite lo que dice el castellano"), no_contiene("se oye dos veces"), no_contiene("se oye entera")]),
        ("empalme_repetido_mono", "lo mismo casi en mono (al original no se le puede quitar solo la voz): se queda y se "
                                  "avisa para escucharlo",
         lambda: empalme_ingles("empalme_repetido_mono", "Creo que deberíamos esperar aquí hasta que pase la tormenta.",
                                1.0, fin_en=109.4),
         [sin_error, un_corte(10000, 40, 99.6, 100.4), contiene("no se le puede quitar la voz"),
          contiene("se oye dos veces"), no_contiene("repite lo que dice el castellano")]),
        ("hueco_imagen_desplazada", "24 s sin coincidencias del audio con 10 s de menos y la imagen 0,2 s desplazada de "
                                    "su sonido: la imagen pone el salto en su cambio de plano", hueco_imagen_desplazada,
         [sin_error, no_contiene("Señal de análisis: vídeo"), contiene("medido con los cambios de plano, el salto de "
                                                                       "+10000 ms"),
          contiene("ms desplazada de su sonido)"), contiene("plano a plano con la imagen, en"),
          un_corte(10000, 40, 99.85, 100.15)]),
        ("ruido", "un audio sin relación: error, sin inventarse nada", ruido,
         [error_con("apenas hay coincidencias")]),
        ("salida_estereo", "un 5.1 sin cortes, pedido en 2.0 a 224 kb/s: se recodifica así, no va intacto",
         salida_estereo,
         [sin_error, cortes(0), contiene("5.1 → 2.0"), contiene("pasado a 2.0 como se ha pedido; no había cortes"),
          no_contiene("intacto, sin recodificar"), salida_es(2, "ac3", 224)]),
        ("bloques_cambiados", "dos trozos del original cambiados de orden (con la imagen): sale el original tal cual, "
                              "sin quitar ni añadir nada", bloques_cambiados,
         [sin_error, contiene("Señal de análisis: vídeo"), contiene("bloque en otro orden"), cortes(0),
          no_contiene("Imagen: el doblaje es un recorte"), suena_como("bloques_cambiados", "cambiados.mkv", CAMBIADOS)]),
        ("recorte_tv", "lo mismo con la imagen del doblaje recortada arriba y abajo (una emisión de TV): se ve el "
                       "recorte y sale igual", recorte_tv,
         [sin_error, contiene("Señal de análisis: vídeo"), contiene("Imagen: el doblaje es un recorte"),
          contiene("bloque en otro orden"), cortes(0), suena_como("recorte_tv", "recorte_tv.mkv", CAMBIADOS)]),
        ("cabecera_reeditada", "12 s que el original no tiene y luego sus planos del principio en otro orden: lo que no "
                               "está no se coloca y el resto va en su sitio", cabecera_reeditada,
         [sin_error, contiene("Señal de análisis: vídeo"), suena_como("cabecera_reeditada", "cabecera.mkv", CABECERA)]),
        ("otro_en_medio", "20 s que el original no tiene en lugar de 30 s suyos, entre dos trozos en orden: no se "
                          "colocan y su sitio va con el original", otro_en_medio,
         [sin_error, contiene("Señal de análisis: vídeo"), contiene("Entre dos tramos en orden"),
          suena_como("otro_en_medio", "otro_en_medio.mkv", OTRO_EN_MEDIO)]),
        ("avance_doblaje", "medido con el audio, 30 s de avance (trozos de lo que viene después) que el original no "
                           "tiene: no se colocan y la escena sale entera, con el doblaje", avance_doblaje,
         [sin_error, no_contiene("Señal de análisis: vídeo"), contiene("no está en el original"),
          un_corte(-30000, 80, 104.5, 105.5), suena_como("avance_doblaje", "avance.mkv", AVANCE)]),
        ("avance_escena", "medido con el audio, 30 s de una escena de después que el original no tiene ahí, con el borde "
                          "del audio 3,4 s tarde: el recorte va justo ahí y la escena sale entera", avance_escena,
         [sin_error, contiene("no está en el original"), un_corte(-30000, 80, 74.5, 75.5),
          suena_como("avance_escena", "avance_escena.mkv", AVANCE_ESCENA)]),
        ("cortes_whisper", "lo mismo con --cortes-whisper: el recorte, donde acaban las frases según Whisper, y cada "
                           "unión del resultado escuchada con él", cortes_whisper,
         [sin_error, contiene("no está en el original"), contiene("Uniones revisadas con Whisper"),
          suena_como("cortes_whisper", "avance_escena.mkv", AVANCE_ESCENA)]),
    ]


def subs_principio(sd, np):
    """(1.4.26) La primera ventana de un subtítulo no podía buscar un desfase anterior al global (la búsqueda acababa en
    el principio del vídeo): con 3 s de más al minuto 1 en la otra versión, su primer minuto se llevaba los -3 s del
    resto. Voz sintética: la de los propios subtítulos, 10 min."""
    rng, t, iv_ref = np.random.default_rng(7), 1.0, []
    while t < 595:
        d = rng.uniform(1.0, 3.0)
        iv_ref.append((t, t + d))
        t += d + rng.uniform(0.5, 2.5)
    iv_ref = np.array(iv_ref)
    v = np.zeros(600 * sd.FR_VOZ, np.float32)
    for a, b in iv_ref:
        v[int(a * sd.FR_VOZ):int(b * sd.FR_VOZ)] = 1
    ref = dict(v=v, t0=0.0, escala=1.0)
    iv = iv_ref + np.where(iv_ref[:, :1] >= 60, 3.0, 0.0)     # la otra versión: desde el minuto 1, 3 s más tarde
    r = sd.medir_subtitulo(iv, {"original": ref})
    if r is None or r["identidad"]:
        return [f"no lo reconoce como de otra versión ({'sin medida' if r is None else 'dice que es de este'})"]
    a, L = sd.tramos_subtitulo(iv, ref, r)
    err = a * iv[:, 0] + L - iv_ref[:, 0]
    malos = np.flatnonzero(np.abs(err) > 0.3)
    return [f"{len(malos)} de {len(iv)} subtítulos a más de 0,3 s de su sitio (el primero, de {iv_ref[malos[0], 0]:.0f} s, "
            f"a {err[malos[0]]:+.2f} s)"] if len(malos) else []


def subs_trozo_desplazado(sd, np):
    """(1.4.26) Un subtítulo hecho para este vídeo salvo de 8 a 16 min, 0,45 s adelantado (Trailer Park Boys 2x02: 0,4 s
    de 7:42 a 16:12): se daba por bueno entero y no se tocaba. Lo desplazado vuelve a su sitio (±0,15 s) y lo demás
    queda exactamente igual. Voz sintética: la de los subtítulos, 22 min."""
    rng, t, iv_ref = np.random.default_rng(11), 1.0, []
    while t < 1315:
        d = rng.uniform(1.0, 3.0)
        iv_ref.append((t, t + d))
        t += d + rng.uniform(0.5, 2.5)
    iv_ref = np.array(iv_ref)
    v = np.zeros(1320 * sd.FR_VOZ, np.float32)
    for a, b in iv_ref:
        v[int(a * sd.FR_VOZ):int(b * sd.FR_VOZ)] = 1
    refs = {"original": dict(v=v, t0=0.0, escala=1.0)}
    mover = (iv_ref[:, 0] >= 480) & (iv_ref[:, 0] < 960)
    iv = iv_ref - np.where(mover, 0.45, 0.0)[:, None]
    with tempfile.TemporaryDirectory() as d:
        srt = os.path.join(d, "s.srt")
        escribir_srt_prueba(srt, [(s, e, f"línea {i}") for i, (s, e) in enumerate(iv)])
        mapa = dict(pre=0.0, k=0.0, L=[0.0], inicios=[0.0], fines=[1e12], vel=[1, 1])
        datos, _, informe, _ = sd.preparar_subtitulo(srt, mapa, refs, 0.0, "original", "s.srt", duracion=1320)
        with open(srt, "wb") as fh:
            fh.write(datos)
        sale = leer_srt_prueba(srt)
    if len(sale) != len(iv_ref):
        return [f"salen {len(sale)} subtítulos de {len(iv_ref)}"]
    err = np.array([s for s, _, _ in sale]) - iv_ref[:, 0]
    fallos = []
    if np.abs(err[mover]).max() > 0.15:
        fallos.append(f"lo desplazado sigue a {np.median(err[mover]):+.2f} s (peor {np.abs(err[mover]).max():.2f}); "
                      f"{informe}")
    if np.abs(err[~mover]).max() > 0.002:
        fallos.append(f"lo que estaba bien se ha movido hasta {np.abs(err[~mover]).max():.2f} s")
    return fallos


def subs_empate_tramos(sd, np):
    """(1.4.34; Roswell 1x01: un .srt de 23,976 en una RAW PAL con voz rusa en off) Entre dos conversiones que encajan
    casi igual con la voz, la de menos tramos: 25/23,976 de una pieza encajaba 0,6032 y 25/24 en 4 tramos 0,6033, y
    ganaba la de los escalones (dentro de cada tramo se iba hasta 0,4 s). Si la de los tramos encaja claramente mejor,
    sigue ganando ella. Con lo que encaja cada una fijado (la voz real no se puede fabricar)."""
    from fractions import Fraction
    iv = np.array([(t, t + 2.0) for t in np.arange(10.0, 2400.0, 5.0)])
    ref = dict(v=np.zeros(2500 * sd.FR_VOZ, np.float32), t0=0.0, escala=1.0)
    escalones = np.where(iv[:, 0] < 600, 0.08, np.where(iv[:, 0] < 1300, -0.58, np.where(iv[:, 0] < 2000, -1.2, -1.85)))
    opciones = {0.959041: (0.959041, np.full(len(iv), 0.37)), 0.96: (0.96, escalones)}
    r = dict(a=Fraction(960, 1001), alternativas=[dict(a=Fraction(24, 25))])
    antes, fallos = (sd.tramos_velocidad, sd.encaje), []

    def de_cual(ini):
        return next(k for k, (a, L) in opciones.items() if np.allclose(ini, a * iv[:, 0] + L))
    try:
        sd.tramos_velocidad = lambda iv_, ref_, x: opciones[round(float(x["a"]), 6)]
        for nombre, notas, esperado in (("casi igual", {0.959041: 0.6032, 0.96: 0.6033}, 0.959041),
                                        ("la de los tramos, claramente mejor", {0.959041: 0.60, 0.96: 0.65}, 0.96)):
            sd.encaje = lambda ref_, ini, fin, margen=5.0, notas=notas: notas[de_cual(ini)]
            a, _ = sd.tramos_subtitulo(iv, ref, r)
            if round(a, 6) != esperado:
                fallos.append(f"{nombre}: gana {a} (tendría que ganar {esperado})")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    finally:
        sd.tramos_velocidad, sd.encaje = antes
    return fallos


def subs_voz_predeterminada(sd, np):
    """(1.4.34; Roswell 1x01: el .srt, con la voz rusa en off de la RAW, quedaba 0,13 s tarde del castellano) En «solo
    subtítulos» se prefiere la voz de la pista predeterminada si encaja casi como la otra; si no encaja, la otra.
    Voces sintéticas de 10 min (la doblada a su tiempo; la voz en off, 0,4 s tarde y más larga) con un .srt de 23,976,
    y un MKV fabricado con el ruso primero y el castellano predeterminado."""
    rng, t, iv_ref = np.random.default_rng(3), 2.0, []
    while t < 590:
        d = rng.uniform(1.0, 3.0)
        iv_ref.append((t, t + d))
        t += d + rng.uniform(0.5, 2.5)
    iv_ref = np.array(iv_ref)
    doblada, en_off = np.zeros(600 * sd.FR_VOZ, np.float32), np.zeros(600 * sd.FR_VOZ, np.float32)
    for a, b in iv_ref:
        doblada[int(a * sd.FR_VOZ):int(b * sd.FR_VOZ)] = 1
        en_off[int((a + 0.4) * sd.FR_VOZ):int((b + 0.9) * sd.FR_VOZ)] = 1
    ruido = rng.uniform(0, 1, 600 * sd.FR_VOZ).astype(np.float32)
    iv = iv_ref * 25025 / 24000 + 0.3
    fallos = []
    for nombre, voz_doblada, esperada in (("las dos encajan", doblada, "doblada"),
                                          ("la doblada no encaja", ruido, "en off")):
        refs = {"doblada": dict(v=voz_doblada, t0=0.0, escala=1.0), "en off": dict(v=en_off, t0=0.0, escala=1.0)}
        try:
            r = sd.medir_subtitulo(iv, refs, preferida="doblada")
        except Exception as e:
            fallos.append(f"{nombre}: revienta ({type(e).__name__}: {e})")
            continue
        if r is None or r["ref"] != esperada:
            fallos.append(f"{nombre}: elige {None if r is None else r['ref']} (tendría que ser la {esperada})")
        elif esperada == "doblada":
            a, L = sd.tramos_subtitulo(iv, refs["doblada"], r)
            err = np.median(np.abs(a * iv[:, 0] + L - iv_ref[:, 0]))
            if err > 0.1:
                fallos.append(f"{nombre}: los subtítulos quedan a {err:.2f} s de la voz doblada")
    # la predeterminada del vídeo es la que se prefiere (y si todas lo son, ninguna)
    with tempfile.TemporaryDirectory(prefix="voz_pred_") as d:
        srt = os.path.join(d, "s.srt")
        escribir_srt_prueba(srt, [(1.0, 2.0, "Hola")])
        for nombre, disp, pref_esperada in (("el castellano predeterminado", ["0", "default"], "vídeo (spa)"),
                                            ("las dos predeterminadas", ["default", "default"], None)):
            mkv = os.path.join(d, f"v{len(disp[0])}.mkv")
            hecho = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=25:d=3",
                                    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-f", "lavfi", "-i",
                                    "anullsrc=r=48000:cl=stereo", "-t", "3", "-map", "0:v", "-map", "1:a", "-map", "2:a",
                                    "-c:v", "mpeg4", "-c:a", "flac", "-metadata:s:a:0", "language=rus",
                                    "-metadata:s:a:1", "language=spa", "-disposition:a:0", disp[0],
                                    "-disposition:a:1", disp[1], mkv], capture_output=True).returncode
            if hecho:
                fallos.append(f"{nombre}: no se pudo fabricar el vídeo")
                continue
            visto, antes = {}, sd.preparar_subtitulo

            def falso(src, mapa, refs, t_audio, defecto, nombre_s, datos=None, duracion=None, preferida=None,
                      voces_res=None):
                visto.update(claves=list(refs), preferida=preferida)
                return b"", 0, [], []
            try:
                sd.preparar_subtitulo = falso
                sd.sincronizar_subtitulos(mkv, srt, os.path.join(d, f"sale{len(disp[0])}.srt"), p=lambda *_: None)
            except Exception as e:
                fallos.append(f"{nombre}: revienta ({type(e).__name__}: {e})")
            finally:
                sd.preparar_subtitulo = antes
            if visto.get("preferida") != pref_esperada or set(visto.get("claves") or []) != {"vídeo (rus)", "vídeo (spa)"}:
                fallos.append(f"{nombre}: compara con {visto.get('claves')} prefiriendo {visto.get('preferida')} "
                              f"(tendría que preferir {pref_esperada})")
    return fallos


def dependencias_descarga():
    """(1.4.35; un compañero del usuario borró scipy sin querer: la ventana decía «Pulsa Descargar lo que falta» y el
    botón no hacía nada) [(nombre, qué, fallos)]: sin scipy (o con su carpeta vacía) se ofrece descargarlo al abrir;
    el botón instala los módulos que falten y ffmpeg; ffmpeg se baja primero de GitHub (gyan.dev iba a 53 KB/s) y una
    fuente lenta deja paso a la siguiente. Sin red: la API, las descargas y los módulos que faltan son de mentira."""
    import hashlib, io, types, zipfile
    out = []
    # 1) al abrir, en otro proceso: scipy oculto, o solo su carpeta vacía (un borrado a medias)
    codigo = r"""
import importlib.machinery as m, json, os, sys
original = m.PathFinder.find_spec
vacia = os.environ.get("CARPETA_VACIA")
def buscar(cls, nombre, path=None, target=None):
    if nombre == "scipy":
        return original(nombre, [vacia] if vacia else [], target)
    if nombre.startswith("scipy."):
        return None
    return original(nombre, path, target)
if os.environ.get("OCULTAR_SCIPY"):
    m.PathFinder.find_spec = classmethod(buscar)
sys.argv = ["x"]
import Sincronizar_Doblaje_Gui as gui
print(json.dumps({"motor": gui.sd is not None, "error": gui.ERROR_IMPORT, "scipy": gui.check_module("scipy")["found"]}))
"""
    fallos = []
    vacia = tempfile.mkdtemp(prefix="sin_scipy_")
    os.makedirs(os.path.join(vacia, "scipy"))
    for caso, entorno, esperado in (("con scipy", {}, (True, True)),
                                    ("sin scipy", {"OCULTAR_SCIPY": "1"}, (False, False)),
                                    ("con la carpeta de scipy vacía", {"OCULTAR_SCIPY": "1", "CARPETA_VACIA": vacia},
                                     (False, False))):
        try:
            proc = subprocess.run([sys.executable, "-c", codigo], cwd=AQUI, capture_output=True, text=True,
                                  timeout=120, env=dict(os.environ, SINCRO_GUI_RELANZADA="1", **entorno))
            r = json.loads(proc.stdout.strip().splitlines()[-1])
            if (r["motor"], r["scipy"]) != esperado:
                fallos.append(f"{caso}: abre la ventana normal {r['motor']} (esperado {esperado[0]}), "
                              f"scipy instalado {r['scipy']} (esperado {esperado[1]})")
        except Exception as e:
            fallos.append(f"{caso}: revienta ({type(e).__name__}: {e}) {locals().get('proc') and proc.stderr[-300:]}")
    shutil.rmtree(vacia, ignore_errors=True)
    out.append(("deps_sin_scipy", "sin scipy, o con su carpeta vacía, al abrir se ofrece descargarlo (no se abre la "
                "ventana sin poder analizar)", fallos))
    # 2) «Descargar lo que falta»: qué instala, según lo que falte y con qué Python va la ventana
    fallos = []
    try:
        sys.path.insert(0, AQUI)
        import Sincronizar_Doblaje_Gui as gui
        antes = (gui.ffmpeg_disponible, gui.con_el_venv, gui.tk.Toplevel, gui.Instalador)
        hay = lambda: {"found": True, "version": "1"}
        todo = {"numpy": hay(), "scipy": hay(), "tkinterdnd2": hay()}
        for caso, estados, ffmpeg, venv, modulos_esp, ffmpeg_esp in (
                ("falta scipy", dict(todo, scipy={"found": False}), True, True, ["scipy"], False),
                ("no falta nada", todo, True, True, [], False),
                ("falta ffmpeg", todo, False, True, [], True),
                ("falta tkinterdnd2 (opcional)", dict(todo, tkinterdnd2={"found": False}), True, True,
                 ["tkinterdnd2"], False),
                ("numpy viejo, la ventana va con el .venv", dict(todo, numpy={"found": False, "viejo": True}), True,
                 True, [], False),
                ("numpy viejo, la ventana va con otro Python", dict(todo, numpy={"found": False, "viejo": True}),
                 True, False, ["numpy"], False),
                ("faltan scipy y ffmpeg", dict(todo, scipy={"found": False}), False, True, ["scipy"], True)):
            tareas = []

            class Nada:
                def __getattr__(self, nombre):
                    return lambda *a, **k: 0
            a = types.SimpleNamespace(dependency_status=estados, master=Nada(), _get_palette=lambda: {},
                                      _show_info=lambda *x: tareas.append("nada que descargar"))
            for nombre in ("_modulos_por_instalar", "_hay_que_descargar", "_offer_downloads"):
                setattr(a, nombre, getattr(gui.App, nombre).__get__(a))
            gui.ffmpeg_disponible, gui.con_el_venv = (lambda f=ffmpeg: f), (lambda v=venv: v)
            gui.tk.Toplevel = lambda *x, **k: Nada()
            gui.Instalador = lambda ventana, mensaje, ts, *x: tareas.extend(f for _, f in ts)
            try:
                a._offer_downloads()
            finally:
                gui.ffmpeg_disponible, gui.con_el_venv, gui.tk.Toplevel, gui.Instalador = antes
            esperadas = ([gui.instalar_modulos] if modulos_esp else []) + ([gui.instalar_ffmpeg] if ffmpeg_esp else [])
            if tareas != (esperadas or ["nada que descargar"]):
                fallos.append(f"{caso}: hace {[getattr(t, '__name__', t) for t in tareas]}")
            gui.ffmpeg_disponible, gui.con_el_venv = (lambda f=ffmpeg: f), (lambda v=venv: v)
            try:
                if a._modulos_por_instalar() != modulos_esp or a._hay_que_descargar() != bool(esperadas):
                    fallos.append(f"{caso}: módulos {a._modulos_por_instalar()}, botón activo {a._hay_que_descargar()}")
            finally:
                gui.ffmpeg_disponible, gui.con_el_venv = antes[:2]
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("deps_boton_descargar", "«Descargar lo que falta» instala los módulos que faltan (en el .venv) y "
                "ffmpeg; si no falta nada, lo dice", fallos))
    # 3) ffmpeg: primero GitHub (con la suma de su API); si falla o va lenta, gyan.dev
    fallos = []
    try:
        import Sincronizar_Doblaje_Gui as gui
        mem = io.BytesIO()
        with zipfile.ZipFile(mem, "w") as z:
            z.writestr("ffmpeg-9.1-essentials_build/bin/ffmpeg.exe", b"ffmpeg de prueba")
            z.writestr("ffmpeg-9.1-essentials_build/bin/ffprobe.exe", b"ffprobe de prueba")
        zip_bytes = mem.getvalue()
        suma = hashlib.sha256(zip_bytes).hexdigest()
        api = json.dumps({"assets": [
            {"name": "ffmpeg-9.1-essentials_build.7z", "digest": "sha256:" + "0" * 64,
             "browser_download_url": "https://github.com/x/ffmpeg-9.1-essentials_build.7z"},
            {"name": "ffmpeg-9.1-essentials_build.zip", "digest": "sha256:" + suma,
             "browser_download_url": "https://github.com/x/ffmpeg-9.1-essentials_build.zip"}]}).encode()
        gyan, gyan_sumas = gui.FUENTES_FFMPEG[0]

        class Respuesta(io.BytesIO):
            def __init__(self, datos, total=None, lenta=False):
                super().__init__(datos)
                self.headers = {"Content-Length": str(total or len(datos))}
                self.lenta = lenta

            def read(self, n=-1):
                if self.lenta:
                    reloj[0] += 25.0            # cada MB, 25 s: tardaría mucho más de 10 min
                return super().read(n)
        reloj = [0.0]
        for caso, github_falla, github_lenta, usa_esp in (
                ("GitHub va bien", False, False, "github"), ("la API de GitHub falla", True, False, "gyan"),
                ("GitHub va lentísimo", False, True, "gyan")):
            pedidas = []

            def abrir(url, timeout=60, gf=github_falla, gl=github_lenta):
                pedidas.append(url)
                if url == gui.GITHUB_GYAN:
                    if gf:
                        raise OSError("sin respuesta")
                    return Respuesta(api)
                if url.startswith("https://github.com/x/"):
                    return Respuesta(zip_bytes[:1 << 20], total=113 << 20, lenta=True) if gl else Respuesta(zip_bytes)
                if url == gyan_sumas:
                    return Respuesta(suma.encode())
                if url == gyan:
                    return Respuesta(zip_bytes)
                raise OSError(f"no debería pedir {url}")
            destino = tempfile.mkdtemp(prefix="ffmpeg_prueba_")
            antes = (gui._abrir_url, gui.FFMPEG_LOCAL, time.monotonic, os.environ.get("PATH", ""))
            gui._abrir_url, gui.FFMPEG_LOCAL = abrir, destino
            time.monotonic = lambda: reloj[0]
            try:
                gui.instalar_ffmpeg(lambda m: None, lambda h, t: None)
                bajado = [u for u in pedidas if u.endswith(".zip")]
                if usa_esp == "github" and bajado != ["https://github.com/x/ffmpeg-9.1-essentials_build.zip"]:
                    fallos.append(f"{caso}: baja {bajado}")
                if usa_esp == "gyan" and bajado[-1:] != [gyan]:
                    fallos.append(f"{caso}: baja {bajado}")
                if sorted(os.listdir(destino)) != ["ffmpeg.exe", "ffprobe.exe"]:
                    fallos.append(f"{caso}: deja {sorted(os.listdir(destino))}")
            except Exception as e:
                fallos.append(f"{caso}: revienta ({type(e).__name__}: {e}); pide {pedidas}")
            finally:
                gui._abrir_url, gui.FFMPEG_LOCAL, time.monotonic = antes[:3]
                os.environ["PATH"] = antes[3]
                shutil.rmtree(destino, ignore_errors=True)
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("deps_fuentes_ffmpeg", "ffmpeg se baja primero de GitHub (suma de su API); si falla o va lentísimo, "
                "de gyan.dev", fallos))
    # 4) (1.4.35; un compañero: «el scroll en la ventana principal, cuando está por el medio, no funciona») encima de una
    # lista con su propia barra, la rueda la desplaza mientras pueda y, si no, sigue con la página; y las tres (episodios,
    # cortes, registro) la tienen enganchada
    fallos = []
    try:
        import Sincronizar_Doblaje_Gui as gui
        for caso, vista, delta, lista_esp, pagina_esp in (
                ("lista corta, rueda abajo", (0.0, 1.0), -120, 0, 1), ("lista corta, rueda arriba", (0.0, 1.0), 120, 0, -1),
                ("lista larga arriba del todo, rueda abajo", (0.0, 0.5), -120, 1, 0),
                ("lista larga abajo del todo, rueda abajo", (0.5, 1.0), -120, 0, 1),
                ("lista larga arriba del todo, rueda arriba", (0.0, 0.5), 120, 0, -1),
                ("lista larga por el medio, rueda arriba", (0.2, 0.7), 120, -1, 0)):
            movido = {"lista": 0, "página": 0}
            w = types.SimpleNamespace(yview=lambda v=vista: v,
                                      yview_scroll=lambda n, u: movido.__setitem__("lista", movido["lista"] + n))
            a = types.SimpleNamespace(canvas=types.SimpleNamespace(
                yview_scroll=lambda n, u: movido.__setitem__("página", movido["página"] + n)))
            r = gui.App._rueda_interior(a, types.SimpleNamespace(widget=w, delta=delta))
            if (movido["lista"], movido["página"]) != (lista_esp, pagina_esp) or r != "break":
                fallos.append(f"{caso}: lista {movido['lista']}, página {movido['página']}, devuelve {r}")
        codigo = r"""
import json, sys
sys.argv = ["x"]
import Sincronizar_Doblaje_Gui as gui
gui.actualizador = None
root = gui.tk.Tk()
root.withdraw()
app = gui.App(root, dnd=False)
print(json.dumps({n: bool(getattr(app, n).bind("<MouseWheel>")) for n in ("tree", "cortes_tree", "log_text")}))
root.destroy()
"""
        proc = subprocess.run([sys.executable, "-c", codigo], cwd=AQUI, capture_output=True, text=True, timeout=120,
                              env=dict(os.environ, SINCRO_GUI_RELANZADA="1"))
        enganchadas = json.loads(proc.stdout.strip().splitlines()[-1])
        if not all(enganchadas.values()):
            fallos.append(f"sin la rueda enganchada: {[n for n, v in enganchadas.items() if not v]}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("rueda_encadenada", "encima de una lista con su barra, la rueda la desplaza mientras pueda y luego "
                "sigue con la página", fallos))
    return out


def imagen_parcial_sueltas():
    """(1.4.36, --imagen-parcial; El increíble Hulk 2x01: la RAW en HEVC de 10 bits tardó 24 de los 40 min en leerse
    entera por un hueco de la guía) [(nombre, qué, fallos)]: leer solo unos trozos de un vídeo da en ellos los mismos
    cambios de plano (y las mismas miniaturas) que leerlo entero; los trozos se juntan bien; y lo que se lee para
    confirmar el contraste son sus trozos débiles y un poco de los firmes de al lado."""
    sys.path.insert(0, AQUI)
    import numpy as np
    import sincronizar_doblaje as sd
    out, fallos = [], []
    try:
        with tempfile.TemporaryDirectory(prefix="imagen_parcial_") as d:
            v = os.path.join(d, "cortes.mkv")
            # 60 s a 25 fps: un plano de otro color cada 3,7 s, con ruido para que haya algo de movimiento
            bordes = [0.0] + [round(x, 1) for x in np.arange(3.7, 60, 3.7)] + [60.0]
            colores = ["red", "blue", "green", "yellow", "white", "purple", "orange", "cyan", "gray", "pink", "brown",
                       "navy", "olive", "teal", "maroon", "lime", "silver"]
            grafo = "".join(f"color=c={colores[i % len(colores)]}:s=320x240:r=25:d={b - a:.3f}[c{i}];"
                            for i, (a, b) in enumerate(zip(bordes, bordes[1:])))
            grafo += "".join(f"[c{i}]" for i in range(len(bordes) - 1)) + \
                f"concat=n={len(bordes) - 1}:v=1:a=0,noise=alls=20:allf=t[v]"
            subprocess.run(["ffmpeg", "-v", "error", "-filter_complex", grafo, "-map", "[v]", "-c:v", "mpeg4", "-q:v",
                            "4", "-g", "50", "-y", v], check=True, capture_output=True)
            idx = sd.pista_video(v)
            m_e, m_p = os.path.join(d, "entero.gris"), os.path.join(d, "trozos.gris")
            _, t_e, s_e = sd.cortes_video(v, idx, 0.0, "cpu", lambda *a: None, miniaturas=m_e)
            _, t_p, s_p = sd.cortes_video(v, idx, 0.0, "cpu", lambda *a: None, miniaturas=m_p,
                                          trozos=[(10.0, 25.0), (40.0, 55.0)])
            dentro = lambda t: [round(float(x), 3) for x in t if 10.2 < x < 24.8 or 40.2 < x < 54.8]
            if not dentro(t_e[s_e > 0.5]) or dentro(t_e[s_e > 0.5]) != dentro(t_p[s_p > 0.5]):
                fallos.append(f"cambios de plano en los trozos: enteros {dentro(t_e[s_e > 0.5])}, "
                              f"por trozos {dentro(t_p[s_p > 0.5])}")
            if not len(t_p) or t_p.min() < 9.5 or t_p.max() > 55.5:
                fallos.append("lee fuera de los trozos")
            me, mp = sd.leer_miniaturas(m_e), sd.leer_miniaturas(m_p)
            if me is None or mp is None:
                fallos.append("sin miniaturas de los trozos")
            else:
                (te_, xe), (tp_, xp) = me, mp
                i_e = {round(float(x), 3): k for k, x in enumerate(te_)}
                comunes = [(i_e[round(float(x), 3)], k) for k, x in enumerate(tp_) if round(float(x), 3) in i_e]
                if len(comunes) < 0.95 * len(tp_) or any(not np.array_equal(xe[a], xp[b]) for a, b in comunes[::25]):
                    fallos.append(f"las miniaturas de los trozos no son las del vídeo entero ({len(comunes)} de "
                                  f"{len(tp_)} en el mismo instante)")
            me = mp = xe = xp = None            # (sueltan los archivos para poder borrar la carpeta)
            import gc
            gc.collect()
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    jt = sd.juntar_trozos([(50, 70), (-5, 10), (9.5, 20), (100, 90)], 60)
    if jt != [(0.0, 20.0), (50.0, 60.0)]:
        fallos.append(f"juntar_trozos da {jt}")
    out.append(("imagen_parcial_trozos", "leer solo unos trozos del vídeo da en ellos los mismos cambios de plano y "
                "miniaturas que leerlo entero", fallos))
    # lo que se lee para confirmar el contraste: los trozos débiles enteros (con 2 s) y hasta 90 s de los firmes de al lado
    fallos = []
    partes = [(0.0, 300.0, 0.02, 20, ""), (300.0, 360.0, 0.2, 3, ""), (360.0, 700.0, 0.03, 30, ""),
              (700.0, 710.0, 0.0, 2, "")]
    cortes_a = [dict(c=300.0), dict(c=360.0), dict(c=700.0)]
    L = [1.0, 1.2, 1.3, 1.4]
    try:
        r = sd.trozos_para_arbitrar(L, cortes_a, dict(partes=partes), 800.0, 1.0, 900.0)
        dob, ori = r if r else (None, None)
        if dob != [(210.0, 450.0)]:
            fallos.append(f"del doblaje lee {dob}, se esperaba [(210, 450)]")
        h = sd.IMAGEN_PARCIAL_HOLGURA + sd.IMAGEN_BUSCA
        if not ori or abs(ori[0][0] - (211.0 - h)) > 1e-6 or abs(ori[0][1] - (451.3 + h)) > 1e-6:
            fallos.append(f"del original lee {ori}")
        if sd.trozos_para_arbitrar(L, cortes_a, dict(partes=[p_ for p_ in partes if p_[3] >= 8]), 800.0, 1.0,
                                   900.0) is not None:
            fallos.append("sin trozos débiles, lee algo")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("imagen_parcial_contraste", "para confirmar el contraste se leen sus trozos débiles y hasta 90 s de los "
                "firmes de al lado, y del original lo que les corresponde", fallos))
    return out


def velocidad_cercana_cortes(sd, np):
    """Cambios de plano de un doblaje a 25/26 del original, con uno de cada cinco perdidos, otros tantos falsos y sus
    tiempos bailando: a 0,96 coinciden casi todos los minutos, pero con un parecido flojo (0,49; el de verdad, 0,52)."""
    from fractions import Fraction
    if not hasattr(sd, "velocidad_cercana"):
        return ["no busca la velocidad cerca de una conversión"]
    azar = np.random.default_rng(3)
    te = np.sort(azar.uniform(0, 1300, 650))
    se = azar.uniform(0.35, 1.0, len(te))
    quedan = azar.random(len(te)) > 0.2
    tm = np.concatenate([te[quedan] * 26 / 25 + 3.0 + azar.normal(0, 0.02, quedan.sum()), azar.uniform(0, 1340, 150)])
    gm = sd.senal_cortes(tm, np.concatenate([se[quedan], azar.uniform(0.35, 1.0, 150)]))

    def medida(v):
        return sd.coherencia_video(sd.ventanas_video(gm, sd.senal_cortes(te / float(v), se)))
    med = {v: medida(v) for v in [Fraction(1)] + sd.VELOCIDADES}
    r = sd.velocidad_cercana(gm, te, se, med, Fraction(1), medida)
    fallos = [] if r and abs(float(r[0]) - 25 / 26) < 0.0005 else [f"da {float(r[0]) if r else None}, no 0,9615"]
    # lo mismo con 8 huecos (una descarga incompleta): menos minutos enteros, y ni una décima mejor que a 0,96
    huecos = [(70, 40), (200, 60), (380, 45), (560, 70), (700, 30), (860, 80), (1010, 40), (1150, 50)]
    tr, sr = tm.copy(), np.concatenate([se[quedan], azar.uniform(0.35, 1.0, 150)])
    dentro = np.zeros(len(tr), bool)
    for a, largo in huecos:
        dentro |= (tm >= a) & (tm < a + largo)
        tr -= np.where(tm >= a + largo, largo, 0)
    gm = sd.senal_cortes(np.sort(tr[~dentro]), sr[~dentro][np.argsort(tr[~dentro])])
    med = {v: medida(v) for v in [Fraction(1)] + sd.VELOCIDADES}
    r = sd.velocidad_cercana(gm, te, se, med, Fraction(1), medida)
    if not r or abs(float(r[0]) - 25 / 26) > 0.0005:
        fallos.append(f"con huecos da {float(r[0]) if r else None}, no 0,9615")
    otro = np.sort(azar.uniform(0, 1340, 700))
    gm = sd.senal_cortes(otro, azar.uniform(0.35, 1.0, len(otro)))
    med = {v: medida(v) for v in [Fraction(1)] + sd.VELOCIDADES}
    r = sd.velocidad_cercana(gm, te, se, med, Fraction(1), medida)
    return fallos + ([f"con otro episodio da {float(r[0])}"] if r else [])


def velocidad_barrida_saltos(sd, np):
    """Un doblaje a 25/26 con un salto de -0,13 s cada 165 s: el barrido lo reparte como deriva (0,9622) y la velocidad es
    la de dentro de cada trozo."""
    if not hasattr(sd, "velocidad_barrida"):
        return ["la velocidad del barrido no se afina por trozos"]
    azar = np.random.default_rng(4)
    te = np.sort(azar.uniform(0, 1300, 600))
    se = azar.uniform(0.35, 1.0, len(te))
    tm = te * 26 / 25 + 3.0
    tm = tm - 0.13 * np.floor(tm / 165) + azar.normal(0, 0.01, len(te))
    gm = sd.senal_cortes(tm, se)

    def medida(v):
        return sd.coherencia_video(sd.ventanas_video(gm, sd.senal_cortes(te / float(v), se)))
    s1 = medida(1)[1]
    r = sd.velocidad_barrida(gm, te, se, medida, lambda m: m[0] >= 3 and m[1] >= 0.6 * m[0] and m[1] >= s1 + 1.0)
    return [] if r and abs(float(r[0]) * 26 / 25 - 1) < 0.0002 else [f"da {float(r[0]) if r else None}, no 0,9615"]


def subtitulo_a_la_voz(sd, np):
    """Un subtítulo 0,5 s adelantado hasta el minuto 10 y 0,4 s atrasado después: cada tramo va a la voz, sin líneas
    pisadas; en su sitio, o con las voces de otro episodio, no se mueve."""
    if not hasattr(sd, "afinar_subtitulo"):
        return ["no lleva los subtítulos a las voces"]

    def habla(semilla):
        azar, t, v = np.random.default_rng(semilla), 5.0, []
        while t < 1290:
            largo = azar.uniform(0.6, 4.0)
            v.append((t, t + largo))
            t += largo + (azar.uniform(0.15, 1.2) if azar.random() < 0.7 else azar.uniform(2, 12))
        return np.array(v)
    voz = habla(1)
    azar = np.random.default_rng(2)
    # (la otra pista: lo mismo dicho por otros, con sus diferencias; el subtítulo entra 0,1 s antes y sale 0,3 después)
    otra = voz + azar.normal(0, 0.15, voz.shape)
    sub = voz + np.array([-0.1, 0.3])
    sub[:-1, 1] = np.minimum(sub[:-1, 1], sub[1:, 0] - 0.02)
    mapa = dict(pre=0.0, k=0.0, L=[0.0], inicios=[0.0], fines=[1e12], vel=[1, 1])
    fallos = []
    corrido = sub + np.where(sub[:, :1] < 600, -0.5, 0.4)
    corrido[:-1, 1] = np.minimum(corrido[:-1, 1], corrido[1:, 0] - 0.02)
    srt = sd.escribir_srt([dict(s=a, e=b, resto=b"", texto=[b"Hola"]) for a, b in corrido], b"")
    viejo = sd.medir_subtitulo
    sd.medir_subtitulo = lambda iv, refs, preferida=None: dict(ref="original", identidad=True, sin_desfase=20, total=21,
                                                               ventanas=[(60.0 * i, 0.0, 0.5) for i in range(21)],
                                                               cadena=np.ones(21, bool), a=1, n=21)
    try:
        curva = np.zeros(1300 * sd.FR_VOZ, np.float32)
        for a, b in voz:
            curva[int(a * sd.FR_VOZ):int(b * sd.FR_VOZ)] = 1
        datos, _, informe, _ = sd.preparar_subtitulo("s.srt", mapa, {"original": dict(v=curva, t0=0.0, escala=1.0)}, 0.0,
                                                     "original", "s.srt", datos=srt, voces_res=[voz, otra])
    finally:
        sd.medir_subtitulo = viejo
    r = np.array([(e["s"], e["e"]) for e in sd.leer_srt(datos)[0]])
    if len(r) != len(voz):
        return [f"{len(r)} líneas de {len(voz)}"]
    fuera = np.abs(r[:, 0] - sub[:, 0])
    fuera[np.abs(sub[:, 0] - 600) < 15] = 0         # (en el salto mismo, una línea puede ir con el de al lado)
    if fuera.max() > 0.12:
        fallos.append(f"líneas a {fuera.max():.2f} s de su voz ({'; '.join(informe)})")
    if (r[:-1, 1] > r[1:, 0] + 0.002).any():
        fallos.append("líneas que se pisan")
    for como, iv, v in (("en su sitio", sub, [voz, otra]), ("con otro episodio", sub, [habla(7), habla(8)])):
        mueve, tramos = sd.afinar_subtitulo(iv, v)
        if tramos:
            fallos.append(f"{como}, lo mueve: {tramos}")
    return fallos


def roto_recolocado(sd, np):
    """Un doblaje al que le faltan 0,7 s de audio al 1:40 y 0,8 s más al 3:20 (descarga incompleta): cada trozo vuelve a
    su sitio; entero, no se toca."""
    if not hasattr(sd, "recolocar_roto"):
        return ["no recoloca un archivo dañado"]
    AR, azar = sd.AR, np.random.default_rng(5)
    y = (azar.normal(0, 0.002, 300 * AR)).astype(np.float32)
    for t0 in azar.uniform(0, 299, 900):
        n = int(azar.uniform(0.03, 0.2) * AR)
        a = int(t0 * AR)
        golpe = azar.normal(0, azar.uniform(0.05, 0.4), n) * np.exp(-np.arange(n) / (n / 3))
        y[a:a + n] += golpe[:len(y) - a].astype(np.float32)
    x = np.concatenate([y[:100 * AR], y[int(100.7 * AR):int(200.7 * AR)], y[int(201.5 * AR):]])
    niveles = lambda s: lambda: 20 * np.log10(np.sqrt((s[:len(s) // 80 * 80].reshape(-1, 80) ** 2).mean(1)) + 1e-6)
    L, cortes, partes = sd.recolocar_roto(x, y, [0.0], [], len(x) / AR, niveles(x), lambda *a: None)
    fallos = []
    if len(L) != 3 or any(abs(a - b) > 0.04 for a, b in zip(L, (0.0, 0.7, 1.5))):
        fallos.append("tramos a " + ", ".join(f"{v:.2f}" for v in L) + " s, no 0,00, 0,70 y 1,50")
    L, cortes, partes = sd.recolocar_roto(y, y, [0.0], [], len(y) / AR, niveles(y), lambda *a: None)
    return fallos + ([f"entero, lo mueve: {L}"] if L != [0.0] or cortes else [])


def golpes_sueltos(sd, np, azar, dur, cuantos):
    """Un sonido de `dur` s lleno de golpes sueltos, y una función (donde, dur) que da otro con los mismos golpes
    puestos en donde(t) (None: ese no)."""
    AR, golpes = sd.AR, []
    for t in np.sort(azar.uniform(0, dur - 1, cuantos)):
        n = int(azar.uniform(0.03, 0.2) * AR)
        golpes.append((t, (azar.normal(0, azar.uniform(0.05, 0.4), n) * np.exp(-np.arange(n) / (n / 3))).astype(np.float32)))

    def sonido(donde, dur):
        x = azar.normal(0, 0.002, int(dur * AR)).astype(np.float32)
        for t, g in golpes:
            d = donde(t)
            a = -1 if d is None else int(d * AR)
            if 0 <= a < len(x):
                x[a:a + len(g)] += g[:len(x) - a]
        return x
    return sonido(lambda t: t, dur), sonido


def roto_escena_corta(sd, np):
    """En un archivo dañado, dos escenas de 11 s en otro orden que van 0,8 s más allá de donde las pone la imagen: la primera
    con 3 s de la de antes pegados y la segunda con 30 s detrás que no son de ningún sitio. Van a su sitio; la de 9 s de
    antes, sin nada en común, no se va a otro por una ventana suelta."""
    if not hasattr(sd, "fuera_de"):
        return ["una escena corta de un archivo dañado no se mide sola"]
    AR, azar = sd.AR, np.random.default_rng(11)
    y = golpes_sueltos(sd, np, azar, 400, 1500)[0]
    otro = golpes_sueltos(sd, np, azar, 60, 220)[0]
    de = lambda a, b: y[int(a * AR):int(b * AR)]
    nada = otro[:9 * AR].copy()
    nada[int(6.8 * AR):int(8.2 * AR)] = 4 * de(309.6, 311.0)     # (un ruido que se parece a otro, a 2,8 s: una sola ventana)
    x = np.concatenate([de(0, 100), nada, otro[9 * AR:12 * AR], de(230.8, 242.3), de(150, 250), de(350.8, 361.8),
                        otro[12 * AR:42 * AR]])
    inicios = [0.0, 100.0, 109.0, 123.5, 223.5]
    L = [0.0, 200.0, 118.0, 26.5, 126.5]        # donde los pone la imagen
    cortes = [dict(c=c, reordenado=True) for c in inicios[1:]]
    niveles = lambda: 20 * np.log10(np.sqrt((x[:len(x) // 80 * 80].reshape(-1, 80) ** 2).mean(1)) + 1e-6)
    nL, nc, partes = sd.recolocar_roto(x, y, L, cortes, len(x) / AR, niveles, lambda *a: None, saltar=[(234.5, 264.5)])
    if len(nL) != 5:
        return [f"{len(nL)} tramos, no 5"]
    fallos = [f"la escena de {cual} va a {nL[i] - L[i]:+.2f} s, no a +0,80" for cual, i in (("1:49", 2), ("3:43", 4))
              if abs(nL[i] - L[i] - 0.8) > 0.04]
    if abs(nL[1] - L[1]) > 1:
        fallos.append(f"la que no tiene nada en común se mueve {nL[1] - L[1]:+.2f} s")
    return fallos + [f"el tramo {i} se mueve {nL[i] - L[i]:+.2f} s" for i in (0, 3) if abs(nL[i] - L[i]) > 0.04]


def repaso_una_pista(sd, np):
    """Dos audios de una sola pista, montados de verdad: el doblaje lleva 50 s (1:40-2:30) 0,4 s tarde, y ahí su onda no se
    parece a la del original (los mismos golpes, con otro ruido): la medida no lo ve y el repaso lo lleva a su sitio."""
    AR, azar = sd.AR, np.random.default_rng(14)
    es, en = (azar.normal(0, 0.002, 260 * AR).astype(np.float32) for _ in range(2))
    for t in azar.uniform(0, 259, 900):
        n, fuerza = int(azar.uniform(0.03, 0.2) * AR), azar.uniform(0.05, 0.4)
        ruido = lambda: (azar.normal(0, fuerza, n) * np.exp(-np.arange(n) / (n / 3))).astype(np.float32)
        g, otro = ruido(), 100 <= t < 150
        for x, t0, que in ((en, t, g), (es, t + 0.4 * otro, ruido() if otro else g)):
            a = int(t0 * AR)
            x[a:a + n] += que[:len(x) - a]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        rutas = [os.path.join(d, n) for n in ("es.wav", "en.wav", "fin.mka")]
        for r, x in zip(rutas, (es, en)):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(AR), "-ac", "1", "-i", "-", "-ar",
                            "48000", "-ac", "2", r], input=(x * 0.5).tobytes(), check=True)
        dicho = io.StringIO()
        with contextlib.redirect_stdout(dicho):
            sd.sincronizar(*rutas)
    lineas = dicho.getvalue().splitlines()
    mapa = next((json.loads(x[6:]) for x in lineas if x.startswith("Mapa: ")), None)
    if mapa is None:
        return ["no monta nada: " + " | ".join(lineas[-3:])]
    va = lambda t: next(L for L, b in zip(mapa["L"], mapa["fines"]) if t < b)
    return [f"{sd.mmss(t)} va a {va(t):+.2f} s, no a {d:+.2f}" for t, d in ((50, 0.0), (125, -0.4), (200, 0.0))
            if abs(va(t) - d) > 0.05]


def velocidad_por_el_sonido(sd, np):
    """El sonido del doblaje se va apartando de su imagen 0,28 ms por segundo, en línea recta: se mide. Con 0,05, o a saltos
    que no llevan a ningún lado, no."""
    if not hasattr(sd, "deriva_del_sonido"):
        return ["no mira si el sonido va a otra velocidad que la imagen"]
    azar = np.random.default_rng(12)
    y, sonido = golpes_sueltos(sd, np, azar, 700, 2500)
    gy, segs, L = sd.golpes_bandas(y), [[0.0, 250.0], [250.0, 690.0]], [0.0, 3.0]
    # en el original, t de un tramo cae en t + L + m * t (más el salto)
    saltos = (0.0, 0.07, -0.05, 0.06, -0.07, 0.03, -0.04)

    def medido(m, salto=lambda t: 0.0):
        def donde(t):
            d = t / (1 + m) if t < 250 else ((t - 3) / (1 + m) if t > 253.2 else None)
            return None if d is None else d - salto(d)
        return sd.deriva_del_sonido(sd.golpes_bandas(sonido(donde, 696)), gy, segs, L, 0.0)
    fallos = []
    if abs((m := medido(2.8e-4)) - 2.8e-4) > 3e-5:
        fallos.append(f"con 280 ppm mide {m * 1e6:+.0f}")
    for cual, m in (("50 ppm", medido(5e-5)), ("saltos", medido(0.0, lambda t: saltos[int(t // 60) % 7]))):
        if m:
            fallos.append(f"con {cual} corrige {m * 1e6:+.0f} ppm")
    return fallos


def creditos_a_medias(sd, np):
    """Un doblaje ralentizado (0,9615) que acaba con 17 s de los créditos a la velocidad del original, porque el archivo se
    corta ahí: se encuentran; los mismos 17 s en mitad del episodio, no."""
    if not hasattr(sd, "SIN_RALENTIZAR_EXTREMO"):
        return ["unos créditos a medias no se encuentran"]
    v, azar = 25 / 26, np.random.default_rng(13)
    y, sonido = golpes_sueltos(sd, np, azar, 300, 1100)
    escalon = lambda t, t0: t + 0.1 * np.floor((t - t0) * (1 / v - 1) / 0.1)
    fallos = []
    for cual, t1, dur_o in (("al final", 283.0, 300), ("en medio", 140.0, 157)):
        despues = escalon(t1, 0) + 17.0
        donde = lambda t: (escalon(t, 0) if t < t1 else escalon(t1, 0) + t - t1 if t < dur_o else
                           escalon(t, dur_o) - dur_o + despues)
        dur = float(escalon(t1, 0) + 17) if cual == "al final" else float(donde(299.0))
        x = sonido(donde, dur)
        cortes = [100.0, float(escalon(t1, 0)), 200.0] if cual == "al final" else [100.0, float(escalon(t1, 0)), despues, 220.0]
        cortes = sorted(c for c in cortes if c < dur - 1)
        inicios, fines = [0.0, *cortes], [*cortes, dur]
        t_o = np.linspace(0, 299, 3000)
        t_d = np.array([donde(t) for t in t_o])
        L = [float(np.median((t_o / v - t_d)[(t_d >= a) & (t_d < b)])) for a, b in zip(inicios, fines)]
        db = 20 * np.log10(np.sqrt((x[:len(x) // 80 * 80].reshape(-1, 80) ** 2).mean(1)) + 1e-6)
        tramos = sd.tramos_sin_ralentizar(x, y, L, inicios, fines, v, db)
        if cual == "en medio":
            if tramos:
                fallos.append(f"en medio del episodio, encuentra {tramos}")
        elif len(tramos) != 1 or abs(tramos[0][0] - escalon(t1, 0)) > 3 or abs(tramos[0][1] - dur) > 0.1 \
                or abs(tramos[0][2] - (t1 - escalon(t1, 0))) > 0.05:
            fallos.append(f"los créditos ({escalon(t1, 0):.1f}-{dur:.1f} s) salen {tramos}")
    return fallos


def repaso_sin_creditos(sd, np):
    """Los créditos que se ponen enteros después (30 s al final, aquí 0,6 s tarde) no los mira el repaso del castellano
    montado: callados no dice ni mueve nada; si los ve, los da por descolocados (y arrastraba la escena de antes)."""
    if not hasattr(sd, "callar"):
        return ["los repasos miran los créditos que se ponen enteros después"]
    AR = sd.AR
    y = golpes_sueltos(sd, np, np.random.default_rng(15), 240, 900)[0]
    x = y.copy()
    x[200 * AR:230 * AR] = y[int(199.4 * AR):int(229.4 * AR)]
    db = 20 * np.log10(np.sqrt((x[:len(x) // 80 * 80].reshape(-1, 80) ** 2).mean(1)) + 1e-6)
    fallos = []
    for cual, senal, ve in (("vistos", x, True), ("callados", sd.callar(x, [(200.0, 231.0)]), False)):
        L, _, lineas = sd.repasar_trechos(senal, y, [0.0], [], 240.0, 240.0, db)
        if bool(lineas) != ve or (not ve and L != [0.0]):
            fallos.append(f"con los créditos {cual}: {lineas or 'no dice nada'}; los tramos, a {[round(v, 2) for v in L]}")
    if sd.callar(x, []) is not x or not x[201 * AR:229 * AR].any():
        fallos.append("callar toca el doblaje")
    return fallos


def entero_repasado(sd, np):
    """Un doblaje entero al que un trozo de 50 s en mitad del episodio le va 0,4 s tarde: vuelve a su sitio solo ese trozo,
    lo de alrededor no se mueve; con 0,1 s, o si es de los que no se miran, nada."""
    if "entero" not in getattr(sd, "recolocar_roto", entero_repasado).__code__.co_varnames:
        return ["no repasa un doblaje entero con todo el sonido en común"]
    AR, azar = sd.AR, np.random.default_rng(8)
    y = azar.normal(0, 0.002, 400 * AR).astype(np.float32)
    for t0 in azar.uniform(0, 399, 1200):
        n = int(azar.uniform(0.03, 0.2) * AR)
        a = int(t0 * AR)
        golpe = azar.normal(0, azar.uniform(0.05, 0.4), n) * np.exp(-np.arange(n) / (n / 3))
        y[a:a + n] += golpe[:len(y) - a].astype(np.float32)
    niveles = lambda s: lambda: 20 * np.log10(np.sqrt((s[:len(s) // 80 * 80].reshape(-1, 80) ** 2).mean(1)) + 1e-6)

    def caso(tarde, **mas):
        d = int(tarde * AR)
        x = y.copy()
        x[180 * AR:230 * AR] = y[180 * AR - d:230 * AR - d]
        return sd.recolocar_roto(x, y, [0.0], [], len(x) / AR, niveles(x), lambda *a: None, entero=True, **mas)
    fallos = []
    L, cortes, _ = caso(0.4)
    if len(L) != 3 or any(abs(a - b) > 0.04 for a, b in zip(L, (0.0, -0.4, 0.0))):
        fallos.append("tramos a " + ", ".join(f"{v:.2f}" for v in L) + " s, no 0,00, -0,40 y 0,00")
    elif any(abs(c["c"] - t) > 6 for c, t in zip(cortes, (180, 230))):
        fallos.append("cortes en " + ", ".join(f"{c['c']:.1f}" for c in cortes) + " s, no hacia 180 y 230")
    # 30 s sin nada en común y, en medio, un ruido de 3 s que suena 2,2 s antes: lo dicen cuatro ventanas, pero es el
    # mismo ruido en las cuatro (Sherlock 1x15, 5:42)
    suelto = y.copy()
    suelto[180 * AR:210 * AR] = y[300 * AR:330 * AR] * 0.5
    suelto[193 * AR:196 * AR] = 3 * y[int(195.2 * AR):int(195.2 * AR) + 3 * AR]
    r_suelto = sd.recolocar_roto(suelto, y, [0.0], [], len(y) / AR, niveles(suelto), lambda *a: None, entero=True)
    for como, r in (("0,1 s", caso(0.1)), ("lo que no se mira", caso(0.4, saltar=[(170, 240)])), ("un ruido", r_suelto)):
        if any(abs(v) > 1e-6 for v in r[0]):
            fallos.append(f"{como}: lo mueve ({r[0]})")
    # y un trozo de 21 s entre dos cortes, puesto 0,2 s antes sin motivo: a su sitio, y sin los cortes, que ya no mueven nada
    L, cortes, _ = sd.recolocar_roto(y, y, [0.0, -0.2, 0.0], [dict(c=200.0), dict(c=221.0)], len(y) / AR, niveles(y),
                                     lambda *a: None, entero=True)
    if len(L) != 1 or abs(L[0]) > 0.03 or cortes:
        fallos.append(f"el trozo de 21 s: tramos a {L} s y {len(cortes)} cortes, no uno a 0")
    # lo mismo con otros sonidos encima (las ventanas destacan menos): basta, porque así va como los de al lado; si no
    # queda como ellos, hace falta que destaquen más
    encima = y.copy()
    encima[195 * AR:226 * AR] = 0.06 * y[195 * AR:226 * AR] + 1.5 * y[295 * AR:326 * AR]
    for despues, tramos in ((0.0, 1), (0.6, 3)):
        L, cortes, _ = sd.recolocar_roto(encima, y, [0.0, -0.2, despues], [dict(c=200.0), dict(c=221.0)], 226.0,
                                         niveles(encima), lambda *a: None, entero=True)
        if len(L) != tramos:
            fallos.append(f"el trozo de 21 s con sonidos encima y el de después a {despues} s: {len(L)} tramos, no {tramos}")
    return fallos


def sintonia_entera(sd, np):
    """Un doblaje ralentizado (0,9615) con la cabecera a la velocidad del original: se encuentra y va entera en su sitio;
    un trecho de 18 s que por casualidad no se ralentiza, o un doblaje sin cabecera así, no se tocan."""
    if not hasattr(sd, "tramos_sin_ralentizar"):
        return ["no encuentra la cabecera a la velocidad del original"]
    AR, v, azar = sd.AR, 25 / 26, np.random.default_rng(7)
    golpes = []
    for t in np.sort(azar.uniform(0, 299, 1100)):
        n = int(azar.uniform(0.03, 0.2) * AR)
        golpes.append((t, (azar.normal(0, azar.uniform(0.05, 0.4), n) * np.exp(-np.arange(n) / (n / 3))).astype(np.float32)))

    def sonido(donde, dur):
        x = azar.normal(0, 0.002, int(dur * AR)).astype(np.float32)
        for t, g in golpes:
            a = int(donde(t) * AR)
            if 0 <= a < len(x):
                x[a:a + len(g)] += g[:len(x) - a]
        return x
    y = sonido(lambda t: t, 300)
    # la cabecera (original 0-60) en el doblaje desde 1 s, sin ralentizar; el resto, ralentizado en escalones de 0,1 s
    escalon = lambda t, t0: t + 0.1 * np.floor((t - t0) * (1 / v - 1) / 0.1)
    con = lambda t: t + 1 if t < 60 else escalon(t, 60) + 3
    sin = lambda t: escalon(t, 0) + 1 if t < 140 else (escalon(140, 0) + t - 139 if t < 158 else
                                                       escalon(t, 158) + escalon(140, 0) - 139)
    fallos = []
    for cual, donde, cortes in (("con cabecera", con, (20.0, 40.0, 62.0)), ("sin ella", sin, (100.0, 141.0, 160.0, 220.0))):
        dur = float(donde(299.0))
        x = sonido(donde, dur)
        inicios, fines = [0.0, *cortes], [*cortes, dur]
        t_o = np.linspace(0, 299, 3000)
        t_d = np.array([donde(t) for t in t_o])
        L = [float(np.median((t_o / v - t_d)[(t_d >= a) & (t_d < b)])) for a, b in zip(inicios, fines)]
        db = 20 * np.log10(np.sqrt((x[:len(x) // 80 * 80].reshape(-1, 80) ** 2).mean(1)) + 1e-6)
        tramos = sd.tramos_sin_ralentizar(x, y, L, inicios, fines, v, db)
        if cual == "sin ella":
            if tramos:
                fallos.append(f"sin cabecera así, encuentra {tramos}")
            continue
        if len(tramos) != 1 or tramos[0][0] > 1 or abs(tramos[0][1] - 62) > 3 or abs(tramos[0][2] + 1) > 0.05:
            fallos.append(f"la cabecera (0-62 s, -1,00) sale {tramos}")
            continue
        out = np.zeros((int(310 * AR), 1), np.float32)
        x[30 * AR:30 * AR + 400] = 5.0
        (a, b), = sd.poner_sin_ralentizar(out, AR, x.reshape(-1, 1), tramos, v, pre=AR)
        marca = int(np.abs(out[:, 0]).argmax()) / AR - 1
        if abs(marca - 29 / v) > 0.06 or abs((b - a) / AR - (tramos[0][1] - tramos[0][0]) / v) > 0.1:
            fallos.append(f"la marca cae en {marca:.2f} s, no en {29 / v:.2f}")
    if sd.descontar([(1.0, 0, 100, 0.0), (2.0, 300, 500, 0.0)], [(50, 400)], 10) != [(1.0, 0, 50, 0.0), (2.0, 400, 500, 0.0)]:
        fallos.append("los rellenos no descuentan lo que va encima")
    tapado = lambda a: sd.aviso_tapado(a, [(0.0, 62.0, -1.0)], [(0.0, 63.4)])
    if not tapado("[revisar] 0:10.00-0:20.00 del doblaje: colocado solo con la imagen") or tapado(
            "0:50.00-1:20.00 del doblaje: rodeo") or not tapado("tramo 2 (0:20.00-0:40.00): desfase residual -51 ms"):
        fallos.append("los avisos de lo que va entero no se distinguen")
    return fallos


def doblaje_mudo(sd, np):
    """Un trozo del doblaje sin sonido mientras el original suena va con el original; si también calla el original, si es
    corto o si son muchos, no. Y el tope de audio original no salta con un doblaje al que le falta la mitad."""
    if not hasattr(sd, "trozos_mudos"):
        return ["no ve los trozos mudos del doblaje"]
    db, db_o = np.full(60000, -25.0, np.float32), np.full(60000, -28.0, np.float32)
    db[2100:3100] = -79             # (10 s; el original, 2 s después, suena)
    db[10000:10150] = -79           # corto
    db[20000:20800] = -79           # el original también calla
    db_o[20150:21050] = -70
    db[59000:] = -79                # el final
    mudos, muchos = sd.trozos_mudos(db, db_o, [2.0], [0.0], [600.0])
    fallos = [] if mudos == [(21.0, 31.0)] and not muchos else [f"da {mudos}, {muchos}; no 21-31 s"]
    for i in range(8):
        db[30000 + i * 1000:30400 + i * 1000] = -79
    if not sd.trozos_mudos(db, db_o, [2.0], [0.0], [600.0])[1]:
        fallos.append("con 9 trozos mudos no dice que son muchos")
    casos = [((663, 1335, 683, 0.91), False), ((690, 1335, 683, 0.91), False), ((690, 1335, 683, 0.2), True),
             ((5000, 7000, 7000, 0.6), True), ((300, 1335, 1100, 0.1), False)]
    return fallos + [f"tope de audio original {c}: {not r}" for c, r in casos if sd.casi_todo_original(*c) != r]


def pruebas_sueltas(carpeta=CARPETA):
    """Comprobaciones de funciones sueltas del motor, sin fabricar nada: [(nombre, qué, fallos)]; fallos None: no se ha
    probado (necesita un vídeo de la carpeta de pruebas y no hay carpeta)."""
    sys.path.insert(0, AQUI)
    import numpy as np
    import sincronizar_doblaje as sd
    out = []
    muestra = ("frame:0    pts:0       pts_time:0\ntimecode=00:00:00:00\nlavfi.scd.mafd=0.000\nlavfi.scd.score=0.000\n"
               "frame:1    pts:42      pts_time:0.042\nlavfi.scd.mafd=0.632\nlavfi.scd.score=0.632\n")
    n = len(sd.RE_FOTOGRAMA.findall(muestra))
    out.append(("patron_fotogramas", "las líneas de ffmpeg con código de tiempo se leen",
                [] if n == 2 else [f"lee {n} fotogramas de 2"]))
    out.append(("subs_principio", "subtítulo de otra versión con 3 s de más al minuto 1: su primer minuto también va "
                "a su sitio", subs_principio(sd, np)))
    out.append(("subs_trozo_desplazado", "subtítulo hecho para el vídeo salvo 8 minutos 0,45 s adelantados: esos "
                "vuelven a su sitio y lo demás no se toca", subs_trozo_desplazado(sd, np)))
    out.append(("subs_empate_tramos", "entre dos conversiones de un subtítulo que encajan casi igual, la de menos "
                "tramos; si la de más encaja claramente mejor, esa", subs_empate_tramos(sd, np)))
    out.append(("subs_voz_predeterminada", "en «solo subtítulos», la voz de la pista predeterminada si encaja casi "
                "como la otra (con voz en off en la RAW, el subtítulo no queda donde entra ella)",
                subs_voz_predeterminada(sd, np)))
    # (1.4.26) la lista «Avisos:» en palabras sencillas y con los minutos del vídeo final (los «del doblaje» y los de
    # los cortes, llevados a él con el mapa; los demás ya lo son)
    mapa = dict(pre=0.0, k=0.0, L=[0.0, 3.0], inicios=[0.0, 60.0], fines=[60.0, 300.0], vel=[1, 1])
    esperados = [
        ("1:10.00-1:20.00 del doblaje: bloque en otro orden que en el original (va en 2:00.00); conviene comprobarlo",
         "1:13-1:23: esta escena iba en otro orden"),
        ("corte 1:10.00: sin silencio claro, conviene escucharlo", "1:13: hay un corte en el castellano"),
        ("relleno 1:03.00-1:05.00: 2.0 s con el audio original, conviene escuchar las uniones",
         "1:03-1:05: al castellano le faltaba este trozo"),
        ("1:42.80-1:46.10: el castellano habla donde el original calla, y en 1:50.80-1:54.10 el original habla y el "
         "castellano calla (puede ir descolocado +8.0 s); conviene comprobarlo",
         "1:42-1:47: una frase en castellano parece estar fuera de su sitio (unos 8,0 s antes"),
        ("subtítulo s.srt: no estaba hecho para este vídeo (otra versión); se ha convertido, conviene comprobarlo",
         "Subtítulo s.srt: era de otra versión"),
        ("algo nuevo en 0:30.25-0:40.75 del doblaje y en 2:05.50", "algo nuevo en 0:30-0:41 y en 2:05"),
        ("[revisar] unión 1:50.93: el inglés se corta a media frase («I think»)",
         "1:50: unión con el audio original: el inglés se corta"),
        ("relleno 1:50.17: la frase del original dice lo mismo; se oye dos veces, conviene escucharlo",
         "1:50: junto al audio original puede oírse una frase dos veces"),
    ]
    fallos = [f"«{a}» -> «{sd.aviso_claro(a, mapa)}»" for a, b in esperados if not sd.aviso_claro(a, mapa).startswith(b)]
    out.append(("avisos_claros", "los avisos en palabras sencillas, con los minutos del vídeo final", fallos))
    out.append(("velocidad_cercana", "un doblaje a una velocidad que no es de fps (0,9615): los cambios de plano la "
                "encuentran; con otro episodio no se inventa ninguna", velocidad_cercana_cortes(sd, np)))
    out.append(("velocidad_barrida", "un doblaje a 0,9615 con pequeños saltos: su velocidad es la de dentro de cada trozo, "
                "no la que reparte los saltos", velocidad_barrida_saltos(sd, np)))
    out.append(("subtitulo_a_la_voz", "un subtítulo medio segundo antes que la voz, o a escalones: cada tramo va a su voz",
                subtitulo_a_la_voz(sd, np)))
    out.append(("roto_recolocado", "un archivo dañado (le faltan trozos de audio): cada trozo vuelve a su sitio",
                roto_recolocado(sd, np)))
    out.append(("roto_escena_corta", "en un archivo dañado, una escena de 11 s en otro orden se mide sola y va a su sitio",
                roto_escena_corta(sd, np)))
    out.append(("repaso_sin_creditos", "los créditos que se ponen enteros después no los miran los repasos",
                repaso_sin_creditos(sd, np)))
    out.append(("repaso_una_pista", "dos audios de una pista, con 50 s del doblaje 0,4 s tarde donde la onda no se parece: "
                "los corrige el repaso", repaso_una_pista(sd, np)))
    out.append(("velocidad_por_el_sonido", "el sonido se va apartando de su imagen en línea recta: la velocidad, la del "
                "sonido", velocidad_por_el_sonido(sd, np)))
    out.append(("creditos_a_medias", "los últimos 17 s, unos créditos a la velocidad del original cortados: se encuentran",
                creditos_a_medias(sd, np)))
    out.append(("entero_repasado", "un doblaje entero con un trozo que va 0,4 s tarde: vuelve a su sitio solo ese trozo",
                entero_repasado(sd, np)))
    out.append(("sintonia_entera", "la cabecera que el doblaje trae a la velocidad del original va entera, sin cortes; "
                "un trecho corto que lo parece, no", sintonia_entera(sd, np)))
    out.append(("doblaje_mudo", "un trozo del doblaje sin sonido va con el original, y a un doblaje al que le falta la mitad "
                "no le salta el tope de audio original", doblaje_mudo(sd, np)))
    c = sd.ncc_curve(np.ones(100, np.float32), np.ones(50, np.float32))
    out.append(("ncc_corto", "buscar un trozo más largo que la señal no revienta",
                [] if c is None else ["no devuelve None"]))
    av = ["corte 1:00.00: sin silencio claro, conviene escucharlo",
          "1:00-2:00: 12 cambios de plano seguidos del doblaje no encajan con el original; puede estar descolocado"]
    clase = [sd.para_revisar(a) for a in av]
    out.append(("clases_de_aviso", "los avisos se separan en «revisar» y «escuchar»",
                [] if clase == [False, True] else [f"clasificados {clase}"]))
    # el nombre del audio sincronizado: el nuevo, y los de antes se siguen reconociendo (no se repite lo ya hecho)
    fallos = []
    with tempfile.TemporaryDirectory(prefix="nombres_") as d:
        dob = os.path.join(d, "Serie 1x01.avi")
        nuevo = sd.ruta_salida(dob, "es-ES")
        if os.path.basename(nuevo) != "Serie 1x01_[es-ES]_SYNC.mka":
            fallos.append(f"nombre nuevo: {os.path.basename(nuevo)}")
        for viejo, idioma in (("Serie 1x01_[spa]_SYNC_ENG.mka", "es-ES"), ("Serie 1x01_[spa]_SYNC_ENG.flac", "es-ES"),
                              ("Serie 1x01_[spa]_SYNC_ENG.mka", "es-419")):
            open(os.path.join(d, viejo), "w").close()
            r = os.path.basename(sd.ruta_salida(dob, idioma))
            if r != viejo:
                fallos.append(f"con {viejo} ya hecho ({idioma}) da {r}")
            os.remove(os.path.join(d, viejo))
        otra = os.path.join(d, "salida")
        os.makedirs(otra)
        open(os.path.join(otra, "Serie 1x01_[spa]_SYNC_ENG.mka"), "w").close()
        if os.path.dirname(sd.ruta_salida(dob, "es-ES", otra)) != otra or \
                not sd.ruta_salida(dob, "es-ES", otra).endswith("_SYNC_ENG.mka"):
            fallos.append("con carpeta de salida no encuentra el de antes")
    out.append(("nombre_salida", "«…_[es-ES]_SYNC.mka», y los «…_[spa]_SYNC_ENG» de antes se reconocen", fallos))
    # (1.4.18) la lista de saltos para VLC sale de los avisos y el mapa del informe: lo de «[revisar]» primero; un corte
    # (en tiempo del doblaje) pasado al del resultado y junto a su relleno corto; un relleno largo, sus dos uniones
    fallos = []
    with tempfile.TemporaryDirectory(prefix="lista_vlc_") as d:
        informe, video = os.path.join(d, "x_informe.txt"), os.path.join(d, "Serie 1x01.mkv")
        mapa = '{"pre": 0.0, "k": 0.0, "L": [0.0, 3.0], "inicios": [0.0, 60.0], "fines": [60.0, 300.0], "vel": [1, 1]}'
        with open(informe, "w", encoding="utf-8") as f:
            f.write("Avisos: \n  - [revisar] unión 2:00.50: frase partida «...a» | «b...»\n"
                    "  - corte 1:00.00: sin silencio claro, conviene escucharlo\n"
                    "  - relleno 1:03.00-1:05.00: 2.0 s con el audio original, conviene escuchar las uniones\n"
                    "  - relleno 3:00.00-3:40.00: 40.0 s con el audio original, conviene escuchar las uniones\n"
                    f"Audio doblado: en FLAC\nMapa: {mapa}\n")
        linea = sd.lista_para_vlc(informe, video, p=lambda *a: None)
        ruta = os.path.join(d, "Serie 1x01 - revisar.xspf")
        if not linea or not os.path.exists(ruta):
            fallos.append("no hace la lista")
        else:
            xml = open(ruta, encoding="utf-8").read()
            empieza = [float(x) for x in re.findall(r"start-time=([\d.]+)", xml)]
            acaba = [float(x) for x in re.findall(r"stop-time=([\d.]+)", xml)]
            titulos = re.findall(r"<title>(.*?)</title>", xml)[1:]
            if empieza != [116.5, 59.0, 176.0, 216.0] or acaba != [128.5, 73.0, 188.0, 228.0]:
                fallos.append(f"trozos {list(zip(empieza, acaba))}")
            if not titulos or not titulos[0].startswith("⚠ 2:00.50") or "corte: sin silencio claro" not in xml:
                fallos.append(f"títulos {titulos}")
            if xml.count("<location>Serie%201x01.mkv</location>") != 4:
                fallos.append("el vídeo no va junto a la lista")
        with open(informe, "w", encoding="utf-8") as f:
            f.write(f"Avisos: ninguno\nMapa: {mapa}\n")
        if sd.lista_para_vlc(informe, video, p=lambda *a: None) is not None or os.path.exists(ruta):
            fallos.append("sin nada que escuchar sigue habiendo lista")
    out.append(("lista_vlc", "la lista de saltos para VLC: lo de revisar primero, el corte en el tiempo del resultado "
                 "y junto a su relleno, sin avisos ninguna", fallos))
    # (1.4.35; avisos que pedían escucharse y no salían en la lista: la música desplazada de un 1x02, los trozos
    # corregidos con los golpes de un 2x01) todo aviso con minutos entra, cada uno en su reloj (los del doblaje, con el
    # mapa: +3 s desde el minuto 1), y también los trozos movidos al contrastar, que van en el cuerpo del informe; uno
    # largo, por su principio y su final; los «a la par» no
    fallos = []
    with tempfile.TemporaryDirectory(prefix="lista_vlc_todos_") as d:
        informe = os.path.join(d, "x_informe.txt")
        mapa = '{"pre": 0.0, "k": 0.0, "L": [0.0, 3.0], "inicios": [0.0, 60.0], "fines": [60.0, 300.0], "vel": [1, 1]}'
        with open(informe, "w", encoding="utf-8") as f:
            f.write("Contraste con el original: dentro del doblaje NO va a la par de la guía (...); se corrige por "
                    "trozos:\n"
                    "     2:00.00-2:10.00 del doblaje: a la par de la guía (5 ventanas)\n"
                    "Contraste con los golpes (disparos, impactos: ...): se corrige, con 1 cortes nuevos en sus "
                    "silencios:\n"
                    "     1:30.00-1:36.00 del doblaje: iba 473 ms tarde (2 ventanas)\n"
                    "Detalle de los avisos:\n"
                    "    · 1:20.00-1:30.00: música desplazada +0.9 s en el doblaje, no se corta; conviene escucharlo\n"
                    "    · principio del doblaje (1:10.00-1:12.00) colocado con su sonido, 1,5 s distinto de la "
                    "imagen\n"
                    "    · 12 cortes sin silencio claro (de 1:10.00 a 4:00.00, en la lista de cortes): conviene "
                    "escuchar alguno\n"
                    "    · tramo 2 (2:20.00-2:25.00): desfase residual +60 ms\n"
                    "    · subtítulo s.srt: 2:40.00-2:45.00 devueltos a su sitio solo por la voz\n"
                    "    · 3:20.00-4:00.00: música desplazada -1.2 s en el doblaje, no se corta; conviene escucharlo\n"
                    "    · el sonido del doblaje iba descolocado en algunos trozos según los golpes de los efectos "
                    "(hasta 473 ms); se ha corregido, conviene comprobarlo\n"
                    "Avisos: \n  - lo que sea\n"
                    f"Mapa: {mapa}\n")
        try:
            puntos = sd.puntos_a_revisar(informe)
            t0s = sorted(round(q[0], 2) for q in puntos)
            # (principio colocado y resumen de cortes 73; música 80; golpes 93; tramo 140; subtítulo 160; la música
            # larga, 200 y 240)
            if t0s != [73.0, 73.0, 80.0, 93.0, 140.0, 160.0, 200.0, 240.0]:
                fallos.append(f"puntos en {t0s} s")
            golpes = [q for q in puntos if round(q[0], 2) == 93.0]
            if not golpes or round(golpes[0][1], 2) != 99.0 or "473 ms tarde" not in golpes[0][2]:
                fallos.append(f"el trozo de los golpes: {golpes}")
        except Exception as e:
            fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("lista_vlc_todos", "todo aviso con minutos va a la lista para VLC, en su reloj, y también los trozos "
                "corregidos al contrastar", fallos))
    # (1.4.35) el resumen de muchos cortes sin silencio da los minutos de sus cortes, del doblaje: en «Avisos:», al vídeo
    # final con el mapa, como un corte suelto (hasta la 1.4.34 se tomaban por del resultado)
    claro = sd.aviso_claro("12 cortes sin silencio claro (de 1:10.00 a 4:00.00, en la lista de cortes): conviene "
                           "escuchar alguno", dict(pre=0.0, k=0.0, L=[0.0, 3.0], inicios=[0.0, 60.0],
                                                   fines=[60.0, 300.0], vel=[1, 1]))
    out.append(("avisos_resumen_cortes", "el resumen de cortes sin silencio, con los minutos del vídeo final",
                [] if claro.startswith("12 cortes en el castellano donde no hay silencio (de 1:13 a 4:03)")
                else [f"sale «{claro}»"]))
    # (1.4.35; a cada episodio de Roswell había que ponerle a mano «Castellano» al subtítulo) el .srt suelto se muxea con
    # el título de la pista de audio (--mux-titulo), y el motor se lo pasa al muxear
    fallos = []
    with tempfile.TemporaryDirectory(prefix="titulo_srt_") as d:
        salida = os.path.join(d, "Serie 1x01_[es-ES]_SYNC.mka")
        open(os.path.splitext(salida)[0] + ".srt", "w", encoding="utf-8").write("1\n00:00:01,000 --> 00:00:02,000\nHola\n")
        try:
            subs = sd.subs_para_muxear(os.path.join(d, "no_existe.mkv"), salida, "es-ES", pistas=[], titulo="Castellano")
            if [(s["idioma"], s["titulo"], s["pred"]) for s in subs] != [("es-ES", "Castellano", False)]:
                fallos.append(f"sale {[(s['idioma'], s['titulo'], s['pred']) for s in subs]}")
        except Exception as e:
            fallos.append(f"revienta ({type(e).__name__}: {e})")
    if "subs_para_muxear(es_path, salida, args.mux_idioma, titulo=args.mux_titulo)" not in \
            open(os.path.join(AQUI, "sincronizar_doblaje.py"), encoding="utf-8").read():
        fallos.append("el motor no le pasa el título al muxear")
    out.append(("titulo_subtitulo_suelto", "el .srt suelto se muxea con el título de la pista («Castellano»)", fallos))
    # (1.4.19) la autocomprobación de las uniones con el original (medida_union, autocomprobar_uniones): un relleno de
    # 8 a 12 s del resultado y su final junto al castellano; cada cosa sale con sus dos medidas, y sola con una no
    fallos, fs_ = [], 8000
    rng = np.random.default_rng(7)
    ruido = lambda n, amp: (amp * rng.standard_normal((n, 2))).astype(np.float32)

    def union(frase=None, voz=(9.0, 11.5), sin_voz=(), pausas=((29.0, 34.0),), fondo_cast=1.0, fondo_ori=1.0,
              plan="", palabras=(), fondo_rel=1.0):
        x0 = 2 * fs_                                    # (el original de alrededor, de 2 a 18 s del resultado)
        x = np.concatenate([ruido(10 * fs_, 0.01 * fondo_rel), ruido(6 * fs_, 0.01 * fondo_ori)])
        res = np.concatenate([ruido(12 * fs_, 0.01), ruido(8 * fs_, 0.01 * fondo_cast)])
        res[x0:12 * fs_] = x[:10 * fs_]                 # (el relleno: el original hasta el borde, a los 12 s)
        voz_x = np.zeros(1600, bool)
        for v0, v1 in (voz if isinstance(voz[0], tuple) else [voz]):
            voz_x[int((v0 - 2) * 100):int((v1 - 2) * 100)] = True
        frases = [(frase[0] - 2, frase[1] - 2, "We should wait here until the storm has passed.")] if frase else []
        u = sd.medida_union(12 * fs_, -1, 30.0, fs_, res, x, x0, frases, voz_x, list(sin_voz), 0.0, 30.0,
                            lambda q0, q1: [q for q in pausas if q[1] > q0 and q[0] < q1], plan, 6.0)
        return sd.autocomprobar_uniones([u], lambda a, b: [w for w in palabras if w[2] > a and w[1] < b])
    esperado = [
        ("bien", union(), None),
        ("inglés cortado", union((10.5, 13.5), (10.5, 13.5)), "se corta a media frase"),
        ("Whisper alarga la frase, pero no hay voz al otro lado", union((10.5, 13.5), (10.5, 11.9)), None),
        ("cortado en la pausa de una coma («What, | the outhouse?», Xena 6x10)",
         union((10.5, 13.5), ((10.5, 11.85), (12.2, 13.5))), "se corta a media frase"),
        ("del negro de un cambio de escena al castellano: no se mide", union(fondo_cast=10.0, fondo_rel=0.001), None),
        ("sin voz y cabía", union((10.5, 13.5), (10.5, 13.5), [(10.35, 12.0)]), "va sin voz y cabía"),
        ("sin voz, el castellano habla (pausas)", union((10.5, 13.5), (10.5, 13.5), [(10.35, 12.0)], ((29.0, 30.5),)),
         None),
        ("sin voz, el castellano habla (Whisper)", union((10.5, 13.5), (10.5, 13.5), [(10.35, 12.0)],
                                                         palabras=[("Sí", 30.4, 30.7)]), None),
        ("sin voz a propósito", union((10.5, 13.5), (10.5, 13.5), [(10.35, 12.0)],
                                      plan="el castellano dice lo mismo justo después"), None),
        ("salto del fondo", union(fondo_cast=10.0), "el fondo sube 20 dB"),
        ("salto que el original también tiene", union(fondo_cast=10.0, fondo_ori=10.0), None),
    ]
    for que, malos, sale in esperado:
        texto = "; ".join(m[1] for m in malos)
        if (sale is None and malos) or (sale is not None and sale not in texto):
            fallos.append(f"{que}: {texto or 'nada'}")
    out.append(("autocomprobar_uniones", "las uniones con el original: inglés cortado, sin voz que cabía y salto del "
                "fondo, cada uno con sus dos medidas (y nada si una no lo confirma)", fallos))
    # (1.4.20) los inventos de Whisper con frases de vídeos de internet: fuera solo si además no hay voz ahí (Silero)
    import forzados_vo
    from types import SimpleNamespace
    seg = lambda texto, a, b: SimpleNamespace(text=texto, start=a, end=b, words=[])
    segs = [seg(" Y nos vemos en el próximo vídeo, ¡hasta la próxima!", 20.4, 24.8), seg(" ¡Scribete y haz un spazm!", 110.0, 112.0),
            seg(" Thanks for watching!", 170.0, 171.0), seg(" See you next time.", 160.0, 161.0),
            seg(" Escríbete una nota.", 30.0, 31.0), seg(" ¿Qué?", 40.0, 40.5)]
    quedan = lambda voz: [s.text.strip() for s in forzados_vo.sin_coletillas(segs, None, lambda x: voz)]
    fallos = []
    if quedan([]) != ["See you next time.", "Escríbete una nota.", "¿Qué?"]:
        fallos.append(f"sin voz quedan {quedan([])}")
    if len(quedan([(0.0, 200.0)])) != len(segs):
        fallos.append(f"con voz en todo quedan {quedan([(0.0, 200.0)])}")
    llamadas = []
    forzados_vo.sin_coletillas([segs[3], segs[5]], None, lambda x: llamadas.append(1) or [])
    if llamadas:
        fallos.append("pasa el detector de voz sin ninguna coletilla")
    out.append(("inventos_whisper", "las frases de vídeos de internet que se inventa Whisper en la música, fuera solo si "
                "además el detector no oye voz ahí", fallos))
    # la pista de la RAW con la que se mide (y se rellena): por idioma y, si no decide, por el título (el DVDRemux de
    # Becker: ucraniano «MVO» primero, inglés «Original» después, doblaje .avi sin idioma)
    pista = lambda n, idioma="", titulo="": {"_n": n, "index": n, "codec_name": "ac3", "channels": 2,
                                            "tags": {k: v for k, v in (("language", idioma), ("title", titulo)) if v}}
    casos_pista = [  # (pistas de la RAW, pistas del doblaje, la que tiene que salir)
        ([pista(1, "ukr", "MVO | Comedy Central"), pista(2, "eng", "Original")], [pista(1)], 2),
        ([pista(1, "rus", "Закадровый"), pista(2, "eng")], [pista(1)], 2),
        ([pista(1, "eng", "Commentary"), pista(2, "eng", "English")], [pista(1)], 2),
        ([pista(1, "dan"), pista(2, "eng")], [pista(1, "spa"), pista(2, "eng")], 2),      # por idioma
        ([pista(1, "spa", "Castellano"), pista(2, "eng", "V.O.")], [pista(1)], 2),
        ([pista(1, "ukr"), pista(2, "eng")], [pista(1)], 1),                               # nada lo dice: la primera
        ([pista(1, "eng", "Original")], [pista(1)], 1),
    ]
    fallos, antes = [], sd.pistas_audio
    try:
        for ori, dob, bien in casos_pista:
            sd.pistas_audio = lambda ruta, ori=ori, dob=dob: ori if ruta == "raw" else dob
            sale = sd.elegir_original("raw", "doblaje", "spa", p=lambda *a: None)["_n"]
            if sale != bien:
                fallos.append(f"con {[sd.describir_pista(s) for s in ori]} elige la {sale}, no la {bien}")
    finally:
        sd.pistas_audio = antes
    out.append(("pista_original", "de la RAW se mide con la versión original, no con voces superpuestas", fallos))
    # etiquetas de idioma que no lo son (La pelu del señor Pan 3x14: «???» en ffprobe, «und» en mkvmerge): sin idioma, y
    # que no acaben en el nombre de un archivo («?» no vale en Windows: salía «Broken pipe»)
    fallos = [f"«{e}» -> «{sd.idioma_valido(e)}»" for e, bien in (("???", ""), ("und", ""), ("", ""), ("spa", "spa"),
                                                                  ("es-ES", "es-ES"), ("eng", "eng"))
              if sd.idioma_valido(e) != bien]
    ruta = sd.ruta_pista_extra("x_SYNC.mka", {"_n": 2, "tags": {"language": "???"}})
    if any(ch in os.path.basename(ruta) for ch in '?*<>|:"'):
        fallos.append(f"nombre de la pista extra: {ruta}")
    out.append(("idioma_sin_valor", "«???» y «und» son «sin idioma» y no van al nombre de archivo", fallos))
    # numpy 1 (en Windows, enteros de 32 bits que desbordan: Sissi 1955 se perdió al final de la tanda, 27-11-2026): se
    # avisa de por qué y de cómo actualizarlo, y el motor no empieza; con numpy 2 o posterior, nada
    import contextlib, io
    fallos = [f"numpy {v}: avisa" for v in ("2.1.3", "2.0.0rc1", "3.0.0") if sd.numpy_viejo(v)]
    aviso = sd.numpy_viejo("1.26.4", "C:/Python/python.exe") or ""
    fallos += [f"el aviso no dice «{x}»: {aviso!r}" for x in ("numpy 1.26.4", f"numpy {sd.NUMPY_MIN} o posterior",
                                                             '"C:/Python/python.exe" -m pip install --upgrade numpy scipy')
               if x not in aviso]
    antes_v, antes_argv, salida = sd.np.__version__, sys.argv, io.StringIO()
    try:
        sd.np.__version__, sys.argv = "1.26.4", ["sincronizar_doblaje.py", "no_existe_es.mkv", "no_existe_raw.mkv"]
        with contextlib.redirect_stdout(salida):
            sd.main()
        fallos.append("con numpy 1.26.4 el motor empieza")
    except SystemExit as e:
        if e.code != 1 or not salida.getvalue().startswith("ERROR: numpy 1.26.4 es demasiado viejo"):
            fallos.append(f"con numpy 1.26.4 sale con {e.code} y dice {salida.getvalue()[:200]!r}")
    except Exception as e:
        fallos.append(f"con numpy 1.26.4 el motor empieza y revienta después ({e})")
    finally:
        sd.np.__version__, sys.argv = antes_v, antes_argv
    out.append(("numpy_viejo", "con numpy 1 se dice por qué falla y cómo actualizarlo, y el motor no empieza (con el 2, "
                               "nada)", fallos))
    # (1.4.28) scipy 1.15.1 (el Python del sistema del usuario, 12-12-2026): su filtro de mediana daba un resultado
    # distinto en cada llamada, y en float32 ni siquiera la mediana. Con el scipy de este Python, nada; con un filtro que
    # no da la mediana, se dice por qué y cómo actualizarlo, y el motor no empieza
    fallos = []
    if sd.scipy_mediana_rota():
        fallos.append(f"el scipy de este Python tiene el fallo: {sd.scipy_mediana_rota()}")
    antes_f, antes_argv, salida = sd.median_filter, sys.argv, io.StringIO()
    try:
        sd.median_filter = lambda v, size=None, mode=None: np.array(v)     # no da la mediana
        aviso = sd.scipy_mediana_rota("C:/Python/python.exe") or ""
        fallos += [f"el aviso no dice «{x}»: {aviso!r}" for x in ("filtro de mediana",
                                                                 '"C:/Python/python.exe" -m pip install --upgrade scipy')
                   if x not in aviso]
        sys.argv = ["sincronizar_doblaje.py", "no_existe_es.mkv", "no_existe_raw.mkv"]
        with contextlib.redirect_stdout(salida):
            sd.main()
        fallos.append("con el filtro roto el motor empieza")
    except SystemExit as e:
        if e.code != 1 or not salida.getvalue().startswith("ERROR: scipy"):
            fallos.append(f"con el filtro roto sale con {e.code} y dice {salida.getvalue()[:200]!r}")
    except Exception as e:
        fallos.append(f"con el filtro roto el motor empieza y revienta después ({e})")
    finally:
        sd.median_filter, sys.argv = antes_f, antes_argv
    out.append(("scipy_mediana", "con un scipy cuyo filtro de mediana falla se dice cómo actualizarlo y el motor no "
                                 "empieza (con uno bueno, nada)", fallos))
    # (1.4.22; El increíble Hulk 1x02, dos episodios unidos: el original empieza con 1 s de silencio digital y ahí sonaba
    # el final del resumen del doblaje) donde el original empieza o acaba en silencio digital, lo que el doblaje tenga
    # ahí no va si lo separa del episodio una pausa; sin pausa (una frase que sigue), sí. Montado de verdad (montar), con
    # ruido fabricado: el episodio E, un resumen R más fuerte y una pausa a -73 dB
    fallos = []
    fs_b = 8000
    rng = np.random.default_rng(3)
    E_b, R_b = 0.1 * rng.standard_normal(20 * fs_b), 0.3 * rng.standard_normal(3 * fs_b)
    pausa_b, nada_b = 3e-4 * rng.standard_normal(int(0.15 * fs_b)), np.zeros(fs_b)
    db_ = lambda x: 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-30)

    def montado_b(dob, ori, L0):
        o2 = np.asarray(ori, np.float32)[:, None]
        msgs = []
        res = sd.montar(np.asarray(dob, np.float32)[:, None], fs_b, 0.0, [L0], [], len(ori) / fs_b, 0,
                        original=lambda tr: [o2[max(a, 0):max(b, 0)] for a, b in tr], p=msgs.append)[0][:, 0]
        return res, msgs
    casos_b = (("un resumen con pausa antes del episodio", np.concatenate([R_b, pausa_b, E_b]),
                np.concatenate([nada_b, E_b]), 1.0 - 3.15, "principio", True),
               ("un resumen que sigue sin pausa", np.concatenate([R_b, E_b]), np.concatenate([nada_b, E_b]), 1.0 - 3.0,
                "principio", False),
               ("el original sin silencio al principio", np.concatenate([R_b, pausa_b, E_b]), E_b, -3.15, "principio",
                None),
               ("algo después del episodio, con pausa", np.concatenate([E_b, pausa_b, R_b]),
                np.concatenate([E_b, nada_b]), 0.0, "final", True))
    for nombre_b, dob_b, ori_b, L_b, donde_b, quita_b in casos_b:
        try:
            res_b, msgs_b = montado_b(dob_b, ori_b, L_b)
        except Exception as e:
            fallos.append(f"{nombre_b}: revienta ({e})")
            continue
        borde = res_b[:int(0.95 * fs_b)] if donde_b == "principio" else res_b[-int(0.95 * fs_b):]
        dentro = res_b[int(1.1 * fs_b):int(19 * fs_b)] if donde_b == "principio" else res_b[int(1 * fs_b):int(19 * fs_b)]
        esperado = E_b[int(0.1 * fs_b):int(18 * fs_b)] if donde_b == "principio" and ori_b is not E_b else None
        dicho = any(x.startswith("Principio: el original empieza" if donde_b == "principio" else "Final: el original acaba")
                    for x in msgs_b)
        if quita_b and (db_(borde) > -60 or not dicho):
            fallos.append(f"{nombre_b}: lo de fuera del episodio suena ({db_(borde):.0f} dB) o no se dice ({msgs_b})")
        if quita_b is False and (db_(borde) < -30 or dicho):
            fallos.append(f"{nombre_b}: se corta (la frase sigue sin pausa: {db_(borde):.0f} dB; {msgs_b})")
        if quita_b is None and dicho:
            fallos.append(f"{nombre_b}: corta sin silencio en el original ({msgs_b})")
        if esperado is not None and np.corrcoef(dentro[:len(esperado)], esperado[:len(dentro)])[0, 1] < 0.99:
            fallos.append(f"{nombre_b}: el episodio no va en su sitio")
    out.append(("bordes_en_silencio", "donde el original empieza o acaba en silencio digital, lo que el doblaje tenga ahí "
                                      "(un resumen, una cortinilla) no va si lo separa una pausa; una frase que sigue, sí",
                fallos))
    # (1.4.22; El increíble Hulk 1x02, 62:31-63:19: el original sonaba encima del castellano) un tramo que los cortes
    # dejan en nada, con un desfase que lo pone en medio de otro trozo ya colocado: el hueco de después se contaba desde
    # él. Tres tramos en otro orden (0-30 s del doblaje en 0-30; nada en el 10; 30-60 en 40-70): el original solo va en
    # 30-40, y en 0-30 solo el castellano
    fallos = []
    D_m, O_m = 0.1 * rng.standard_normal(60 * fs_b), 0.1 * rng.standard_normal(70 * fs_b)
    db_m = sd.niveles_db(D_m.astype(np.float32)[:, None], fs_b)
    cortes_m = [dict(sd.corte_exacto(db_m, 30.0), reordenado=True), dict(sd.corte_exacto(db_m, 30.0), reordenado=True)]
    o2_m = O_m.astype(np.float32)[:, None]
    try:
        res_m = sd.montar(D_m.astype(np.float32)[:, None], fs_b, 0.0, [0.0, -20.0, 10.0], cortes_m, 70.0, 0,
                          original=lambda tr: [o2_m[max(a, 0):max(b, 0)] for a, b in tr], p=lambda *_: None)[0][:, 0]
        cc = lambda x, y: float(np.corrcoef(x, y)[0, 1])
        c_dob = cc(res_m[12 * fs_b:28 * fs_b], D_m[12 * fs_b:28 * fs_b])
        c_ori = cc(res_m[31 * fs_b:39 * fs_b], O_m[31 * fs_b:39 * fs_b])
        if c_dob < 0.99:
            fallos.append(f"en 12-28 s no va solo el castellano (se parece {c_dob:.2f} a él: el original va encima)")
        if c_ori < 0.9:
            fallos.append(f"en 31-39 s no va el original (se parece {c_ori:.2f})")
    except Exception as e:
        fallos.append(f"revienta ({e})")
    out.append(("relleno_sin_pisar", "el original solo va donde no hay castellano, aunque un tramo que se queda en nada "
                                     "caiga en medio de otro", fallos))
    # (1.4.22; El increíble Hulk 1x02) las escenas en otro orden medidas con el audio (bloques_en_audio), con las que
    # «encuentra la imagen» puestas a mano (bloques_lejanos y piezas_por_imagen, sustituidas) y el sonido fabricado: del
    # original (ruido, 360 s), 0-60 en su sitio, 150-180 en el 60 del doblaje, 2 s que el original no tiene y 201,5-309,5
    # en el 92. El audio lo había medido todo desde el 60 con -50 s (lo que daba a la zona sin coincidencias).
    # 1) Entre dos escenas colocadas, los 2 s de en medio no se quedan con -50: son el sitio del salto entre las dos.
    # 2) Una escena que la imagen encuentra en 60-100 (con 60-90 ya colocado con otro desfase): lo libre, 90-100, se
    #    coloca (con las ventanas de 60-90 el audio no la confirmaba)
    fallos = []
    AR = sd.AR
    b_o = rng.standard_normal(360 * AR).astype(np.float32)
    a_d = np.concatenate([b_o[:60 * AR], b_o[150 * AR:180 * AR], rng.standard_normal(2 * AR).astype(np.float32),
                          b_o[int(201.5 * AR):int(309.5 * AR)]])
    fr_o = rng.integers(0, 256, (3600, 24, 32), dtype=np.uint8)
    img_o = ((np.arange(2000) / 10, fr_o[:2000]), (np.arange(3600) / 10, fr_o))
    cambios_o = (np.arange(0.0, 200.0, 3.0), np.ones(67), np.arange(0.0, 360.0, 3.0), np.ones(120))
    antes_bl, antes_pz = sd.bloques_lejanos, sd.piezas_por_imagen
    try:
        for nombre_o, propuestas, bien in (
                ("la rendija entre dos escenas", [(60.0, 90.0, 90.0), (92.0, 200.0, 109.5)],
                 lambda n, e: (not any(abs(s[2] + 50) < 1 for s in n) and any(89.9 <= v[0] and v[1] <= 92.1
                                                                            for v in e.values()))),
                ("una escena que incluye otra ya colocada", [(60.0, 90.0, 90.0), (60.0, 100.0, 109.5)],
                 lambda n, e: any(abs(s[2] - 109.5) < 0.1 and s[0] <= 92.5 and s[1] >= 99.5 for s in n))):
            sd.bloques_lejanos = lambda segs_i, L_i, *a_, _p=propuestas: (segs_i, L_i, list(_p), [])
            sd.piezas_por_imagen = lambda *a_: (None, None, [], None)
            msgs_o = []
            nuevos_o, entre_o, _ = sd.bloques_en_audio([[0.0, 60.0, 0.0], [60.0, 200.0, -50.0]], {}, 0.0, cambios_o,
                                                       0.0, img_o, a_d, b_o, msgs_o.append)
            if not bien(nuevos_o, entre_o):
                fallos.append(f"{nombre_o}: sale {[[round(x, 2) for x in s] for s in nuevos_o]}, saltos "
                              f"{ {i: (round(v[0], 2), round(v[1], 2)) for i, v in entre_o.items()} }")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    finally:
        sd.bloques_lejanos, sd.piezas_por_imagen = antes_bl, antes_pz
    out.append(("escenas_colocadas", "entre dos escenas colocadas no queda un trozo con un desfase que no dice nada, y lo "
                                     "libre de una escena que incluye otra ya colocada se coloca", fallos))
    # (1.4.23; El increíble Hulk 1x02, 47:41: el montaje de la tele puso dos frases 8 s antes, encima de otros planos)
    # frases_junto_a_saltos con sonido fabricado: el original (120 s) con su fondo y su voz (ruido en la banda de la voz
    # con sílabas al azar), y la guía: 0-40 como el original; 40,3-43,3, la frase que el original dice en 48-51, sobre
    # otro fondo; hasta 50, lo que solo tiene el doblaje; y desde 50, el original desde 51,5. Los tramos, como los deja
    # la medida: 0-46 con 0 y 46-80 con +1,5. La doblada, con el mismo fondo y otra voz (otras sílabas) donde se habla.
    # 1) la frase va con +7,7 (en 48 del original), con lo que sobra de la junta fuera y sus dos cortes fijos;
    # 2) si en ese trozo las dos pistas suenan igual (no se habla: música, efectos), no se toca;
    # 3) si el tramo de después ya está confirmado donde iría (el doblaje sigue con el original desde 47,5), tampoco
    fallos = []
    AR = sd.AR
    rng_f = np.random.default_rng(23)
    sos_v = sd.butter(4, (300, 3000), btype="band", fs=AR, output="sos")
    sos_g = sd.butter(4, 250, btype="low", fs=AR, output="sos")
    voz_banda = lambda n: sd.sosfiltfilt(sos_v, rng_f.standard_normal(n)).astype(np.float32)
    fondo = lambda n, g=0.3: (g * sd.sosfiltfilt(sos_g, rng_f.standard_normal(n)) +
                              0.01 * rng_f.standard_normal(n)).astype(np.float32)

    def silabas(dur, frases):           # envolvente de una voz: sílabas al azar dentro de las frases, a AR
        e = np.zeros(int(dur * 100), np.float32)
        for f0, f1 in frases:
            t = f0
            while t < f1:
                n = rng_f.uniform(0.12, 0.3)
                e[int(t * 100):int(min(t + n, f1) * 100)] = rng_f.uniform(0.4, 1.0)
                t += n + rng_f.uniform(0.03, 0.12)
        return np.repeat(e, AR // 100)

    frases_o = [(5, 8), (12, 15), (20, 24), (30, 33), (36, 39), (41, 42), (48, 51), (55, 58), (62, 66), (70, 74)]
    bg_o, voz_o = fondo(120 * AR), voz_banda(120 * AR) * silabas(120, frases_o)
    b_f = bg_o + voz_o
    seg = lambda x, t0, t1: x[int(round(t0 * AR)):int(round(t1 * AR))]
    bg_d = fondo(10 * AR, 0.5)
    guia = np.concatenate([seg(b_f, 0, 40), bg_d[:int(0.3 * AR)],
                           seg(bg_d, 0.3, 3.3) + seg(voz_o, 48, 51), seg(bg_d, 3.3, 10), seg(b_f, 51.5, 81.5)])
    # (la doblada: el fondo de la guía y otra voz donde la guía habla, con las mismas frases)
    voz_g = np.concatenate([seg(voz_o, 0, 40), np.zeros(int(0.3 * AR), np.float32), seg(voz_o, 48, 51),
                            np.zeros(int(6.7 * AR), np.float32), seg(voz_o, 51.5, 81.5)])
    n_g = min(len(guia), len(voz_g))
    frases_d = [(f0, f1) for f0, f1 in [(5, 8), (12, 15), (20, 24), (30, 33), (36, 39), (40.3, 43.3), (53.5, 56.5),
                                         (60.5, 64.5), (68.5, 72.5)]]
    doblada = guia[:n_g] - voz_g[:n_g] + (voz_banda(n_g) * silabas(n_g / AR, frases_d)[:n_g])
    try:
        for nombre_f, a_f, vd_f, bien in (
                ("la frase junto a la junta", guia, doblada,
                 lambda n, fu, fi: len(n) == 3 and abs(n[1][2] - 7.7) < 0.1 and 39.5 <= n[1][0] <= 40.6 and
                 43.2 <= n[1][1] and n[0][1] == n[1][0] and fu and len(fi) == 2),
                ("sin diálogo (las dos pistas suenan igual)", guia, guia, lambda n, fu, fi: len(n) == 2),
                ("con el tramo de después confirmado donde iría",
                 np.concatenate([guia[:46 * AR], seg(b_f, 47.5, 51.5), guia[50 * AR:]]), doblada,
                 lambda n, fu, fi: len(n) == 2)):
            msgs_f = []
            n_f, e_f, fu_f, fi_f, av_f = sd.frases_junto_a_saltos([[0.0, 46.0, 0.0], [46.0, 80.0, 1.5]], {}, 0.0, a_f,
                                                                  b_f, a_f, b_f, None, 0.0, msgs_f.append, vd_f)
            if not bien(n_f, fu_f, fi_f):
                fallos.append(f"{nombre_f}: sale {[[round(x, 2) for x in s] for s in n_f]}, fuera {fu_f}, fijos {fi_f}"
                              + (f" ({msgs_f[0]})" if msgs_f else ""))
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("frase_junto_a_salto", "una frase junto a una junta que la voz de la guía pone en otro sitio va ahí "
                                       "(solo si se habla, y sin pisar lo confirmado del otro tramo)", fallos))
    # cuándo la envolvente mide bien sin la imagen: el mismo sonido con otra codificación (parecido 0,85-0,94, desfase
    # estable) sí; otra mezcla (el desfase salta 0,18 s de ida y vuelta) no
    t = np.arange(600.0)
    estable = np.column_stack([t, 0.465 + np.random.default_rng(2).normal(0, 0.001, 600), np.full(600, 0.88)])
    salta = estable.copy()
    salta[::7, 1] += 0.18
    fallos = ([] if sd.envolvente_precisa(estable) else ["el mismo sonido con parecido 0,88 no se da por preciso"]) + \
             (["otra mezcla, con saltos de 0,18 s, se da por precisa"] if sd.envolvente_precisa(salta) else [])
    out.append(("envolvente_precisa", "la envolvente vale sin imagen si el desfase es estable, no si salta", fallos))
    # subtítulo de otra versión con diálogo seguido (huecos de 0,5 s) y dos desfases candidatos a 30 s que cubren voz
    # por bloques alternos (Black Mask, 01-11-2026: se alternaban y las líneas salían desordenadas y solapadas)
    iv = np.array([(10 + 2.5 * i, 12 + 2.5 * i) for i in range(48)])
    v = np.zeros(400 * sd.FR_VOZ, np.float32)
    for i, (x0, x1) in enumerate(iv):
        L = 0.0 if (i // 6) % 2 == 0 else -30.0        # el desfase con el que cada bloque de 6 cubre voz
        v[int((x0 + L + 40) * sd.FR_VOZ):int((x1 + L + 40) * sd.FR_VOZ)] = 1
    ref = dict(v=v, t0=-40.0, escala=1.0)
    a, L = sd._tramos_con_deriva(iv, ref, 1.0, 0.0, np.array([50.0, 60, 100, 110]), np.array([0.0, 0, -30, -30]))
    ini, fin = a * iv[:, 0] + L, a * iv[:, 1] + L
    mal = int((ini[1:] < fin[:-1] - sd.SUB_TOL_ORDEN - 1e-9).sum())
    out.append(("subtitulo_en_orden", "un subtítulo de otra versión no sale nunca antes que el anterior",
                [f"{mal} subtítulos salen antes que el anterior"] if mal else []))
    # velocidad con la envolvente (La pelu del señor Pan 3x21): a la misma velocidad una ventana suelta de 0,80 (música
    # lenta, que la envolvente casa aunque vaya un 4 % más rápida) no puede vetar la PAL, confirmada con 0,94-0,98
    misma, pal = (-1.0, 1, 0.80, 5, 0.80), (0.97, 2, 0.95, 5, 0.98)
    fallos = [] if sd.encaja_velocidad(pal, sd.base_envolvente(misma), True) else ["la PAL no encaja"]
    if sd.encaja_velocidad(misma, sd.ENV_RUIDO, True):
        fallos.append("una ventana suelta a la misma velocidad se da por buena")
    out.append(("velocidad_suelta", "una ventana suelta a la misma velocidad no veta la PAL confirmada", fallos))
    # el seguimiento empieza con el desfase del principio, no con el mejor (La pelu del señor Pan 3x18: +1,01 s al
    # principio y +28,4 s, más claro, al final; empezando en +28,4 el primer minuto salía con desfases casuales)
    rng = np.random.default_rng(1)
    AR, n = sd.AR, 700 * sd.AR
    x = rng.standard_normal(n + 60 * AR).astype(np.float32)
    a = x[30 * AR:30 * AR + n]
    b = np.concatenate([x[29 * AR:29 * AR + 300 * AR] + rng.standard_normal(300 * AR).astype(np.float32),
                        x[5 * AR + 300 * AR:5 * AR + n]])                      # +1 s (con ruido) y luego +25 s
    p, m = sd.desfase_inicial(a, b, primero=True)[0], sd.desfase_inicial(a, b)[0]
    out.append(("desfase_del_principio", "con dos desfases en el episodio, el seguimiento empieza por el del principio",
                [] if abs(p - 1) < 0.01 and abs(m - 25) < 0.01 else [f"primero {p:+.3f} s, mejor {m:+.3f} s"]))
    # la limpieza del ruido de la cinta, por trozos (1.4.2: una película de 86 min no se limpiaba, «demasiado largo»):
    # los trozos casan con la limpieza de una vez, en disco sale lo mismo que en la RAM, el ruido de las pausas baja
    # y un 5.1 no se toca (con su aviso). Un tono con vibrato y pausas, siseo, zumbido de 50 Hz, continua y chasquidos.
    # El tono entra y sale en 30 ms, como un sonido de verdad: cortado en seco a -13 dB, el siseo (tramas de 46 ms) deja
    # algo de ese corte en la pausa de al lado y el ruido de las pausas enteras solo bajaba 7 dB (igual en la 1.4.1)
    import limpiar_vhs as lv
    from scipy.ndimage import uniform_filter1d
    fs, fallos, calla = 44100, [], lambda *a: None
    rng = np.random.default_rng(3)
    t = np.arange(100 * fs) / fs
    suena = np.sin(2 * np.pi * 0.25 * t) > -0.3                     # 1,6 s de pausa cada 4 s
    tono = 0.3 * np.sin(2 * np.pi * 180 * t + 2 * np.sin(2 * np.pi * 3 * t)) * uniform_filter1d(suena * 1.0,
                                                                                                int(0.03 * fs))
    x = (tono[:, None] + rng.standard_normal((len(t), 2)) * 0.004
         + 0.003 * np.sin(2 * np.pi * 50 * t)[:, None] - 0.03).astype(np.float32)
    x[rng.choice(np.arange(fs, len(t) - fs), 100, replace=False)] += 0.4
    entero = np.array(lv.limpiar(x, fs, p=calla, bloque_s=1000)[0])
    trozos = np.array(lv.limpiar(x, fs, p=calla, bloque_s=30)[0])
    with tempfile.TemporaryDirectory(prefix="limpieza_", ignore_cleanup_errors=True) as d:
        ruta = os.path.join(d, "x.f32")
        x.tofile(ruta)
        xm = np.memmap(ruta, np.float32, "r", shape=x.shape)
        lienzo = lambda forma: np.memmap(tempfile.mktemp(suffix=".f32", dir=d), np.float32, "w+", shape=forma)
        y = lv.limpiar(xm, fs, p=calla, lienzo=lienzo, bloque_s=30)[0]
        en_disco = np.array(y)
        del xm, y
    if np.abs(trozos - entero).max() > 1e-4:
        fallos.append(f"por trozos difiere de una vez hasta {np.abs(trozos - entero).max():.1e}")
    if np.abs(en_disco - trozos).max() > 1e-6:
        fallos.append(f"en disco difiere de en la RAM hasta {np.abs(en_disco - trozos).max():.1e}")
    pausa = (uniform_filter1d(suena * 1.0, int(0.4 * fs)) == 0) & (t > 1)      # sin los 0,2 s junto al tono
    baja = 10 * np.log10(np.var(x[pausa]) / np.var(entero[pausa]))
    if baja < 10:
        fallos.append(f"el ruido de las pausas solo baja {baja:.1f} dB")
    y, av = lv.limpiar(np.zeros((10 * fs, 6), np.float32), fs, p=calla)
    if y.shape[1] != 6 or not any("más de 2 canales" in a for a in av):
        fallos.append(f"un 5.1 no da su aviso: {av}")
    out.append(("limpieza_por_trozos", "la limpieza del ruido de la cinta por trozos casa con la de una vez", fallos))
    # (1.4.28; Flashpoint, VHS: el zumbido de 48 Hz iba de +20 a +26 dB según la zona y, medido en toda la película,
    # donde sonaba más fuerte el Wiener lo tomaba por sonido y lo dejaba: +26,7 -> +24,2 dB) el ruido de la cinta cambia
    # a mitad del audio (más zumbido y algo más de siseo en la 1.ª mitad): la mitad fuerte también se limpia, la floja
    # igual que antes, el tono no cambia y la unión de los trozos no salta más que el propio audio
    fallos, informe = [], []
    rng = np.random.default_rng(5)
    t = np.arange(120 * fs) / fs
    suena = np.sin(2 * np.pi * 0.25 * t) > -0.3
    tono = 0.3 * np.sin(2 * np.pi * 180 * t + 2 * np.sin(2 * np.pi * 3 * t)) * uniform_filter1d(suena * 1.0,
                                                                                                int(0.03 * fs))
    fuerte = t < 60
    x = (tono[:, None] + rng.standard_normal((len(t), 2)) * np.where(fuerte, 0.005, 0.004)[:, None]
         + (np.where(fuerte, 0.008, 0.003) * np.sin(2 * np.pi * 50 * t))[:, None]).astype(np.float32)
    y = np.array(lv.limpiar(x, fs, p=informe.append, bloque_s=30)[0])
    pausa = (uniform_filter1d(suena * 1.0, int(0.4 * fs)) == 0) & (t > 1)
    a50 = lambda s, sel: 2 * abs(np.mean(s[sel].mean(1) * np.exp(-2j * np.pi * 50 * t[sel])))   # zumbido (lock-in)
    for mitad, sel, z_min in (("fuerte", pausa & fuerte, 20), ("floja", pausa & ~fuerte, 20)):
        zb = 20 * np.log10(a50(x, sel) / a50(y, sel))
        sb = 10 * np.log10(np.var(x[sel]) / np.var(y[sel]))
        if zb < z_min or sb < 10:
            fallos.append(f"mitad {mitad}: el zumbido baja {zb:.1f} dB y el siseo {sb:.1f} dB (al menos {z_min} y 10)")
    con = uniform_filter1d(suena * 1.0, int(0.4 * fs)) == 1
    cambio = 10 * np.log10(np.mean(y[con] ** 2) / np.mean(x[con] ** 2))
    if abs(cambio) > 0.2:
        fallos.append(f"el tono cambia {cambio:+.2f} dB")
    u = int(round(30 * fs / lv.REJILLA)) * lv.REJILLA * 2
    sy, sx = (20 * np.log10(np.abs(np.diff(s[u - 2000:u + 2000, 0])).max()) for s in (y, x))
    if sy > sx + 1:
        fallos.append(f"la unión de los trozos salta a {sy:.1f} dBFS (el audio, {sx:.1f})")
    if not any("aparte en 2 de 4" in s for s in informe):
        fallos.append(f"el informe no dice que la mitad fuerte se midió aparte: {[s for s in informe if 'aparte' in s]}")
    out.append(("limpieza_ruido_que_cambia", "si el ruido de la cinta cambia a mitad del audio, cada zona se limpia con "
                                             "el suyo", fallos))
    # canales y kb/s del audio de salida (1.4.3, lo pidió un compañero del usuario): un mono pasa a 2.0 igual en los dos
    # lados; un 5.1, con cada canal donde toca (los delanteros enteros, el central y los de los lados a -3 dB, sin el
    # subgrave) y sin saturar; «igual» no toca los canales; los kb/s pedidos van a los admitidos; y sin cortes se
    # recodifica solo si lo pedido no es lo que ya tiene
    import json
    fallos, fs = [], 48000
    t = np.arange(3 * fs) / fs

    def leer_salida(ruta):
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,channels,bit_rate", "-of",
                            "json", ruta], capture_output=True, text=True)
        st = json.loads(r.stdout)["streams"][0]
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", ruta, "-f", "f32le", "-"], capture_output=True).stdout
        return st, np.frombuffer(raw, np.float32).reshape(-1, int(st["channels"]))

    def amplitud(x, f):
        return 2 * abs(np.fft.rfft(x[fs // 2:fs // 2 + 2 * fs])[int(f * 2)]) / (2 * fs)   # bin de 0,5 Hz, 2 s
    with tempfile.TemporaryDirectory(prefix="canales_") as d:
        mono = (0.5 * np.sin(2 * np.pi * 440 * t))[:, None].astype(np.float32)
        r = sd.codificar(mono, fs, "mono", "flac", None, os.path.join(d, "mono.mka"), "2.0")
        st, y = leer_salida(os.path.join(d, "mono.mka"))
        if st["channels"] != 2 or r != "1.0 → 2.0":
            fallos.append(f"mono: {st['channels']} canales, «{r}»")
        elif np.abs(y[:, 0] - y[:, 1]).max() > 2e-4 or abs(amplitud(y[:, 0], 440) - 0.5) > 0.01:
            fallos.append(f"mono: los dos lados no llevan el mono entero ({amplitud(y[:, 0], 440):.3f} de 0,5)")
        frecs = (300, 500, 700, 50, 900, 1100)          # FL FR FC LFE SL SR
        x51 = np.stack([0.3 * np.sin(2 * np.pi * f * t) for f in frecs], 1).astype(np.float32)
        r = sd.codificar(x51, fs, "5.1(side)", "flac", None, os.path.join(d, "x51.mka"), "2.0")
        st, y = leer_salida(os.path.join(d, "x51.mka"))
        espera = {0: {300: 0.3, 700: 0.212, 900: 0.212, 500: 0, 1100: 0, 50: 0},
                  1: {500: 0.3, 700: 0.212, 1100: 0.212, 300: 0, 900: 0, 50: 0}}
        if st["channels"] != 2 or r != "5.1 → 2.0":
            fallos.append(f"5.1: {st['channels']} canales, «{r}»")
        else:
            for lado, tabla in espera.items():
                for f, a in tabla.items():
                    if abs(amplitud(y[:, lado], f) - a) > 0.01:
                        fallos.append(f"5.1: {'izquierdo' if lado == 0 else 'derecho'} con {amplitud(y[:, lado], f):.3f} "
                                      f"de {f} Hz, se esperaba {a}")
        fuerte = np.stack([0.9 * np.sin(2 * np.pi * 440 * t)] * 6, 1).astype(np.float32)
        r = sd.codificar(fuerte, fs, "5.1", "flac", None, os.path.join(d, "fuerte.mka"), "2.0")
        st, y = leer_salida(os.path.join(d, "fuerte.mka"))
        if "bajado" not in r or np.abs(y).max() > 1.0:
            fallos.append(f"5.1 fuerte: pico {np.abs(y).max():.3f}, «{r}»")
        r = sd.codificar(x51, fs, "5.1(side)", "ac3", 448000, os.path.join(d, "igual.mka"), "igual")
        st, _ = leer_salida(os.path.join(d, "igual.mka"))
        if st["channels"] != 6 or r:
            fallos.append(f"«igual» deja {st['channels']} canales, «{r}»")
    for f_, k, ch, tasa_, quiere in (("ac3", 200, 2, 48000, 192000), ("ac3", 900, 6, 48000, 640000),
                                     ("opus", 510, 1, 48000, 256000), ("aac", 512, 1, 44100, 256000),
                                     ("flac", 192, 2, 48000, None)):
        if sd.kbps_elegido(f_, k, ch, tasa_) != quiere:
            fallos.append(f"{k} kb/s en {f_} con {ch} canales da {sd.kbps_elegido(f_, k, ch, tasa_)}, no {quiere}")
    st = {"codec_name": "ac3", "channels": 6, "bit_rate": "448000", "sample_rate": "48000"}
    for canales, kbps, formato, quiere in (("2.0", None, "ac3", "pasado a 2.0"), ("igual", None, "ac3", None),
                                           ("igual", 448, "ac3", None), ("igual", 192, "ac3", "AC3 192 kb/s"),
                                           ("igual", 192, "flac", None)):
        m = sd.motivo_recodificar(canales, kbps, formato, st, "")
        if (m is None) != (quiere is None) or (quiere and quiere not in m):
            fallos.append(f"sin cortes, {canales} y {kbps} kb/s en {formato}: «{m}»")
    out.append(("canales_y_kbps", "1.0 y 5.1 pasan bien a 2.0, sin saturar; los kb/s pedidos van a los admitidos",
                fallos))
    # con guía, la pista doblada se contrasta con el original (1.4.4, Diagnóstico asesinato S06): un trozo 120 ms tarde
    # se corrige con dos cortes en sus silencios; a la par no se toca; sin relación no se inventa nada; un pico ancho (una
    # envolvente) no es ambiguo y varios iguales (música con ritmo) sí
    fallos = []
    AR = sd.AR
    rng = np.random.default_rng(1)
    n = 300 * AR
    from scipy.signal import butter as _butter, sosfilt as _sosfilt
    me = _sosfilt(_butter(4, 200, "low", fs=AR, output="sos"), rng.standard_normal(n)) * 3
    me *= np.repeat(rng.uniform(0.2, 1.0, n // AR + 1), AR)[:n]
    golpes = np.zeros(n)
    golpes[rng.integers(0, n, 400)] = 1
    me += np.convolve(golpes, np.exp(-np.arange(400) / 60) * rng.standard_normal(400), "same")
    voz = lambda s: _sosfilt(_butter(4, [300, 3400], "band", fs=AR, output="sos"),
                             np.random.default_rng(s).standard_normal(n)) * 0.8
    y = (me + voz(2)).astype(np.float32)
    x = (me + voz(3)).astype(np.float32)
    d = int(0.120 * AR)
    x[100 * AR:200 * AR] = x[100 * AR - d:200 * AR - d].copy()
    for t_ in (100, 200):
        x[int((t_ - 0.4) * AR):int((t_ + 0.4) * AR)] = 0
    db_x = sd.niveles_db(x.reshape(-1, 1), AR)
    L, cs, inf = sd.contrastar_doblada(x, y, [0.0], [], 300.0, lambda: db_x)
    if inf["estado"] != "corregido" or len(L) != 3 or abs(L[1] + 0.120) > 0.003 or abs(L[0]) > 0.003 \
            or abs(L[2]) > 0.003:
        fallos.append(f"trozo 120 ms tarde: {inf['estado']}, L {[round(v * 1000) for v in L]} ms")
    elif any(abs(c["c"] - t_) > 0.5 for c, t_ in zip(cs, (100, 200))):
        fallos.append(f"los cortes van en {[round(c['c'], 2) for c in cs]} s, no en los silencios de 100 y 200")
    else:
        v = sd.verificar_contraste(x, y, L, cs, 300.0)
        if not v["n"] or v["p90"] > 3:
            fallos.append(f"verificación con el castellano: {v.get('p90')} ms ({v['n']} ventanas)")
    if sd.contrastar_doblada(y.copy(), y, [0.0], [], 300.0, lambda: db_x)[2]["estado"] != "igual":
        fallos.append("a la par: no sale «igual»")
    otro = (np.random.default_rng(9).standard_normal(n) * 0.3).astype(np.float32)
    if sd.contrastar_doblada(otro, y, [0.0], [], 300.0, lambda: db_x)[2]["estado"] != "sin_medida":
        fallos.append("un audio sin relación no sale «sin_medida»")
    k = np.arange(-600, 601)
    if sd.ambigua(np.exp(-(k / 15.0) ** 2)):
        fallos.append("un pico ancho se da por ambiguo")
    if not sd.ambigua(0.5 + 0.5 * np.cos(2 * np.pi * k / 30) * np.exp(-(k / 300.0) ** 2)):
        fallos.append("picos iguales cada 30 ms no se dan por ambiguos")
    # 1.4.5: un tramo corto (10 s, sin ventana entera) que va 100 ms tarde se mide con una a su medida; estricto (medido
    # con la imagen), un tramo sin medida se queda donde está; y la corrección que proponen los avisos se puede leer
    xc = x.copy()
    xc[100 * AR:200 * AR] = y[100 * AR:200 * AR]                # (ya sin el trozo tarde de antes)
    for t_ in (100, 200):
        xc[int((t_ - 0.4) * AR):int((t_ + 0.4) * AR)] = 0
    d2 = int(0.100 * AR)
    xc[150 * AR:160 * AR] = y[150 * AR - d2:160 * AR - d2]       # 1:50-1:60 del doblaje, 100 ms tarde
    cortes_c = [dict(c=150.0, q0=149.9, q1=150.1, suelo=-90.0), dict(c=160.0, q0=159.9, q1=160.1, suelo=-90.0)]
    db_c = sd.niveles_db(xc.reshape(-1, 1), AR)
    Lc, _, infc = sd.contrastar_doblada(xc, y, [0.0, 0.0, 0.0], cortes_c, 300.0, lambda: db_c)
    if infc["estado"] != "corregido" or abs(Lc[1] + 0.100) > 0.005:
        fallos.append(f"tramo corto 100 ms tarde: {infc['estado']}, L {[round(v * 1000) for v in Lc]} ms")
    # estricto: el primer tramo va 120 ms tarde y el segundo no tiene nada que compartir (casi solo «voz»): sin estricto
    # va como el de al lado; estricto (medido con la imagen), se queda donde lo pone la imagen
    x0 = (me + voz(3)).astype(np.float32)                       # (el doblaje sin ningún trozo desplazado)
    pocas = x0.copy()
    pocas[:150 * AR] = np.concatenate([np.zeros(d, np.float32), x0[:150 * AR - d]])    # 0-150 s, 120 ms tarde
    # (otros graves: con los mismos más flojos, la correlación, que no mira el volumen, sí lo mediría)
    otros = _sosfilt(_butter(4, 200, "low", fs=AR, output="sos"), np.random.default_rng(5).standard_normal(n)) * 3
    pocas[150 * AR:] = (otros[150 * AR:] + voz(3)[150 * AR:]).astype(np.float32)
    pocas[int(149.6 * AR):int(150.4 * AR)] = 0
    db_p = sd.niveles_db(pocas.reshape(-1, 1), AR)
    corte_p = [dict(c=150.0, q0=149.6, q1=150.4, suelo=-120.0)]
    L_no = sd.contrastar_doblada(pocas, y, [0.0, 0.0], corte_p, 300.0, lambda: db_p)[0]
    L_es = sd.contrastar_doblada(pocas, y, [0.0, 0.0], corte_p, 300.0, lambda: db_p, estricto=True)[0]
    if len(L_no) != 1 or abs(L_no[0] + 0.120) > 0.005:
        fallos.append(f"sin estricto, el tramo sin medida no va como el de al lado: L {[round(v * 1000) for v in L_no]}")
    if len(L_es) != 2 or abs(L_es[0] + 0.120) > 0.005 or abs(L_es[1]) > 1e-9:
        fallos.append(f"estricto, el tramo sin medida no se queda donde estaba: L {[round(v * 1000) for v in L_es]}")
    # (1.4.31) estricto, un trozo de 30 s (unas 4 ventanas) 120 ms tarde no se aparta de la imagen: con menos de
    # CONTRASTE_FIRME ventanas los trozos se iban por picos falsos de la música (El increíble Hulk 3x11 y 3x13); sin
    # estricto, el contraste sí lo ve
    xs = x0.copy()
    xs[120 * AR:150 * AR] = x0[120 * AR - d:150 * AR - d]
    for t_ in (120, 150):
        xs[int((t_ - 0.4) * AR):int((t_ + 0.4) * AR)] = 0
    db_s = sd.niveles_db(xs.reshape(-1, 1), AR)
    L_ns, _, inf_ns = sd.contrastar_doblada(xs, y, [0.0], [], 300.0, lambda: db_s)
    L_s, _, inf_s = sd.contrastar_doblada(xs, y, [0.0], [], 300.0, lambda: db_s, estricto=True)
    if inf_ns["estado"] != "corregido":
        fallos.append(f"sin estricto, el trozo de 30 s 120 ms tarde no se ve ({inf_ns['estado']})")
    if any(abs(v) > 1e-9 for v in L_s):
        fallos.append(f"estricto, un trozo de 30 s (pocas ventanas) se aparta de la imagen: L "
                      f"{[round(v * 1000) for v in L_s]} ms")
    sug = sd.avisos_descolocados([(99.3, 108.6, 1.5, 4, 4)])[0]
    m = re.search(r"«(.+)»", sug)
    try:
        leida = sd.leer_correcciones(m[1]) if m else None
    except ValueError:
        leida = None
    if not leida or abs(leida[0][2] - 1.5) > 1e-6 or leida[0][0] > 99.3 or leida[0][1] < 108.6:
        fallos.append(f"la corrección sugerida no se lee bien: «{m[1] if m else sug}» -> {leida}")
    # el repaso del recorrido: 3 ventanas seguidas de acuerdo (aunque dos sean flojas) y apartadas 30 ms o más hacen
    # trozo aparte; 2, no; y el aviso de un corte dudoso solo si el salto se notaría (40 ms o más)
    pk = np.array([-138.0] * 4 + [-14.0, -15.0, -13.0] + [-138.0] * 4)
    fz = np.array([0.6] * 4 + [0.22, 0.25, 0.35] + [0.6] * 4)
    tr = sd.apartar_seguidas([dict(w0=0, w1=10, d=-0.138, apoyo=[0, 1, 2, 3, 7, 8, 9, 10])], pk, fz)
    if [round(t["d"] * 1000) for t in tr] != [-138, -14, -138]:
        fallos.append(f"repaso: 3 ventanas a -14 dentro de -138 dan {[round(t['d'] * 1000) for t in tr]}")
    pk2, fz2 = pk.copy(), fz.copy()
    fz2[4] = 0.1
    if len(sd.apartar_seguidas([dict(w0=0, w1=10, d=-0.138, apoyo=list(range(11)))], pk2, fz2)) != 1:
        fallos.append("repaso: con solo 2 ventanas a -14 se parte el trozo")
    duda = dict(dudas=[(130.0, 186.0, 137.8)])
    if not sd.avisos_dudas(duda) or "entre 2:10" not in sd.avisos_dudas(duda)[0]:
        fallos.append(f"aviso de corte dudoso: {sd.avisos_dudas(duda)}")
    out.append(("contraste_con_el_original", "con guía, la pista doblada se contrasta con el original y se corrige "
                                             "por trozos solo si hace falta (y los tramos cortos; estricto con la "
                                             "imagen; la corrección sugerida se puede usar)", fallos))
    # el montaje con bloques en otro orden (Top Dog, 1.4.9): el doblaje A C B D de un original A B C D, con los desfases
    # medidos, sale A B C D sin quitar ni rellenar nada; y si al doblaje le faltan 3 s entre B y C, solo esos 3 s van
    # con el original. En orden, lo de siempre: lo que sobra se quita y lo que falta se rellena
    fs = 8000
    rng = np.random.default_rng(4)
    trozo = lambda s: (rng.standard_normal((int(s * fs), 2)) * 0.1).astype(np.float32)
    A, B, C, D = trozo(10), trozo(10), trozo(10), trozo(10)
    es = np.concatenate([A, C, B, D])
    orig = (rng.standard_normal((60 * fs, 2)) * 0.1).astype(np.float32)
    original = lambda tramos: [orig[a:b] for a, b in tramos]
    cortes_m = [dict(c=c, q0=c - 0.1, q1=c + 0.1, suelo=-50.0) for c in (10.0, 20.0, 30.0)]
    fallos = []
    if [sd.es_reordenado(cortes_m, [0.0, 10.0, -10.0, 0.0], 40.0, i) for i in range(3)] != [False, True, False]:
        fallos.append("el bloque que vuelve atrás no se ve como bloque en otro orden")
    out_m, _, rell = sd.montar(es, fs, 0.0, [0.0, 10.0, -10.0, 0.0], cortes_m, 40.0, 0, original)
    F = int(sd.FADE_S * fs)
    dif = np.abs(out_m - np.concatenate([A, B, C, D])).max(1)
    lejos = [i for i in np.where(dif > 1e-6)[0] if min(abs(i - q) for q in range(0, 40 * fs + 1, 10 * fs)) > F]
    if lejos or rell:
        fallos.append(f"A C B D no sale A B C D: {len(lejos)} muestras distintas, rellenos {rell}")
    _, _, rell = sd.montar(es, fs, 0.0, [0.0, 13.0, -10.0, 3.0], cortes_m, 43.0, 0, original)
    if [(round(a / fs, 3), round(b / fs, 3)) for _, a, b, _ in rell] != [(20.0, 23.0)]:
        fallos.append(f"con 3 s que faltan entre B y C, rellenos {[(a / fs, b / fs) for _, a, b, _ in rell]}")
    cortes_o = [dict(c=10.0, q0=9.0, q1=11.0, suelo=-50.0)]
    if sd.limites(cortes_o, [0.0, -1.0], 40.0) != ([0.0, 10.5], [9.5, 40.0]):
        fallos.append(f"en orden, 1 s que sobra: {sd.limites(cortes_o, [0.0, -1.0], 40.0)}")
    out.append(("montaje_en_otro_orden", "bloques en otro orden: no se quita ni se rellena nada (en orden, lo de "
                                         "siempre)", fallos))
    # la comprobación de los empalmes de los rellenos (1.4.6): un relleno de 20-30 s; si el corte va 1 s tarde, lo de
    # justo antes del relleno es lo de después del hueco. También con la lateral callada, solo con la mezcla
    rng = np.random.default_rng(5)
    en = rng.standard_normal(60 * sd.AR).astype(np.float32)
    mal = en.copy()
    mal[19 * sd.AR:20 * sd.AR] = en[29 * sd.AR:30 * sd.AR]
    tarde = en.copy()
    tarde[30 * sd.AR:31 * sd.AR] = en[20 * sd.AR:21 * sd.AR]
    trozos = lambda x: (lambda i0, n: x[i0:i0 + n])
    fallos = []
    if sd.empalmes_dudosos(en, en, [(20.0, 30.0)]):
        fallos.append("avisa de un empalme que está bien")
    for nombre, x, lado, lat, mezcla in (("tarde", mal, "antes", mal, None), ("pronto", tarde, "después", tarde, None),
                                         ("tarde, con la lateral callada", mal, "antes", np.zeros_like(en),
                                          (trozos(mal), trozos(en)))):
        e = sd.empalmes_dudosos(lat, en if mezcla is None else rng.standard_normal(len(en)).astype(np.float32),
                                [(20.0, 30.0)], mezcla)
        if len(e) != 1 or e[0][2] != lado:
            fallos.append(f"empalme {nombre}: {e}")
        elif not any("el empalme del relleno" in a and sd.para_revisar(a) for a in sd.avisos_empalmes(e)):
            fallos.append(f"empalme {nombre}: el aviso no es para revisar: {sd.avisos_empalmes(e)}")
    out.append(("empalme_del_relleno", "un relleno con el empalme 1 s tarde o pronto se avisa, también donde la "
                                       "lateral calla", fallos))
    # el contraste con las voces (1.4.8, Aquellos maravillosos 70 3x04): habla fabricada (frases con tono de voz, sílabas
    # y pausas) y otro ruido de fondo en el doblaje; su primer minuto, 300 ms tarde. Tiene que partir el tramo en la pausa
    # de después de la última frase desplazada (61,86-62,90 s), y no tocar lo que ya mide la onda ni lo que va a la par
    dur = 150.0
    tt_ = np.arange(int(dur * sd.AR)) / sd.AR

    def frases(desplaza):
        out_, r_, s_ = np.zeros(len(tt_), np.float32), np.random.default_rng(11), 0.5
        while s_ < dur - 4:
            d_, f0 = r_.uniform(0.8, 2.5), r_.uniform(110, 220)
            i0, n_ = int(desplaza(s_) * sd.AR), int(d_ * sd.AR)
            t_ = np.arange(n_) / sd.AR
            onda = sum(np.sin(2 * np.pi * f0 * k * t_ + k) / k for k in range(1, 9))
            out_[i0:i0 + n_] += (onda * (0.55 + 0.45 * np.sin(2 * np.pi * 4 * t_))).astype(np.float32)
            s_ += d_ + r_.uniform(0.4, 1.5)
        return out_
    rng = np.random.default_rng(7)
    en = frases(lambda s: s) + 0.05 * rng.standard_normal(len(tt_)).astype(np.float32)
    fondo = 0.05 * rng.standard_normal(len(tt_)).astype(np.float32)
    bien, mal = frases(lambda s: s) + fondo, frases(lambda s: s + 0.3 if s < 60 else s) + fondo
    fallos = []
    for nombre, x, prot, esperado in (("a la par", bien, (), False), ("el primer minuto 300 ms tarde", mal, (), True),
                                      ("lo mismo, donde ya mide la onda", mal, ((10.0, 25.0),), False)):
        _, nc, mov, nuevos, _ = sd.contrastar_voces(x, en, [0.0], [], dur,
                                                    lambda: sd.niveles_db(x.reshape(-1, 1), sd.AR), prot)
        if not esperado and mov:
            fallos.append(f"{nombre}: lo mueve {[(round(a, 1), round(b, 1), round(d * 1000)) for a, b, d, _ in mov]}")
        elif esperado and (len(mov) != 1 or abs(mov[0][2] + 0.3) > 0.02 or nuevos != 1
                           or not 61.86 <= nc[0]["c"] <= 62.90):
            fallos.append(f"{nombre}: {[(round(a, 2), round(b, 2), round(d * 1000)) for a, b, d, _ in mov]}, "
                          f"cortes nuevos {nuevos}" + (f" en {nc[0]['c']:.2f} s" if nc else ""))
    out.append(("contraste_con_las_voces", "sin sonido en común, las voces dicen si el doblaje va desfasado de su imagen "
                                           "y desde dónde (cortado en la pausa justa); lo que mide la onda no se toca",
                fallos))
    # (1.4.26; versión recortada de Crash Canyon 1x01: las voces solas movían 137 ms un trozo que iba bien, y en Becker
    # 1x02, 58 ms) lo mismo con el primer minuto 120 ms tarde: con las voces solas no se toca (es lo que se aparta una
    # voz doblada de la original); si los golpes de los efectos dicen lo mismo, sí
    fallos = []
    mal120 = frases(lambda s: s + 0.12 if s < 60 else s) + fondo
    dbf = lambda: sd.niveles_db(mal120.reshape(-1, 1), sd.AR)
    solas_ = []
    try:
        _, _, mov, _, _ = sd.contrastar_voces(mal120, en, [0.0], [], dur, dbf, solas=solas_)
        if mov:
            fallos.append(f"con las voces solas lo mueve "
                          f"{[(round(a, 1), round(b, 1), round(d * 1000)) for a, b, d, _ in mov]}")
        elif not solas_:
            fallos.append("con las voces solas no se anota lo que no se corrige")
        _, _, mov, _, _ = sd.contrastar_voces(mal120, en, [0.0], [], dur, dbf, golpes=lambda d0, d1, Li: [-0.12] * 5)
        if len(mov) != 1 or abs(mov[0][2] + 0.12) > 0.03:
            fallos.append(f"con golpes que dicen lo mismo: "
                          f"{[(round(a, 1), round(b, 1), round(d * 1000)) for a, b, d, _ in mov]}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("voces_solas", "un desfase pequeño que solo dicen las voces no se corrige; con los golpes de acuerdo, sí",
                fallos))
    # (1.4.26) la imagen también confirma al principio y al final del original: con el margen de búsqueda entero
    # (±0,3 s) se salía y daba «nan» (versión recortada de Xena 6x10: sus 8 primeros segundos, con el audio original)
    fallos = []
    rng_i = np.random.default_rng(5)
    tiempos = np.arange(500) / 25.0

    def unidad(n):
        v = rng_i.standard_normal((n, 16)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    I_, M_ = unidad(500), unidad(500)
    R_ = dict(td=tiempos, Id=I_, Md=M_, to=tiempos, Io=I_, Mo=M_)
    for nombre_i, t0_, t1_, Lg_, finito in (("el principio a desfase 0", 0.0, 8.0, 0.0, True),
                                            ("el final a desfase 0", 12.0, 20.0, 0.0, True),
                                            ("en medio, como siempre", 5.0, 10.0, 0.0, True),
                                            ("el principio 2 s antes del original (no cabe)", 0.0, 8.0, -2.0, False)):
        v_ = sd.parecido_desfase(R_, t0_, t1_, Lg_)
        if bool(np.isfinite(v_)) != finito or (finito and v_ < 0.9):
            fallos.append(f"{nombre_i}: {v_}")
    out.append(("imagen_en_los_bordes", "la imagen confirma un trozo del principio o del final del original", fallos))
    # (1.4.27) un cartel quieto (el aviso del principio de Celebrity Deathmatch, que el castellano lee en voz alta): sin
    # movimiento que comparar, el parecido se quedaba en la mitad de lo que se parece la imagen y el cartel salía como
    # «no se parece a nada»: 7 s de castellano cambiados por el audio original. Con la imagen sola, sí; y un cartel que el
    # original no tiene sigue sin confirmarse
    fallos = []
    rng_c = np.random.default_rng(7)
    t_c = np.arange(500) / 25.0
    bloques = lambda: np.kron(rng_c.integers(0, 2, (12, 16)) * 150.0 + 50.0, np.ones((4, 4)))
    cartel, otro_cartel, mezcla = bloques(), bloques(), bloques()
    movido = [np.kron(rng_c.random((12, 16)) * 200.0 + 25.0, np.ones((4, 4))) for _ in range(300)]

    def video_c(fijo, marca):
        x = np.empty((500, 48, 64), np.float32)
        for i in range(500):
            if i < 200:
                ruido = (rng_c.random((48, 64)) < 0.05) * rng_c.choice([-1.0, 1.0], (48, 64))
                x[i] = fijo + ruido
                x[i][marca] = 255.0
            else:
                x[i] = movido[i - 200]
        return np.clip(x, 0, 255).astype(np.uint8)
    marca_dob, marca_orig = np.s_[0:8, 48:64], np.s_[0:12, 0:16]
    original_c = video_c(cartel * 0.4 + mezcla * 0.6, marca_orig)
    for nombre_c, fijo, debe in (("el mismo cartel, con otra marca de la cadena", cartel, True),
                                 ("un cartel que el original no tiene", otro_cartel, False)):
        R_c = sd.rasgos_de(((t_c, video_c(fijo, marca_dob)), (t_c, original_c)))
        et_c, v_c, _ = sd.etiqueta_plano(R_c, 2.7, 5.4, [0.0, 0.0], 0.0, con_valor=True)
        if (et_c == 0) != debe:
            fallos.append(f"{nombre_c}: {'no se confirma' if debe else 'se confirma'} (parecido {v_c:.2f})")
    out.append(("cartel_quieto", "un cartel quieto se confirma con su imagen; uno que el original no tiene, no", fallos))
    # (1.4.27) un resto de 2,4 s a otro desfase entre dos tramos que van al mismo (Celebrity Deathmatch 1x01: +41 entre
    # dos a +79, con dos cambios de plano que encajaban ahí de casualidad): su imagen va con los de al lado y sobra (se
    # quitaban 38,6 s de castellano para ir allí). Un bloque en otro orden de verdad, con su imagen, se queda
    fallos = []
    rng_v = np.random.default_rng(11)
    to_v, td_v = np.arange(0, 100, 0.08), np.arange(0, 40, 0.08)

    def unidad_v(n):
        v = rng_v.standard_normal((n, 16)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    Io_v, Mo_v = unidad_v(len(to_v)), unidad_v(len(to_v))
    ev_v = np.array([2.0, 5.0, 9.0, 13.0, 16.0, 18.5, 19.8, 22.0, 26.0, 31.0, 35.0])
    ref_v = np.array(sorted([t + 10.0 for t in ev_v if not 18.0 < t < 20.4] + [68.5, 69.8, 90.0]))
    for nombre_v, desfase_imagen, debe in (("su imagen va con los de al lado", 10.0, True),
                                           ("un bloque en otro orden, con su imagen", 50.0, False)):
        j_v = np.round((td_v + np.where((td_v >= 18.0) & (td_v < 20.4), desfase_imagen, 10.0)) / 0.08).astype(int)
        R_v = dict(td=td_v, Id=Io_v[j_v], Md=Mo_v[j_v], to=to_v, Io=Io_v, Mo=Mo_v)
        try:
            _, L_v, quitados_v = sd.sin_idas_y_vueltas([[0.0, 18.0, 10.0], [18.0, 20.4, 50.0], [20.4, 40.0, 10.0]],
                                                       [10.0, 50.0, 10.0], ev_v, ref_v, 0.0, R_v)
        except Exception as e:
            fallos.append(f"{nombre_v}: {type(e).__name__}: {e}")
            continue
        if bool(quitados_v) != debe:
            fallos.append(f"{nombre_v}: {'se queda' if debe else 'se quita'} (desfases {L_v})")
    out.append(("ida_y_vuelta_con_imagen", "un trozo a otro desfase entre dos iguales sobra si su imagen va con ellos; "
                                           "un bloque en otro orden con su imagen, no", fallos))
    # las voces con música fuerte (1.4.11, repaso de puntos débiles): habla real (Vaya Semanita) igual en los dos, a la
    # par, con una canción real (la cabecera de Sandokan) al doble de volumen que en el doblaje va 0,4 s más tarde (la
    # música vuelta a poner): la envolvente sigue a la música y la 1.4.10 lo «corregía» -400 ms. No se toca (y se
    # anota). Y el doblaje entero, música incluida, 0,25 s tarde con la música al mismo volumen: eso sí se corrige
    fallos = []
    try:
        if not carpeta:
            raise LookupError("sin la carpeta de vídeos de prueba")
        def clip(nombre, desde, largo):
            r = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(desde), "-t", str(largo), "-i",
                                os.path.join(carpeta, nombre), "-vn", "-ac", "1", "-ar", str(sd.AR), "-f", "f32le", "-"],
                               capture_output=True)
            return np.frombuffer(r.stdout, np.float32).copy()
        dur = 45.0
        n_ = int(dur * sd.AR)
        habla = clip(OTRO_DIALOGO, 20, dur)[:n_]
        musica = clip("Sandokan - El tigre de Malasia Opening Español.mp4", 1, dur + 1)
        if len(habla) < n_ or len(musica) < n_ + sd.AR // 2:
            raise RuntimeError("no se han podido leer los clips")
        musica *= np.sqrt(np.mean(habla ** 2)) / (np.sqrt(np.mean(musica ** 2)) + 1e-9)
        rng = np.random.default_rng(3)
        ruido = lambda: 0.01 * rng.standard_normal(n_).astype(np.float32)
        sh = int(0.4 * sd.AR)
        x, en = habla + 2 * musica[:n_] + ruido(), habla + 2 * musica[sh:sh + n_] + ruido()
        _, _, mov, _, desc = sd.contrastar_voces(x, en, [0.0], [], dur, lambda: sd.niveles_db(x.reshape(-1, 1), sd.AR))
        if mov:
            fallos.append(f"música movida, voces a la par: lo mueve "
                          f"{[(round(a, 1), round(b, 1), round(d * 1000)) for a, b, d, _ in mov]}")
        elif not desc:
            fallos.append("música movida, voces a la par: no se anota lo que la voz no sostiene")
        sh = int(0.25 * sd.AR)
        todo = habla + musica[sh:sh + n_]
        x, en = np.concatenate([np.zeros(sh, np.float32), todo[:-sh]]) + ruido(), todo + ruido()
        _, _, mov, _, _ = sd.contrastar_voces(x, en, [0.0], [], dur, lambda: sd.niveles_db(x.reshape(-1, 1), sd.AR))
        if len(mov) != 1 or abs(mov[0][2] + 0.25) > 0.02:
            fallos.append(f"el doblaje entero 250 ms tarde: {[(round(a, 1), round(b, 1), round(d * 1000)) for a, b, d, _ in mov]}")
    except LookupError:
        fallos = None                   # (sin vídeos: no se prueba)
    except Exception as e:
        fallos.append(f"no se pudo probar: {e}")
    out.append(("voces_con_musica", "con música fuerte movida y las voces a la par no se toca nada; el doblaje entero "
                                    "desfasado, sí", fallos))
    # el principio con el sonido (1.4.8, Aquellos maravillosos 70 3x04: la cortinilla sonaba dos veces): el doblaje empieza
    # con 1 s de silencio y la misma cortinilla (que acaba en un silencio corto), y a su escena le faltan 2 s; la imagen
    # lo ha puesto todo con el desfase de la escena (+1 s). La cortinilla tiene que ir a -1 s, con el corte entre las dos
    rng = np.random.default_rng(3)
    en = rng.standard_normal(int(60 * sd.AR)).astype(np.float32)
    en[int(5.4 * sd.AR):int(6.0 * sd.AR)] *= 0.01
    dob = np.concatenate([np.zeros(sd.AR, np.float32), en[:6 * sd.AR], en[8 * sd.AR:]])
    fallos = []
    _, nc, partes = sd.extremos_por_sonido(dob, en, [1.0], [], len(dob) / sd.AR,
                                           lambda: sd.niveles_db(dob.reshape(-1, 1), sd.AR))
    if (len(partes) != 1 or partes[0][0] != "Principio" or abs(partes[0][3] + 2.0) > 0.01
            or not 6.3 <= nc[0]["c"] <= 7.1):
        fallos.append(f"principio: {[(l, round(a, 2), round(b, 2), round(d, 3)) for l, a, b, d, _ in partes]}")
    _, _, partes = sd.extremos_por_sonido(en, en, [0.0], [], len(en) / sd.AR, lambda: sd.niveles_db(en.reshape(-1, 1), sd.AR))
    if partes:
        fallos.append(f"con el mismo audio a la par mueve {partes}")
    out.append(("principio_con_el_sonido", "medido con la imagen, la cortinilla del principio va donde la pone su sonido "
                                           "(no suena dos veces), cortada antes de la escena", fallos))
    # los golpes con huecos (1.4.10, Top Dog 24:48-26:54: golpes a ratos, todos a +300 ms, con medio minuto de diálogo sin
    # golpes en medio; solo se corregían los trozos con tres ventanas seguidas). Tres tramos; en el del medio los golpes
    # del doblaje van 300 ms adelantados al principio y al final, y en su mitad no hay ninguno: se mueve entero
    fs_g = sd.GOLPES_FS
    rng = np.random.default_rng(11)
    dur_g = 120.0
    y = (0.01 * rng.standard_normal(int(dur_g * fs_g))).astype(np.float32)
    x = (0.01 * rng.standard_normal(int(dur_g * fs_g))).astype(np.float32)     # (cada uno con su fondo)
    t_g = 1.0
    while t_g < dur_g - 1:
        if not 45.0 <= t_g < 75.0:          # (el diálogo: sin golpes)
            golpe = (rng.standard_normal(int(0.006 * fs_g)) * np.hanning(int(0.006 * fs_g))).astype(np.float32)
            j = int(t_g * fs_g)
            y[j:j + len(golpe)] += golpe
            k = int((t_g - 0.3 if 30.0 <= t_g < 90.0 else t_g) * fs_g)
            x[k:k + len(golpe)] += golpe
        t_g += rng.uniform(0.25, 0.9)
    cortes_g = [dict(c=30.0, q0=30.0, q1=30.0, suelo=-60.0), dict(c=90.0, q0=90.0, q1=90.0, suelo=-60.0)]
    nL, nc, mov, nuevos = sd.contrastar_golpes(x, y, [0.0, 0.0, 0.0], cortes_g, dur_g,
                                               lambda: sd.niveles_db(x.reshape(-1, 1), fs_g), (), fs_g)
    fallos = []
    if (len(mov) != 1 or abs(mov[0][0] - 30.0) > 0.01 or abs(mov[0][1] - 90.0) > 0.01 or abs(mov[0][2] - 0.3) > 0.02
            or nuevos != 0 or len(nL) != 3 or abs(nL[0]) > 1e-9 or abs(nL[2]) > 1e-9):
        fallos.append(f"mueve {[(round(a, 2), round(b, 2), round(d * 1000)) for a, b, d, _ in mov]}, cortes nuevos "
                      f"{nuevos}, desfases {[round(v, 3) for v in nL]}")
    out.append(("golpes_con_huecos", "los golpes de un tramo cuentan juntos aunque haya un rato sin golpes en medio: se "
                                     "mueve entero, y lo de al lado no", fallos))
    # lo poco desplazado junto a una racha (1.4.11, Locomundo de Tex Avery 1x60: 0:43-1:01 a -48 ms entre -74 y -144 se
    # quedaba en 0, una isla con dos cortes): un tramo con los golpes del doblaje 74 ms tarde (0-30 s), 40 ms (30-50 s) y
    # 144 ms (50-100 s). Lo del medio va con lo de antes: un solo corte, a ±1,5 s de los 50 s (con lo que mide cada lado
    # junto al corte: con la mediana de todo lo de antes caía en 45 s)
    rng = np.random.default_rng(12)
    dur_g = 100.0
    y = (0.01 * rng.standard_normal(int(dur_g * fs_g))).astype(np.float32)
    x = (0.01 * rng.standard_normal(int(dur_g * fs_g))).astype(np.float32)
    t_g = 1.0
    while t_g < dur_g - 1:
        golpe = (rng.standard_normal(int(0.006 * fs_g)) * np.hanning(int(0.006 * fs_g))).astype(np.float32)
        y[int(t_g * fs_g):int(t_g * fs_g) + len(golpe)] += golpe
        k = int((t_g + (0.074 if t_g < 30.0 else 0.040 if t_g < 50.0 else 0.144)) * fs_g)
        x[k:k + len(golpe)] += golpe
        t_g += rng.uniform(0.25, 0.9)
    nL, nc, mov, nuevos = sd.contrastar_golpes(x, y, [0.0], [], dur_g,
                                               lambda: sd.niveles_db(x.reshape(-1, 1), fs_g), (), fs_g)
    fallos = []
    if (len(mov) != 2 or abs(mov[0][0]) > 0.01 or abs(mov[0][2] + 0.074) > 0.01 or abs(mov[1][2] + 0.144) > 0.01
            or not 48.5 <= mov[0][1] <= 51.5 or nuevos != 1):
        fallos.append(f"mueve {[(round(a, 2), round(b, 2), round(d * 1000)) for a, b, d, _ in mov]}, cortes nuevos "
                      f"{nuevos}")
    out.append(("golpes_poco_junto", "lo que se aparta poco junto a una corrección va con ella (sin isla en 0 ni corte de "
                                     "más)", fallos))
    # el corte en un hueco sin golpes (1.4.11, Locomundo 1x60 con 300 ms metidos: caía al principio del hueco, 8 s antes):
    # -74 ms con golpes en 0-40 s, -144 ms en 60-100 s y sin golpes en medio (el cambio, en 50 s). En la mitad del hueco
    # (la 1.4.10: 56,1 s y 41,9 s según el ruido)
    fallos = []
    for semilla in (12, 14):
        rng = np.random.default_rng(semilla)
        y = (0.01 * rng.standard_normal(int(dur_g * fs_g))).astype(np.float32)
        x = (0.01 * rng.standard_normal(int(dur_g * fs_g))).astype(np.float32)
        t_g = 1.0
        while t_g < dur_g - 1:
            if not 40.0 <= t_g < 60.0:
                golpe = (rng.standard_normal(int(0.006 * fs_g)) * np.hanning(int(0.006 * fs_g))).astype(np.float32)
                y[int(t_g * fs_g):int(t_g * fs_g) + len(golpe)] += golpe
                k = int((t_g + (0.074 if t_g < 50.0 else 0.144)) * fs_g)
                x[k:k + len(golpe)] += golpe
            t_g += rng.uniform(0.25, 0.9)
        nL, nc, mov, nuevos = sd.contrastar_golpes(x, y, [0.0], [], dur_g,
                                                   lambda: sd.niveles_db(x.reshape(-1, 1), fs_g), (), fs_g)
        if len(mov) != 2 or not 48.0 <= mov[0][1] <= 52.0 or nuevos != 1:
            fallos.append(f"ruido {semilla}: mueve {[(round(a, 2), round(b, 2), round(d * 1000)) for a, b, d, _ in mov]}, "
                          f"cortes nuevos {nuevos}")
    out.append(("golpes_corte_en_hueco", "entre dos desplazamientos con un hueco sin golpes, el corte va en la mitad del "
                                         "hueco", fallos))
    # una ventana suelta que no va con nada no frena (1.4.11, Locomundo 1x60 con 300 ms metidos: una ventana a +565 ms
    # entre una racha a -448 y otra a -111 dejaba 16 s en 0 con dos cortes). Con lo que miden las ventanas puesto a mano:
    # -448 ms en 0-45 s, una sola a +565 en 50 s y -111 ms en 56-90 s: un corte, sin nada en 0 entre las dos. (Con ruido
    # en vez de golpes, dónde caen los cortes es cosa del ruido y la 1.4.10 también sale bien aquí: lo que demuestra el
    # arreglo es la copia de Locomundo con fallos metidos; esto guarda que no vuelva)
    fallos = []
    medir_ = sd.medir_golpes
    try:
        for nombre, suelta, esperado in (("suelta a +565 ms", 0.565, 1),):
            def falso(gx, gy, t, L, suelta=suelta):
                return -0.448 if t < 45.0 else -0.111 if 56.0 <= t < 90.0 else suelta if abs(t - 50.0) < 0.5 else None
            sd.medir_golpes = falso
            ruido_g = (0.01 * np.random.default_rng(1).standard_normal(int(100 * fs_g))).astype(np.float32)
            nL, nc, mov, nuevos = sd.contrastar_golpes(ruido_g, ruido_g, [0.0], [], 100.0,
                                                       lambda: sd.niveles_db(ruido_g.reshape(-1, 1), fs_g), (), fs_g)
            if nuevos != esperado or (esperado == 1 and [round(d, 3) for _, _, d, _ in mov] != [-0.448, -0.111]):
                fallos.append(f"{nombre}: mueve {[(round(a, 2), round(b, 2), round(d * 1000)) for a, b, d, _ in mov]}, "
                              f"cortes nuevos {nuevos} (tenían que ser {esperado})")
    finally:
        sd.medir_golpes = medir_
    out.append(("golpes_suelta", "una ventana suelta que no va con nada no hace de barrera (una que mide 0, sí)",
                fallos))
    # golpes fiables (1.4.10, Top Dog): una explosión colocada distinto en la mezcla del doblaje arrastraba las ventanas
    # que la contenían (66:43-67:01, +517 ms), y la rejilla de 10 ms decidía sola entre dos picos donde los golpes eran
    # flojos (70:09-70:26: +150 con la del doblaje, +1 con la del resultado). Doblaje bien colocado con un golpe muy
    # fuerte 500 ms más tarde: no se mueve nada; y el mismo audio, con el desfase a media trama o a un cuarto, mide igual
    rng = np.random.default_rng(13)
    y = (0.01 * rng.standard_normal(int(dur_g * fs_g))).astype(np.float32)
    x = (0.01 * rng.standard_normal(int(dur_g * fs_g))).astype(np.float32)
    t_g = 1.0
    while t_g < dur_g - 1:
        golpe = (rng.standard_normal(int(0.006 * fs_g)) * np.hanning(int(0.006 * fs_g))).astype(np.float32)
        a_g = rng.uniform(0.15, 0.4)
        if not 45.0 <= t_g < 75.0:          # (alrededor de la explosión, diálogo: ningún otro golpe)
            y[int(t_g * fs_g):int(t_g * fs_g) + len(golpe)] += a_g * golpe
            x[int(t_g * fs_g):int(t_g * fs_g) + len(golpe)] += a_g * golpe
        t_g += rng.uniform(0.4, 1.2)
    fuerte = (rng.standard_normal(int(0.03 * fs_g)) * np.hanning(int(0.03 * fs_g))).astype(np.float32) * 6.0
    y[int(60.0 * fs_g):int(60.0 * fs_g) + len(fuerte)] += fuerte
    x[int(60.5 * fs_g):int(60.5 * fs_g) + len(fuerte)] += fuerte
    fallos = []
    _, _, mov, _ = sd.contrastar_golpes(x, y, [0.0], [], dur_g, lambda: sd.niveles_db(x.reshape(-1, 1), fs_g), (), fs_g)
    if mov:
        fallos.append(f"un solo golpe desplazado mueve {[(round(a, 1), round(b, 1), round(d * 1000)) for a, b, d, _ in mov]}")
    medidas = []
    for frac in (0.0, 0.25, 0.5, 0.75):        # (el desfase, a esa fracción de trama de 10 ms)
        dl = int(round((3.0 + frac * 0.01) * fs_g))
        gx_ = sd.senal_golpes(np.concatenate([np.zeros(dl, np.float32), y]), fs_g)
        gy_ = sd.senal_golpes(y, fs_g)
        medidas.append([sd.medir_golpes(gx_, gy_, t + dl / fs_g, -dl / fs_g) for t in (20.0, 40.0, 80.0)])
    for m_ in medidas[1:]:
        if any((u is None) != (v is None) or (u is not None and abs(u - v) > 0.003) for u, v in zip(m_, medidas[0])):
            fallos.append(f"con el desfase a media trama o a un cuarto mide distinto: {medidas}")
            break
    if any(v is None or abs(v) > 0.003 for v in medidas[0]):
        fallos.append(f"el mismo audio no mide 0: {medidas[0]}")
    out.append(("golpes_fiables", "un solo golpe desplazado no mueve nada, y lo medido no depende de dónde caiga la "
                                  "rejilla de 10 ms", fallos))
    # las frases enteras en los bordes (1.4.10, Top Dog, la cabecera): un recorte de 1,8 s centrado en el corte partía dos
    # frases; tiene que ir donde sus dos bordes caen en pausas de la voz (lo de antes y lo de después, donde iban)
    fs_v = 16000
    tt_v = np.arange(int(30 * fs_v)) / fs_v

    def voces(tramos):
        z = (0.003 * np.random.default_rng(5).standard_normal(len(tt_v))).astype(np.float32)
        for a_, b_ in tramos:
            m_ = (tt_v >= a_) & (tt_v < b_)
            t_ = tt_v[m_] - a_
            z[m_] += (0.3 * sum(np.sin(2 * np.pi * 160 * k * t_) / k for k in range(1, 9))
                      * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t_))).astype(np.float32)
        return z.reshape(-1, 1)
    es_v = voces([(10.0, 12.0), (12.6, 13.4), (14.6, 16.0)])
    db_v = sd.niveles_db(es_v, fs_v)
    fallos = []
    c_v = [dict(c=12.3, q0=12.2, q1=12.4, suelo=-40.0)]
    sd.recortes_en_pausas(es_v, fs_v, c_v, [0.0, -1.8], 30.0, db_v)
    s_v = c_v[0]["c"] - 0.9
    if not (12.03 <= s_v <= 12.57 and 13.43 <= s_v + 1.8 <= 14.57):
        fallos.append(f"el recorte va en {s_v:.2f}-{s_v + 1.8:.2f} s (tenía que empezar tras la frase de 10-12 s y "
                      "acabar entre 13,4 y 14,6 s)")
    # un trozo de voz corto que sigue enseguida en lo que se quita es una frase partida (el «¿Por» de «¿Por qué?»): de
    # las dos formas de quitar 2,5 s con los bordes en pausas, la que no lo deja colgando
    es_p = voces([(10.0, 11.5), (11.85, 12.05), (12.4, 13.0), (13.3, 13.95), (15.0, 16.0)])
    c_p = [dict(c=12.25 + 1.25, q0=12.1, q1=12.4, suelo=-40.0, reordenado=False)]
    sd.recortes_en_pausas(es_p, fs_v, c_p, [0.0, -2.5], 30.0, sd.niveles_db(es_p, fs_v))
    s_p = c_p[0]["c"] - 1.25
    if not (11.5 <= s_p <= 11.85 and 13.95 <= s_p + 2.5 <= 15.0):
        fallos.append(f"con una frase partida, el recorte va en {s_p:.2f}-{s_p + 2.5:.2f} s (tenía que empezar entre "
                      "11,5 y 11,85 s, sin dejar suelto el trozo de 11,85-12,05 s)")
    c_v = [dict(c=14.0, q0=13.5, q1=14.5, suelo=-60.0)]          # (ya en una pausa: no se toca)
    sd.recortes_en_pausas(es_v, fs_v, c_v, [0.0, -0.5], 30.0, db_v)
    if abs(c_v[0]["c"] - 14.0) > 1e-9:
        fallos.append(f"un recorte que ya cae en una pausa se mueve a {c_v[0]['c']:.2f} s")
    # lo que no se coloca (la imagen acaba en 7,5 s y vuelve en 15 s) empieza tras la frase que cruza 7,5 s y acaba antes
    # de la que cruza 15 s
    es_z = voces([(5.0, 8.0), (14.6, 17.0)])
    silero = sd.voz_silero_en
    try:
        sd.voz_silero_en = lambda *a: None          # (la banda sola: la voz fabricada no es habla para Silero)
        zonas_v = [dict(d0=7.5, d1=15.0)]
        sd.bordes_de_zonas(es_z, fs_v, zonas_v, [0.0], [], 30.0)
        if not (8.03 <= zonas_v[0]["d0"] <= 8.5 and 14.0 <= zonas_v[0]["d1"] <= 14.57):
            fallos.append(f"lo que no se coloca va de {zonas_v[0]['d0']:.2f} a {zonas_v[0]['d1']:.2f} s (tenía que ir "
                          "de tras la frase que acaba en 8 s a antes de la que empieza en 14,6 s)")
        # (1.4.21) con Silero de segunda medida (uno de mentira, que oye lo que se le dice): si oye una pausa de
        # verdad donde está el borde, no se mueve; si donde lo lleva la banda aún oye voz, al final de esa voz; y una voz
        # que sigue más allá de lo que se escucha no es un principio ni un final de frase
        for voz_s, esperado, que in (([(5.0, 7.2), (7.7, 8.0)], (7.49, 7.51), "con una pausa de 0,5 s en el borde"),
                                     ([(5.0, 8.2)], (8.2, 8.3), "con la voz hasta 8,2 s"),
                                     ([(0.0, 30.0)], (7.49, 7.51), "con voz más allá de lo que se escucha")):
            sd.voz_silero_en = lambda x, fs, a, b, v=voz_s: [(max(s, a), min(e, b)) for s, e in v if e > a and s < b]
            zonas_v = [dict(d0=7.5, d1=15.0)]
            sd.bordes_de_zonas(es_z, fs_v, zonas_v, [0.0], [], 30.0)
            if not esperado[0] <= zonas_v[0]["d0"] <= esperado[1]:
                fallos.append(f"{que}, lo que no se coloca empieza en {zonas_v[0]['d0']:.2f} s (se esperaba "
                              f"{esperado[0]:.2f}-{esperado[1]:.2f})")
    finally:
        sd.voz_silero_en = silero
    out.append(("frases_enteras", "un recorte va donde sus dos bordes caen en pausas de la voz, y lo que no se coloca, "
                                  "del final de una frase al principio de otra", fallos))
    # el recorte, dentro de donde la medida pone el salto (1.4.11, repaso de puntos débiles) salvo que ahí parta una frase
    # (1.4.13, El último superviviente 1x01; el usuario: ninguna frase partida, ni en castellano ni en inglés): la imagen
    # dice que sobra 1 s entre dos cambios de plano (12,0 y 13,3 s) y ahí dentro no hay dónde quitarlo sin partir la
    # frase de 12,4-14,5 s. A 1 s antes hay dos pausas justas, pero eso sería quitar entera la frase de 11,3-11,9 s, que
    # el original tiene (la 1.4.10 lo hacía): eso nunca. Va en la pausa de después de esa frase (la imagen, ese rato, 1 s
    # desplazada): no se quita ninguna frase ni se parte. Y con el margen del audio, igual
    fallos = []
    es_e = voces([(9.0, 10.8), (11.3, 11.9), (12.4, 14.5)])
    db_e = sd.niveles_db(es_e, fs_v)
    c_e = [sd.punto_entre(db_e, 12.0, 13.3, -1.0)]
    sd.recortes_en_pausas(es_e, fs_v, c_e, [0.0, -1.0], 30.0, db_e)
    q0_e, q1_e = c_e[0]["c"] - 0.5, c_e[0]["c"] + 0.5
    if not 14.5 <= q0_e <= 15.0:
        fallos.append(f"lo que se quita va de {q0_e:.2f} a {q1_e:.2f} s (tenía que ir en la pausa de después de la frase "
                      "de 12,4-14,5 s: sin partirla ni quitar la de 11,3-11,9 s)")
    c_a = [dict(sd.punto_silencio(db_e, 12.6, 0.1), entre=(11.95, 13.35))]
    sd.recortes_en_pausas(es_e, fs_v, c_a, [0.0, -1.0], 30.0, db_e)
    if not 14.5 <= c_a[0]["c"] - 0.5 <= 15.0:
        fallos.append(f"con el margen del audio, lo que se quita va de {c_a[0]['c'] - 0.5:.2f} a {c_a[0]['c'] + 0.5:.2f} s")
    # y si dentro hay dónde quitarlo limpio, ahí, aunque fuera haya pausas más largas
    es_l = voces([(9.0, 10.8), (11.3, 11.9), (12.0, 12.3), (13.6, 14.5)])
    db_l = sd.niveles_db(es_l, fs_v)
    c_l = [sd.punto_entre(db_l, 12.0, 14.0, -1.0)]
    sd.recortes_en_pausas(es_l, fs_v, c_l, [0.0, -1.0], 30.0, db_l)
    if not (12.0 - 1e-6 <= c_l[0]["c"] - 0.5 and c_l[0]["c"] + 0.5 <= 14.0 + 1e-6):
        fallos.append(f"con sitio limpio dentro, lo que se quita va de {c_l[0]['c'] - 0.5:.2f} a "
                      f"{c_l[0]['c'] + 0.5:.2f} s, fuera de los cambios de plano (12,0-14,0 s)")
    out.append(("recorte_en_su_sitio", "un recorte no sale de donde la medida pone el salto salvo para no partir una "
                                       "frase, y nunca se lleva una frase que el original tiene", fallos))
    # (1.4.12) dos trozos del doblaje en el mismo sitio del original (El último superviviente 1x02, lo de antes de las
    # pausas): imagen y sonido fabricados (fotogramas al azar, 10 por segundo, y ruido), con 30 s de 150-180 del original
    # metidos en el 60 del doblaje. Medido mal a propósito: el avance encima de su escena (+90) y 90-120 con un desfase
    # donde la imagen no está (-10, no -30). 90-120 vuelve a -30 (paso 1), el avance no se coloca (paso 2) y el recorte
    # de 30 s va en 60-90. Medido como lo dejaba el audio en la prueba avance_escena (el avance con el tramo de antes), lo
    # mismo (paso 3). Y bien medido no se toca nada
    fallos = []
    rng = np.random.default_rng(7)
    fo = rng.integers(0, 256, (240 * 10, 48, 64), dtype=np.uint8)
    au = rng.standard_normal(240 * sd.AR).astype(np.float32)
    partes_r = [(0, 60), (150, 180), (60, 240)]
    fd = np.concatenate([fo[x * 10:y * 10] for x, y in partes_r])
    ad = np.concatenate([au[x * sd.AR:y * sd.AR] for x, y in partes_r])
    img_r = ((np.arange(len(fd)) / 10, fd), (np.arange(len(fo)) / 10, fo))
    for nombre_r, segs_r in (("con el avance colocado", [[0.0, 60.0, 0.0], [60.0, 90.0, 90.0], [90.0, 120.0, -10.0],
                                                          [120.0, 270.0, -30.0]]),
                             ("con el avance en el tramo de antes", [[0.0, 90.0, 0.0], [90.0, 270.0, -30.0]])):
        msgs = []
        try:
            nuevos_r, entre_r, av_r = sd.repeticiones_en_audio([list(s) for s in segs_r], {}, 0.0, None, 0.0, img_r, ad,
                                                               au, msgs.append)
        except Exception as e:
            fallos.append(f"{nombre_r}: revienta ({e})")
            continue
        bien = (len(nuevos_r) == 2 and abs(nuevos_r[0][1] - 60) < 0.3 and abs(nuevos_r[0][2]) < 0.01
                and abs(nuevos_r[1][0] - 90) < 0.3 and abs(nuevos_r[1][2] + 30) < 0.01 and 0 in entre_r
                and abs(entre_r[0][0] - 60) < 0.3 and abs(entre_r[0][1] - 90) < 0.3
                and any("no está en el original" in x for x in av_r))
        if not bien:
            fallos.append(f"{nombre_r}: sale {[[round(x, 2) for x in s] for s in nuevos_r]}, huecos "
                          f"{ {i: (round(v[0], 2), round(v[1], 2)) for i, v in entre_r.items()} }, avisos {av_r}")
        dice = [x[:27] for x in msgs]
        if len(segs_r) == 4 and not ("Desfase con la imagen: 1:30" in dice and "Repetición: 1:00.00-1:30.00" in dice):
            fallos.append(f"{nombre_r}: no lo dice el informe ({msgs})")
    # (bien medido: al doblaje le faltan 60-90 del original, y eso no se toca)
    segs_b = [[0.0, 60.0, 0.0], [60.0, 210.0, 30.0]]
    fd_b, ad_b = np.concatenate([fo[:600], fo[900:]]), np.concatenate([au[:60 * sd.AR], au[90 * sd.AR:]])
    img_b = ((np.arange(len(fd_b)) / 10, fd_b), img_r[1])
    if sd.repeticiones_en_audio(segs_b, {}, 0.0, None, 0.0, img_b, ad_b, au, lambda *_: None)[0] is not segs_b:
        fallos.append("bien medido, cambia algo")
    out.append(("repeticiones", "dos trozos del doblaje en el mismo sitio del original: se queda el que dice la imagen "
                                "(o el largo) y lo que no está en el original va en el recorte", fallos))
    # formato «Original»: una pista E-AC3 5.1 y otra FLAC de 24 bits se vuelven a codificar con sus mismos parámetros
    # (códec, frecuencia, canales, distribución, bits y bitrate) y se rechaza lo que no se puede conservar
    fallos = []
    with tempfile.TemporaryDirectory(prefix="formato_original_") as d:
        fs = 48000
        t = np.arange(fs * 2) / fs
        senal = lambda ch: np.column_stack([0.15 * np.sin(2 * np.pi * (200 + 90 * i) * t)
                                            for i in range(ch)]).astype(np.float32)
        for codec, layout, ch, extra in (("eac3", "5.1(side)", 6, ["-b:a", "256000"]),
                                         ("flac", "stereo", 2, ["-sample_fmt", "s32", "-bits_per_raw_sample", "24"])):
            fuente = os.path.join(d, f"fuente_{codec}.mka")
            r = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(fs), "-ch_layout", layout, "-i", "-",
                                "-c:a", sd.ENCODERS_ORIGINALES[codec]] + extra + [fuente],
                               input=senal(ch).tobytes(), capture_output=True)
            if r.returncode:
                fallos.append(f"{codec}: no se pudo fabricar la fuente ({r.stderr.decode(errors='replace')[-200:]})")
                continue
            st = sd.probe_audio(fuente)
            salida = os.path.join(d, f"salida_{codec}.mka")
            try:
                plan = sd.preparar_original(fuente, st, salida, lambda *_: None)
                sd.codificar_original(senal(ch), plan, salida, lambda *_: None)
                real = sd.probe_audio(salida)
            except Exception as e:
                fallos.append(f"{codec}: revienta ({e})")
                continue
            for campo in ("codec_name", "sample_rate", "channels", "channel_layout"):
                if str(real.get(campo)) != str(st.get(campo)):
                    fallos.append(f"{codec}: {campo} {st.get(campo)} -> {real.get(campo)}")
            if codec == "flac" and sd.bits_audio(real) != 24:
                fallos.append(f"flac: sale con {sd.bits_audio(real)} bits en vez de 24")
            try:
                sd.codificar_original(senal(ch), plan, salida, lambda *_: None)
                fallos.append(f"{codec}: sobrescribe un audio que ya existe")
            except RuntimeError:
                pass
        try:
            sd.preparar_original("x.mka", dict(codec_name="truehd", profile="Dolby TrueHD + Dolby Atmos", _n=1,
                                               sample_rate="48000", channels=8), "y.mka", lambda *_: None)
            fallos.append("acepta Atmos (no se puede reconstruir)")
        except RuntimeError:
            pass
        try:
            sd.sincronizar("a.mka", "b.mkv", os.path.join(d, "c.mka"), formato="original", canales="2.0")
            fallos.append("el formato Original acepta cambiar los canales")
        except ValueError:
            pass
    out.append(("formato_original", "el formato «Original» conserva los parámetros de cada pista o da error", fallos))
    # referencia fija (--mantener-original): el mapa pasa al reloj del original (velocidad 1: el vídeo no se toca)
    fallos = []
    mapa = dict(pre=1.0, k=0.001, L=[0.5, 2.0], inicios=[0.0, 60.0], fines=[60.0, 120.0], vel=[25, 24],
                curva=[[0.0, 0.0], [100.0, 1.0]])
    f = sd.Fraction(25, 24)
    nuevo = sd.mapa_al_original(mapa, f)
    if nuevo["vel"] != [1, 1] or sd.velocidad_del_mapa(nuevo) != 1:
        fallos.append(f"velocidad {nuevo['vel']}")
    if abs(nuevo["pre"] - float(f)) > 1e-9 or abs((1 + nuevo["k"]) - 1.001 * float(f)) > 1e-9:
        fallos.append(f"pre/k: {nuevo['pre']}, {nuevo['k']}")
    if [round(x, 9) for x in nuevo["L"]] != [round(x * float(f), 9) for x in mapa["L"]]:
        fallos.append(f"L: {nuevo['L']}")
    if nuevo["velocidad_doblaje"] != [25, 24] or not nuevo["referencia_fija"]:
        fallos.append("no apunta la velocidad del doblaje")
    with tempfile.TemporaryDirectory(prefix="referencia_fija_") as d:
        x = np.random.default_rng(0).uniform(-0.2, 0.2, (48000, 2)).astype(np.float32)
        try:
            with sd.muestras_al_original(x, 48000, f) as y:
                n = len(y)
            if abs(n - round(len(x) * float(f))) > 4:
                fallos.append(f"muestras: {n} en vez de {round(len(x) * float(f))}")
        except Exception as e:
            fallos.append(f"muestras: revienta ({e})")
        srt = os.path.join(d, "s.srt")
        with open(srt, "w", encoding="utf-8") as fh:
            fh.write("1\n00:00:24,000 --> 00:00:48,000\nHola\n")
        sd.escalar_subtitulo(srt, f)
        with open(srt, encoding="utf-8") as fh:
            if "00:00:25,000 --> 00:00:50,000" not in fh.read():
                fallos.append("el subtítulo no pasa al reloj del original")
    if sd.referencia_requiere_cambio():
        fallos.append("sin --mantener-original pide cambiar el reloj")
    out.append(("referencia_fija", "con el original fijo, mapa, muestras y subtítulos van a su reloj", fallos))
    # --solo-video: tras verificar el MKV solo se borran los auxiliares de ese trabajo, nunca las entradas; si el MKV
    # no tiene las pistas esperadas, no se borra nada
    fallos = []
    with tempfile.TemporaryDirectory(prefix="solo_video_") as d:
        ori, dob = os.path.join(d, "Serie 1x01.mkv"), os.path.join(d, "Serie 1x01 castellano.mka")
        salida = os.path.join(d, "Serie 1x01 castellano_[es-ES]_SYNC.mka")
        mkv = os.path.join(d, "Serie 1x01 [Dual].mkv")
        hechos = [subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=25:d=1", "-f",
                                  "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "1", "-c:v", "mpeg4", "-c:a",
                                  "flac", ori], capture_output=True).returncode,
                  subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "1",
                                  "-c:a", "flac", salida], capture_output=True).returncode,
                  subprocess.run(["ffmpeg", "-v", "error", "-i", ori, "-i", salida, "-map", "0", "-map", "1", "-c",
                                  "copy", mkv], capture_output=True).returncode]
        if any(hechos):
            fallos.append("no se pudieron fabricar los archivos")
        else:
            informe = os.path.splitext(salida)[0] + "_informe.txt"
            srt = os.path.splitext(salida)[0] + ".srt"
            ajeno = os.path.join(d, "otro_informe.txt")
            for ruta in (informe, srt, ajeno, dob):
                open(ruta, "w").close()
            try:
                sd.finalizar_solo_video(mkv, salida, ori, audios=[salida, salida], subtitulos=[srt], fuentes=[dob],
                                        p=lambda *_: None)
                fallos.append("con una pista de menos en el MKV, borra")
            except RuntimeError:
                pass
            if not all(os.path.exists(x) for x in (salida, informe, srt)):
                fallos.append("con la verificación fallida ha borrado algo")
            sd.finalizar_solo_video(mkv, salida, ori, audios=[salida], subtitulos=[], fuentes=[dob, ori],
                                    p=lambda *_: None)
            if any(os.path.exists(x) for x in (salida, informe)):
                fallos.append("no borra el audio sincronizado o su informe")
            if not all(os.path.exists(x) for x in (ori, dob, mkv, ajeno, srt)):
                fallos.append("borra algo que no es suyo (entradas, MKV, otros archivos o lo no muxeado)")
    out.append(("solo_video", "--solo-video verifica el MKV y solo borra los auxiliares de ese trabajo", fallos))
    # (1.4.24; El increíble Hulk 1x02: «no pusiste los forzados como predeterminados») con forzados, ellos son el único
    # subtítulo predeterminado: el del doblaje que ya lo era deja de serlo (el reproductor elegía ese); con mkvmerge y
    # con ffmpeg
    fallos = []
    with tempfile.TemporaryDirectory(prefix="forzados_pred_") as d:
        raw_p, aud_p = os.path.join(d, "raw.mkv"), os.path.join(d, "cast.mka")
        forz_p, sub_p = os.path.join(d, "forz.srt"), os.path.join(d, "sub.srt")
        hechos = [subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=25:d=2", "-f",
                                  "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "2", "-c:v", "mpeg4", "-c:a", "flac",
                                  raw_p], capture_output=True).returncode,
                  subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "2",
                                  "-c:a", "flac", aud_p], capture_output=True).returncode]
        for ruta in (forz_p, sub_p):
            with open(ruta, "w", encoding="utf-8") as fh:
                fh.write("1\n00:00:00,500 --> 00:00:01,500\nHola\n")
        if any(hechos):
            fallos.append("no se pudieron fabricar los archivos")
        else:
            subs_p = [dict(ruta=sub_p, idioma="spa", titulo="Español", pred=True, forz=False, cod="UTF-8")]
            antes_mkv = sd.ruta_mkvmerge
            try:
                for con, ruta_mkv in (("mkvmerge", antes_mkv), ("ffmpeg", lambda: None)):
                    if con == "mkvmerge" and not antes_mkv():
                        continue
                    sd.ruta_mkvmerge = ruta_mkv
                    mkv_p = os.path.join(d, f"final_{con}.mkv")
                    sd.muxear(raw_p, aud_p, mkv_p, forzados=forz_p, subtitulos=subs_p, p=lambda *_: None)
                    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries",
                                        "stream_disposition=default,forced:stream_tags=title", "-of", "json", mkv_p],
                                       capture_output=True, text=True, encoding="utf-8", errors="replace")
                    pred = [(s.get("tags") or {}).get("title") for s in json.loads(r.stdout or "{}").get("streams", [])
                            if (s.get("disposition") or {}).get("default")]
                    if pred != ["Forzados"]:
                        fallos.append(f"con {con}: predeterminados {pred} (solo tendrían que ser los forzados)")
            except Exception as e:
                fallos.append(f"revienta ({type(e).__name__}: {e})")
            finally:
                sd.ruta_mkvmerge = antes_mkv
    out.append(("forzados_predeterminados", "con forzados, ellos son el único subtítulo predeterminado del vídeo muxeado",
                fallos))
    # (1.4.24; del PR de un compañero del usuario) cómo empareja la ventana, sin abrirla: un doblaje y una RAW solos van
    # juntos aunque los nombres no coincidan («Manual»); con número de episodio, por él; dos de cada sin número no se
    # emparejan solos y no se pierde ninguno; MKV y MP4 del mismo episodio, el MKV con el doblaje y el MP4 en su fila;
    # una pareja elegida a mano manda (también al intercambiarlos), y el mismo archivo para los dos no vale
    fallos = []
    try:
        import types
        import Sincronizar_Doblaje_Gui as gui

        def ventana(entradas):
            a = types.SimpleNamespace(trabajos=[], archivos_media=set())
            for nombre in ("_place", "_unir_pareja_unica", "_recoger_filas_sueltas", "_asignar_pareja", "_auto_subs"):
                setattr(a, nombre, getattr(gui.App, nombre).__get__(a))
            for ruta, rol in entradas:
                a._place(ruta, rol, sd.episodio(os.path.basename(ruta)))
            a._unir_pareja_unica()
            return a
        filas = lambda a: sorted((os.path.basename(j.doblaje or ""), os.path.basename(j.original or ""), j.etiqueta())
                                 for j in a.trabajos)
        r = lambda n: os.path.join(tempfile.gettempdir(), "parejas_no_existe", n)
        for nombre, entradas, esperado in (
                ("un doblaje y una RAW solos, con nombres distintos",
                 [(r("Pelicula castellano.mka"), "doblaje"), (r("Movie original.mkv"), "original")],
                 [("Pelicula castellano.mka", "Movie original.mkv", "Manual")]),
                ("por el número de episodio",
                 [(r("Serie 1x02 castellano.mka"), "doblaje"), (r("Serie 1x01 castellano.mka"), "doblaje"),
                  (r("Show S01E01.mkv"), "original"), (r("Show S01E02.mkv"), "original")],
                 [("Serie 1x01 castellano.mka", "Show S01E01.mkv", "1x01"),
                  ("Serie 1x02 castellano.mka", "Show S01E02.mkv", "1x02")]),
                ("dos de cada sin número: sin emparejar y sin perder ninguno",
                 [(r("Uno castellano.mka"), "doblaje"), (r("Dos castellano.mka"), "doblaje"),
                  (r("Movie A.mkv"), "original"), (r("Movie B.mkv"), "original")],
                 [("", "Movie A.mkv", "—"), ("", "Movie B.mkv", "—"), ("Dos castellano.mka", "", "—"),
                  ("Uno castellano.mka", "", "—")]),
                ("MKV y MP4 del mismo episodio",
                 [(r("Serie 1x03 castellano.mka"), "doblaje"), (r("Serie 1x03.mp4"), "original"),
                  (r("Serie 1x03.mkv"), "original")],
                 [("", "Serie 1x03.mp4", "1x03"), ("Serie 1x03 castellano.mka", "Serie 1x03.mkv", "1x03")])):
            a = ventana(entradas)
            if filas(a) != sorted(esperado):
                fallos.append(f"{nombre}: {filas(a)}")
        a = ventana([(r("Serie 1x04 castellano.mka"), "doblaje"), (r("Serie 1x04.mkv"), "original")])
        j = a.trabajos[0]
        a._asignar_pareja(j.original, j.doblaje, j)
        if (os.path.basename(j.doblaje), os.path.basename(j.original), j.etiqueta()) != \
                ("Serie 1x04.mkv", "Serie 1x04 castellano.mka", "Manual"):
            fallos.append(f"al intercambiarlos: {filas(a)}")
        try:
            a._asignar_pareja(j.doblaje, j.doblaje, j)
            fallos.append("acepta el mismo archivo como doblaje y RAW")
        except ValueError:
            pass
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("parejas", "la ventana empareja por episodio, o a mano, sin perder archivos", fallos))
    out += dependencias_descarga()
    out += imagen_parcial_sueltas()
    # (1.4.29; Sissi 3, DVD-Rip con el castellano frente a un Blu-ray de otro montaje: el desfase subía y bajaba plano a
    # plano, salieron 21 min con el audio original y 74 trozos de castellano quitados, y nada lo decía claro) otro_montaje
    # con mapas fabricados: los del mismo montaje (cortes hacia un lado, saltos de la velocidad variable, metraje de más y
    # de menos en pocos sitios, Celebrity Deathmatch 1x01) no avisan; los de otro montaje, sí. Y la ventana: lee la línea
    # del informe, lo pone en el resumen de la fila y, al acabar la tanda, lo enseña en una ventana (una vez)
    fallos = []
    try:
        # (types y gui, importados arriba, en «parejas»)
        for nombre, L, dur, avisa in (
                ("el mismo desfase", [1.5], 1320, False),
                ("cortes de censura, siempre hacia el mismo lado", [0, 3, 3.5, 10, 25, 31], 1320, False),
                ("velocidad variable: saltos de ~1 s que van y vuelven", [0.9 * (i % 2) for i in range(80)], 2700, False),
                ("metraje de más y de menos en unos pocos sitios", [0, 30, 0, 5, -10, 0], 1320, False),
                ("Celebrity Deathmatch 1x01: dos saltos de 79 s", [-0.36, 41.0, 78.45], 1150, False),
                ("película con 8 idas y vueltas en 100 min", [0, 3] * 5, 6000, False),
                ("película de otro montaje: 39 idas y vueltas en 105 min",
                 [16 - 1.5 * i + (4 if i % 2 else 0) for i in range(41)], 6300, True),
                ("episodio de otro montaje: 10 idas y vueltas en 3,5 min", [0, -3] * 6, 210, True)):
            r = sd.otro_montaje(L, dur)
            if bool(r) != avisa:
                fallos.append(f"{nombre}: {'avisa' if r else 'no avisa'} ({r})")
        linea =("Otro montaje: el desfase va y vuelve 60 veces (saltos de 2 s o más: 77); van 21 min 30 s con el audio "
                 "original y se quitan 4 min 52 s de castellano")
        res = gui.leer_informe([linea, "Avisos: ", "  - [revisar] El doblaje parece de otro montaje de la película"])
        if res["otro_montaje"] != linea[len("Otro montaje: "):]:
            fallos.append(f"la ventana no lee la línea: {res['otro_montaje']}")
        if not gui.resumen_corto(res).startswith("OTRO MONTAJE"):
            fallos.append(f"el resumen de la fila no lo dice: {gui.resumen_corto(res)}")
        if gui.leer_informe(["Avisos: ninguno"])["otro_montaje"] is not None:
            fallos.append("la ventana lo ve en un informe sin la línea")
        vistas = []
        a = types.SimpleNamespace(otro_montaje_tanda=[types.SimpleNamespace(
            etiqueta=lambda: "Manual", doblaje=os.path.join("x", "Pelicula castellano.mkv"), res=res)],
            _show_warning=lambda titulo, texto: vistas.append((titulo, texto)))
        gui.App._avisar_otro_montaje(a)
        gui.App._avisar_otro_montaje(a)         # (la segunda, ya sin nada: ninguna ventana más)
        if len(vistas) != 1:
            fallos.append(f"{len(vistas)} ventanas, se esperaba una")
        elif not all(x in vistas[0][1] for x in ("otro montaje", "Pelicula castellano.mkv", "va y vuelve 60 veces")):
            fallos.append(f"la ventana no dice lo que tiene que decir: {vistas[0]}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("otro_montaje_aviso", "un doblaje de otro montaje (el desfase va y vuelve muchas veces) se avisa, también "
                                      "en una ventana; uno del mismo montaje, no", fallos))
    # (1.4.30; El increíble Hulk T3, AVI de Telegram: el inglés de otro máster en MP3 se parecía al Blu-ray 0,37-0,74,
    # el castellano 0,04-0,31) elegir_pistas con sonido fabricado (150 s): el original, fondo y voz (sílabas al azar); su
    # versión original de otro máster, el mismo con un zumbido grave fuerte (la onda se le parece ~0,45, los diálogos
    # igual); un doblaje con otro fondo y otra voz, y otro con el MISMO fondo y otra voz (la trampa: la música en común).
    # 1) con idioma (spa, eng): el inglés es la guía aunque se parezca menos de 0,5; 2) sin idioma: la versión original
    # se reconoce por sus diálogos (guía, y no se sincroniza como otra doblada); 3) sin idioma y sin versión original
    # (dos doblajes con la música en común): ninguna se da por versión original
    fallos = []
    rng_p = np.random.default_rng(30)
    AR = sd.AR
    sos_vp = sd.butter(4, (300, 3000), btype="band", fs=AR, output="sos")
    sos_gp = sd.butter(4, 250, btype="low", fs=AR, output="sos")
    sos_zp = sd.butter(4, (40, 120), btype="band", fs=AR, output="sos")

    def silabas_p(dur, frases):
        e = np.zeros(int(dur * 100), np.float32)
        for f0, f1 in frases:
            t = f0
            while t < f1:
                n = rng_p.uniform(0.12, 0.3)
                e[int(t * 100):int(min(t + n, f1) * 100)] = rng_p.uniform(0.4, 1.0)
                t += n + rng_p.uniform(0.03, 0.12)
        return np.repeat(e, AR // 100)

    N_p = 150 * AR
    frases_p = [(t, t + rng_p.uniform(2, 4)) for t in np.arange(3, 145, 6.0)]
    voz_p = lambda: (sd.sosfiltfilt(sos_vp, rng_p.standard_normal(N_p)) * silabas_p(150, frases_p)).astype(np.float32)
    fondo_p = lambda: (0.3 * sd.sosfiltfilt(sos_gp, rng_p.standard_normal(N_p))).astype(np.float32)
    fondo_o = fondo_p()
    orig_p = fondo_o + voz_p()
    zumbido = sd.sosfiltfilt(sos_zp, rng_p.standard_normal(N_p)).astype(np.float32)
    vo_p = orig_p + zumbido * (2.0 * float(orig_p.std()) / float(zumbido.std()))
    dob_otro = fondo_p() + voz_p()
    dob_mismo = fondo_o + voz_p()
    dob_mismo2 = fondo_o + voz_p()
    estereo = lambda x: np.stack([x, x], axis=1).astype(np.float32)
    pista_p = lambda n, idioma: dict(index=n, _n=n, codec_name="mp3", channels=2,
                                     tags={"language": idioma} if idioma else {})
    viejo_pistas = sd.pistas_audio
    try:
        for nombre_p, pistas, audios_p, bien in (
                ("con idioma: el inglés, guía aunque se parezca poco", [pista_p(1, "spa"), pista_p(2, "eng")],
                 [dob_otro, vo_p], lambda r: r[0]["_n"] == 1 and r[1] is not None and r[1]["_n"] == 2),
                ("sin idioma: la versión original, por sus diálogos", [pista_p(1, ""), pista_p(2, "")],
                 [dob_mismo, vo_p],
                 lambda r: r[0]["_n"] == 1 and r[1] is not None and r[1]["_n"] == 2 and not r[4]),
                ("sin idioma y sin versión original (la música en común)", [pista_p(1, ""), pista_p(2, "")],
                 [dob_mismo, dob_mismo2], lambda r: r[1] is None and [s["_n"] for s in r[4]] == [2])):
            sd.pistas_audio = lambda ruta, pistas=pistas: [dict(s) for s in pistas]
            msgs_p = []
            r = sd.elegir_pistas("doblaje.mkv", estereo(orig_p), None, None, msgs_p.append,
                                 [estereo(a) for a in audios_p], "eng", "spa")
            if not bien(r):
                fallos.append(f"{nombre_p}: sincroniza {r[0]['_n']}, guía {r[1]['_n'] if r[1] else None}, otras "
                              f"{[s['_n'] for s in r[4]]} ({' / '.join(msgs_p)})")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    finally:
        sd.pistas_audio = viejo_pistas
    out.append(("guia_poco_parecida", "la versión original es la guía aunque se parezca poco (otro máster): con idioma, "
                                      "o sin él por sus diálogos; dos doblajes con la música en común no", fallos))
    # (1.4.39; El increíble Hulk 2x07 y 2x06: el inglés del AVI con la onda al revés, y uno con la onda estropeada al que se le
    # quitaba el sitio la pista castellana, que llevaba su misma música) con los mismos sonidos: la versión original se
    # reconoce por sus diálogos aunque su onda vaya al revés o baile (±4 ms, como una cinta), se endereza, y si no se puede se
    # mide con la envolvente; con las etiquetas de idioma cambiadas, también
    fallos = []
    try:
        t_p = np.arange(N_p) / AR
        baila_p = np.interp(t_p + 0.004 * np.sin(2 * np.pi * 0.7 * t_p), t_p, orig_p).astype(np.float32)
        musica_p = 4 * fondo_o + voz_p()
        for nombre_p, idiomas_p, audios_p, env_p in (
                ("al revés", ("spa", "eng"), (dob_otro, -orig_p), False), ("baila", ("spa", "eng"), (dob_otro, baila_p), True),
                ("sin idioma, al revés", ("", ""), (musica_p, -orig_p), False),
                ("sin idioma, baila", ("", ""), (musica_p, baila_p), True),
                ("etiquetas cambiadas", ("eng", "spa"), (musica_p, -orig_p), False)):
            sd.pistas_audio = lambda ruta, i=idiomas_p: [pista_p(1, i[0]), pista_p(2, i[1])]
            msgs_p = []
            r = sd.elegir_pistas("doblaje.mkv", estereo(orig_p), None, None, msgs_p.append, [estereo(a) for a in audios_p],
                                 "eng", "spa")
            if r[0]["_n"] != 1 or r[1] is None or r[1]["_n"] != 2 or r[4]:
                fallos.append(f"{nombre_p}: sincroniza {r[0]['_n']}, guía {r[1]['_n'] if r[1] else None} ({' / '.join(msgs_p)})")
            elif r[6] != env_p or (not env_p and float(np.corrcoef(r[2].sum(1), orig_p)[0, 1]) < 0.9):
                fallos.append(f"{nombre_p}: se mide {'con la envolvente' if r[6] else 'con la onda'} sin enderezar "
                              f"({' / '.join(msgs_p)})")
        al_reves = sd.onda_al_reves(np.tile(-orig_p, 3), np.tile(orig_p, 3))
        if al_reves is None or al_reves[1] < 0.9 or sd.onda_al_reves(np.tile(orig_p, 3), np.tile(orig_p, 3)) is not None \
                or sd.onda_al_reves(np.tile(dob_otro, 3), np.tile(orig_p, 3)) is not None:
            fallos.append(f"onda_al_reves: {al_reves} con la onda al revés, o dice que lo está una que no")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    finally:
        sd.pistas_audio = viejo_pistas
    out.append(("guia_onda_rota", "la versión original del archivo sirve de guía aunque su onda vaya al revés o baile: se "
                "reconoce por sus diálogos y se endereza, o se mide con su envolvente", fallos))
    # (1.4.30; El increíble Hulk 3x07: la cabecera castellana iba 0,68 s tarde de su inglés dentro del AVI, más de lo que
    # busca el contraste, ±0,6 s; se quedaba con un pico de su música y los 0,68 s se oían dos veces) contrastar_doblada
    # con sonido fabricado (300 s, música con ritmo: golpes cada 0,5 s y un tono que cambia cada compás): la doblada como
    # el original, salvo 100-180 s, que va 0,68 s tarde (en 100 repite 0,68 s; en 180 se los salta). Tiene que salir un
    # trozo con -0,68 s y sus dos cortes donde salta, a ±0,1 s
    fallos = []
    try:
        rng_m = np.random.default_rng(7)
        t_m = np.arange(300 * AR) / AR
        golpes = np.zeros(len(t_m), np.float32)
        for tg in np.arange(0, 300, 0.5):
            i = int(tg * AR)
            golpes[i:i + int(0.06 * AR)] += np.exp(-np.arange(int(0.06 * AR)) / (0.01 * AR))[:len(golpes[i:i + int(0.06 * AR)])]
        notas = rng_m.uniform(110, 440, 300 // 2 + 1)
        tono = np.sin(2 * np.pi * notas[(t_m // 2).astype(int)] * t_m).astype(np.float32)
        y_m = (golpes * sd.sosfiltfilt(sos_gp, rng_m.standard_normal(len(t_m))) * 4 + 0.3 * tono
               + 0.05 * rng_m.standard_normal(len(t_m))).astype(np.float32)
        d_m = int(0.68 * AR)
        x_m = np.concatenate([y_m[:100 * AR], y_m[100 * AR - d_m:180 * AR - d_m], y_m[180 * AR:]])
        db_m = sd.niveles_db(x_m.reshape(-1, 1), AR)
        # (y con un corte de tramo 3 s antes de donde salta, como en el 3x07: el salto no va en el corte, va en 100)
        for nombre_m, L_m, cortes_m in (("en medio de un tramo", [0.0], []),
                                        ("3 s después del corte de un tramo", [0.0, 0.0], [sd.corte_exacto(db_m, 97.0)])):
            nL, nc, inf = sd.contrastar_doblada(x_m, y_m, L_m, cortes_m, 300.0, lambda: db_m)
            partes = [(round(a, 1), round(b, 1), round(d, 3)) for a, b, d, *_ in inf.get("partes", [])]
            trozo = [pt for pt in partes if abs(pt[2] + 0.68) < 0.02]
            saltos = sorted(c["c"] for c, l0, l1 in zip(nc, nL, nL[1:]) if abs(l1 - l0) > 0.3)
            if not trozo or not any(abs(s - 100) < 0.1 for s in saltos) or not any(abs(s - 180) < 0.1 for s in saltos):
                fallos.append(f"{nombre_m}: partes {partes}, cortes donde cambia {[round(s, 2) for s in saltos]}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("contraste_lejos", "un trozo del castellano desplazado más de lo que busca el contraste (0,68 s) se "
                                   "corrige, con los cortes justo donde salta", fallos))
    # (1.4.30; El increíble Hulk 3x06: el contraste movió tres trozos con 1-4 ventanas al revés, 127-158 ms) repasar_contraste
    # con sonido fabricado (240 s de ruido de banda ancha): la doblada va 0,13 s antes en 60-120 s y el contraste ha dejado
    # ese tramo con +0,10; el repaso lo lleva a -0,13 (±10 ms) sin tocar los otros dos. Y si todo está bien, nada
    fallos = []
    try:
        y_r = sd.sosfiltfilt(sd.butter(4, 3500, fs=AR, output="sos"), rng_m.standard_normal(240 * AR)).astype(np.float32)
        d_r = int(0.13 * AR)
        x_r = np.concatenate([y_r[:60 * AR], y_r[60 * AR - d_r:120 * AR - d_r], y_r[120 * AR:]])
        db_r = sd.niveles_db(x_r.reshape(-1, 1), AR)
        cortes_r = [sd.corte_exacto(db_r, 60.0), sd.corte_exacto(db_r, 120.0)]
        L_r, lineas_r = sd.repasar_contraste(x_r, y_r, [0.0, 0.10, 0.0], cortes_r, 240.0)
        if abs(L_r[1] + 0.13) > 0.01 or abs(L_r[0]) > 1e-9 or abs(L_r[2]) > 1e-9:
            fallos.append(f"sale L {[round(v, 3) for v in L_r]} ({' / '.join(lineas_r)})")
        L_b, lineas_b = sd.repasar_contraste(x_r, y_r, [0.0, -0.13, 0.0], cortes_r, 240.0)
        if [round(v, 3) for v in L_b] != [0.0, -0.13, 0.0] or lineas_b:
            fallos.append(f"bien colocado, lo toca: L {[round(v, 3) for v in L_b]} ({' / '.join(lineas_b)})")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("repaso_contraste", "un tramo que el contraste ha dejado desplazado se lleva donde dicen sus ventanas "
                                    "(y lo que está bien no se toca)", fallos))
    # (1.4.30; El increíble Hulk 3x01, 47:48: el recorte quitaba 0,33 s de silencio digital y 0,54 s de ruido de fondo a
    # -46/-66 dB, y avisaba de «recorte fuera del silencio») recorte_se_oye: lo de fuera del silencio a -50 dB no se oye;
    # a -30 dB, sí
    fallos = []
    try:
        db_s = np.full(1000, -20.0, np.float32)           # 10 s a -20 dB
        db_s[400:433] = -140.0                              # 4,00-4,33: silencio digital
        db_s[433:487] = -50.0                               # 4,33-4,87: ruido de fondo
        c_s = dict(c=4.165, q0=4.0, q1=4.33, suelo=-140.0)
        if sd.recorte_se_oye(c_s, db_s, 4.0, 4.87):
            fallos.append("avisa de un recorte que solo quita silencio y ruido de fondo a -50 dB")
        db_s[433:487] = -30.0
        if not sd.recorte_se_oye(c_s, db_s, 4.0, 4.87):
            fallos.append("no avisa de un recorte que quita sonido a -30 dB")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("recorte_casi_silencio", "un recorte que además del silencio solo quita ruido de fondo muy bajo no se "
                                         "avisa; uno que quita algo que se oye, sí", fallos))
    # (1.4.30; El increíble Hulk 3x04 y 3x06: «El golpe DVDRipSpanish English DivX» en el nombre del vídeo final)
    fallos = []
    for texto_n, esperado_n in (("El_Increible_Hulk_3x04_El_golpe_DVDRipSpanish_English_DivX", "El golpe"),
                                ("El_Increible_Hulk_3x06_Jake_DVDRipSpanish_English_DivXcifirip_tusseries", "Jake"),
                                ("El_Increible_Hulk_3x01_Metamorfosis_DVD+DVBSpanish_English", "Metamorfosis"),
                                ("Serie 1x03 El regreso [TDTrip] dual esp ale 720p", "El regreso"),
                                ("Xena.6x10.El.regreso.DVDRip.XviD", "El regreso"),
                                ("Becker 1x02 Divorcio a la americana", "Divorcio a la americana"),
                                ("El Increible Hulk 3x07 Detrás del volante.", "Detrás del volante")):
        if sd.limpiar_nombre(texto_n, True) != esperado_n:
            fallos.append(f"«{texto_n}» -> «{sd.limpiar_nombre(texto_n, True)}» (se esperaba «{esperado_n}»)")
    out.append(("nombre_sin_ripeo", "el nombre del episodio sin etiquetas de ripeo pegadas (DVDRipSpanish...)", fallos))
    # (1.4.31; El increíble Hulk 3x11, 15-12-2026: «0:00-0:32.3 -281» no se entendía) las décimas de las correcciones a
    # mano, con coma o con punto tras los dos puntos; «1.42» sigue siendo 1 min 42 s
    fallos = []
    try:
        leidas = sd.leer_correcciones("0:00-0:32.3 -281; 0:32,3-1:10.9 -199; 1.42-1.50 +5; -100")
        esperadas = [(0.0, 32.3, -0.281), (32.3, 70.9, -0.199), (102.0, 110.0, 0.005), (None, None, -0.1)]
        if len(leidas) != 4 or any((a is None) != (b is None) or (a is not None and abs(a - b) > 1e-6)
                                   for x, y in zip(leidas, esperadas) for a, b in zip(x, y)):
            fallos.append(f"lee {leidas}")
    except Exception as e:
        fallos.append(f"no las entiende ({type(e).__name__}: {e})")
    out.append(("correcciones_decimales", "las correcciones a mano con décimas («0:32.3» o «0:32,3»)", fallos))
    # (1.4.31; El increíble Hulk 3x11 en PAL con la RAW NTSC fija: «45:28-46:08 +184» caía en 45:25-46:02 del doblaje,
    # casi 2 minutos antes, y los minutos de «Avisos:» eran los del montaje, no los del vídeo que se reproduce) con la
    # referencia fija y otra velocidad, las correcciones se dan, y los avisos y la lista para VLC se leen, con los
    # minutos del vídeo final
    fallos = []
    F_r = 171 / 164
    try:
        db_r = np.full(300000, -70.0, np.float32)           # 3000 s en silencio: el corte, donde se pida
        L_r, cortes_r = sd.aplicar_correcciones([(2728.2, 2768.3, 0.184)], [1.0], [], db_r, 3000.0,
                                                lambda *a, **k: None, None, F_r)
        bordes_r = [c["c"] for c in cortes_r]
        dentro = [l_ for l_, a_, b_ in zip(L_r, [0.0] + bordes_r, bordes_r + [3000.0]) if a_ > 2000]
        if len(bordes_r) != 2 or abs(bordes_r[0] - (2728.2 / F_r - 1.0)) > 1.1 or \
                abs(bordes_r[1] - (2768.3 / F_r - 1.0)) > 1.1:
            fallos.append(f"la corrección de 45:28-46:08 del vídeo final cae en {bordes_r} del doblaje (se esperaba "
                          f"{2728.2 / F_r - 1.0:.1f}-{2768.3 / F_r - 1.0:.1f})")
        elif not dentro or abs(dentro[0] - (1.0 + 0.184 / F_r)) > 1e-3:
            fallos.append(f"mueve el trozo {dentro} (se esperaba {1.0 + 0.184 / F_r:.4f})")
    except Exception as e:
        fallos.append(f"las correcciones revientan ({type(e).__name__}: {e})")
    mapa_r = dict(pre=0.0, k=0.0, L=[1.0], inicios=[0.0], fines=[3000.0], vel=[171, 164])
    for aviso_r, esperado_r in (
            ("relleno 46:02.94-46:04.29: 1.3 s con el audio original, conviene escuchar las uniones", "48:00-48:03: al "),
            ("corte 43:33.14: sin silencio claro, conviene escucharlo", "45:25: hay un corte")):
        try:
            claro_r = sd.aviso_claro(aviso_r, mapa_r, F_r)
        except Exception as e:
            claro_r = f"revienta ({type(e).__name__}: {e})"
        if not claro_r.startswith(esperado_r):
            fallos.append(f"«{aviso_r}» -> «{claro_r}» (se esperaba «{esperado_r}...»)")
    tmp_r = tempfile.mkdtemp(prefix="reloj_final_")
    try:
        inf_r = os.path.join(tmp_r, "x_informe.txt")
        with open(inf_r, "w", encoding="utf-8") as f:
            f.write("Detalle de los avisos:\n"
                    "    · corte 43:33.14: sin silencio claro, conviene escucharlo\n"
                    "    · relleno 46:02.94-46:04.29: 1.3 s con el audio original, conviene escuchar las uniones\n"
                    "Avisos: \n  - lo que sea\n"
                    "Mapa: " + json.dumps(sd.mapa_al_original(mapa_r, sd.Fraction(171, 164))) + "\n")
        puntos_r = sorted(q[0] for q in sd.puntos_a_revisar(inf_r))
        esperados_r = [(2613.14 + 1.0) * F_r, 2762.94 * F_r]
        if len(puntos_r) != 2 or any(abs(a - b) > 0.05 for a, b in zip(puntos_r, esperados_r)):
            fallos.append(f"la lista para VLC va a {[round(x, 1) for x in puntos_r]} s (se esperaba "
                          f"{[round(x, 1) for x in esperados_r]})")
    except Exception as e:
        fallos.append(f"la lista para VLC revienta ({type(e).__name__}: {e})")
    finally:
        shutil.rmtree(tmp_r, ignore_errors=True)
    out.append(("reloj_del_video_final", "con la RAW fija y el doblaje a otra velocidad, las correcciones a mano, los "
                "minutos de los avisos y la lista para VLC son los del vídeo final", fallos))
    # (1.4.31; El increíble Hulk 3x11 y 3x13: con la guía que encaja en todo no se leía la imagen, y lo que el contraste
    # corregía con 1-7 ventanas quedaba 100-440 ms desplazado de ella) arbitrar_con_imagen con un episodio fabricado de
    # 600 s: cambios de plano cada 2,5 s, la imagen 50 ms desplazada de su sonido en todo el episodio (se descuenta) y el
    # trozo 100-130 s corregido por el contraste a +0,30 s
    fallos = []

    def arbitrar_caso(nombre_a, ventanas_a, desfase_img, L_a, quitar_planos=False, esperado=None, fijos_esp=0,
                      aviso_esp=None, destello=False):
        try:
            tm_a = np.arange(1.0, 600.0, 2.5)
            if destello:            # (100-130 s, un cambio de plano cada 0,25 s: cualquier desfase encuentra uno)
                tm_a = np.sort(np.concatenate([tm_a[(tm_a < 100) | (tm_a > 130)], np.arange(100.3, 129.8, 0.25)]))
            verdad = np.array([desfase_img(t) for t in tm_a])
            if quitar_planos:
                fuera = (tm_a > 100) & (tm_a < 130)
                tm_a, verdad = tm_a[~fuera], verdad[~fuera]
            cambios_a = (tm_a, np.ones(len(tm_a)), tm_a + verdad + 0.05, np.ones(len(tm_a)))
            cortes_a = [dict(c=100.0, q0=99.9, q1=100.1, suelo=-60.0), dict(c=130.0, q0=129.9, q1=130.1, suelo=-60.0),
                        dict(c=300.0, q0=299.9, q1=300.1, suelo=-60.0)]
            partes_a = [(0.0, 100.0, 0.0, 15, None), (100.0, 130.0, 0.30, ventanas_a, None),
                        (130.0, 300.0, 0.0, 30, None), (300.0, 600.0, L_a[3] - 1.0, 50, None)]
            con = dict(estado="corregido", partes=partes_a, dudas=[(95.0, 105.0, 100.0)])
            nL, nc, fijos_a, av_a = sd.arbitrar_con_imagen(list(L_a), cortes_a, con, 600.0, cambios_a,
                                                           lambda *a, **k: None)
            ini_a, fin_a = sd.limites(nc, nL, 600.0)
            nivel = lambda t: next(l_ for l_, a_, b_ in zip(nL, ini_a, fin_a) if a_ <= t < b_)
            if abs(nivel(115.0) - esperado) > 0.003 or abs(nivel(50.0) - 1.0) > 1e-6:
                fallos.append(f"{nombre_a}: el trozo 100-130 s va a {nivel(115.0):.3f} (se esperaba {esperado:.3f})")
            if len(fijos_a) != fijos_esp:
                fallos.append(f"{nombre_a}: {len(fijos_a)} trozos que no repasar (se esperaban {fijos_esp})")
            if aviso_esp and not any(aviso_esp in a for a in av_a):
                fallos.append(f"{nombre_a}: sin el aviso «{aviso_esp}» ({av_a})")
            if not aviso_esp and av_a:
                fallos.append(f"{nombre_a}: avisos que no tocan ({av_a})")
            if esperado == 1.0 and len(nc) != 1:
                fallos.append(f"{nombre_a}: quedan {len(nc)} cortes (se esperaba solo el de 300 s, que es suyo)")
        except Exception as e:
            fallos.append(f"{nombre_a}: revienta ({type(e).__name__}: {e})")

    igual = lambda t: 1.0
    arbitrar_caso("corregido con 3 ventanas y la imagen lo contradice", 3, igual, [1.0, 1.3, 1.0, 1.0], esperado=1.0,
                  fijos_esp=1, aviso_esp="corregido con la imagen")
    arbitrar_caso("corregido con 3 ventanas y la imagen lo confirma", 3, lambda t: 1.3 if 100 < t < 130 else 1.0,
                  [1.0, 1.3, 1.0, 1.0], esperado=1.3)
    arbitrar_caso("corregido con 12 ventanas (firme) aunque la imagen diga otra cosa", 12, igual, [1.0, 1.3, 1.0, 1.0],
                  esperado=1.3)
    arbitrar_caso("sin cambios de plano, entre dos trozos que van igual", 3, igual, [1.0, 1.3, 1.0, 1.0],
                  quitar_planos=True, esperado=1.0, fijos_esp=1, aviso_esp="corregido con la imagen")
    arbitrar_caso("un destello (un cambio de plano cada 0,25 s) no confirma nada por casualidad", 3, igual,
                  [1.0, 1.3, 1.0, 1.0], esperado=1.0, fijos_esp=1, aviso_esp="corregido con la imagen", destello=True)
    arbitrar_caso("sin cambios de plano y los de al lado no van igual", 3,
                  lambda t: 1.0 if t < 130 else 1.5, [1.0, 1.3, 1.5, 1.5], quitar_planos=True, esperado=1.3,
                  aviso_esp="con poca medida")
    out.append(("contraste_con_la_imagen", "con guía, lo que el contraste corrige con pocas ventanas lo confirma la "
                "imagen del doblaje (descontado lo que se aparta de su sonido): si lo contradice, va donde ella; sin "
                "imagen, un trozo suelto entre dos iguales va como ellos; lo firme no se toca", fallos))
    # (1.4.37; El increíble Hulk 2x03: en esos AVI la imagen va con la guía inglesa, no con el castellano, y movía 215 ms
    # un trozo de 6 ventanas que decía lo mismo que el firme de al lado) la imagen, con la guía en todo el episodio (y 50
    # ms de su sonido); el castellano, +0,22 s de la guía en el trozo firme 0-100 s y +0,20 en el de 6 ventanas 100-130
    fallos = []
    try:
        tm_v = np.arange(1.0, 600.0, 2.5)
        cambios_v = (tm_v, np.ones(len(tm_v)), tm_v + 1.0 + 0.05, np.ones(len(tm_v)))
        cortes_v = [dict(c=c, q0=c - 0.1, q1=c + 0.1, suelo=-60.0) for c in (100.0, 130.0, 300.0)]
        for nombre_v, d_v, esperado_v in (("dice lo mismo que el firme de al lado (+0,22)", 0.20, 1.20),
                                          ("se aparta del firme de al lado", 0.34, 1.00)):
            partes_v = [(0.0, 100.0, 0.22, 15, None), (100.0, 130.0, d_v, 6, None), (130.0, 300.0, 0.0, 30, None),
                        (300.0, 600.0, 0.0, 50, None)]
            nL, nc, fijos_v, av_v = sd.arbitrar_con_imagen([1.22, 1.0 + d_v, 1.0, 1.0], cortes_v,
                                                           dict(estado="corregido", partes=partes_v, dudas=[]), 600.0,
                                                           cambios_v, lambda *a, **k: None)
            ini_v, fin_v = sd.limites(nc, nL, 600.0)
            nivel_v = next(l_ for l_, a_, b_ in zip(nL, ini_v, fin_v) if a_ <= 115.0 < b_)
            if abs(nivel_v - esperado_v) > 0.003:
                fallos.append(f"{nombre_v}: el trozo 100-130 s va a {nivel_v:.3f} (se esperaba {esperado_v:.3f})")
            if (esperado_v == 1.20) == bool(fijos_v or av_v):
                fallos.append(f"{nombre_v}: colocados con la imagen {fijos_v}, avisos {av_v}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("contraste_vecino_firme", "un trozo del contraste con pocas ventanas que dice lo mismo que el trozo firme "
                "de al lado no lo mueve la imagen; si se aparta de él, sí", fallos))
    # (1.4.37; El increíble Hulk 2x03: dos ventanas en -600 ms justos, el borde de la búsqueda, hacían un trozo de 53 s
    # «600 ms tarde») una onda lenta (10 s) que el original tiene 1 s más tarde: a ±0,6 s el parecido sigue subiendo hasta
    # el borde y no es un pico; 0,3 s más tarde sí se mide
    fallos = []
    try:
        t_b = np.arange(0.0, 60.0, 1.0 / sd.AR)
        onda = lambda t: np.sin(2 * np.pi * t / 10.0).astype(np.float32)
        for retraso_b, esperado_b in ((1.0, None), (0.3, 300.0)):
            _, pk_b, fz_b = sd.medir_contraste([(onda(t_b), onda(t_b - retraso_b))], [(20.0, 0.0)])
            if esperado_b is None and (np.isfinite(pk_b[0]) or fz_b[0] > 0):
                fallos.append(f"con el original {retraso_b:.1f} s más tarde mide {pk_b[0]:+.0f} ms (fuerza {fz_b[0]:.2f}): "
                              "un máximo en el borde de la búsqueda no es un pico")
            if esperado_b is not None and not (np.isfinite(pk_b[0]) and abs(pk_b[0] - esperado_b) <= 2):
                fallos.append(f"con el original {retraso_b:.1f} s más tarde mide {pk_b[0]:+.0f} ms (se esperaba "
                              f"{esperado_b:+.0f})")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("contraste_pico_en_el_borde", "en el contraste, una ventana con el máximo en el borde de la búsqueda no "
                "cuenta como medida", fallos))
    # (1.4.38; El increíble Hulk T2: con el tono corregido solo contrastaban los graves, que medían 2-7 ventanas por trozo)
    # lo que comparten doblaje y original son golpes de 3 kHz (nada en los graves), cada uno con su ruido; el original,
    # 0,2 s más tarde: con las subidas de energía se mide
    fallos = []
    try:
        rng_s = np.random.default_rng(38)
        n_s = int(120 * sd.AR)
        golpes_s = np.zeros(n_s, np.float32)
        t_g = np.arange(int(0.03 * sd.AR)) / sd.AR
        for t0 in np.sort(rng_s.uniform(1.0, 118.0, 150)):
            i0 = int(t0 * sd.AR)
            golpes_s[i0:i0 + len(t_g)] += (0.5 * np.sin(2 * np.pi * 3000 * t_g)).astype(np.float32)
        ruido = lambda: (0.02 * rng_s.standard_normal(n_s)).astype(np.float32)
        retraso_s = int(0.2 * sd.AR)
        x_s = golpes_s + ruido()
        y_s = np.concatenate([np.zeros(retraso_s, np.float32), golpes_s[:-retraso_s]]) + ruido()
        ventanas_s = [(float(t0), 0.0) for t0 in np.arange(5.0, 100.0, 5.0)]
        _, pk_s, fz_s = sd.medir_contraste(sd.senales_contraste(x_s, y_s, True), ventanas_s)
        buenas_s = (fz_s >= sd.CONTRASTE_FIABLE) & np.isfinite(pk_s)
        if buenas_s.sum() < 0.8 * len(ventanas_s):
            fallos.append(f"solo {int(buenas_s.sum())} de {len(ventanas_s)} ventanas buenas con el tono corregido (golpes "
                          "de 3 kHz, sin graves)")
        elif np.any(np.abs(pk_s[buenas_s] - 200.0) > 3):
            fallos.append(f"mide {np.round(pk_s[buenas_s]).tolist()} ms (se esperaba +200)")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("contraste_subidas_energia", "con el tono corregido, el contraste mide también con las subidas de energía "
                "de todo el sonido (golpes que no tienen graves)", fallos))
    # (1.4.38; El increíble Hulk T2) un castellano a la par de la guía hasta el 150 s y 0,2 s adelantado desde ahí, que
    # comparte con el original los golpes pero no la onda (otro tono y otro ruido). Comparando la onda no se mide nada (como
    # en el 2x10 y el 2x13): hay que pasar a las envolventes. Y con cada golpe bailando unos ms (como en el 2x03), lo que
    # dicen las ventanas apoya su trozo aunque no coincida a +-4 ms
    def castellano_suelto(baile, semilla):
        rng_c = np.random.default_rng(semilla)
        n_c = int(300 * sd.AR)
        t_c = np.arange(int(0.06 * sd.AR)) / sd.AR
        x_c, y_c = (0.004 * rng_c.standard_normal(n_c) for _ in range(2))
        for t0 in np.sort(rng_c.uniform(1.0, 297.0, 360)):
            fuerte = rng_c.uniform(0.2, 0.6)
            for senal, tono, donde in ((x_c, 120.0, t0 + rng_c.normal(0.0, baile)), (y_c, 97.0, t0 + 0.2 * (t0 >= 150.2))):
                i0 = int(donde * sd.AR)
                if 0 <= i0 < n_c - len(t_c):
                    senal[i0:i0 + len(t_c)] += fuerte * np.exp(-t_c / 0.02) * np.sin(
                        2 * np.pi * tono * t_c + rng_c.uniform(0, 6.28))
        return x_c.astype(np.float32), y_c.astype(np.float32)
    for nombre_c, que_c, baile_c, semilla_c, env_c in (
            ("contraste_onda_a_envolventes", "si la onda del castellano no se parece a la del original (otro tono), el "
             "contraste lo mide con las envolventes en vez de darlo por hecho", 0.0, 7, False),
            ("contraste_apoyo_envolvente", "con envolventes, una ventana apoya su trozo aunque su pico baile unos ms (no se "
             "queda en dudoso lo que dicen muchas)", 0.024, 23, True)):
        fallos = []
        try:
            x_c, y_c = castellano_suelto(baile_c, semilla_c)
            nL, nc, inf_c = sd.contrastar_doblada(x_c, y_c, [0.0], [], 300.0, lambda: np.full(30000, -60.0), env_c)
            if inf_c["estado"] != "corregido":
                fallos.append(f"el contraste dice «{inf_c['estado']}» ({inf_c['n']} ventanas buenas)")
            else:
                ini_c, fin_c = sd.limites(nc, nL, 300.0)
                for t, esperado_c in ((80.0, 0.0), (230.0, 0.2)):
                    va_c = next(l_ for l_, a_, b_ in zip(nL, ini_c, fin_c) if a_ <= t < b_)
                    if abs(va_c - esperado_c) > 0.015:
                        fallos.append(f"en {t:.0f} s va a {va_c * 1000:+.0f} ms (se esperaba {esperado_c * 1000:+.0f})")
                apoyo_c = max(pt[3] for pt in inf_c["partes"] if pt[0] <= 230.0 <= pt[1])
                if apoyo_c < sd.CONTRASTE_FIRME:
                    fallos.append(f"el trozo desplazado se queda en dudoso ({apoyo_c} ventanas de apoyo)")
        except Exception as e:
            fallos.append(f"revienta ({type(e).__name__}: {e})")
        out.append((nombre_c, que_c, fallos))
    # (1.4.38; La pelu del señor Pan 3x02) con envolventes, 18 ms en todo el episodio es lo que baila la medida: va a la par y
    # no se toca; 40 ms, sí
    fallos = []
    try:
        x_p, y_p = castellano_suelto(0.0, 7)
        x_p, y_p = x_p[:int(145 * sd.AR)], y_p[:int(148 * sd.AR)]
        for ms_p, esp_p in ((18, "igual"), (40, "corregido")):
            n_p = int(ms_p / 1000 * sd.AR)
            _, _, inf_p = sd.contrastar_doblada(x_p, np.concatenate([np.zeros(n_p, np.float32), y_p]), [0.0], [], 145.0,
                                                lambda: np.full(14500, -60.0), True)
            if inf_p["estado"] != esp_p:
                fallos.append(f"con {ms_p} ms en todo el episodio dice «{inf_p['estado']}» (se esperaba «{esp_p}»)")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("contraste_envolvente_minimo", "con envolventes no se corrige lo que baila la medida (menos de 25 ms)", fallos))
    # (1.4.38; El increíble Hulk 2x07: 4 s a 0,44 s de su sitio) el castellano salta 0,9 s en el 90 y el tramo de la imagen (o de
    # la guía) cambia en el 94: lo que va del 94 a la primera ventana ya está desplazado, no se deja como lo de antes
    fallos = []
    try:
        for semilla_j, L_j in ((7, 0.0), (7, -0.1), (23, 0.0), (23, -0.1)):
            x_j, y_j = (v_[:149 * sd.AR] for v_ in castellano_suelto(0.0, semilla_j))
            x_j = np.concatenate([x_j[:90 * sd.AR], x_j[90 * sd.AR + int(0.9 * sd.AR):]])
            db_j = np.full(14900, -60.0)
            nL, nc, _ = sd.contrastar_doblada(x_j, y_j, [0.0, L_j], [sd.corte_exacto(db_j, 94.0)], len(x_j) / sd.AR,
                                              lambda: db_j, True)
            ini_j, fin_j = sd.limites(nc, nL, len(x_j) / sd.AR)
            for t, esp_j in ((60.0, 0.0), (95.0, 0.9), (97.0, 0.9), (120.0, 0.9)):
                va_j = next(l_ for l_, a_, b_ in zip(nL, ini_j, fin_j) if a_ <= t < b_)
                if abs(va_j - esp_j) > 0.03:
                    fallos.append(f"semilla {semilla_j}, tramo a {L_j:+.1f}: en {t:.0f} s va a {va_j:+.2f} (se esperaba {esp_j:+.2f})")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("contraste_lejos_borde", "lo que hay entre el corte de un tramo y la primera ventana de un trozo desplazado "
                "va con él si los golpes lo dicen", fallos))
    # (1.4.38; El increíble Hulk 2x13: el corte iba en el silencio más largo del hueco entre dos trozos, 55 s antes de
    # tiempo) el mismo castellano, con su cambio en el 150 s y el silencio más largo a los 143: el corte va en el cambio. Y si
    # no comparte nada con el original, el hueco se queda como estaba
    fallos = []
    try:
        x_h, y_h = castellano_suelto(0.0, 7)
        db_h = np.full(30000, -40.0)
        db_h[14300:14400] = -90.0
        _, nc, _ = sd.contrastar_doblada(x_h, y_h, [0.0], [], 300.0, lambda: db_h, True)
        donde_h = [round(c["c"], 1) for c in nc]
        if len(donde_h) != 1 or abs(donde_h[0] - 150.0) > 3.0:
            fallos.append(f"el corte va en {donde_h} s (el cambio está en 150)")
        ruido_h = np.random.default_rng(3).standard_normal(len(x_h)).astype(np.float32) * 0.1
        a_h, b_h = sd.acotar_cambio(x_h, y_h, 60.0, 240.0, 0.0, 0.2)
        if not (a_h <= 150.5 and b_h >= 149.5 and b_h - a_h <= 8.0):
            fallos.append(f"entre 60 y 240 s lo acota a {a_h:.1f}-{b_h:.1f}")
        a_h, b_h = sd.acotar_cambio(ruido_h, y_h, 60.0, 240.0, 0.0, 0.2)
        if b_h - a_h < 20.0:
            fallos.append(f"sin nada en común se fía de {a_h:.1f}-{b_h:.1f}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("contraste_acotar_cambio", "el corte entre dos trozos del contraste va donde el castellano cambia de verdad de "
                "desfase, no en el silencio más largo del hueco", fallos))
    # (1.4.40; El increíble Hulk 2x14: 75 s a 0,23 s de su sitio) la guía tiene un corte y el castellano salta 0,2 s en otro
    # punto, con casi nada en común entre los dos: el salto va donde lo dicen los golpes y el corte de la guía se queda. Con
    # el salto después del corte y antes; y si salta justo en el corte de la guía, no se pone ninguno más
    fallos = []
    try:
        for semilla_g in (7, 23):
            for caso_g, corte_g, sin_g in (("salta después", 105.0, (106.0, 145.0)), ("salta antes", 195.0, (155.0, 194.0)),
                                           ("salta en el corte", 150.1, None)):
                x_g, y_g = castellano_suelto(0.0, semilla_g)
                if sin_g:
                    a_g, b_g = (int(q * sd.AR) for q in sin_g)
                    x_g[a_g:b_g] = castellano_suelto(0.0, semilla_g + 100)[0][a_g:b_g]
                # (la guía: 0,1 s de más en el original desde su corte; el castellano los lleva también)
                i_g = int(corte_g * sd.AR)
                x_g = np.concatenate([x_g[:i_g], x_g[i_g + int(0.1 * sd.AR):]])
                dur_g, db_g = len(x_g) / sd.AR, np.full(30000, -60.0)
                nL, nc, _ = sd.contrastar_doblada(x_g, y_g, [0.0, 0.1], [sd.corte_exacto(db_g, corte_g)], dur_g, lambda: db_g, True)
                ini_g, fin_g = sd.limites(nc, nL, dur_g)
                for t in (60.0, 100.0, 120.0, 147.0, 153.0, 180.0, 200.0, 250.0):
                    esp_g = 0.1 * (t > corte_g) + 0.2 * (t > 150.0)
                    va_g = next(l_ for l_, a_, b_ in zip(nL, ini_g, fin_g) if a_ <= t < b_)
                    if abs(va_g - esp_g) > 0.02:
                        fallos.append(f"{caso_g}, semilla {semilla_g}: en {t:.0f} s va a {va_g:+.2f} (se esperaba {esp_g:+.2f})")
                if len(nc) != (2 if sin_g else 1):
                    fallos.append(f"{caso_g}, semilla {semilla_g}: {len(nc)} cortes, en {[round(c['c'], 1) for c in nc]} s")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("contraste_corte_de_la_guia", "si el castellano salta lejos del corte de la guía, el salto va en su sitio y no en "
                "ese corte", fallos))
    # (1.4.38; El increíble Hulk 2x13: 4 minutos 0,4 s adelantados salían solo como «escúchalo») la comprobación del
    # castellano montado: con la segunda mitad sin corregir (0,2 s adelantada) lo dice, con sus segundos; bien montado, no
    # dice nada; y si no comparte nada con el original, que no se ha podido comprobar
    fallos = []
    try:
        x_m, y_m = castellano_suelto(0.0, 7)
        corte_m, hueco_m = int(150 * sd.AR), int(0.2 * sd.AR)
        bien_m = np.concatenate([x_m[:corte_m], np.zeros(hueco_m, np.float32), x_m[corte_m:-hueco_m]])
        mal_m = sd.comprobar_montado(x_m, y_m)["trechos"]
        if len(mal_m) != 1 or abs(mal_m[0][2] - 200) > 15 or abs(mal_m[0][0] - 150) > 8 or mal_m[0][1] < 285:
            fallos.append(f"con 150-300 s adelantado 200 ms dice {mal_m}")
        r_m = sd.comprobar_montado(bien_m, y_m)
        if r_m["trechos"] or r_m["minutos"] < r_m["de"]:
            fallos.append(f"bien montado dice {r_m}")
        r_m = sd.comprobar_montado(np.random.default_rng(5).standard_normal(len(y_m)).astype(np.float32) * 0.1, y_m)
        if r_m["trechos"] or r_m["minutos"] >= sd.MONTADO_MINUTOS * r_m["de"]:
            fallos.append(f"sin nada en común dice {r_m}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("comprobar_montado", "el castellano ya montado se comprueba entero frente al original: dice los trechos que "
                "van fuera de su sitio y calla si está bien", fallos))
    # (1.4.38; El increíble Hulk 2x05 y 2x13: trechos de 15-20 s mal dentro de un trozo bien colocado, que el contraste no ve
    # con ventanas de 15 s) el mismo castellano con el corte 20 s antes de su sitio, o con 25 s al desfase del otro lado: se
    # corrige; bien colocado, no se toca
    fallos = []
    try:
        x_t, y_t = castellano_suelto(0.0, 7)
        corte_t = lambda c: dict(c=c, q0=c - 0.05, q1=c + 0.05, suelo=-60.0)
        db_t = np.full(30000, -60.0)
        for nombre_t, L_t, c_t, toca_t in (("bien colocado", [0.0, 0.2], [150.0], False),
                                           ("el corte 20 s antes", [0.0, 0.2], [130.0], True),
                                           ("25 s al otro desfase", [0.0, 0.2, 0.0, 0.2], [150.0, 200.0, 225.0], True)):
            nL, nc, lin_t = sd.repasar_trechos(x_t, y_t, list(L_t), [corte_t(c) for c in c_t], 300.0, len(y_t) / sd.AR, db_t)
            ini_t, fin_t = sd.limites(nc, nL, 300.0)
            for t, esp_t in ((60.0, 0.0), (140.0, 0.0), (160.0, 0.2), (212.0, 0.2), (280.0, 0.2)):
                va_t = next(l_ for l_, a_, b_ in zip(nL, ini_t, fin_t) if a_ <= t < b_)
                if abs(va_t - esp_t) > 0.03:
                    fallos.append(f"{nombre_t}: en {t:.0f} s va a {va_t * 1000:+.0f} ms (se esperaba {esp_t * 1000:+.0f})")
            if bool(lin_t) != toca_t or len(nc) != 1:
                fallos.append(f"{nombre_t}: {len(nc)} cortes, {lin_t}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("repasar_trechos", "un trecho corto que, montado, sigue fuera de su sitio se corrige (o se mueve el corte que "
                "estaba mal); lo que está bien no se toca", fallos))
    # (1.4.39; El increíble Hulk 2x12: 12 s con el castellano 0,33 s tarde, que el usuario oía mal, y solo tres ventanas
    # medidas; no se avisaba) las tres señales de la comprobación del castellano montado: 8 s a 330 ms con las tres muy
    # parecidas se dicen, y repasar_trechos los corrige; lo mismo con la mitad del sonido distinto (como en 37:05 del mismo
    # episodio, que el usuario oye bien), no
    fallos = []
    try:
        x_s, y_s = castellano_suelto(0.0, 7)
        y_s = np.concatenate([y_s[:150 * sd.AR], y_s[int(150.2 * sd.AR):], np.zeros(int(0.2 * sd.AR), np.float32)])

        def trecho_s(dura, mezcla):
            z_s, w_s, rng_s, n_s, a_s = x_s.copy(), y_s.copy(), np.random.default_rng(3), 20 * sd.AR, 78 * sd.AR
            suave = lambda r: np.repeat(np.convolve(r.uniform(0, 1, 2000) ** 3, np.ones(8) / 8, "same"), n_s // 2000)
            for banda_s in ((60, 250), (400, 3000)):
                sos_s = sd.butter(4, banda_s, btype="band", fs=sd.AR, output="sos")
                comun = suave(rng_s)
                for q_s, parte, r in ((w_s, 0.0, 1), (z_s, mezcla, 2)):
                    propia = suave(np.random.default_rng(r + banda_s[0]))
                    son = sd.sosfiltfilt(sos_s, rng_s.standard_normal(n_s)) * (comun * (1 - parte) + propia * parte)
                    q_s[a_s:a_s + n_s] = son + (q_s[a_s:a_s + n_s] if banda_s[0] > 100 else 0.0)
            d_s, p_s, q0_s = int(0.33 * sd.AR), 84 * sd.AR, (84 + dura) * sd.AR
            z_s[p_s:q0_s] = z_s[p_s - d_s:q0_s - d_s].copy()
            return z_s, w_s
        z_s, w_s = trecho_s(8, 0.0)
        dice_s = sd.comprobar_montado(z_s, w_s)["trechos"]
        if len(dice_s) != 1 or abs(dice_s[0][2] + 330) > 15 or not 78 < dice_s[0][0] < 90:
            fallos.append(f"8 s a 330 ms tarde, con las tres señales de acuerdo, dice {dice_s}")
        nL, nc, lin_s = sd.repasar_trechos(z_s, w_s, [0.0], [], 300.0, 300.0, np.full(30000, -60.0))
        ini_s, fin_s = sd.limites(nc, nL, 300.0)
        for t, esp_s in ((60.0, 0.0), (88.0, -0.33), (120.0, 0.0)):
            va_s = next(l_ for l_, a_, b_ in zip(nL, ini_s, fin_s) if a_ <= t < b_)
            if abs(va_s - esp_s) > 0.03:
                fallos.append(f"corregido, en {t:.0f} s va a {va_s * 1000:+.0f} ms (se esperaba {esp_s * 1000:+.0f}; {lin_s})")
        dice_s = sd.comprobar_montado(*trecho_s(8, 0.35))["trechos"]
        if dice_s:
            fallos.append(f"con las señales a medias dice {dice_s}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("montado_tres_senales", "un trecho de pocos segundos fuera de su sitio se ve si las subidas, los graves y la "
                "voz dicen lo mismo, y se corrige; con las señales a medias no se toca", fallos))
    # (1.4.39; El increíble Hulk 2x13: la pista castellana traía 7,3 s de silencio digital metidos y el minuto siguiente iba 7 s
    # tarde; la comprobación decía «en su sitio en todo lo que se puede medir») el mismo castellano con 7,3 s de silencio en
    # el 100 y a la par otra vez desde el 167,3: lo de en medio se lleva a su sitio. Sin nada metido, o con una música que se
    # repite cada 12 s, no se toca nada
    fallos = []
    try:
        x_z, y_z = castellano_suelto(0.0, 11)
        y_z = np.concatenate([y_z[:150 * sd.AR], y_z[int(150.2 * sd.AR):], np.zeros(int(0.2 * sd.AR), np.float32)])
        mete = int(7.3 * sd.AR)
        roto_z = np.concatenate([x_z[:100 * sd.AR], np.zeros(mete, np.float32), x_z[100 * sd.AR:160 * sd.AR],
                                 x_z[160 * sd.AR + mete:]])
        repite = lambda v: np.concatenate([v[:60 * sd.AR], np.tile(v[60 * sd.AR:72 * sd.AR], 8), v[156 * sd.AR:]])
        for nombre_z, x_, y_, toca_z in (("silencio metido", roto_z, y_z, True), ("sin nada metido", x_z, y_z, False),
                                         ("música que se repite", repite(x_z), repite(y_z), False)):
            db_z = sd.niveles_db(x_.reshape(-1, 1), sd.AR)
            nL, nc, lin_z, mov_z, _ = sd.repasar_trozos(x_, y_, [0.0], [], 300.0, 300.0, db_z)
            if bool(mov_z) != toca_z or len(nc) != (2 if toca_z else 0):
                fallos.append(f"{nombre_z}: {len(nc)} cortes, {lin_z}")
                continue
            ini_z, fin_z = sd.limites(nc, nL, 300.0)
            for t, esp_z in ((60.0, 0.0), (98.0, 0.0), (110.0, -7.3), (140.0, -7.3), (165.0, -7.3), (175.0, 0.0),
                             (280.0, 0.0)) if toca_z else ():
                va_z = next((l_ for l_, a_, b_ in zip(nL, ini_z, fin_z) if a_ <= t < b_), None)
                if va_z is None or abs(va_z - esp_z) > 0.03:
                    fallos.append(f"{nombre_z}: en {t:.0f} s va a {va_z} (se esperaba {esp_z:+.1f})")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("trozo_de_otro_sitio", "un trozo del castellano varios segundos fuera de su sitio (un silencio metido) se lleva a "
                "donde encaja en todo el original; una música que se repite, no", fallos))
    # (1.4.40; El increíble Hulk 2x08: un trozo de 30 s a 1,75 s de su sitio; al llevarlo a él, la 1.4.39 se llevaba también los
    # 8 s de antes, que iban a 40 ms del suyo, y los 13 de después, hasta el corte siguiente: 1,8 s tarde y sin avisar) el
    # castellano va a 0 hasta el 100, a 1,75 hasta el 130, a 0 hasta el 143 y a -0,25 después: solo se mueve lo suyo
    fallos = []
    try:
        x_b, y_b = castellano_suelto(0.0, 11)
        y_b = np.concatenate([y_b[:150 * sd.AR], y_b[int(150.2 * sd.AR):], np.zeros(int(0.2 * sd.AR), np.float32)])
        def con_saltos(partes):
            """El mismo castellano, cada trozo [(hasta, desfase de verdad en s)] con el suyo."""
            sale, a_ = np.zeros_like(x_b), 0
            for b_, d_ in partes:
                b_ = int(b_ * sd.AR)
                sale[a_:b_] = x_b[np.clip(np.arange(a_, b_) + int(round(d_ * sd.AR)), 0, len(x_b) - 1)]
                a_ = b_
            return sale
        corte_b = lambda c: dict(c=c, q0=c - 0.05, q1=c + 0.05, suelo=-60.0)
        roto_b = con_saltos([(100.0, 0.0), (130.0, 1.75), (143.0, 0.0), (300.0, -0.25)])
        nL, nc, lin_b, mov_b, _ = sd.repasar_trozos(roto_b, y_b, [0.04, 0.0, -0.25], [corte_b(102.0), corte_b(143.0)], 300.0, 300.0,
                                                    sd.niveles_db(roto_b.reshape(-1, 1), sd.AR))
        ini_b, fin_b = sd.limites(nc, nL, 300.0)
        for t, esp_b in ((90.0, 0.04), (96.0, 0.04), (104.0, 1.75), (126.0, 1.75), (134.0, 0.0), (140.0, 0.0), (160.0, -0.25)):
            va_b = next((l_ for l_, a_, b_ in zip(nL, ini_b, fin_b) if a_ <= t < b_), None)
            if va_b is None or abs(va_b - esp_b) > 0.03:
                fallos.append(f"en {t:.0f} s va a {va_b} (se esperaba {esp_b:+.2f}; {lin_b})")
        # lo que ya estaba en su sitio y se estropea al mover se ve (y moverlo bien no es estropear); ventanas de 8 s: unos segundos
        # de margen
        sy_b = sd.senales_montado(y_b)
        antes_b = ([0.0, -0.25], [corte_b(143.0)])
        mal_b = sd.empeorados(roto_b, sy_b, antes_b, ([0.0, 1.75, -0.25], [corte_b(100.0), corte_b(143.0)]), 300.0)
        if len(mal_b) != 1 or not (125.0 <= mal_b[0][0] <= 133.0 and 140.0 <= mal_b[0][1] <= 143.5):
            fallos.append(f"lo estropeado del 130 al 143 sale como {mal_b}")
        bien_b = sd.empeorados(roto_b, sy_b, antes_b, ([0.0, 1.75, 0.0, -0.25], [corte_b(c) for c in (100.0, 130.0, 143.0)]), 300.0)
        if bien_b:
            fallos.append(f"bien movido, dice que estropea {bien_b}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("bordes_del_trozo", "al llevar un trozo a su sitio se mueve solo él: lo de antes y lo de después que ya estaba bien "
                "se queda, y si algo se estropeara se vería", fallos))
    # (1.4.40; el mismo episodio) 16 s a 1,8 s de su sitio: la comprobación de lo montado solo miraba a 1,5 s. Se ve y se
    # corrige; una base que se repite cada 2,5 s, igual de parecida allí, no
    fallos = []
    try:
        lejos_b = con_saltos([(100.0, 0.0), (116.0, -1.8), (300.0, 0.0)])
        dice_b = sd.comprobar_montado(lejos_b, y_b)["trechos"]
        if len(dice_b) != 1 or abs(dice_b[0][2] + 1800) > 25 or not 97 < dice_b[0][0] < 106:
            fallos.append(f"16 s a 1,8 s, dice {dice_b}")
        nL, nc, lin_b = sd.repasar_trechos(lejos_b, y_b, [0.0], [], 300.0, 300.0, np.full(30000, -60.0))
        ini_b, fin_b = sd.limites(nc, nL, 300.0)
        for t, esp_b in ((90.0, 0.0), (108.0, -1.8), (125.0, 0.0)):
            va_b = next((l_ for l_, a_, b_ in zip(nL, ini_b, fin_b) if a_ <= t < b_), None)
            if va_b is None or abs(va_b - esp_b) > 0.03:
                fallos.append(f"corregido, en {t:.0f} s va a {va_b} (se esperaba {esp_b:+.2f}; {lin_b})")
        base = lambda v: np.concatenate([v[:100 * sd.AR], np.tile(v[100 * sd.AR:int(102.5 * sd.AR)], 8), v[120 * sd.AR:]])
        dice_b = sd.comprobar_montado(base(x_b), base(y_b))["trechos"]
        if dice_b:
            fallos.append(f"una base que se repite sale como {dice_b}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("montado_lejos", "un trecho de pocos segundos a 1,8 s de su sitio también se ve en la comprobación de lo montado, y se "
                "corrige; una base que se repite, no", fallos))
    # (1.4.40; El increíble Hulk 2x12, 2x13 y 2x14: 4-37 s al lado de un corte con el desfase del otro lado, porque el corte no
    # estaba donde salta el castellano) saltos de 0,25 en el 100 y de -0,5 en el 200, con los cortes 6 s antes y 8 después: van
    # a su sitio. Ya en su sitio, sin sonido en común, o si es poco salto y allí no hay silencio, no se tocan. Y lo que quede
    # suelto se dice
    fallos = []
    try:
        roto_b, sy_b = con_saltos([(100.0, 0.0), (200.0, 0.25), (300.0, -0.25)]), sd.senales_montado(y_b)
        leve_b = con_saltos([(100.0, 0.0), (300.0, 0.1)])
        ruido_b = np.random.default_rng(3).standard_normal(len(y_b)).astype(np.float32) * 0.1
        plano_b, suena_b = np.full(30000, -60.0), np.full(30000, -20.0)
        suena_b[9300:9500] = -60.0
        for nombre_b, x_, L_, donde_b, db_b, esp_b in (
                ("mal puestos", roto_b, [0.0, 0.25, -0.25], (94.0, 208.0), plano_b, (100.0, 200.0)),
                ("en su sitio", roto_b, [0.0, 0.25, -0.25], (100.0, 200.0), plano_b, (100.0, 200.0)),
                ("sin nada en común", ruido_b, [0.0, 0.25, -0.25], (94.0, 208.0), plano_b, (94.0, 208.0)),
                ("salto leve sin silencio", leve_b, [0.0, 0.1], (94.0,), suena_b, (94.0,)),
                ("salto leve con silencio", leve_b, [0.0, 0.1], (94.0,), plano_b, (100.0,))):
            _, nc, lin_b, mov_b = sd.repasar_cortes(x_, sy_b, L_, [corte_b(c) for c in donde_b], 300.0, db_b)
            if any(abs(c["c"] - e_) > 1.6 for c, e_ in zip(nc, esp_b)) or bool(mov_b) != (donde_b != esp_b):
                fallos.append(f"{nombre_b}: los cortes quedan en {[round(c['c'], 1) for c in nc]} (se esperaba {esp_b}; {lin_b})")
        # (un trozo de 30 s con un desfase que no es el suyo, entre dos que van igual: al poner el primer corte no queda nada)
        nL, nc, lin_b, _ = sd.repasar_cortes(con_saltos([(300.0, 0.0)]), sy_b, [0.0, -0.13, 0.01], [corte_b(110.0), corte_b(140.0)],
                                             300.0, plano_b)
        if len(nL) != 2 or len(nc) != 1:
            fallos.append(f"un trozo que sobra deja {len(nc)} cortes, en {[round(c['c'], 1) for c in nc]} ({lin_b})")
        suelto_b = sd.sonidos_sueltos(con_saltos([(100.0, 0.0), (107.0, 0.25), (300.0, 0.0)]), sy_b)
        if len(suelto_b) != 1 or abs(abs(suelto_b[0][2]) - 250) > 20 or not 98 <= suelto_b[0][0] <= 103:
            fallos.append(f"7 s a 0,25 s de su sitio salen como {suelto_b}")
        if sd.sonidos_sueltos(con_saltos([(300.0, 0.03)]), sy_b):
            fallos.append("a 30 ms de su sitio dice que hay algo suelto")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("cortes_donde_salta", "un corte a unos segundos de donde salta el castellano se lleva a su sitio, y si queda algo "
                "suelto se dice; bien puesto o sin sonido en común, no se toca", fallos))
    # (1.4.39; El increíble Hulk 2x14: seis trozos de 3-25 s en un minuto, a desfases que daba la guía y el castellano no)
    # una racha de trozos cortos con el sonido seguido: un solo desfase, sin cortes; si el castellano salta de verdad, no
    fallos = []
    try:
        x_r, y_r = castellano_suelto(0.0, 7)
        y_r = np.concatenate([y_r[:150 * sd.AR], y_r[int(150.2 * sd.AR):], np.zeros(int(0.2 * sd.AR), np.float32)])
        sy_r = sd.senales_montado(y_r)
        corte_r = lambda c: dict(c=c, q0=c - 0.05, q1=c + 0.05, suelo=-60.0)
        c_r, L_r = [40.0, 55.0, 72.0, 90.0, 104.0], [0.0, 0.5, -0.4, 0.3, -0.3, 0.0]
        nL, nc, lin_r = sd.quitar_rachas(x_r, sy_r, L_r, [corte_r(c) for c in c_r], 300.0)
        if len(lin_r) != 1 or len(nL) != 3 or abs(nL[1]) > 0.03 or nL[0] != 0.0 or nL[2] != 0.0:
            fallos.append(f"racha que el castellano no da: {[round(float(l_), 3) for l_ in nL]}, {lin_r}")
        ini_r = [0.0] + c_r
        salta = np.zeros_like(x_r)
        for a_, b_, l_ in zip(ini_r, c_r + [300.0], L_r):       # (el castellano, con esos saltos de verdad)
            i0, i1, d_ = int(a_ * sd.AR), int(b_ * sd.AR), int(l_ * sd.AR)
            salta[i0:i1] = x_r[np.clip(np.arange(i0, i1) + d_, 0, len(x_r) - 1)]
        nL, nc, lin_r = sd.quitar_rachas(salta, sy_r, L_r, [corte_r(c) for c in c_r], 300.0)
        if lin_r or nL != L_r:
            fallos.append(f"racha de verdad: {[round(float(l_), 3) for l_ in nL]}, {lin_r}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("racha_de_cortes", "varios cortes seguidos de la guía que el castellano no da se quitan; los que da, se quedan",
                fallos))
    # (1.4.39; pedido del usuario: 20-30 cortes por episodio, casi la mitad por menos de 100 ms; nota 100 ms, y 50 no) los
    # trozos seguidos que caben a ±45 ms (los largos, ±30) de un mismo desfase van juntos, sin que ninguno se aparte más; y si al juntarlos
    # sale un trecho fuera de su sitio (uno que ya llevaba algo de error), se quedan como estaban
    fallos = []
    try:
        corte_j = lambda c: dict(c=c, q0=c - 0.05, q1=c + 0.05, suelo=-60.0)
        L_j = [0.0, 0.03, 0.08, 0.30, 0.34, 0.20, 0.34]
        c_j = [corte_j(c) for c in (50.0, 90.0, 130.0, 170.0, 200.0, 200.2)]
        nL, nc, menos_j = sd.juntar_trozos_cerca(L_j, c_j, 300.0)
        if [c["c"] for c in nc] != [130.0] or menos_j != 5:
            fallos.append(f"quedan los cortes {[c['c'] for c in nc]} ({menos_j} menos; se esperaba solo el 130)")
        elif max(abs(nL[0] - l_) for l_ in L_j[:3]) > 0.0451 or max(abs(nL[1] - l_) for l_ in (0.30, 0.34)) > 0.0451:
            fallos.append(f"alguno se aparta más de 45 ms: {nL}")
        nL, nc, _ = sd.juntar_trozos_cerca([0.0, 0.06, 0.12, 0.18], [corte_j(c) for c in (50.0, 100.0, 150.0)], 300.0)
        if len(nc) != 1 or max(abs(v_ - l_) for v_, l_ in zip((nL[0], nL[0], nL[1], nL[1]), (0.0, 0.06, 0.12, 0.18))) > 0.0451:
            fallos.append(f"una escalera de 60 ms: {nL}, {[c['c'] for c in nc]}")
        nL, nc, _ = sd.juntar_trozos_cerca([0.0, 0.08], [corte_j(150.0)], 300.0)
        if len(nc) != 1:
            fallos.append(f"dos trozos largos a 80 ms, juntos: {nL}")
        x_j, _ = castellano_suelto(0.0, 7)
        y_j = np.zeros_like(x_j)
        for a_, b_, d_ in ((0.0, 150.0, 0.0), (150.0, 210.0, 0.05), (210.0, 235.0, 0.115), (235.0, 299.0, 0.05)):
            y_j[int((a_ + d_) * sd.AR):int((b_ + d_) * sd.AR)] = x_j[int(a_ * sd.AR):int(b_ * sd.AR)]
        for nombre_j, y_, esp_j in (("con un trecho que se iría a 90 ms", y_j, 1), ("sin él", None, 0)):
            if y_ is None:
                y_ = y_j.copy()
                y_[int(209 * sd.AR):int(236 * sd.AR)] = x_j[int(208.95 * sd.AR):int(208.95 * sd.AR) + 27 * sd.AR]
            nL, nc, _ = sd.quitar_cortes_de_mas(x_j, sd.senales_montado(y_), [0.0, 0.05], [corte_j(150.0)], 300.0, 300.0)
            if len(nc) != esp_j:
                fallos.append(f"{nombre_j}: {len(nc)} cortes, {nL}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("cortes_de_mas", "los cortes por diferencias que no se notan (±45 ms) se quitan, salvo si dejan algo fuera de su "
                "sitio", fallos))
    # (1.4.39; El increíble Hulk 2x12: tres ventanas decían 240 ms tarde en un tramo que el usuario oye perfecto, y salía en
    # los avisos) los tramos que se apartan: con muchas ventanas es seguro; con pocas, solo si la comprobación de todo lo
    # montado ve ahí lo mismo
    fallos = []
    try:
        vc_v = dict(por_seg=[(20, 90.0), (3, -240.0), (3, -240.0), (2, 300.0), (30, 40.0)],
                    coloc=[(0.0, 60.0), (60.0, 120.0), (120.0, 180.0), (180.0, 240.0), (240.0, 300.0)])
        mont_v = dict(n=200, trechos=[(130.0, 150.0, -235.0, 5), (70.0, 80.0, 200.0, 4)])
        dice_v = [(a_, seguro) for a_, _, _, _, seguro in sd.residuos_por_tramos(vc_v, [0.0] * 5, mont_v, 55.0)]
        if dice_v != [(0.0, True), (60.0, False), (120.0, True)]:
            fallos.append(f"dice {dice_v}")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("residuo_pocas_ventanas", "un tramo que se aparta según tres ventanas solo se avisa si la comprobación de todo lo "
                "montado lo confirma", fallos))
    # (1.4.39; pedido del usuario) la copia del informe: cada montaje, la suya, también el que falla (programa de verdad, con dos
    # archivos que no existen); y si no se puede escribir, o no se quiere, el programa sigue igual
    fallos = []
    tmp_i = tempfile.mkdtemp(prefix="pruebas_informes_")
    antes_i = os.environ.get("SYNC_MASTER_INFORMES")
    try:
        carpeta_i = os.path.join(tmp_i, "Informes")
        os.environ["SYNC_MASTER_INFORMES"] = carpeta_i
        for _ in range(2):
            sd.empezar_copia_informe(r"D:\vídeos\Serie: 1x01 ¿qué?.avi")
            sd.anotar_copia_informe("una línea con ñ")
            sd.anotar_copia_informe("otra")
        hay = sorted(os.listdir(carpeta_i))
        textos = [open(os.path.join(carpeta_i, f), encoding="utf-8").read() for f in hay]
        if len(hay) != 2 or textos != ["una línea con ñ\notra\n"] * 2 or not all("1x01 ¿qué_" in f for f in hay):
            fallos.append(f"dos montajes dejan {hay}: {textos}")
        estorbo = os.path.join(tmp_i, "archivo")
        open(estorbo, "w").close()
        for valor in (os.path.join(estorbo, "dentro"), ""):
            os.environ["SYNC_MASTER_INFORMES"] = valor
            sd.empezar_copia_informe("a.avi")
            sd.anotar_copia_informe("nada")
            if sd._COPIA_INFORME[0] is not None:
                fallos.append(f"con la carpeta «{valor}» cree que guarda en {sd._COPIA_INFORME[0]}")
        for f in hay:
            os.remove(os.path.join(carpeta_i, f))
        r_i = subprocess.run([sys.executable, MOTOR, os.path.join(tmp_i, "no está.avi"), os.path.join(tmp_i, "tampoco.mkv"),
                              "-o", os.path.join(tmp_i, "sale.mka")], capture_output=True, text=True, encoding="utf-8",
                             errors="replace", cwd=tmp_i, env=dict(os.environ, SYNC_MASTER_INFORMES=carpeta_i))
        hay = os.listdir(carpeta_i)
        texto_i = open(os.path.join(carpeta_i, hay[0]), encoding="utf-8").read() if hay else ""
        if len(hay) != 1 or "ERROR" not in texto_i:
            fallos.append(f"un montaje que falla deja {hay}: {texto_i[-200:]} ({r_i.stderr[-200:]})")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    finally:
        if antes_i is None:
            os.environ.pop("SYNC_MASTER_INFORMES", None)
        else:
            os.environ["SYNC_MASTER_INFORMES"] = antes_i
        shutil.rmtree(tmp_i, ignore_errors=True)
    out.append(("copia_informe", "cada montaje deja una copia de su informe en la carpeta Informes, también si falla; no poder "
                "escribirla no estropea nada", fallos))
    # (1.4.38; El increíble Hulk T2: la imagen de esos AVI va con la guía, no con el castellano, y devolvía a la guía lo que
    # el contraste medía con pocas ventanas) 600 s, cambios de plano cada 2,5 s, cuatro trozos firmes que el contraste ha
    # movido distinto (0, +0,25, -0,20, +0,10 s) y uno de 4 ventanas a +0,30: con la imagen en la guía, no se mueve; con la
    # imagen en el castellano (y ahí el castellano de verdad a +0,10), va donde ella
    fallos = []
    try:
        d_g = [0.0, 0.25, -0.20, 0.30, 0.10, 0.0]
        v_g = [15, 12, 20, 4, 14, 30]
        cortes_g = [dict(c=c, q0=c - 0.1, q1=c + 0.1, suelo=-60.0) for c in (100.0, 200.0, 300.0, 400.0, 500.0)]
        partes_g = [(100.0 * k, 100.0 * (k + 1), d_g[k], v_g[k], None) for k in range(6)]
        tm_g = np.arange(1.0, 600.0, 2.5)
        for nombre_g, imagen_g, esperado_g, fijos_esp_g in (
                ("la imagen va con la guía", lambda k: 0.0, 1.30, 0),
                ("la imagen no va a la par de ninguno (como en el 2x11)", lambda k: (0.0, 0.13, -0.30, 0.0, 0.0, 0.11)[k],
                 1.30, 0),
                ("la imagen va con el castellano", lambda k: 0.10 if k == 3 else d_g[k], 1.10, 1)):
            te_g = tm_g + 1.0 + np.array([imagen_g(min(int(t // 100), 5)) for t in tm_g]) + 0.05
            lineas_g = []
            nL, nc, fijos_g, av_g = sd.arbitrar_con_imagen(
                [1.0 + d for d in d_g], list(cortes_g), dict(estado="corregido", partes=partes_g, dudas=[]), 600.0,
                (tm_g, np.ones(len(tm_g)), te_g, np.ones(len(tm_g))), lambda *a, **k: lineas_g.append(" ".join(map(str, a))))
            ini_g, fin_g = sd.limites(nc, nL, 600.0)
            nivel_g = next(l_ for l_, a_, b_ in zip(nL, ini_g, fin_g) if a_ <= 350.0 < b_)
            if abs(nivel_g - esperado_g) > 0.003:
                fallos.append(f"{nombre_g}: el trozo 300-400 s va a {nivel_g:.3f} (se esperaba {esperado_g:.3f})")
            if len(fijos_g) != fijos_esp_g:
                fallos.append(f"{nombre_g}: {len(fijos_g)} trozos colocados con la imagen (se esperaban {fijos_esp_g})")
            if fijos_esp_g == 0 and not any("poca medida" in a for a in av_g):
                fallos.append(f"{nombre_g}: sin el aviso de lo movido con poca medida ({av_g})")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("imagen_con_la_guia", "si la imagen del doblaje va con la guía, o no acierta en los trozos firmes, no mueve "
                "lo que el contraste mide con pocas ventanas; si va con el castellano, sí", fallos))
    # (1.4.38; El increíble Hulk 2x02: la imagen acertaba en los trozos firmes y aun así movió cuatro mal, de 90 a 470 ms)
    # el castellano de castellano_suelto, 0-150 s a 0 y 150-300 a +0,2 s; el contraste lo tiene bien con 5 ventanas en
    # 50-100 y 200-250 s, y la imagen los pone 0,2 s más allá: los golpes dicen que no. Con el contraste mal y la imagen
    # bien, va donde ella
    fallos = []
    try:
        x_a, y_a = castellano_suelto(0.0, 7)
        tm_a = np.arange(1.0, 300.0, 2.5)
        cortes_a = [dict(c=c, q0=c - 0.1, q1=c + 0.1, suelo=-60.0) for c in (50.0, 100.0, 150.0, 200.0, 250.0)]
        bien_a = [0.0, 0.0, 0.0, 0.2, 0.2, 0.2]
        for nombre_a, tiene_a, imagen_a, esp_a in (
                ("la imagen se equivoca", bien_a, [0.0, -0.2, 0.0, 0.2, 0.4, 0.2], bien_a),
                ("se equivoca el contraste", [0.0, -0.2, 0.0, 0.2, 0.4, 0.2], bien_a, bien_a)):
            con_a = dict(estado="corregido", dudas=[], partes=[
                (50.0 * k, 50.0 * (k + 1), tiene_a[k] + 0.05, 5 if k in (1, 4) else 20, None) for k in range(6)])
            te_a = tm_a + np.array([imagen_a[min(int(t // 50), 5)] for t in tm_a])
            nL, nc, _, _ = sd.arbitrar_con_imagen(list(tiene_a), list(cortes_a), con_a, 300.0,
                                                  (tm_a, np.ones(len(tm_a)), te_a, np.ones(len(tm_a))),
                                                  lambda *a, **k: None, (x_a, y_a))
            ini_a, fin_a = sd.limites(nc, nL, 300.0)
            for k in (1, 4):
                va_a = next(l_ for l_, a_, b_ in zip(nL, ini_a, fin_a) if a_ <= 50.0 * k + 25 < b_)
                if abs(va_a - esp_a[k]) > 0.01:
                    fallos.append(f"{nombre_a}: el trozo {50 * k}-{50 * k + 50} s va a {va_a:+.3f} (se esperaba {esp_a[k]:+.3f})")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("imagen_o_golpes", "antes de mover un trozo a donde lo pone la imagen se mira con los golpes cuál de los dos "
                "sitios encaja", fallos))
    # (1.4.38; El increíble Hulk 2x14: un ffmpeg con «-hwaccel auto» se quedó colgado 67 min y el programa esperándolo)
    # un «ffmpeg con GPU» que no saca nada: se cierra a los GPU_SIN_AVANCE s; y en la lectura por trozos se sigue con la CPU
    import threading
    fallos = []
    limite_v, popen_v = sd.GPU_SIN_AVANCE, sd.subprocess.Popen
    tmp_v = tempfile.mkdtemp(prefix="gpu_colgada_")
    colgado_v = [sys.executable, "-c", "import time; time.sleep(60)"]
    try:
        sd.GPU_SIN_AVANCE = 1.5
        res_v = {}
        hilo_v = threading.Thread(target=lambda: res_v.update(r=sd.ffmpeg_de_lectura(colgado_v + ["-hwaccel", "auto"])),
                                  daemon=True)
        t_v = time.time()
        hilo_v.start()
        hilo_v.join(20)
        if hilo_v.is_alive():
            fallos.append("un ffmpeg con GPU que no saca nada deja el programa esperando (20 s y sigue)")
        elif res_v["r"].returncode == 0 or time.time() - t_v > 10:
            fallos.append(f"el ffmpeg colgado acaba con el código {res_v['r'].returncode} a los {time.time() - t_v:.1f} s")
        video_v = os.path.join(tmp_v, "v.mkv")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25:d=12", "-c:v",
                        "ffv1", video_v], check=True, **sd.SIN_VENTANA)

        def popen_colgado(cmd, *a, **k):     # (con GPU, el ffmpeg se cuelga; sin ella, el de verdad)
            return popen_v(colgado_v if "-hwaccel" in cmd else cmd, *a, **k)
        sd.subprocess.Popen = popen_colgado
        res_v = {}
        hilo_v = threading.Thread(target=lambda: res_v.update(fr=sd.fotogramas_en_trozos(
            video_v, 0, "auto", lambda *a, **k: None, [(1.0, 11.0)])), daemon=True)
        hilo_v.start()
        hilo_v.join(30)
        if hilo_v.is_alive():
            fallos.append("la lectura por trozos se queda esperando al ffmpeg con GPU colgado")
        elif len(res_v.get("fr", [])) < 200:
            fallos.append(f"la lectura por trozos no sigue con la CPU ({len(res_v.get('fr', []))} fotogramas)")
    except Exception as e:
        fallos.append(f"revienta ({type(e).__name__}: {e})")
    finally:
        sd.GPU_SIN_AVANCE, sd.subprocess.Popen = limite_v, popen_v
        shutil.rmtree(tmp_v, ignore_errors=True)
    out.append(("gpu_colgada", "un ffmpeg que decodifica con la GPU y se queda colgado se cierra y se sigue con la CPU",
                fallos))
    # (1.4.32; El increíble Hulk 3x09: ningún trozo del contraste llegaba a 8 ventanas, la imagen no se podía calibrar y
    # nada lo comprobaba ni lo avisaba) sin trozos firmes, la imagen se calibra con todas las ventanas buenas juntas; si
    # ni así, se avisa de lo movido con poca medida. Episodio fabricado de 600 s, cambios de plano cada 2,5 s y la imagen
    # 50 ms desplazada de su sonido
    fallos = []

    def sin_firmes(nombre_s, partes_s, L_s, cortes_s, ventanas_s, castellano, esperado, fijos_esp=0, aviso_esp=None,
                   lineas_esp=(), planos=True):
        lineas = []
        try:
            tm_s = np.arange(1.0, 600.0, 2.5) if planos else np.array([50.0, 300.0])
            cambios_s = (tm_s, np.ones(len(tm_s)), tm_s + castellano + 0.05, np.ones(len(tm_s)))
            cortes_d = [dict(c=c, q0=c - 0.1, q1=c + 0.1, suelo=-60.0) for c in cortes_s]
            con = dict(estado="corregido", partes=partes_s, dudas=[], ventanas=ventanas_s)
            nL, nc, fijos_s, av_s = sd.arbitrar_con_imagen(list(L_s), cortes_d, con, 600.0, cambios_s,
                                                           lambda *a, **k: lineas.append(" ".join(map(str, a))))
            ini_s, fin_s = sd.limites(nc, nL, 600.0)
            nivel = lambda t: next(l_ for l_, a_, b_ in zip(nL, ini_s, fin_s) if a_ <= t < b_)
            for t, e in esperado:
                if abs(nivel(t) - e) > 0.003:
                    fallos.append(f"{nombre_s}: a los {t:.0f} s va a {nivel(t):.3f} (se esperaba {e:.3f})")
            if len(fijos_s) != fijos_esp:
                fallos.append(f"{nombre_s}: {len(fijos_s)} trozos colocados con la imagen (se esperaban {fijos_esp})")
            if aviso_esp and not any(aviso_esp in a for a in av_s):
                fallos.append(f"{nombre_s}: sin el aviso «{aviso_esp}» ({av_s})")
            if not aviso_esp and av_s:
                fallos.append(f"{nombre_s}: avisos que no tocan ({av_s})")
            for le in lineas_esp:
                if sum(le in x for x in lineas) < lineas_esp.count(le):
                    fallos.append(f"{nombre_s}: el informe no dice «{le}» ({lineas})")
                    break
        except Exception as e:
            fallos.append(f"{nombre_s}: revienta ({type(e).__name__}: {e})")

    # un trozo, 300 ms fuera por un pico falso de 2 ventanas; las otras 8, a 20 ms de donde está: vuelve con los demás
    sin_firmes("ningún trozo firme y uno se va 300 ms", [(0.0, 100.0, 0.02, 3, ""), (100.0, 130.0, 0.32, 2, ""),
                                                         (130.0, 300.0, 0.02, 3, ""), (300.0, 600.0, 0.02, 2, "")],
               [1.02, 1.32, 1.02, 1.02], [100.0, 130.0, 300.0],
               [(t, 1.02) for t in (20.0, 50.0, 80.0, 150.0, 200.0, 250.0, 350.0, 450.0)] + [(115.0, 1.32), (120.0, 1.32)],
               1.0, [(115.0, 1.02), (50.0, 1.02), (400.0, 1.02)], fijos_esp=1, aviso_esp="corregido con la imagen")
    # como el Hulk 3x09: el castellano a -65 ms de su guía, partido en -69 y -38 con 2 ventanas cada trozo (10 buenas,
    # de -32 a -107): la imagen, calibrada con todas, confirma los dos trozos; nada se mueve ni se avisa
    picos_09 = [(30.0, -68.6), (60.0, -68.6), (120.0, -61.8), (200.0, -103.9), (320.0, -107.0), (340.0, -107.0),
                (420.0, -42.7), (500.0, -32.0), (520.0, -38.5), (540.0, -38.1)]
    sin_firmes("ningún trozo firme y la imagen los confirma (Hulk 3x09)",
               [(0.0, 300.0, -0.069, 2, ""), (300.0, 600.0, -0.038, 2, "")], [0.931, 0.962], [300.0],
               [(t, 1.0 + d / 1000) for t, d in picos_09], 0.935, [(100.0, 0.931), (400.0, 0.962)],
               lineas_esp=("la imagen lo confirma", "la imagen lo confirma"))
    # 4 ventanas buenas: ni así se sabe cuánto se aparta la imagen; queda como estaba, con aviso (uno para los dos trozos)
    sin_firmes("ningún trozo firme y solo 4 ventanas", [(0.0, 300.0, -0.069, 2, ""), (300.0, 600.0, -0.038, 2, "")],
               [0.931, 0.962], [300.0], [(t, 1.0 + d / 1000) for t, d in picos_09[:2] + picos_09[-2:]], 0.935,
               [(100.0, 0.931), (400.0, 0.962)], aviso_esp="0:00.00-10:00.00 del doblaje: el castellano se ha movido "
                                                            "con poca medida (4 ventanas)")
    sin_firmes("sin cambios de plano con que comprobarlo", [(0.0, 300.0, -0.069, 2, ""), (300.0, 600.0, -0.038, 2, "")],
               [0.931, 0.962], [300.0], [(t, 1.0 + d / 1000) for t, d in picos_09], 0.935,
               [(100.0, 0.931), (400.0, 0.962)], aviso_esp="se ha movido con poca medida", planos=False)
    # el aviso, sin imagen (un doblaje sin vídeo): lo seguido, junto; lo que no se ha movido y lo firme, sin aviso; y en
    # Avisos, en palabras sencillas
    try:
        av_p = sd.avisos_poca_medida([(0.0, 100.0, 0.02, 3, ""), (100.0, 130.0, 0.0, 0, ""),
                                      (130.0, 200.0, 0.05, 0, "vecino"), (200.0, 300.0, 0.04, 1, ""),
                                      (300.0, 600.0, 0.04, 12, "")])
        if len(av_p) != 2 or "0:00.00-1:40.00 del doblaje" not in av_p[0] or "(3 ventanas)" not in av_p[0] or \
                "2:10.00-5:00.00 del doblaje" not in av_p[1] or "(1 ventana)" not in av_p[1]:
            fallos.append(f"sin imagen: los avisos de lo movido con poca medida salen mal ({av_p})")
        elif "aquí el castellano se ha movido con poca medida" not in sd.aviso_claro(av_p[0]):
            fallos.append(f"sin imagen: en Avisos no sale en palabras sencillas ({sd.aviso_claro(av_p[0])})")
    except Exception as e:
        fallos.append(f"sin imagen: revienta ({type(e).__name__}: {e})")
    out.append(("contraste_sin_trozos_firmes", "con guía y ningún trozo del contraste firme, la imagen se calibra con "
                "todas sus ventanas buenas juntas (lo que se va, vuelve; lo que confirma, se queda); si no se puede, o "
                "sin imagen, se avisa de lo movido con poca medida", fallos))
    # (1.4.33, el usuario: «tarda un rato en iniciarse el programa») importar el motor (lo hace la ventana) no carga
    # scipy, que costaba 2 s, y más de 8 con el disco frío; al usar sus funciones se carga y dan lo mismo que scipy. Y la
    # ventana sale sin esperar a comprobar ffmpeg, ffprobe y mkvmerge (aquí, 1 s cada uno): va en otro hilo, y antes de
    # procesar se espera a que acabe. Cada parte en un Python aparte, recién abierto, como al abrir el programa
    fallos = []
    aqui_sd = os.path.dirname(os.path.abspath(sd.__file__))
    codigo_motor = r"""
import json, sys
import numpy as np
import sincronizar_doblaje as sd, limpiar_vhs as lv
pesados = ("scipy.signal", "scipy.ndimage", "scipy.linalg", "scipy.fft")
r = {"al_importar": sorted(m for m in pesados if m in sys.modules)}
from scipy import signal, ndimage, fft
x = np.random.default_rng(3).standard_normal(20000)
sos = signal.butter(4, 300, "highpass", fs=8000, output="sos")
r["iguales"] = [bool(np.array_equal(sd.sosfiltfilt(sd.butter(4, 300, "highpass", fs=8000, output="sos"), x),
                                    signal.sosfiltfilt(sos, x))),
                bool(np.array_equal(sd.median_filter(x, size=41, mode="nearest"),
                                    ndimage.median_filter(x, size=41, mode="nearest"))),
                bool(np.allclose(sd.fftconvolve(x[:3000], x[:900]), signal.fftconvolve(x[:3000], x[:900]))),
                bool(np.array_equal(sd.sp_fft.rfft(x), fft.rfft(x))),
                bool(np.array_equal(lv.signal.windows.hann(64), signal.windows.hann(64)))]
r["mediana_rota"] = sd.scipy_mediana_rota()
print(json.dumps(r))
"""
    codigo_ventana = r"""
import json, sys, threading, time
sys.argv = ["x"]
import Sincronizar_Doblaje_Gui as gui
gui.actualizador = None         # (sin el actualizador: nada de registro de instancias ni comprobar versiones)
lentos = []
def lento(comando, *a, **k):
    lentos.append(threading.current_thread() is threading.main_thread())
    time.sleep(1.0)
    return {"found": True, "path": comando, "version": f"{comando} de prueba"}
gui.check_dependency_binary = lento
root = gui.tk.Tk()
root.withdraw()
t = time.perf_counter()
app = gui.App(root, dnd=False)
r = {"app_s": round(time.perf_counter() - t, 2), "al_salir": sorted(app.dependency_status),
     "resumen_al_salir": app.deps_resumen.get()}
getattr(app, "_fin_dependencias_al_abrir", lambda: None)()   # al pulsar «Procesar» si aún no ha acabado: esperar
r["despues"] = sorted(app.dependency_status)
r["resumen"] = app.deps_resumen.get()
r["en_el_hilo_principal"] = lentos
r["claves"] = sorted(d["key"] for d in gui.DEPENDENCIES + gui.MODULOS)
root.destroy()
print(json.dumps(r))
"""
    for que, codigo in (("motor", codigo_motor), ("ventana", codigo_ventana)):
        try:
            proc = subprocess.run([sys.executable, "-c", codigo], cwd=aqui_sd, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=180)
            r = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 and proc.stdout.strip() else None
            if r is None:
                fallos.append(f"{que}: no acaba bien (código {proc.returncode}): {proc.stderr.strip()[-300:]}")
            elif que == "motor":
                if r["al_importar"]:
                    fallos.append(f"importar el motor carga {', '.join(r['al_importar'])} (tendría que esperar a usarlo)")
                if not all(r["iguales"]):
                    fallos.append(f"las funciones de scipy del motor no dan lo mismo que scipy ({r['iguales']})")
                if r["mediana_rota"]:
                    fallos.append("la prueba del filtro de mediana falla con el scipy de siempre")
            else:
                if r["al_salir"] or r["app_s"] >= 2.5:
                    fallos.append(f"la ventana espera a comprobar las dependencias para salir ({r['app_s']} s; ya "
                                  f"comprobadas: {r['al_salir']})")
                elif "omprobando" not in r["resumen_al_salir"]:
                    fallos.append(f"mientras se comprueba, el resumen no lo dice ({r['resumen_al_salir']!r})")
                if r["despues"] != r["claves"]:
                    fallos.append(f"antes de procesar no espera a la comprobación (comprobadas: {r['despues']})")
                elif not r["resumen"].startswith("✔"):
                    fallos.append(f"al acabar la comprobación, el resumen sale mal ({r['resumen']!r})")
                if any(r["en_el_hilo_principal"]):
                    fallos.append("los programas externos se comprueban en el hilo de la ventana")
        except Exception as e:
            fallos.append(f"{que}: revienta ({type(e).__name__}: {e})")
    out.append(("arranque_rapido", "la ventana sale sin cargar scipy ni esperar a comprobar ffmpeg, ffprobe y mkvmerge "
                "(van en otro hilo; antes de procesar se espera); el motor carga scipy al usarlo y da lo mismo", fallos))
    # (1.4.34; la RAW de Roswell 1x01, un MKV de DVD hecho con mkvmerge 8: la cabecera lleva la duración de un campo,
    # 20 ms, y ffprobe da 50 fps con 25 de verdad) los fps son los de los fotogramas: al adaptar la velocidad del
    # original su vídeo no sale al doble de rápido, y con la GPU no parece que se pierda la mitad; un MKV normal, igual
    from fractions import Fraction
    fallos = []
    with tempfile.TemporaryDirectory(prefix="fps_de_verdad_") as d:
        normal, campos = os.path.join(d, "normal.mkv"), os.path.join(d, "campos.mkv")
        aud_p = os.path.join(d, "cast.mka")
        hechos = [subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=25:d=12",
                                  "-c:v", "mpeg2video", "-g", "12", normal], capture_output=True).returncode,
                  subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t",
                                  "12.6", "-c:a", "flac", aud_p], capture_output=True).returncode]
        datos = bytearray(open(normal, "rb").read()) if not any(hechos) else bytearray()
        i = datos.find(b"\x23\xe3\x83")            # DefaultDuration: 40 ms -> 20 ms, como en esa RAW
        n = datos[i + 3] & 0x0f if i >= 0 and datos[i + 3] >= 0x80 else 0
        if any(hechos) or not n or int.from_bytes(datos[i + 4:i + 4 + n], "big") != 40000000:
            fallos.append("no se pudieron fabricar los archivos")
        else:
            datos[i + 4:i + 4 + n] = (20000000).to_bytes(n, "big")
            with open(campos, "wb") as fh:
                fh.write(datos)
            r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=avg_frame_rate", "-of", "csv=p=0", campos], capture_output=True, text=True)
            if r.stdout.strip().strip(",") != "50/1":
                fallos.append(f"el MKV fabricado no reproduce el caso (ffprobe da {r.stdout.strip()!r}, no 50/1)")
            try:
                for ruta, nombre_f in ((normal, "MKV normal"), (campos, "MKV con 20 ms por fotograma")):
                    if sd.fps_video(ruta) != 25:
                        fallos.append(f"{nombre_f}: {sd.fps_video(ruta)} fps (son 25)")
                    esperados = sd.fotogramas_esperados(ruta, sd.pista_video(ruta))
                    if not esperados or abs(esperados - 300) > 5:
                        fallos.append(f"{nombre_f}: se esperan {esperados} fotogramas con la GPU (son 300)")
                if sd.ruta_mkvmerge():
                    mkv_p = os.path.join(d, "final.mkv")
                    sd.muxear(campos, aud_p, mkv_p, vel=Fraction(24000, 25025), p=lambda *_: None)
                    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                        "packet=pts_time", "-of", "csv=p=0", mkv_p], capture_output=True, text=True)
                    pts = sorted(float(x) for x in r.stdout.split() if x.replace(".", "", 1).isdigit())
                    fps_f = (len(pts) - 1) / (pts[-1] - pts[0]) if len(pts) > 1 and pts[-1] > pts[0] else 0
                    if len(pts) != 300 or abs(fps_f / (25 * 24000 / 25025) - 1) > 0.005:
                        fallos.append(f"a 23,976 desde 25: el vídeo muxeado va a {fps_f:.3f} fps con {len(pts)} "
                                      "fotogramas (tendría que ir a 23,976 con 300)")
            except Exception as e:
                fallos.append(f"revienta ({type(e).__name__}: {e})")
    out.append(("fps_de_verdad", "un MKV que dice 50 fps y va a 25 se trata como de 25: al adaptar la velocidad del "
                "original su vídeo no sale al doble", fallos))
    # (1.4.24; El increíble Hulk 1x02: dos frases 8 s antes y, donde se dicen, silencio, sin que nada avisara)
    # voz_contra_voz con las voces fabricadas de un episodio de 120 s: frases cada 6 s, el castellano 0,2-0,3 s más
    # tarde y más largo o más corto (lo normal en un doblaje): nada; una frase 8 s antes: descolocada; una que el
    # castellano no tiene, de 6 s: falta castellano, salvo que ahí vaya un relleno con el original
    fallos = []
    ori_v = [(t, t + 2.5) for t in np.arange(5.0, 110.0, 6.0)]
    cast_v = [(a + 0.3, b + (0.2 if i % 2 else -0.3)) for i, (a, b) in enumerate(ori_v)]
    callado, con_musica = np.full(12001, -70.0), np.full(12001, -20.0)
    for nombre_v, cast_x, ori_x, excluir_v, esperado, nivel_c in (
            ("un doblaje normal", cast_v, ori_v, [], [], None),
            ("una frase 8 s antes", [x for x in cast_v if not 52 < x[0] < 54] + [(45.0, 47.6)], ori_v, [],
             ["puede ir descolocado"], None),
            ("6 s que el castellano no tiene (y calla)", cast_v, ori_v + [(111.0, 117.0)], [], ["¿falta castellano?"],
             callado),
            ("lo mismo con música en el castellano (el detector no oye voz, pero no calla)", cast_v,
             ori_v + [(111.0, 117.0)], [], [], con_musica),
            ("lo mismo con un relleno ahí", cast_v, ori_v + [(111.0, 117.0)], [(110.5, 117.5)], [], callado)):
        av = sd.voz_contra_voz(cast_x, ori_x, 120.0, excluir_v, nivel_c)
        if [any(e in a[2] for a in av) for e in esperado] != [True] * len(esperado) or len(av) != len(esperado):
            fallos.append(f"{nombre_v}: {[a[2] for a in av]}")
    # otro diálogo, que no sigue la voz del original (la prueba estereo_otro_dialogo: cuatro «descolocadas» por
    # casualidad), con lo mismo que la frase 8 s antes: el castellano calla donde habla el original (53-55,5) y habla 9 s
    # antes, donde el original calla; alrededor, lo que no casan es lo de la casualidad: nada
    rng, otro, t_v = np.random.default_rng(7), [], 0.5
    while t_v < 118.0:
        largo = float(rng.uniform(1.5, 3.5))
        otro.append((t_v, min(t_v + largo, 119.5)))
        t_v += largo + float(rng.uniform(0.5, 3.0))
    otro = [x for x in otro if x[1] < 43.6 or x[0] > 55.9] + [(44.0, 46.6)]
    av = sd.voz_contra_voz(otro, ori_v, 120.0, [], con_musica, con_musica)
    if av:
        fallos.append(f"otro diálogo: {[a[2] for a in av]}")
    # (1.4.25; el latino del Hulk 1x02, 51:44: una pareja falsa donde el detector, pasado a trozos de 5 minutos, no
    # había oído una frase de cada uno) la frase 8 s antes solo es descolocada si, con el detector solo ahí, el
    # castellano calla donde habla el original (53-55,5) y el original donde habla el castellano (45-47,6)
    frase8 = [x for x in cast_v if not 52 < x[0] < 54] + [(45.0, 47.6)]
    preguntas = []
    for nombre_v, confirmar_v, esperado in (
            ("frase 8 s antes, los dos callan de verdad", lambda lado, a, b: preguntas.append((lado, a, b)) or 0.0, True),
            ("frase 8 s antes, pero ahí el original habla", lambda lado, a, b: 0.9 if lado == "original" else 0.0, False),
            ("frase 8 s antes, pero ahí el castellano habla", lambda lado, a, b: 0.9 if lado == "castellano" else 0.0,
             False)):
        try:
            av = sd.voz_contra_voz(frase8, ori_v, 120.0, [], None, None, confirmar_v)
        except Exception as e:
            fallos.append(f"{nombre_v}: revienta ({type(e).__name__}: {e})")
            continue
        if any("descolocado" in a[2] for a in av) != esperado:
            fallos.append(f"{nombre_v}: {[a[2] for a in av]}")
    if not (any(lado == "castellano" and 52.5 <= a <= 53.5 for lado, a, b in preguntas)
            and any(lado == "original" and 44.5 <= a <= 45.5 for lado, a, b in preguntas)):
        fallos.append(f"confirma otros trozos: {preguntas}")
    out.append(("voz_contra_voz", "donde el original habla y el castellano calla (o al revés) se avisa: frase "
                                  "descolocada, castellano que falta o que sobra; un doblaje normal no", fallos))
    # un nombre sin definir solo revienta al pasar por esa línea (así se paró la tanda de «solo subtítulos» de la GUI
    # tras el primer episodio, 23-10-2026): se buscan en todos los archivos del programa sin ejecutarlos
    fallos = [f"{os.path.basename(f)}, línea {ln} ({func}): «{nombre}» no existe"
              for f in ("sincronizar_doblaje.py", "Sincronizar_Doblaje_Gui.py", "limpiar_vhs.py",
                        "probar_sincronizador.py", "actualizador.py", "actualizador_ventana.py")
              if os.path.exists(os.path.join(AQUI, f))
              for ln, func, nombre in nombres_sin_definir(os.path.join(AQUI, f))]
    out.append(("nombres_definidos", "ninguna función usa una variable que no existe", fallos))
    return out


FUNCIONES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _mismo_ambito(nodo):
    """Los nodos que cuelgan de un ámbito sin entrar en las funciones y clases de dentro (que son otro ámbito)."""
    for h in ast.iter_child_nodes(nodo):
        yield h
        if not isinstance(h, FUNCIONES + (ast.ClassDef,)):
            yield from _mismo_ambito(h)


def _ligados(nodo):
    """Los nombres que crea un ámbito: argumentos, asignaciones, imports, def, except … as, global, for, :=."""
    out = set()
    if isinstance(nodo, FUNCIONES):
        a = nodo.args
        out |= {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg] if x}
    for n in _mismo_ambito(nodo):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {(x.asname or x.name).split(".")[0] for x in n.names}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            out |= set(n.names)
        elif isinstance(n, ast.comprehension):
            out |= {t.id for t in ast.walk(n.target) if isinstance(t, ast.Name)}
        elif isinstance(n, ast.NamedExpr):
            out.add(n.target.id)
    return out


def nombres_sin_definir(ruta):
    """[(línea, función, nombre)] que una función lee y no existe ni en ella, ni en las que la contienen, ni en el
    módulo, ni en Python. (Lo de una clase no se ve desde sus métodos, como en Python.)"""
    arbol = ast.parse(open(ruta, encoding="utf-8").read())
    fallos = set()

    def revisar(nodo, visibles):
        vis = visibles | _ligados(nodo)
        for n in _mismo_ambito(nodo):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in vis:
                fallos.add((n.lineno, getattr(nodo, "name", "lambda"), n.id))
        funciones(nodo, vis)

    def funciones(nodo, vis):
        for n in _mismo_ambito(nodo):
            if isinstance(n, FUNCIONES):
                revisar(n, vis)
            elif isinstance(n, ast.ClassDef):
                funciones(n, vis)

    funciones(arbol, _ligados(arbol) | set(dir(builtins)) | {"__file__"})
    return sorted(fallos)


# --- Casos reales (1.4.17): trozos de 3 min de finales del usuario hechos con el programa (vídeo, castellano e inglés,
# alineados), en CARPETA\finales (los crea publicacion\crear_trozos_finales.py). De cada uno se fabrica un «doblaje» y
# una «RAW» con cambios conocidos y lo que sale se compara con su castellano (la referencia), ventana a ventana: así
# una versión nueva no puede estropear sin que se vea lo que ya salía bien en series aprobadas (22-11-2026: la 1.4.16
# dejaba el primer minuto de Crash Canyon 1x01 100 ms adelantado; las voces corregían contra los golpes).
# trozos (s del trozo): dob = lo que lleva el doblaje, raw = la RAW, audio_dob = el audio del doblaje si va a trozos
# distintos que su imagen; cortes esperados: (s del doblaje, ms con signo, tolerancia s, tolerancia ms), y hasta
# cortes_extra más (los del contraste); excl: s del resultado que no se comparan; banda: desfase admitido (ms; el
# negativo, castellano más tarde que en el final) entre lo que dice la imagen y lo que dicen los efectos. Desde la
# 1.4.21, el empalme con lo que le falta al doblaje, a 0,05 s de su sitio (en su fotograma: antes se daba por bueno a
# 1,6-2,5 s, y en la escucha del usuario se oía lo de entre los dos sitios al otro lado del relleno)
FINALES = "finales"
REALES = [
    dict(nombre="real_buzz_cabecera", trozo="buzz_1x09.mkv", que="Buzz Lightyear 1x09: a la cabecera doblada (sin sonido "
         "en común) le faltan 0,5 s al final: va con la imagen y el corte, ahí", dob=[(0, 55.22), (55.72, 180)],
         raw=[(0, 180)], cortes=[(55.22, 500, 3.0, 60)], excl=[(55.22, 55.72)], tol_ms=45),
    dict(nombre="real_ironman_censura", trozo="ironman_2x01.mkv", que="Iron Man 2x01: a la RAW le falta un plano de 2,1 s "
         "donde los audios no se parecen (censura): se recorta ahí", dob=[(0, 180)], raw=[(0, 82.15), (84.27, 180)],
         cortes=[(83.2, -2120, 2.6, 80)], excl=[(82.15, 82.15)], tol_ms=45),
    dict(nombre="real_ironman_av", trozo="ironman_2x01.mkv", que="Iron Man 2x01 medido con la imagen y el sonido del "
         "doblaje 180 ms tarde de ella (el AVI de Kojak 4x10): se corrige", dob=[(0, 180)], raw=[(0, 180)],
         retraso_dob=0.18, opciones=["--medir", "video"], cortes=[], cortes_extra=3, excl=[], tol_ms=45),
    dict(nombre="real_crash_rellenos", trozo="crash_1x01.mkv", que="Crash Canyon 1x01 (otra mezcla, con la imagen): al "
         "doblaje le faltan un plano de 3,1 s y 12 s: rellenos en su sitio, y nada más se mueve fuera de lo que dicen la "
         "imagen y los efectos", dob=[(0, 51.24), (54.36, 92.56), (104.56, 180)], raw=[(0, 180)],
         cortes=[(51.24, 3120, 0.05, 60), (89.44, 12000, 0.05, 60)], excl=[(51.24, 54.36), (92.56, 104.56)], tol_ms=45,
         banda=(-115, 45)),
    dict(nombre="real_godzilla_pal", trozo="godzilla_1x09.mkv", que="Godzilla 1x09: doblaje PAL (castellano mono, otra "
         "mezcla) frente a la RAW a 23,976; le faltan 2 s", dob=[(0, 80.0), (82.0, 180)], raw=[(0, 180)],
         raw_lento=True, cortes=[(80.0, 2000, 0.05, 60)], excl=[(80.0, 82.0)], tol_ms=45, texto=["23,976"],
         banda=(-117, 45), bajas=1),
    dict(nombre="real_becker_destellos", trozo="becker_1x02.mkv", que="Becker 1x02: cabecera de destellos y el castellano con "
         "1,4 s de retraso en el contenedor; le falta 1,5 s al principio", dob=[(1.5, 180)], raw=[(0, 180)], cortes=[],
         inicio=(1500, 45), excl=[(0, 1.5)], tol_ms=45),
    # (1.4.19) solo con la imagen y planos largos: lo de entre dos huecos seguidos va a un desfase intermedio con solo 3
    # cambios de plano (iba 5 s adelantado y 2,5 s tarde, sin aviso: intermedios_con_imagen), y el segundo en negro del
    # principio se quedaba con el desfase de después y el rodeo de la voz se llevaba ahí la cabecera (2 s tarde)
    dict(nombre="real_becker_huecos", trozo="becker_1x02.mkv", que="Becker 1x02 (sin sonido en común: solo con la "
         "imagen): al doblaje le faltan 2 s tras los destellos de la cabecera y luego 5 s y, 17 s después en planos "
         "largos, otros 2,5: cada hueco en su sitio", dob=[(0, 20.38), (22.38, 63.94), (68.94, 86.37), (88.87, 180)],
         raw=[(0, 180)], cortes=[(20.38, 2000, 0.05, 60), (61.94, 5000, 0.05, 60), (79.37, 2500, 0.05, 60)],
         excl=[(20.38, 22.38), (63.94, 68.94), (86.37, 88.87)], tol_ms=45),
    dict(nombre="real_pan_guia", trozo="pan_3x02.mkv", que="La pelu del señor Pan 3x02: con la guía inglesa (lateral "
         "estropeada, onda distinta); le sobran 2 s", dob=[(0, 92.0), (90.0, 180)], raw=[(0, 180)], guia=True,
         cortes=[(91.0, -2000, 2.0, 60)], excl=[(90.0, 92.0)], tol_ms=10),
    dict(nombre="real_xena_audio", trozo="xena_6x10.mkv", que="Xena 6x10 (medida con el audio): le sobran 2 s y le falta 1 s",
         dob=[(0, 82.0), (80.0, 140.0), (141.0, 180)], raw=[(0, 180)],
         cortes=[(81.0, -2000, 2.6, 60), (142.0, 1000, 0.05, 60)], cortes_extra=1, excl=[(77.5, 82.5), (140.0, 141.0)],
         tol_ms=10, banda=(-91, 15)),
    # (1.4.21, en la escucha del usuario) sin Whisper, la unión del relleno iba 0,28 s antes, a mitad de «¿...si no le
    # importa?» (la banda de la voz tomaba el final flojo de la palabra por una pausa) y lo de entre los dos sitios, al
    # otro lado del relleno: ahora el empalme se queda donde se mide (en la pausa de 0,45 s de después)
    dict(nombre="real_pan_frase", trozo="pan_3x02.mkv", que="La pelu del señor Pan 3x02: al doblaje le faltan 4 s justo "
         "tras «¿...si no le importa?»: la unión, en la pausa de después (no a mitad de la palabra)",
         dob=[(0, 120.0), (124.0, 180)], raw=[(0, 180)], guia=True, cortes=[(120.0, 4000, 0.12, 60)],
         excl=[(120.0, 124.0)], tol_ms=10),
    # (1.4.21, en la escucha del usuario: «muy distorsionado») la frase inglesa que cruza la unión iba con la lateral de
    # Xena, 24 dB por debajo de su fondo: 4 s de hueco con los restos de la codificación
    dict(nombre="real_xena_lateral", trozo="xena_6x10.mkv", que="Xena 6x10: al doblaje le faltan 4 s donde una frase "
         "inglesa cruza la unión y la lateral apenas suena: va con su voz, no un hueco de 4 s",
         dob=[(0, 30.0), (34.0, 180)], raw=[(0, 180)], cortes=[(30.0, 4000, 0.05, 60)], cortes_extra=1,
         excl=[(30.0, 34.0)], tol_ms=10, banda=(-91, 15), texto=["la lateral apenas suena"], no_texto=["va su lateral"]),
    dict(nombre="real_topdog_golpes", trozo="topdog.mkv", que="Top Dog: el castellano 300 ms adelantado de su imagen en "
         "0:48-2:15 del trozo (donde los golpes ya lo corrigieron en su día): se corrige con los golpes",
         dob=[(0, 180)], audio_dob=[(0, 48.0), (48.3, 135.3), (135.0, 180)], raw=[(0, 180)], cortes=[], cortes_extra=4,
         # (los bordes, con margen: la vuelta se lleva a la pausa de la voz de antes para no partir una frase, ~9 s
         # antes; la 1.4.16 lo hacía igual)
         excl=[(46.0, 52.0), (124.0, 137.0)], tol_ms=45),
    # (1.4.26) versión recortada (El traje nuevo del emperador, 29-10-2026: al DVD latino le faltaban 13 escenas en 8,5
    # min; se juntaron recortes cercanos y el principio iba -1,3 s): a la RAW le faltan escenas cercanas, el doblaje está
    # entero. Con la imagen (Crash: otra mezcla), las voces solas movían 137 ms un trozo que estaba bien; con Xena, los 8
    # s del principio no se confirmaban con la imagen (iban en inglés), un resto de un tramo falso pisaba un bloque (13,6
    # s de castellano con el audio original) y salían «bloques en otro orden» que iban en orden. (El +65 ms del final de
    # Crash, voces y golpes de acuerdo, es su desfase de origen, aceptado desde la 1.4.17: de ahí los 120 ms del recorte)
    dict(nombre="recortada_crash", trozo="crash_1x01.mkv", que="versión recortada, con la imagen: a la RAW le faltan 12, 8, "
         "30 y 8 s cercanos; cada recorte en su sitio y nada más se mueve", dob=[(0, 180)],
         raw=[(0, 25), (37, 70), (78, 95), (125, 150), (158, 180)],
         cortes=[(31.0, -12000, 9.0, 120), (74.0, -8000, 7.0, 120), (110.0, -30000, 18.0, 120), (154.0, -8000, 7.0, 120)],
         excl=[(25.0, 25.0), (58.0, 58.0), (75.0, 75.0), (100.0, 100.0)], tol_ms=45, banda=(-115, 45),
         no_texto=["bloque en otro orden que en el original"]),
    dict(nombre="recortada_xena", trozo="xena_6x10.mkv", que="versión recortada: a la RAW le faltan 6 s a los 8 s del "
         "principio y luego 8, 30 y 6 s: el principio con el castellano y cada recorte en su sitio",
         dob=[(0, 180)], raw=[(0, 8), (14, 60), (68, 80), (110, 140), (146, 180)],
         cortes=[(11.0, -6000, 6.0, 80), (64.0, -8000, 7.0, 80), (95.0, -30000, 18.0, 80), (143.0, -6000, 6.0, 80)],
         excl=[(8.0, 8.0), (54.0, 54.0), (66.0, 66.0), (96.0, 96.0)], tol_ms=10, banda=(-91, 15),
         no_texto=["bloque en otro orden que en el original"]),
    # (1.4.26: voz contra voz no se hacía con el castellano estirado; y no había ningún caso de velocidad variable. Sin
    # los fotogramas fundidos a 29,97 de un VHS como Ninja Sasuke 2, Crash y Buzz con la velocidad así iban por el camino
    # normal, con tramos e inserciones)
    dict(nombre="variable_estirada", trozo="buzz_1x09.mkv", que="velocidad variable (VHS a 29,97 con fotogramas "
         "fundidos: cada 10 s entre la de la RAW y un 3 % más rápido) estirando el castellano: a la par de la RAW, sin "
         "cortes y voz contra voz sin avisos", dob=[(i * 10, i * 10 + 10) for i in range(18)],
         vel_dob=[1, 1.01, 1.02, 1.03, 1.02, 1.01] * 3, vf_dob=",framerate=fps=30000/1001", raw=[(0, 180)],
         opciones=["--medir", "video", "--estirar-variable"], cortes=[], excl=[], tol_ms=45, envolvente=True, bajas=4,
         texto=["La velocidad del doblaje no es fija", "Voz contra voz: sin avisos"]),
    # (1.4.26: los subtítulos no tenían ninguna prueba; el .srt del trozo es el del episodio llevado a su vídeo con
    # --solo-subs, comprobado aparte con el detector de voz: ±0,2 s. TPB no es un final del programa: su castellano
    # del DVD no sirve de referencia del audio (desde 2:15 sus pocos efectos van 78 ms, dos fotogramas PAL, de los
    # ingleses), así que el «doblaje» lleva la pista inglesa, con la que se ajustó el .srt)
    dict(nombre="subs_del_doblaje", trozo="tpb_1x01.mkv", que="Trailer Park Boys 1x01: al doblaje le faltan 3 s y su "
         ".srt (aparte y como pista del doblaje) sale con los mismos cortes que el audio: cada línea a ±60 ms",
         dob=[(0, 60), (63, 180)], raw=[(0, 180)], cortes=[(60.0, 3000, 2.0, 80)], excl=[(60.0, 63.0)], tol_ms=45,
         srt=("doblaje",), srt_dentro=True, srt_tol=(0.06, 0.06), pista_dob=1),
    dict(nombre="subs_otra_version", trozo="tpb_1x01.mkv", que="Trailer Park Boys 1x01: el .srt de otra versión (PAL, "
         "un 4,3 % más rápida, y 4 s de más al principio) se convierte: cada línea a ±0,3 s (lo que el programa da por "
         "sincronizado) y todas igual (±0,1 s)", dob=[(0, 180)], raw=[(0, 180)], cortes=[], excl=[], tol_ms=45,
         srt=("otra", 960 / 1001, 4.0), srt_tol=(0.3, 0.1), pista_dob=1, texto=["hecho para otra versión"]),
]


def montar_trozos(entrada, salida, trozos, audios, video_vf, lento=False, trozos_audio=None, retraso=0.0,
                  velocidades=None):
    """El vídeo y las pistas de audio [(n de 0:a:n, idioma, filtro tras juntar)] de entrada, solo con esos trozos (s),
    seguidos; lento: frenado de 25 a 23,976 (imagen y sonido, con el tono de antes de acelerar); trozos_audio: los del
    audio, si no son los de la imagen; retraso: s que el audio va tarde de su imagen; velocidades: la de cada trozo
    (imagen y sonido, con su tono, como un VHS; sin trozos_audio)."""
    vs = velocidades or [1] * len(trozos)
    f = [f"[0:v]trim={a:.3f}:{b:.3f},setpts=PTS-STARTPTS" + (f",setpts=PTS/{v:.6f}" if v != 1 else "") + f"[v{n}]"
         for n, ((a, b), v) in enumerate(zip(trozos, vs))]
    ta = trozos_audio or trozos
    for n, (a, b) in enumerate(ta):
        for m, (na, _, _) in enumerate(audios):
            f.append(f"[0:a:{na}]aresample=async=1:first_pts=0,atrim={a:.3f}:{b:.3f},asetpts=N/SR/TB"
                     + (f",asetrate=48000*{vs[n]:.6f},aresample=48000,asetpts=N/SR/TB" if trozos_audio is None and vs[n] != 1 else "")
                     + f"[a{n}_{m}]")
    sal = "".join(f"[ac{m}]" for m in range(len(audios)))
    vf = video_vf + (f",setpts=PTS*{PAL:.10f},fps=24000/1001" if lento else "")
    if trozos_audio is None:
        # (imagen y sonido en el mismo concat: cada trozo empieza a la vez en los dos aunque el corte caiga a medio
        # fotograma; por separado, el sonido se adelantaba hasta medio fotograma en cada corte)
        f.append("".join(f"[v{n}]" + "".join(f"[a{n}_{m}]" for m in range(len(audios))) for n in range(len(trozos)))
                 + f"concat=n={len(trozos)}:v=1:a={len(audios)}[vc]{sal};[vc]{vf}[vo]")
    else:
        f.append("".join(f"[v{n}]" for n in range(len(trozos))) + f"concat=n={len(trozos)}:v=1:a=0[vc];[vc]{vf}[vo]")
        f.append("".join("".join(f"[a{n}_{m}]" for m in range(len(audios))) for n in range(len(ta)))
                 + f"concat=n={len(ta)}:v=0:a={len(audios)}{sal}")
    mapas = ["-map", "[vo]"]
    for m, (_, idioma, af) in enumerate(audios):
        af += (f",asetrate=48000/{PAL:.10f},aresample=48000" if lento else "") + \
            (f",adelay={int(round(retraso * 1000))}:all=1" if retraso else "")
        f.append(f"[ac{m}]{af}[ao{m}]")
        mapas += ["-map", f"[ao{m}]", f"-metadata:s:a:{m}", f"language={idioma}"]
    ffmpeg("-i", entrada, "-filter_complex", ";".join(f), *mapas, "-c:v", "libx264", "-preset", "ultrafast", "-crf",
           "22", "-c:a", "flac", salida)


def mono_8k(ruta, mapa="0:a:0"):
    """Una pista de audio en mono a 8 kHz, con sus retrasos del contenedor (como suena)."""
    import numpy as np
    r = subprocess.run(["ffmpeg", "-v", "error", "-copyts", "-i", ruta, "-map", mapa, "-af",
                        "aresample=async=1:first_pts=0,pan=mono|c0=0.5*c0+0.5*c1,aresample=8000", "-f", "f32le", "-"],
                       capture_output=True)
    return np.frombuffer(r.stdout, np.float32)


def coincide_con(salida, referencia, excluir, tol_ms, banda=None, bajas=0, envolvente=False):
    """Lo que sale (salida) frente a la referencia (mono a 8 kHz, en el tiempo del resultado), en ventanas de 3 s cada
    1,5 s sin lo excluido ni lo que no suena: todas a la par (±tol_ms, o dentro de banda) y parecidas (0,5 o más; como
    mucho `bajas` que no). envolvente: se comparan las envolventes (10 ms), no la onda: con el castellano estirado su
    velocidad sigue una curva suavizada y un 1 % de más en 3 s ya descorrela la onda aunque vaya a la par."""
    import numpy as np

    def f(r):
        if not os.path.exists(salida):
            return ["no hay salida"]
        out, ref, AR_ = mono_8k(salida), referencia, 8000
        if envolvente:
            env = lambda s: np.convolve(np.abs(s), np.ones(80, np.float32) / 80, mode="same").astype(np.float32)
            out, ref = env(out), env(ref)
            out, ref = out - out.mean(), ref - ref.mean()
        W, P, S = 3 * AR_, int(1.5 * AR_), int(0.5 * AR_)
        lo, hi = banda or (-tol_ms, tol_ms)
        malas, bajas_, n = [], 0, 0
        for i in range(S, min(len(out), len(ref)) - W - S, P):
            t = i / AR_
            if any(t - 1.5 < b + 1.0 and t + 4.5 > a - 1.0 for a, b in excluir):
                continue
            x = out[i:i + W] - out[i:i + W].mean()
            if np.sqrt((x * x).mean()) < 1e-3:
                continue
            y = ref[i - S:i + W + S]
            c = np.correlate(y, x, mode="valid")
            c = c / (np.sqrt(np.convolve(y * y, np.ones(W), mode="valid") * (x * x).sum()) + 1e-12)
            k = int(np.argmax(c))
            d, n = (k - S) / AR_ * 1000, n + 1
            if c[k] < 0.5:
                bajas_ += 1
            elif not lo <= d <= hi:
                malas.append(f"{t:.1f} s: {d:+.0f} ms")
        return ([f"{len(malas)} de {n} ventanas descolocadas: {', '.join(malas[:6])}"] if malas else []) + \
               ([f"{bajas_} de {n} ventanas no se parecen a la referencia"] if bajas_ > bajas else []) + \
               (["ninguna ventana que comparar"] if not n else [])
    return f


def leer_srt_prueba(ruta):
    """[(inicio, fin en s, texto en una línea)] de un .srt."""
    t = lambda g: int(g[0]) * 3600 + int(g[1]) * 60 + int(g[2]) + int(g[3]) / 1000
    texto = open(ruta, encoding="utf-8-sig").read().replace("\r\n", "\n")
    return [(t(m.groups()[:4]), t(m.groups()[4:8]), " ".join(m[9].split()))
            for m in re.finditer(r"(\d+):(\d+):(\d+),(\d+) --> (\d+):(\d+):(\d+),(\d+)\n(.*?)(?:\n\n|\Z)", texto, re.S)]


def escribir_srt_prueba(ruta, ents):
    f = lambda x: f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{int(x % 60):02d},{int(round(x * 1000)) % 1000:03d}"
    with open(ruta, "w", encoding="utf-8") as fh:
        fh.write("\n".join(f"{i}\n{f(s)} --> {f(e)}\n{x}\n" for i, (s, e, x) in enumerate(ents, 1)))


def en_trozos(x, trozos, fin=False):
    """El instante x del trozo original, en el tiempo de lo montado con esos trozos (seguidos), o None si no está."""
    antes = 0.0
    for a, b in trozos:
        if a <= x < b or (fin and a < x <= b):
            return antes + x - a
        antes += b - a
    return None


def subs_coinciden(ruta, esperado, tol, dispersion, excl):
    """El .srt de ruta frente a lo esperado [(inicio, fin, texto)], emparejados por el texto: cada inicio y fin a ±tol s
    (sin los que caen a menos de 1 s de lo excluido) y, entre todos, a ±dispersion de su mediana (que ninguno vaya
    desplazado respecto a los demás); y que estén casi todos (el 90 %)."""
    import numpy as np
    if not os.path.exists(ruta):
        return [f"no sale {os.path.basename(ruta)}"]
    salida = {}
    for s, e, x in leer_srt_prueba(ruta):
        salida.setdefault(x, []).append((s, e))
    err, faltan = [], 0
    for s, e, x in esperado:
        if any(s < b + 1 and e > a - 1 for a, b in excl):
            continue
        if x not in salida:
            faltan += 1
            continue
        s2, e2 = min(salida[x], key=lambda v: abs(v[0] - s))
        err.append((s, s2 - s, e2 - e))
    if not err:
        return [f"{os.path.basename(ruta)}: ningún subtítulo emparejado"]
    d = np.array(err)
    med = float(np.median(d[:, 1:]))
    malos = [f"{s:.1f} s: {a * 1000:+.0f}/{b * 1000:+.0f} ms" for s, a, b in err
             if max(abs(a), abs(b)) > tol or max(abs(a - med), abs(b - med)) > dispersion]
    return ([f"{os.path.basename(ruta)}: {len(malos)} de {len(err)} subtítulos descolocados (mediana {med * 1000:+.0f} "
             f"ms): {', '.join(malos[:5])}"] if malos else []) + \
        ([f"{os.path.basename(ruta)}: faltan {faltan} de {faltan + len(err)}"] if faltan > 0.1 * (faltan + len(err))
         else [])


def casos_reales(c, tmp):
    """Los casos de REALES, con sus trozos de c\\FINALES (si falta uno, el caso falla diciéndolo)."""
    t = lambda nombre: os.path.join(tmp, nombre)
    out = []
    for caso in REALES:
        def fabricar(caso=caso):
            trozo = os.path.join(c, FINALES, caso["trozo"])
            if not os.path.exists(trozo):
                raise RuntimeError(f"falta el trozo {trozo} (publicacion\\crear_trozos_finales.py)")
            dur = max(b for _, b in caso["raw"])
            guia = [(1, "eng", f"atempo={PAL:.10f},atempo={1 / PAL:.10f},pan=mono|c0=0.5*c0+0.5*c1[gm];anoisesrc="
                               f"d={dur:.0f}:c=pink:r=48000:a=0.2:s=3[gn];[gm][gn]amerge=inputs=2,"
                               "pan=stereo|c0=0.6*c0+c1|c1=0.6*c0-c1")] if caso.get("guia") else []
            dob, raw = t(caso["nombre"] + ".mkv"), t(caso["nombre"] + "_raw.mkv")
            # el doblaje, de otra fuente (recortado por los lados, más pequeño y con algo de ruido)
            montar_trozos(trozo, dob, caso["dob"], [(caso.get("pista_dob", 0), "spa", "anull")] + guia,
                          "crop=iw*0.95:ih*0.95,scale=512:-2,noise=alls=5:allf=t" + caso.get("vf_dob", ""),
                          trozos_audio=caso.get("audio_dob"),
                          retraso=caso.get("retraso_dob", 0.0), velocidades=caso.get("vel_dob"))
            montar_trozos(trozo, raw, caso["raw"], [(1, "eng", "anull")], "null", caso.get("raw_lento", False))
            opciones = list(caso.get("opciones", []))
            if "srt" in caso:
                # el .srt del trozo (en su tiempo) llevado al del doblaje («doblaje») o al de otra versión (a·t + b)
                ents = leer_srt_prueba(os.path.splitext(trozo)[0] + ".srt")
                if caso["srt"][0] == "doblaje":
                    ents = [(x0, x1, x) for s, e, x in ents
                            if (x0 := en_trozos(s, caso["dob"])) is not None and (x1 := en_trozos(e, caso["dob"], True))]
                else:
                    a, b = caso["srt"][1:]
                    ents = [(a * s + b, a * e + b, x) for s, e, x in ents]
                srt = t(caso["nombre"] + "_entrada.srt")
                escribir_srt_prueba(srt, ents)
                if caso.get("srt_dentro"):          # también como pista del doblaje
                    con = t(caso["nombre"] + "_con_sub.mkv")
                    ffmpeg("-i", dob, "-i", srt, "-map", "0", "-map", "1", "-c", "copy", "-metadata:s:s:0",
                           "language=spa", con)
                    dob = con
                opciones += ["--subs", srt]
            return dob, raw, opciones

        def referencia(caso=caso):
            import numpy as np
            ref = mono_8k(os.path.join(c, FINALES, caso["trozo"]), f"0:a:{caso.get('pista_dob', 0)}")
            if caso.get("raw_lento"):           # (el resultado va al tiempo de la RAW adaptada al doblaje: el del trozo)
                return ref
            return np.concatenate([ref[int(a * 8000):int(b * 8000)] for a, b in caso["raw"]])

        def comprobar_ref(r, caso=caso, referencia=referencia):
            return coincide_con(t(caso["nombre"] + "_SYNC.mka"), referencia(), caso["excl"], caso["tol_ms"],
                                caso.get("banda"), caso.get("bajas", 0), caso.get("envolvente", False))(r)

        def cuantos(r, caso=caso):
            n, e = len(r["cortes"]), len(caso["cortes"])
            return [] if e <= n <= e + caso.get("cortes_extra", 0) else [f"{n} cortes {r['cortes']}, se esperaban {e}"]
        def comprobar_subs(r, caso=caso):
            # lo que se espera: el .srt del trozo en el tiempo de la RAW (el del resultado)
            esperado = [(x0, x1, x) for s, e, x in leer_srt_prueba(os.path.join(c, FINALES, caso["trozo"])[:-4] + ".srt")
                        if (x0 := en_trozos(s, caso["raw"])) is not None and (x1 := en_trozos(e, caso["raw"], True))]
            salidas = [t(caso["nombre"] + "_SYNC.srt")] + ([t(caso["nombre"] + "_SYNC_sub1.srt")]
                                                           if caso.get("srt_dentro") else [])
            return [x for ruta in salidas for x in subs_coinciden(ruta, esperado, *caso["srt_tol"], caso["excl"])]
        comprobaciones = [sin_error, cuantos, comprobar_ref] + ([comprobar_subs] if "srt" in caso else []) + \
            [corte_cerca(te, de, tol_ms, tol_s) for te, de, tol_s, tol_ms in caso["cortes"]] + \
            [contiene(x) for x in caso.get("texto", [])] + [no_contiene(x) for x in caso.get("no_texto", [])] + \
            ([inicio(*caso["inicio"])] if "inicio" in caso else [])
        out.append((caso["nombre"], caso["que"], fabricar, comprobaciones))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--carpeta", default=CARPETA,
                    help="la de los vídeos de prueba (o la variable de entorno SYNC_MASTER_PRUEBAS)")
    ap.add_argument("--sin-videos", action="store_true",
                    help="solo las pruebas sueltas (sin la carpeta de vídeos; las que necesitan uno se saltan)")
    ap.add_argument("--solo", default="", help="casos separados por comas")
    ap.add_argument("--conservar", action="store_true", help="no borrar los archivos fabricados")
    args = ap.parse_args()
    if not args.sin_videos and not args.carpeta:
        ap.error("falta la carpeta de los vídeos de prueba: --carpeta CARPETA o la variable de entorno "
                 "SYNC_MASTER_PRUEBAS (sin vídeos: --sin-videos, solo las pruebas sueltas)")
    if args.sin_videos:
        args.carpeta = None
    solo = {x.strip() for x in args.solo.split(",") if x.strip()}
    tmp = tempfile.mkdtemp(prefix="pruebas_sincro_")
    resultados, t_total = [], time.time()
    try:
        for nombre, que, fallos in pruebas_sueltas(args.carpeta):
            if not solo or nombre in solo:
                resultados.append((nombre, que, fallos, 0.0))
        fabricados = [] if args.sin_videos else casos(args.carpeta, tmp) + casos_reales(args.carpeta, tmp)
        for nombre, que, fabricar, comprobaciones in fabricados:
            if solo and nombre not in solo:
                continue
            t0 = time.time()
            try:
                fabricado = fabricar()          # (doblaje, original) u, opcional, opciones del motor
                dob, ori = fabricado[:2]
                extra = list(fabricado[2]) if len(fabricado) > 2 else []
                salida = os.path.join(tmp, nombre + "_SYNC.mka")
                r = subprocess.run([sys.executable, MOTOR, dob, ori, "-o", salida] + extra, capture_output=True,
                                   text=True, encoding="utf-8", errors="replace", cwd=tmp)
                informe = os.path.splitext(salida)[0] + "_informe.txt"
                texto = open(informe, encoding="utf-8").read() if os.path.exists(informe) else ""
                # el informe si lo hay (la salida repite lo mismo); de la salida, el error (con error no hay informe)
                res = leer(texto or r.stdout)
                res["error"] = res["error"] or next((x for x in r.stdout.splitlines() if x.startswith("ERROR")), None)
                if r.returncode and not res["error"]:
                    res["error"] = f"terminó con código {r.returncode}: {r.stderr.strip()[-300:]}"
                fallos = [x for comprobar in comprobaciones for x in comprobar(res)]
                # (1.4.29) el aviso de otro montaje, solo donde lo es: en ningún caso del mismo montaje
                if nombre not in CON_OTRO_MONTAJE and re.search(r"^Otro montaje: ", res["texto"], re.M):
                    fallos.append("avisa de otro montaje en un caso del mismo montaje: "
                                  + re.search(r"^Otro montaje: .*$", res["texto"], re.M)[0])
            except Exception as e:
                fallos = [f"no se pudo probar: {e}"]
            resultados.append((nombre, que, fallos, time.time() - t0))
            print(f"{'OK   ' if not fallos else 'FALLO'} {nombre:18s} {time.time() - t0:5.0f} s  {que}"
                  + "".join(f"\n        - {x}" for x in fallos), flush=True)
    finally:
        if args.conservar:
            print(f"Archivos de las pruebas: {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    malos = [x for x in resultados if x[2]]
    saltadas = [x for x in resultados if x[2] is None]
    for nombre, que, fallos, _ in resultados:
        if not _ and fallos is None:
            print(f"SALTA {nombre:18s}    -   {que} (necesita la carpeta de vídeos de prueba)")
        elif not _ and not fallos:
            print(f"OK    {nombre:18s}    -   {que}")
        elif not _:
            print(f"FALLO {nombre:18s}    -   {que}" + "".join(f"\n        - {x}" for x in fallos))
    print(f"\n{len(resultados) - len(malos) - len(saltadas)} de {len(resultados) - len(saltadas)} pruebas bien"
          + (f"; FALLAN: {', '.join(x[0] for x in malos)}" if malos else "")
          + (f"; {len(saltadas)} saltada{'s' if len(saltadas) != 1 else ''} (sin vídeos)" if saltadas else "")
          + f" ({time.time() - t_total:.0f} s)")
    sys.exit(1 if malos else 0)


if __name__ == "__main__":
    main()

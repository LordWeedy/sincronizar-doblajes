"""Limpieza del audio de una digitalización VHS: continua, cortes de la captura, chasquidos, zumbido y siseo.

Lo usa sincronizar_doblaje.py con el castellano antes de montarlo (--limpiar, casilla de la GUI). Suelto:
    python limpiar_vhs.py entrada salida.flac [--ss S] [--t T] [--reduccion DB] [--z-chasquido Z] [--chasquidos q.flac]

Todo se mide en el propio audio (nada va fijado para una cinta):
1. Continua: se resta la media y un paso alto de 10 Hz quita lo que deriva.
2. Cortes de la captura (las dos pistas a cero un rato): ruido real de la cinta con fundidos de 3 ms; en el borde del
   archivo, silencio.
3. Chasquidos: detector AR de dos lados e interpolación LSAR, recortada a la amplitud de alrededor, hasta 4 pasadas.
   Solo picos de >= 12 sigmas que sobresalen >= 15 dB por encima de 6 kHz y no se repiten al ritmo del tono de voz
   (una voz chillona tiene picos así en cada golpe de glotis: tocarlos cambia el timbre).
4. Zumbido y tonos fijos (la familia de 25 Hz del tambor, la red, silbidos): STFT de 16384 muestras; en sus bandas, y
   solo donde dominan (en las pausas), se bajan hasta el siseo de alrededor. Nada de muescas: resuenan tras la voz, y
   la fase del zumbido no aguanta ni 5 s para restar una onda fija.
5. Siseo: Wiener con SNR a priori dirigida por decisión (Ephraim-Malah), suelo de -12 dB.
Zumbido y siseo se miden en las pausas de todo el audio y, en cada trozo de 10 min cuyo ruido se aparta de ese, en las
suyas (el ruido de una cinta cambia a lo largo de una película); las uniones entre trozos van fundidas.
La misma ganancia va a todos los canales (calculada con la mezcla). Al final se comprueba: ruido en las pausas, tonos,
cambio por bandas con voz, lo quitado con voz frente a sin ella y tramos de ruido que no bajan.
Memoria: el ruido se mide en una pasada por todo el audio y luego se limpia por trozos de 10 min, así que no depende
de la duración: un episodio o una película gastan lo mismo (~1 GB, más el audio, que el sincronizador tiene en disco
si es grande). Antes se limpiaba de una vez, con unas 3 veces el audio en la RAM, y una película de 86 min no cabía.
Ninja Sasuke 2 (VHS, octubre de 2026): ruido de -47 a -58 dBFS, zumbido de +20 a +3 dB, unos 100 chasquidos por minuto.
"""
import argparse
import importlib
import json
import os
import subprocess
import tempfile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


class _ModuloScipy:
    """Un módulo de scipy que se carga la primera vez que se usa algo suyo (1.4.33): el sincronizador importa este
    archivo al cargarse, y la ventana también, aunque no limpie nada; cargar scipy le costaba segundos al abrir."""
    def __init__(self, modulo):
        self._modulo, self._cargado = modulo, None

    def __getattr__(self, nombre):
        if self._cargado is None:
            self._cargado = importlib.import_module(self._modulo)
        return getattr(self._cargado, nombre)


signal, ndimage, linalg, sfft = (_ModuloScipy(f"scipy.{m}") for m in ("signal", "ndimage", "linalg", "fft"))

VERSION = '1.4.33'
NL = 32768              # espectro para buscar los tonos fijos: 1,35 Hz por banda
P_AR = 40               # orden del modelo AR de los chasquidos
BLOQUE_S = 600          # se limpia por trozos de unos 10 min: la memoria no depende de la duración
SOLAPE_S = 5            # cada trozo se limpia con 5 s más a cada lado, donde se asientan el paso alto y el Wiener;
                        # de cada uno se queda la parte central
REJILLA = 4096          # los trozos empiezan en múltiplos de esto: las tramas (512, 4096) y los bloques del detector de
                        # chasquidos (2048) caen donde caerían limpiando de una vez, y los trozos casan muestra a muestra
LEER = 1 << 20          # muestras por lectura al recorrer el audio entero
# El ruido de la cinta cambia a lo largo de una película (Flashpoint, VHS: el zumbido de 48 Hz, de +20 a +26 dB según la
# zona): con el de todo el audio, donde sonaba más fuerte el Wiener lo tomaba por sonido y lo dejaba (+26,7 -> +24,2 dB).
# Cada trozo mide el suyo en sus pausas si se aparta del de todo el audio; si no, el de todo el audio, medido con más.
# En el zumbido, el más fuerte de los dos (combinar_zumbido).
PERFIL_TROZO_S = 8      # s de pausas que necesita un trozo para medir su ruido
PERFIL_DISTINTO_DB = 3  # dB que tiene que apartarse su ruido del de todo el audio para usar el suyo
SUELO_TROZO_MAX_DB = 6  # las pausas de un trozo se buscan con su suelo, como mucho esto por encima del de todo el audio
                        # (una escena con música suave todo el rato no puede hacer de «ruido»)
FUNDIDO_TROZOS_S = 1    # s de fundido en la unión de dos trozos (dentro del solape: los dos ya están asentados)
BANDAS = [(20, 60), (60, 150), (150, 400), (400, 1000), (1000, 3000), (3000, 6000), (6000, 10000), (10000, 15000)]


def leer(f, ss=None, t=None, carpeta=None):
    """(audio float32 (muestras, canales), fs). Con carpeta, a un archivo temporal que se lee según hace falta
    (np.memmap): una película no cabe holgada en la RAM."""
    s = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries',
                                   'stream=sample_rate,channels', '-of', 'json', f],
                                  capture_output=True, text=True, check=True).stdout)['streams'][0]
    fs, ch = int(s['sample_rate']), min(2, int(s['channels']))
    cmd = ['ffmpeg', '-v', 'error'] + (['-ss', str(ss)] if ss else []) + (['-t', str(t)] if t else [])
    cmd += ['-i', f, '-map', '0:a:0', '-ac', str(ch), '-f', 'f32le', '-']
    if carpeta is None:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.float32).reshape(-1, ch), fs
    ruta = tempfile.mktemp(suffix='.f32', dir=carpeta)
    with open(ruta, 'wb') as fo:
        subprocess.run(cmd, stdout=fo, stderr=subprocess.DEVNULL, check=True)
    return np.memmap(ruta, np.float32, 'r', shape=(os.path.getsize(ruta) // (4 * ch), ch)), fs


def escribir(y, fs, ruta):
    """FLAC de 24 bits, pasándole el audio a ffmpeg por partes (y puede estar en disco)."""
    proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(fs), '-ac', str(y.shape[1]),
                             '-i', '-', '-c:a', 'flac', '-sample_fmt', 's32', '-bits_per_raw_sample', '24', ruta],
                            stdin=subprocess.PIPE)
    for i in range(0, len(y), LEER):
        proc.stdin.write(np.ascontiguousarray(y[i:i + LEER], np.float32).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg no ha podido escribir {ruta}")


def mezcla(x):
    return x.mean(1, dtype=np.float32) if x.shape[1] > 1 else np.array(x[:, 0], np.float32)


def niveles(m, fs):
    """Nivel (sin continua) por tramos de 100 ms."""
    fr = fs // 10
    nf = len(m) // fr
    return 10 * np.log10(m[:nf * fr].reshape(nf, fr).var(1, dtype=np.float64) + 1e-20), fr


def medir_entrada(x, fs):
    """Una pasada por todo el audio, por partes: (continua de cada canal, nivel de la mezcla cada 100 ms, fr)."""
    fr = fs // 10
    paso = max(1, LEER // fr) * fr          # partes de tramos de 100 ms enteros
    suma, db = np.zeros(x.shape[1]), []
    for i in range(0, len(x), paso):
        b = np.asarray(x[i:i + paso], np.float32)
        suma += b.sum(0, dtype=np.float64)
        db.append(niveles(mezcla(b), fs)[0])
    return (suma / len(x)).astype(np.float32), np.concatenate(db), fr


def suelo_de(db):
    """Nivel del suelo (db: nivel cada 100 ms): lo más bajo que suena, sin los tramos a cero."""
    vivo = db > -90
    return float(np.percentile(db[vivo], 2)) if vivo.any() else None


def tramos_ruido(db, fr, suelo=None):
    """Tramos de >= 0,4 s a menos de 3 dB del suelo (db: nivel cada 100 ms): ahí solo suena el ruido. Sin suelo, el
    de db."""
    vivo = db > -90
    if not vivo.any():
        return []
    suelo = suelo_de(db) if suelo is None else suelo
    lab, _ = ndimage.label(vivo & (db <= suelo + 3))
    return [(s[0].start * fr, s[0].stop * fr) for s in ndimage.find_objects(lab) if s[0].stop - s[0].start >= 4]


def acumular_espectro(acc, k, trozos, nper):
    """Suma la potencia de las ventanas de nper muestras (solapadas a la mitad) de cada trozo."""
    win = signal.windows.hann(nper)
    for t in trozos:
        for i in range(0, len(t) - nper + 1, nper // 2):
            acc = acc + np.abs(sfft.rfft(t[i:i + nper] * win)) ** 2
            k += 1
    return acc, k


def a_db(acc, k, nper, fs):
    if not k:
        return None, None
    return np.fft.rfftfreq(nper, 1 / fs), 10 * np.log10(acc / k + 1e-30)


def espectro(trozos, nper, fs):
    """Espectro medio (dB) de los trozos dados."""
    return a_db(*acumular_espectro(0, 0, trozos, nper), nper, fs)


def realce(P):
    """dB de cada banda sobre la mediana de su entorno (±20 bandas)."""
    return P - ndimage.median_filter(P, size=41, mode='nearest')


def tope_util(fq, P):
    """Frecuencia hasta la que hay señal (por encima, el AAC/MP3 lo ha cortado y solo queda polvo numérico)."""
    base = ndimage.median_filter(P, size=401, mode='nearest')
    ref = np.median(P[(fq >= 1000) & (fq <= 8000)])
    ok = np.flatnonzero(base >= ref - 25)
    return fq[ok[-1]] if len(ok) else fq[-1]


def buscar_zumbido(fq, P):
    """Fundamental del zumbido (20-65 Hz) que explica las líneas del ruido y armónicos que sobresalen."""
    ex = realce(P)
    pk, _ = signal.find_peaks(ex, height=6, distance=5)
    pk = pk[(fq[pk] >= 15) & (fq[pk] <= 1000)]
    if len(pk) < 2:
        return None, []
    lf, lp = fq[pk], ex[pk]
    rejilla = np.arange(20, 65, 0.005)
    n = np.maximum(np.round(lf[None, :] / rejilla[:, None]), 1)
    punt = ((np.abs(lf[None, :] - n * rejilla[:, None]) < 0.7) * lp[None, :]).sum(1)
    if punt.max() < 20:                     # sin una familia clara de líneas: no hay zumbido que quitar
        return None, []
    f0 = rejilla[punt >= 0.97 * punt.max()].max()
    df = fq[1] - fq[0]

    def pico(f):
        i = int(round(f / df))
        i = i - 1 + int(np.argmax(P[i - 1:i + 2]))
        a, b, c = P[i - 1], P[i], P[i + 1]
        d = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
        return (i + d) * df, ex[i]

    est = [pico(n * f0)[0] / n for n in range(1, int(1000 / f0) + 1) if pico(n * f0)[1] >= 6]
    if est:
        f0 = float(np.median(est))
    arm = []
    for n in range(1, int(tope_util(fq, P) * 0.98 / f0)):
        f, e = pico(n * f0)
        if e >= 4 and abs(f - n * f0) < 1.0 + n * f0 * 2e-4:
            arm.append((n, f, e))
    return f0, arm


def lineas_estables(fq, P, Pa, Pb):
    """Tonos fijos fuera de la familia principal (otro zumbido, silbidos): realce >= 6 dB en todo el ruido y
    >= 4 dB en cada mitad (un tono de música que suena en una pausa concreta no pasa)."""
    ex, ea, eb = realce(P), realce(Pa), realce(Pb)
    pk, _ = signal.find_peaks(ex, height=6, distance=3)
    pk = pk[(fq[pk] >= 15) & (fq[pk] < tope_util(fq, P) * 0.98)]
    return [(0, fq[i], ex[i]) for i in pk if ea[i] >= 4 and eb[i] >= 4]


def tonos_fijos(x, tramos, fs):
    """Zumbido y tonos fijos en la mezcla original de los tramos de ruido: (f0, armónicos, otros tonos, fq, espectro,
    mezclas de los tramos)."""
    m_t = [mezcla(np.asarray(x[a:b])) for a, b in tramos]
    fq, P = espectro(m_t, NL, fs)
    f0, arm = buscar_zumbido(fq, P)
    mitad = int(np.searchsorted(np.cumsum([b - a for a, b in tramos]), sum(b - a for a, b in tramos) / 2)) + 1
    _, Pa = espectro(m_t[:mitad], NL, fs)
    _, Pb = espectro(m_t[mitad:], NL, fs)
    otras = [r for r in lineas_estables(fq, P, Pa, Pb) if all(abs(r[1] - f) > 2 for _, f, _ in arm)] \
        if Pa is not None and Pb is not None else []
    return f0, arm, otras, fq, P, m_t


def diferencia_ruido(fq, P, P0, lineas):
    """dB que se aparta el ruido de un trozo (espectro P) del de todo el audio (P0): en el siseo, la mediana por bandas
    anchas (las líneas no la mueven); en el zumbido, su potencia total (la de todas sus líneas: la mandan las fuertes,
    y un pico casual de las débiles apenas la mueve)."""
    d = P - P0
    siseo = max(abs(float(np.median(d[(fq >= lo) & (fq < hi)]))) for lo, hi in BANDAS)
    df = fq[1] - fq[0]
    idx = sorted({int(round(f / df)) for _, f, _ in lineas})
    if not idx:
        return siseo
    pot = lambda Q: 10 * np.log10(sum(10 ** (Q[i - 1:i + 2].max() / 10) for i in idx))
    return max(siseo, abs(pot(P) - pot(P0)))


def combinar_zumbido(zk, zg):
    """El zumbido de un trozo con el de todo el audio: en cada banda, el más fuerte de los dos y la bajada más honda.
    El zumbido nunca es sonido, y quedarse corto lo deja pasar donde suena algo más que en las pausas medidas
    (Flashpoint, minutos 70-80, los de las pausas más bajas: con solo el suyo, 14 dB más zumbido que con el de todo el
    audio); la bajada sigue sin pasar del siseo de alrededor."""
    if zk is None or zg is None:
        return zk or zg
    return np.maximum(zk[0], zg[0]), np.minimum(zk[1], zg[1]), zk[2] | zg[2]


def perfil(trozos, n, h):
    """Potencia media del ruido por banda STFT (mediana / ln 2: robusta a restos de contenido); None si ningún trozo
    llega a una ventana (a 32 kHz, 0,4 s de pausa no llegan a las 16384 muestras del zumbido)."""
    vent = np.sqrt(signal.windows.hann(n, sym=False))
    pot = [np.abs(sfft.rfft(sliding_window_view(t, n)[::h] * vent, axis=1)) ** 2 for t in trozos if len(t) >= n]
    return np.median(np.vstack(pot), 0) / np.log(2) if pot else None


def wiener_dd(xf, n, h, lam, gmin, alfa, activo=None):
    """Wiener con SNR a priori dirigida por decisión (Ephraim-Malah). Misma ganancia en todos los canales,
    calculada con la mezcla; las bandas fuera de `activo` no se tocan. Por bloques de tramas (sin copiar el audio)."""
    largo, ch = xf.shape
    r = n // h
    vent = np.sqrt(signal.windows.hann(n, sym=False)).astype(np.float32)
    T = (largo + n) // h + 1                # tramas sobre el audio con n ceros a cada lado
    out = np.zeros((largo + 2 * n, ch), np.float32)
    prev = np.zeros(n // 2 + 1)
    bloque = max(r, (1 << 22) // n // r * r)
    for t0 in range(0, T, bloque):
        t1 = min(T, t0 + bloque)
        a = t0 * h - n                      # muestra del audio donde empieza la primera trama del bloque
        seg = np.zeros(((t1 - 1 - t0) * h + n, ch), np.float32)
        lo, hi = max(a, 0), min(a + len(seg), largo)
        if hi > lo:
            seg[lo - a:hi - a] = xf[lo:hi]
        X = [sfft.rfft(sliding_window_view(seg[:, c], n)[::h] * vent, axis=1) for c in range(ch)]
        M = sum(X) / ch
        gam = (M.real ** 2 + M.imag ** 2) / lam
        G = np.empty_like(gam)
        for k in range(len(gam)):
            xi = alfa * prev + (1 - alfa) * np.maximum(gam[k] - 1, 0)
            g = np.maximum(xi / (1 + xi), gmin)
            prev = g * g * gam[k]
            G[k] = g
        if activo is not None:
            G[:, ~activo] = 1
        for c in range(ch):
            y = sfft.irfft(X[c] * G, n, axis=1) * vent
            for j in range(r):              # las tramas j, j+r, ... no se solapan entre sí
                s = y[j::r].reshape(-1)
                o = (t0 + j) * h
                out[o:o + len(s), c] += s
    res = out[n:n + largo]
    res /= r / 2                            # suma de Hann con solape 1 - 1/r = r/2
    return res


def coef_ar(*trozos, p=P_AR):
    """Coeficientes AR (x[n] ~ sum c_k x[n-k]) por autocorrelación, juntando los trozos dados."""
    r = np.zeros(p + 1)
    for s in trozos:
        if len(s) > p:
            F = np.fft.rfft(s * np.hanning(len(s)), 2 * len(s))
            r += np.fft.irfft(np.abs(F) ** 2)[:p + 1]
    if r[0] <= 0:
        return np.zeros(p)
    r[0] *= 1.001
    return linalg.solve_toeplitz(r[:p], r[1:])


def puntuar_chasquidos(m):
    """Detector de dos lados (error de predicción filtrado con el AR al revés) en sigmas robustas por bloque:
    un chasquido se concentra en las muestras que estropea; la voz, no."""
    p, B = P_AR, 2048
    z = np.zeros(len(m), np.float32)
    for i in range(p, len(m) - B - 2 * p, B):
        a = np.r_[1, -coef_ar(m[i - B if i >= B else 0: i + 2 * B])]
        e = signal.lfilter(a, 1, m[i - p:i + B + p])
        d = np.correlate(e, a, 'valid')[p:p + B]
        z[i:i + B] = np.abs(d) / (1.4826 * np.median(np.abs(d)) + 1e-15)
    return z


def realce_agudo(m, i, fs):
    """dB del pico de > 6 kHz en ±0,25 ms sobre el nivel de ±20 ms (sin el ±1 ms central)."""
    W = int(fs * 0.02)
    if i < W + 2000 or i > len(m) - W - 2000:
        return 0.0
    h = signal.sosfiltfilt(signal.butter(6, 6000, 'highpass', fs=fs, output='sos'), m[i - W - 2000:i + W + 2000])
    c = W + 2000
    w1, w2 = int(fs * 0.00025), int(fs * 0.001)
    ent = np.r_[h[c - W:c - w2], h[c + w2:c + W]]
    return 20 * np.log10(np.abs(h[c - w1:c + w1 + 1]).max() / (np.sqrt(np.mean(ent ** 2)) + 1e-15))


def al_ritmo_de_la_voz(m, z, i, fs):
    """¿El pico se repite un periodo de tono (2,5-12 ms) antes y después? Entonces es la voz, no un chasquido."""
    W = int(fs * 0.023)
    if i < W + 600 or i > len(m) - W - 600:
        return False
    seg = m[i - W:i + W].astype(np.float64)
    seg -= seg.mean()
    ac = np.correlate(seg, seg, 'full')[len(seg) - 1:]
    ac /= ac[0] + 1e-15
    lags = np.arange(int(fs * 0.0025), int(fs * 0.012))
    T = lags[np.argmax(ac[lags])]
    if ac[T] < 0.5:
        return False
    return z[i - T - 8:i - T + 9].max() > 0.4 * z[i] and z[i + T - 8:i + T + 9].max() > 0.4 * z[i]


def regiones_chasquido(z, fs, z_min, m=None, ventana=None, realce_min=15.0, max_ms=4.0):
    """Muestras a reparar: alrededor de cada pico >= z_min, las contiguas > 4 sigmas; lo que dure más de
    max_ms es contenido (una consonante, un golpe) y no se toca. Con `m`, solo picos que sobresalen
    >= realce_min dB en los agudos y no van al ritmo de la voz. Los descartes solo se cuentan dentro de
    `ventana` (lo, hi), si se da (el resto de un trozo es solape del de al lado)."""
    pk, _ = signal.find_peaks(z, height=z_min, distance=int(fs * 0.0005))
    cuenta = (lambda i: True) if ventana is None else (lambda i: ventana[0] <= i < ventana[1])
    descartes = {'largos': 0, 'voz': 0, 'sin agudos': 0}
    if m is not None:
        ok = []
        for i in pk:
            if realce_agudo(m, i, fs) < realce_min:
                descartes['sin agudos'] += cuenta(i)
            elif al_ritmo_de_la_voz(m, z, i, fs):
                descartes['voz'] += cuenta(i)
            else:
                ok.append(i)
        pk = ok
    marca = z > 4
    w = int(fs * 0.0015)
    reg = []
    for i in pk:
        a, b = i, i + 1
        while a > i - w and (marca[a - 1] or marca[a - 2] or marca[a - 3]):
            a -= 1
        while b < i + w and (marca[b] or marca[b + 1] or marca[b + 2]):
            b += 1
        a, b = a - 2, b + 2
        if reg and a <= reg[-1][1] + P_AR // 4:
            a = reg[-1][0]
            reg.pop()
        reg.append((a, b))
    lim = int(fs * max_ms / 1000)
    descartes['largos'] = sum(1 for a, b in reg if b - a > lim and cuenta(a))
    return [(a, b) for a, b in reg if b - a <= lim], descartes


def interpolar_ar(x, a0, a1, ctx=1024, p=P_AR):
    """LSAR: las muestras [a0, a1) que hacen mínimo el error de predicción con el AR del entorno."""
    lo, hi = max(0, a0 - ctx), min(len(x), a1 + ctx)
    if a0 - lo < p or hi - a1 < p:
        return
    seg = np.asarray(x[lo:hi], np.float64)
    u0, u1 = a0 - lo, a1 - lo
    a = np.r_[1, -coef_ar(seg[:u0], seg[u1:], p=p)]
    filas = np.arange(u0, min(u1 + p, len(seg)))
    c0 = u0 - p
    A = np.zeros((len(filas), filas[-1] - c0 + 1))
    for k in range(p + 1):
        A[np.arange(len(filas)), filas - k - c0] = a[k]
    desc = np.zeros(A.shape[1], bool)
    desc[u0 - c0:u1 - c0] = True
    conoc = seg[c0:filas[-1] + 1][~desc]
    sol = np.linalg.lstsq(A[:, desc], -A[:, ~desc] @ conoc, rcond=None)[0]
    w = max(p, (a1 - a0) * 2)               # nada más alto que la onda de alrededor
    tope = np.abs(np.r_[seg[max(0, u0 - w):u0], seg[u1:u1 + w]]).max()
    x[a0:a1] = np.clip(sol, -tope, tope)


def quitar_chasquidos(xf, fs, z_min, lo=0, hi=None):
    """Repara en su sitio los chasquidos de xf, en hasta 4 pasadas (al quitar uno, puede asomar el de al lado; más
    pasadas ya no aportan). Cuenta solo los que empiezan en [lo, hi): en un trozo, el resto es solape del de al lado,
    que también se repara para que los dos casen. Devuelve un dict con lo que ha hecho."""
    hi = len(xf) if hi is None else hi
    dentro = lambda i: lo <= i < hi
    hecho = dict(reparados=[], fuerza0=[], fuerza1=[], descartes=None, quedan=0, cambios=[], pasadas=0)
    mx = mezcla(xf)
    z = puntuar_chasquidos(mx)
    for pasada in range(4):
        reg, desc = regiones_chasquido(z, fs, z_min, mx, (lo, hi))
        hecho['descartes'] = hecho['descartes'] or desc
        if not reg:
            break
        hecho['pasadas'] = pasada + 1
        if pasada == 0:
            hecho['fuerza0'] = [float(z[r0:r1].max()) for r0, r1 in reg if dentro(r0)]
        for r0, r1 in reg:
            orig = xf[r0:r1].copy()
            for c in range(xf.shape[1]):
                interpolar_ar(xf[:, c], r0, r1)
            hecho['cambios'].append((r0, orig - xf[r0:r1]))
        hecho['reparados'] += [r for r in reg if dentro(r[0])]
        mx = mezcla(xf)
        z = puntuar_chasquidos(mx)
    hecho['quedan'] = sum(1 for r0, _ in regiones_chasquido(z, fs, z_min, mx)[0] if dentro(r0))
    hecho['fuerza1'] = [float(z[max(0, r0 - 44):r1 + 44].max()) for r0, r1 in hecho['reparados']]
    return hecho


def huecos(x, fs, dc):
    """Cortes de la captura: todas las pistas a cero (continua incluida) durante >= 1 ms; se buscan por partes. En los
    bordes del archivo, con continua, el corte sigue hasta que el audio se acerca a ella: el AAC arranca en 0 y tarda en
    llegar, y esa subida, sin la continua, era un golpe (Ninja Sasuke 2: 41 ms a cero, 16 más cerca de 0 y 8 de subida)."""
    corridas, abierto = [], None
    for i in range(0, len(x), LEER):
        plano = (np.abs(np.asarray(x[i:i + LEER])) < 2e-4).all(1)
        d = np.diff(np.r_[0, plano.astype(np.int8), 0])
        ini, fin = list(np.flatnonzero(d == 1) + i), list(np.flatnonzero(d == -1) + i)
        if abierto is not None:             # una corrida que venía de la parte anterior
            if ini and ini[0] == i:
                ini[0] = abierto
            else:
                corridas.append((abierto, i))
            abierto = None
        if fin and fin[-1] == i + len(plano):
            abierto = ini.pop()
            fin.pop()
        corridas += zip(ini, fin)
    if abierto is not None:
        corridas.append((abierto, len(x)))
    hs = [(int(a), int(b)) for a, b in corridas if b - a >= fs // 1000]
    if hs and np.abs(dc).max() >= 0.005:
        w, tope = fs // 500, fs // 10           # de 2 en 2 ms, como mucho 100 ms
        lejos = lambda i: np.any(np.abs(np.asarray(x[i:i + w]).mean(0) - dc) > np.abs(dc) / 4)
        if hs[0][0] == 0:
            a1 = hs[0][1]
            while a1 < min(tope, len(x) - w) and lejos(a1):
                a1 += w
            hs[0] = (0, a1)
        if hs[-1][1] >= len(x):
            a0 = hs[-1][0]
            while a0 > max(len(x) - tope, w) and lejos(a0 - w):
                a0 -= w
            hs[-1] = (a0, len(x))
    return hs


def tapar_hueco(x, a0, a1, ruido, fs, c0=0, total=None):
    """Rellena el hueco [a0, a1) con ruido real de la cinta y funde 3 ms a cada lado (el audio perdido no vuelve).
    En el borde del archivo no hay nada antes (o después) que dé el golpe: silencio y fundido de 10 ms.
    x puede ser un trozo que empieza en la muestra c0 de un audio de `total` muestras (a0 y a1 son de ese audio)."""
    total = len(x) if total is None else total
    if a0 == 0 or a1 >= total:
        f = int(fs * 0.01)
        a, b = (0, min(total, a1 + f)) if a0 == 0 else (max(0, a0 - f), total)
        w = np.zeros(b - a, np.float32)     # cuánto queda del audio: 0 en el hueco, fundido hacia el audio
        if a0 == 0:
            w[a1 - a:] = np.linspace(0, 1, b - a1)
        else:
            w[:a0 - a] = np.linspace(1, 0, a0 - a)
        relleno = np.zeros((b - a, x.shape[1]), np.float32)
    else:
        f = int(fs * 0.003)
        a, b = max(0, a0 - f), min(total, a1 + f)
        if len(ruido) < b - a:
            ruido = np.tile(ruido, ((b - a) // len(ruido) + 1, 1))
        w = np.zeros(b - a, np.float32)
        w[:a0 - a] = np.linspace(1, 0, a0 - a)
        w[a1 - a:] = np.linspace(0, 1, b - a1)
        relleno = ruido[:b - a]
    lo, hi = max(a, c0), min(b, c0 + len(x))
    if lo < hi:
        k = w[lo - a:hi - a, None]
        x[lo - c0:hi - c0] = x[lo - c0:hi - c0] * k + relleno[lo - a:hi - a] * (1 - k)


def preparar(x, c0, c1, dc, hs, ruido, fs):
    """El trozo [c0, c1) del audio, sin la continua y con los cortes de la captura tapados."""
    seg = np.subtract(x[c0:c1], dc, dtype=np.float32)
    for h0, h1 in hs:
        if h1 > c0 and h0 < c1:
            tapar_hueco(seg, h0, h1, ruido, fs, c0, len(x))
    return seg


def paso_alto(xf, fs, bloque=1 << 20):
    """10 Hz, por bloques y en su sitio (la deriva de la continua); el desfase que mete no se oye."""
    sos = signal.butter(2, 10, 'highpass', fs=fs, output='sos')
    for c in range(xf.shape[1]):
        zi = signal.sosfilt_zi(sos) * float(xf[0, c])
        for i in range(0, len(xf), bloque):
            y, zi = signal.sosfilt(sos, xf[i:i + bloque, c], zi=zi)
            xf[i:i + bloque, c] = y


def perfiles(x, dc, hs, ruido, tr, fs, arm):
    """Perfiles del ruido, medidos en los tramos de ruido solo, cada uno con medio segundo alrededor para que se
    asienten los filtros (sin la continua, con los cortes tapados y el paso alto, como el resto; sin leer el audio
    entero). Devuelve ((lam, gmin, activo) del zumbido, o None sin tonos fijos; lam del siseo, ya sin el zumbido)."""
    M = fs // 2
    zonas = []                              # [inicio, fin, tramos de ruido que caen dentro]
    for a, b in tr:
        z0, z1 = max(0, a - M), min(len(x), b + M)
        if zonas and z0 <= zonas[-1][1]:
            zonas[-1][1] = max(zonas[-1][1], z1)
            zonas[-1][2].append((a, b))
        else:
            zonas.append([z0, z1, [(a, b)]])
    segs = []
    for z0, z1, _ in zonas:
        seg = preparar(x, z0, z1, dc, hs, ruido, fs)
        paso_alto(seg, fs)
        segs.append(seg)

    def en_tramos(segs):
        return [mezcla(seg[a - z0:b - z0]) for (z0, _, trs), seg in zip(zonas, segs) for a, b in trs]
    zumbido = None
    n, h = 16384, 4096
    lam = perfil(en_tramos(segs), n, h) if arm else None
    if lam is not None:
        ldb = 10 * np.log10(lam + 1e-30)
        ex = ldb - ndimage.median_filter(ldb, size=41, mode='nearest')
        df = fs / n
        activo = np.zeros(len(lam), bool)
        for _, f, _ in arm:
            i = int(round(f / df))
            for j in range(max(i - 2, 0), min(i + 3, len(lam))):
                activo[j] |= ex[j] >= 1.5
        zumbido = (lam, np.clip(10 ** (-ex / 20), 0.03, 1), activo)
        segs = [wiener_dd(seg, n, h, lam, zumbido[1], 0.9, activo) for seg in segs]
    return zumbido, perfil(en_tramos(segs), 2048, 512)


def bandas_db(fq, P):
    return [10 * np.log10((10 ** (P[(fq >= lo) & (fq < hi)] / 10)).sum()) for lo, hi in BANDAS]


def limpiar(x, fs, reduccion=12.0, z_chasquido=12.0, p=print, chasquidos=None, lienzo=None, avance=None,
            bloque_s=BLOQUE_S):
    """Devuelve (audio limpio en float32, avisos). x: (muestras, canales), en la RAM o en disco (np.memmap): se lee por
    partes y se limpia por trozos de bloque_s segundos, así que la memoria no depende de la duración. lienzo: función
    que da el audio de salida vacío (en disco, si es grande; None = en la RAM). avance: dónde decir por qué trozo va
    (solo con más de uno; no va al informe). chasquidos: ruta donde guardar solo lo que quita la reparación de
    chasquidos (para escucharlo). Sin con qué medir el ruido, devuelve x tal cual con un aviso."""
    N, ch = x.shape
    dur = N / fs
    if ch > 2:
        aviso = "no se limpia el ruido de la cinta: tiene más de 2 canales (es para audio de VHS: mono o estéreo)"
        p(f"Limpieza del ruido de la cinta: {aviso}")
        return x, [aviso]
    dc, db0, fr = medir_entrada(x, fs)
    tr = tramos_ruido(db0, fr)
    seg_ruido = sum(b - a for a, b in tr) / fs
    if seg_ruido < 3:
        aviso = "no se limpia el ruido de la cinta: hay menos de 3 s de ruido solo para medirlo"
        p(f"Limpieza del ruido de la cinta: {aviso}")
        return x, [aviso]
    L = max(1, round(bloque_s * fs / REJILLA)) * REJILLA
    S = -(-int(SOLAPE_S * fs) // REJILLA) * REJILLA
    n_trozos = -(-N // L)
    p(f"Limpieza del ruido de la cinta: continua {', '.join(f'{d:+.4f}' for d in dc)}; "
      f"{len(tr)} tramos de ruido solo ({seg_ruido:.1f} s) para medirlo"
      + (f"; por trozos de {L / fs / 60:.0f} min ({n_trozos})" if n_trozos > 1 else ""))
    hs = huecos(x, fs, dc)
    a0, b0 = max(tr, key=lambda r: r[1] - r[0])
    ruido = np.subtract(x[a0:b0], dc, dtype=np.float32)
    if hs:
        p(f"  cortes de la captura: {len(hs)} ({sum(h1 - h0 for h0, h1 in hs) / fs * 1000:.0f} ms): "
          + ", ".join(f"{h0 / fs:.2f} s ({(h1 - h0) / fs * 1000:.0f} ms)" for h0, h1 in hs[:10])
          + (", ..." if len(hs) > 10 else ""))

    # zumbido y tonos fijos: en la mezcla original de los tramos de ruido
    f0, arm, otras, fq, P0, m_tr = tonos_fijos(x, tr, fs)
    if f0:
        p(f"  zumbido: fundamental {f0:.3f} Hz, {len(arm)} armónicos: " + ", ".join(f"{f:.0f}" for _, f, _ in arm))
    if otras:
        p(f"  otros tonos fijos ({len(otras)}): " + ", ".join(f"{f:.0f}" for _, f, _ in otras))
    arm = sorted(arm + otras, key=lambda r: r[1])
    if not arm:
        p("  sin zumbido ni tonos fijos")
    zumbido, lam_s = perfiles(x, dc, hs, ruido, tr, fs, arm)
    gmin_s = 10 ** (-reduccion / 20)
    suelo_g = suelo_de(db0)
    propios, difs = 0, []
    F = min(int(FUNDIDO_TROZOS_S * fs), S) if n_trozos > 1 else 0
    cola = None

    # por trozos: de cada uno se guarda su parte [a, b); los tramos de 100 ms que empiezan en ella, para comprobarlo
    out = lienzo((N, ch)) if lienzo else np.empty((N, ch), np.float32)
    q = (lienzo((N, ch)) if lienzo else np.zeros((N, ch), np.float32)) if chasquidos else None
    nf = len(db0)
    fuerte = db0 >= np.percentile(db0, 70)
    db1, dq = np.zeros(nf), np.zeros(nf)
    my_tr = [np.zeros(b - a, np.float32) for a, b in tr]
    V0 = V1 = 0
    kv = 0
    rep = dict(reparados=0, muestras=0, fuerza0=[], fuerza1=[], quedan=0, pasadas=0,
               descartes={'largos': 0, 'voz': 0, 'sin agudos': 0})
    pico0 = pico1 = pico = 0.0
    for i_t, a in enumerate(range(0, N, L)):
        if avance and n_trozos > 1:
            avance(f"  limpiando el ruido: trozo {i_t + 1} de {n_trozos}...")
        b = min(N, a + L)
        c0, c1 = max(0, a - S), min(N, b + S)
        lo, hi = a - c0, b - c0
        f0_, f1_ = -(-a // fr), min(-(-b // fr), nf)
        cuadros = lambda s, sel: [s[(f0_ + i) * fr - c0:(f0_ + i + 1) * fr - c0] for i in sel]
        fu = np.flatnonzero(fuerte[f0_:f1_])
        seg = np.subtract(x[c0:c1], dc, dtype=np.float32)
        V0, _ = acumular_espectro(V0, 0, cuadros(mezcla(seg), fu), 4096)
        for h0, h1 in hs:
            if h1 > c0 and h0 < c1:
                tapar_hueco(seg, h0, h1, ruido, fs, c0, N)
        pico0 = max(pico0, float(np.abs(seg[lo:hi]).max()))
        if z_chasquido:
            hecho = quitar_chasquidos(seg, fs, z_chasquido, lo, hi)
            rep['reparados'] += len(hecho['reparados'])
            rep['muestras'] += sum(r1 - r0 for r0, r1 in hecho['reparados'])
            rep['fuerza0'] += hecho['fuerza0']
            rep['fuerza1'] += hecho['fuerza1']
            rep['quedan'] += hecho['quedan']
            rep['pasadas'] = max(rep['pasadas'], hecho['pasadas'])
            for k, v in hecho['descartes'].items():
                rep['descartes'][k] += v
            if q is not None:
                for r0, d in hecho['cambios']:
                    g0, g1 = max(r0, lo), min(r0 + len(d), hi)
                    if g0 < g1:
                        q[c0 + g0:c0 + g1] += d[g0 - r0:g1 - r0]
            pico1 = max(pico1, float(np.abs(seg[lo:hi]).max()))
            del hecho
        paso_alto(seg, fs)
        m_rep = mezcla(seg)                 # referencia para «lo quitado» por zumbido y siseo
        # el zumbido y el siseo de este trozo, si son otros: medidos en sus pausas, buscadas con su propio suelo (si no,
        # donde la cinta suena más fuerte no se encuentran pausas y se limpia con el ruido de otra zona)
        zum_t, lam_t = zumbido, lam_s
        if n_trozos > 1:
            g0, g1 = a // fr, min(nf, b // fr)
            sk = suelo_de(db0[g0:g1])
            if sk is not None:
                sk = min(max(sk, suelo_g), suelo_g + SUELO_TROZO_MAX_DB)
                tr_k = [(ra + g0 * fr, rb + g0 * fr) for ra, rb in tramos_ruido(db0[g0:g1], fr, sk)]
                if sum(rb - ra for ra, rb in tr_k) >= PERFIL_TROZO_S * fs and any(rb - ra >= NL for ra, rb in tr_k):
                    _, arm_k, otras_k, _, P_k, _ = tonos_fijos(x, tr_k, fs)
                    arm_k = sorted(arm_k + otras_k, key=lambda r: r[1])
                    difs.append(diferencia_ruido(fq, P_k, P0, arm_k + arm))
                    if difs[-1] >= PERFIL_DISTINTO_DB:      # el mismo ruido: mejor el de todo el audio (más pausas)
                        zum_k, lam_t = perfiles(x, dc, hs, ruido, tr_k, fs, arm_k)
                        zum_t = combinar_zumbido(zum_k, zumbido)
                        propios += 1
        if zum_t:
            seg = wiener_dd(seg, 16384, 4096, zum_t[0], zum_t[1], 0.9, zum_t[2])
        y = wiener_dd(seg, 2048, 512, lam_t, gmin_s, 0.98)
        del seg
        out[a:b] = y[lo:hi]
        if F and cola is not None:          # la unión con el trozo anterior, fundida (pueden ir con otro perfil)
            fm = min(len(cola), b - a)      # (el último trozo puede ser más corto que el fundido)
            r = np.linspace(0, 1, len(cola), dtype=np.float32)[:fm, None]
            out[a:a + fm] = cola[:fm] * (1 - r) + y[lo:lo + fm] * r
        cola = np.array(y[hi:hi + F]) if F and b < N else None
        my = mezcla(y)
        sl = slice(f0_ * fr - c0, f1_ * fr - c0)
        db1[f0_:f1_] = niveles(my[sl], fs)[0]
        dq[f0_:f1_] = niveles(m_rep[sl] - my[sl], fs)[0]
        V1, kv = acumular_espectro(V1, kv, cuadros(my, fu), 4096)
        for (ra, rb), buf in zip(tr, my_tr):
            g0, g1 = max(ra, a), min(rb, b)
            if g0 < g1:
                buf[g0 - ra:g1 - ra] = my[g0 - c0:g1 - c0]
        pico = max(pico, float(np.abs(y[lo:hi]).max()))
        del y, my, m_rep
    if difs:
        p(f"  zumbido y siseo medidos aparte en {propios} de {n_trozos} trozos (su ruido se apartaba "
          f"{PERFIL_DISTINTO_DB} dB o más del de todo el audio; diferencias: " + ", ".join(f"{d:.1f}" for d in difs) + " dB)")

    if z_chasquido:
        d = rep['descartes']
        p(f"  chasquidos: {rep['reparados']} reparados en {rep['pasadas']} pasadas ({rep['reparados'] / (dur / 60):.0f}"
          f"/min, {rep['muestras'] / N * 100:.3f} % de las muestras); no se tocan {d['voz']} al ritmo de la voz, "
          f"{d['sin agudos']} sin agudos marcados, {d['largos']} largos")
        if rep['reparados']:
            z0, z1 = rep['fuerza0'] or [0.0], rep['fuerza1']
            p(f"    fuerza en los sitios reparados (sigmas): mediana {np.median(z0):.0f} -> {np.median(z1):.1f}, "
              f"máx {max(z0):.0f} -> {max(z1):.1f}; quedan {rep['quedan']} que cumplan los criterios; pico de la "
              f"señal {20 * np.log10(pico0):.2f} -> {20 * np.log10(pico1):.2f} dBFS")
        if q is not None:
            escribir(q, fs, chasquidos)
            del q

    # --- comprobación
    avisos = []
    enr = np.zeros(nf, bool)
    for a, b in tr:
        enr[a // fr:b // fr] = True
    pw = lambda d, k: 10 * np.log10(np.mean(10 ** (d[k] / 10)))
    p(f"  ruido de fondo (tramos sin contenido): {pw(db0, enr):.1f} -> {pw(db1, enr):.1f} dBFS")
    malos = [(a, 10 * np.log10(u.var(dtype=np.float64)), 10 * np.log10(v.var(dtype=np.float64)))
             for (a, _), u, v in zip(tr, m_tr, my_tr)]
    malos = [r for r in malos if r[2] > r[1] - 3]
    if malos:
        aviso = (f"limpieza: {len(malos)} tramos de ruido bajan menos de 3 dB: "
                 + ", ".join(f"{a / fs:.1f} s ({u:+.1f} -> {v:+.1f})" for a, u, v in malos[:6]))
        p(f"  AVISO: {aviso}")
        avisos.append(aviso)
    _, P1 = espectro(my_tr, NL, fs)
    if arm:
        ex0, ex1 = realce(P0), realce(P1)
        idx = [int(round(f / (fq[1] - fq[0]))) for _, f, _ in arm]
        ip = int(np.argmax([ex0[i] for i in idx]))
        p(f"  tonos fijos sobre su entorno: media {np.mean([ex0[i] for i in idx]):+.1f} -> "
          f"{np.mean([ex1[i] for i in idx]):+.1f} dB; el más fuerte ({arm[ip][1]:.1f} Hz) "
          f"{ex0[idx[ip]]:+.1f} -> {ex1[idx[ip]]:+.1f} dB")
    b0, b1 = bandas_db(fq, P0), bandas_db(fq, P1)
    p("  ruido por bandas (dB): " + " | ".join(f"{lo}-{hi}: {u - v:+.1f}" for (lo, hi), v, u in zip(BANDAS, b0, b1)))
    # voz/música: el 30 % de tramos de más nivel, por bandas, y cuánto se quitó ahí frente al ruido solo
    fq2, E0 = a_db(V0, kv, 4096, fs)
    _, E1 = a_db(V1, kv, 4096, fs)
    if E0 is not None:
        v0, v1 = bandas_db(fq2, E0), bandas_db(fq2, E1)
        p("  con voz/música, cambio por bandas (dB): "
          + " | ".join(f"{lo}-{hi}: {u - v:+.1f}" for (lo, hi), v, u in zip(BANDAS, v0, v1)))
    dif = pw(dq, fuerte) - pw(dq, enr)
    p(f"  lo quitado por zumbido y siseo: {pw(dq, enr):.1f} dBFS en ruido solo, {pw(dq, fuerte):.1f} dBFS con "
      f"voz/música ({dif:+.1f} dB)")
    if dif > 3:
        aviso = "limpieza: con voz/música se quita bastante más que en el ruido solo: parte de lo quitado es contenido"
        p(f"  AVISO: {aviso}")
        avisos.append(aviso)
    if pico >= 0.999:                       # el AAC pasaba de 0 dBFS: se baja todo un poco en vez de recortar
        for i in range(0, N, LEER):
            out[i:i + LEER] *= 0.999 / pico
        p(f"  pico {20 * np.log10(pico):+.2f} dBFS: todo baja {20 * np.log10(pico / 0.999):.2f} dB para no recortar")
    return out, avisos


def main():
    ap = argparse.ArgumentParser(description="Quita el ruido de la cinta del audio de un VHS digitalizado.")
    ap.add_argument('entrada')
    ap.add_argument('salida', help="audio limpio (FLAC de 24 bits)")
    ap.add_argument('--ss', type=float, help="empezar en este segundo (para probar con un trozo)")
    ap.add_argument('--t', type=float, help="solo estos segundos")
    ap.add_argument('--reduccion', type=float, default=12, help='dB máximos de reducción del siseo (12)')
    ap.add_argument('--z-chasquido', type=float, default=12,
                    help='fuerza mínima (sigmas) de un chasquido para repararlo (12); 0 = no tocar chasquidos')
    ap.add_argument('--chasquidos', help='guarda aparte solo lo que quita la reparación de chasquidos')
    a = ap.parse_args()
    # el audio de entrada y el limpio, en disco: una película entera no cabe holgada en la RAM
    with tempfile.TemporaryDirectory(prefix='limpiar_vhs_', ignore_cleanup_errors=True) as tmp:
        x, fs = leer(a.entrada, a.ss, a.t, tmp)
        lienzo = lambda forma: np.memmap(tempfile.mktemp(suffix='.f32', dir=tmp), np.float32, 'w+', shape=forma)
        y, _ = limpiar(x, fs, a.reduccion, a.z_chasquido, chasquidos=a.chasquidos, lienzo=lienzo,
                       avance=lambda s: print(s, flush=True))
        escribir(y, fs, a.salida)
        del x, y


if __name__ == '__main__':
    main()

import argparse
import platform
import subprocess
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import joblib
try:
    import librosa
except ImportError:
    librosa = None
import matplotlib
import numpy as np
import pandas as pd

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    import soundfile as sf
except ImportError:
    sf = None

from interpretar_clusters import (
    explicar_audio_clasificado,
    formatear_catalogo_clusters,
    obtener_o_calcular_significados,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
CARPETA_RESULTADOS = BASE_DIR / "resultados_no_supervisado"
CARPETA_GRABACIONES = BASE_DIR / "grabaciones_prueba"
RUTA_MODELO = CARPETA_RESULTADOS / "modelo_no_supervisado.joblib"
CSV_CACHE = CARPETA_RESULTADOS / "cache_caracteristicas.csv"
CSV_META = BASE_DIR / "dataset_no_supervisado" / "metadata_referencia.csv"
RUTA_PLOT_PRUEBA = CARPETA_RESULTADOS / "prueba_ultimo_audio.png"

SR_OBJETIVO = 16000
MAX_GRABACION_S = 15.0
MIN_GRABACION_S = 0.8
UMBRAL_SILENCIO_PICO = 0.01

# Paleta sincronizada con tab10 (PCA 2D) para identificar cada clúster visualmente
COLORES_CLUSTER = [
    "#2f81f7",  # C0 - Azul
    "#fb8500",  # C1 - Naranja
    "#2ea043",  # C2 - Verde
    "#f85149",  # C3 - Rojo coral
    "#a371f7",  # C4 - Violeta
    "#d29922",  # C5 - Ámbar / Bronce
    "#db61a2",  # C6 - Rosa
    "#39c5cf",  # C7 - Turquesa
    "#8b949e",  # C8+ - Gris pizarra
    "#bc8cff",
]

TEMA_UI = {
    "bg_canvas": "#161920",
    "bg_card": "#222631",
    "bg_card_alt": "#282d3a",
    "bg_card_active": "#233044",
    "bg_chip": "#191d26",
    "bg_callout": "#1a2230",
    "border": "#343b4a",
    "text_primary": "#f1f5f9",
    "text_secondary": "#cbd5e1",
    "text_muted": "#94a3b8",
    "badge_assigned_bg": "#155e3b",
    "badge_assigned_fg": "#a7f3d0",
}


# =============================================================================
# GESTIÓN DE MICRÓFONO Y REPRODUCCIÓN DE AUDIO
# =============================================================================
def guardar_wav_pcm16(ruta: Path, muestras: np.ndarray, sr: int = SR_OBJETIVO) -> None:
    """Guarda un arreglo 1D float32 [-1, 1] como WAV mono PCM de 16 bits."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    y_clip = np.clip(np.asarray(muestras, dtype=np.float32).reshape(-1), -1.0, 1.0)
    if sf is not None:
        sf.write(str(ruta), y_clip, sr, subtype="PCM_16")
    else:
        pcm16 = (y_clip * 32767.0).astype(np.int16)
        with wave.open(str(ruta), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())


def listar_microfonos() -> list[tuple[int | None, str]]:
    """Devuelve lista de (device_index, nombre_mostrar) para dispositivos con entrada."""
    opciones: list[tuple[int | None, str]] = [(None, "Predeterminado del sistema")]
    if sd is None:
        return opciones
    try:
        dispositivos = sd.query_devices()
        default_in = None
        try:
            par_default = sd.default.device
            default_in = (
                par_default[0]
                if isinstance(par_default, (list, tuple, np.ndarray))
                else int(par_default)
            )
        except Exception:
            default_in = None

        for idx, dev in enumerate(dispositivos):
            if int(dev.get("max_input_channels", 0)) > 0:
                nombre = str(dev.get("name", f"Dispositivo {idx}")).strip()
                marca = " [Predeterminado]" if idx == default_in else ""
                opciones.append((idx, f"[{idx}] {nombre}{marca}"))
    except Exception:
        pass
    return opciones


class GrabadorMicrofono:
    """Captura voz en segundo plano con sounddevice sin bloquear la interfaz Tkinter."""

    def __init__(self, sr: int = SR_OBJETIVO) -> None:
        self.sr = sr
        self._lock = threading.Lock()
        self._bloques: list[np.ndarray] = []
        self._total_frames = 0
        self._nivel_pct = 0.0
        self._stream = None
        self.grabando = False

    def iniciar(self, device: int | None = None) -> None:
        if sd is None:
            raise RuntimeError(
                "No se encontró la librería 'sounddevice' (o PortAudio).\n"
                "Instala las dependencias en tu entorno virtual con:\n"
                "  pip install -r requirements.txt"
            )
        if self.grabando:
            return

        with self._lock:
            self._bloques = []
            self._total_frames = 0
            self._nivel_pct = 0.0

        def _callback(indata, frames, _time_info, _status):
            copia = indata[:, 0].copy()
            rms = float(np.sqrt(np.mean(np.square(copia)))) if frames > 0 else 0.0
            nivel = min(100.0, rms * 450.0)
            with self._lock:
                self._bloques.append(copia)
                self._total_frames += int(frames)
                self._nivel_pct = nivel

        try:
            self._stream = sd.InputStream(
                samplerate=self.sr,
                channels=1,
                dtype="float32",
                device=device,
                callback=_callback,
            )
            self._stream.start()
            self.grabando = True
        except Exception as exc:
            self._cerrar_stream()
            raise RuntimeError(
                f"No se pudo abrir el micrófono ({exc}).\n\n"
                "Si estás en macOS, verifica que tu Terminal o editor tenga permiso en:\n"
                "Configuración del Sistema -> Privacidad y seguridad -> Micrófono."
            ) from exc

    def estado_actual(self) -> tuple[float, float]:
        """Devuelve (segundos_grabados, nivel_volumen_0_a_100)."""
        with self._lock:
            dur = self._total_frames / float(self.sr)
            nivel = self._nivel_pct
        return dur, nivel

    def _cerrar_stream(self) -> None:
        stream = self._stream
        self._stream = None
        self.grabando = False
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def cancelar(self) -> None:
        self._cerrar_stream()
        with self._lock:
            self._bloques = []
            self._total_frames = 0
            self._nivel_pct = 0.0

    def detener_y_guardar(self, carpeta_destino: Path = CARPETA_GRABACIONES) -> Path:
        self._cerrar_stream()
        with self._lock:
            bloques = list(self._bloques)
            self._bloques = []
            self._total_frames = 0
            self._nivel_pct = 0.0

        if not bloques:
            raise ValueError("No se recibieron muestras de audio desde el micrófono.")

        y = np.concatenate(bloques).astype(np.float32)
        duracion = len(y) / float(self.sr)
        if duracion < MIN_GRABACION_S:
            raise ValueError(
                f"Grabación muy corta ({duracion:.2f} s). "
                "Habla durante al menos 1.5 a 3 segundos para analizar la voz."
            )

        pico = float(np.max(np.abs(y)))
        if pico < UMBRAL_SILENCIO_PICO:
            raise ValueError(
                "Solo se detectó silencio o un nivel de señal extremadamente bajo.\n"
                "Comprueba que el micrófono correcto esté seleccionado y no esté silenciado."
            )

        marca = datetime.now().strftime("%Y%m%d_%H%M%S")
        ruta_wav = carpeta_destino / f"voz_{marca}.wav"
        guardar_wav_pcm16(ruta_wav, y, self.sr)
        return ruta_wav


class ReproductorAudio:
    """Reproduce un archivo WAV sin congelar la interfaz gráfica."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None

    def detener(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass
        self._proc = None
        if sd is not None:
            try:
                sd.stop()
            except Exception:
                pass

    def reproducir(self, ruta: Path) -> None:
        if not ruta.exists():
            raise FileNotFoundError(f"No existe el archivo de audio: {ruta}")
        self.detener()
        sistema = platform.system()
        if sistema == "Darwin":
            self._proc = subprocess.Popen(["afplay", str(ruta)])
        elif sd is not None and sf is not None:
            datos, sr = sf.read(str(ruta), dtype="float32")
            sd.play(datos, sr)
        else:
            abrir_archivo_so(ruta)


# =============================================================================
# EXTRACCIÓN ACÚSTICA E INFERENCIA ESTRUCTURADA
# =============================================================================
def extraer_vector_audio(ruta_audio: Path, df_cache: pd.DataFrame | None = None) -> dict:
    if librosa is None:
        if df_cache is not None and "archivo" in df_cache.columns:
            coincidencia = df_cache[df_cache["archivo"] == ruta_audio.name]
            if not coincidencia.empty and ruta_audio.exists():
                return coincidencia.iloc[0].to_dict()
        raise ImportError(
            "Se requiere 'librosa' para analizar archivos de audio o grabaciones nuevas.\n"
            "Instala las dependencias con: pip install -r requirements.txt"
        )

    y, sr = librosa.load(str(ruta_audio), sr=SR_OBJETIVO, mono=True)
    y, _ = librosa.effects.trim(y, top_db=25)
    if len(y) < int(SR_OBJETIVO * 0.5):
        raise ValueError("El audio efectivo (sin silencios) dura menos de 0.5 segundos.")

    pico = float(np.max(np.abs(y)))
    if pico > 0:
        y = y / pico

    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
    )
    f0_validos = f0[~np.isnan(f0)]
    if len(f0_validos) > 0:
        f0_mean = float(np.mean(f0_validos))
        f0_std = float(np.std(f0_validos))
        f0_med = float(np.median(f0_validos))
        f0_p10 = float(np.percentile(f0_validos, 10))
        f0_p90 = float(np.percentile(f0_validos, 90))
        f0_range = f0_p90 - f0_p10
    else:
        f0_mean = f0_std = f0_med = f0_p10 = f0_p90 = f0_range = np.nan
    voiced_ratio = float(np.mean(voiced_flag))

    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    if mfccs.shape[1] < 9:
        raise ValueError("El audio es demasiado corto para calcular delta-MFCC.")
    delta_mfccs = librosa.feature.delta(mfccs)

    feats = {
        "duracion_efectiva_s": round(len(y) / sr, 3),
        "f0_mean": f0_mean,
        "f0_std": f0_std,
        "f0_med": f0_med,
        "f0_p10": f0_p10,
        "f0_p90": f0_p90,
        "f0_range": f0_range,
        "voiced_ratio": voiced_ratio,
        "rms_mean": float(np.mean(rms)),
        "rms_std": float(np.std(rms)),
        "rms_max": float(np.max(rms)),
        "zcr_mean": float(np.mean(zcr)),
        "zcr_std": float(np.std(zcr)),
        "centroid_mean": float(np.mean(centroid)),
        "centroid_std": float(np.std(centroid)),
        "bandwidth_mean": float(np.mean(bandwidth)),
        "bandwidth_std": float(np.std(bandwidth)),
        "rolloff_mean": float(np.mean(rolloff)),
        "rolloff_std": float(np.std(rolloff)),
    }
    for i in range(13):
        feats[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i]))
        feats[f"mfcc_{i+1}_std"] = float(np.std(mfccs[i]))
        feats[f"dmfcc_{i+1}_mean"] = float(np.mean(delta_mfccs[i]))
        feats[f"dmfcc_{i+1}_std"] = float(np.std(delta_mfccs[i]))

    return feats


def cargar_recursos():
    if not RUTA_MODELO.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en {RUTA_MODELO}. "
            "Ejecuta primero entrenar_no_supervisado.py."
        )
    paquete = joblib.load(RUTA_MODELO)
    df_cache = pd.read_csv(CSV_CACHE) if CSV_CACHE.exists() else None
    df_meta = pd.read_csv(CSV_META) if CSV_META.exists() else None

    significados_por_k, stats_globales = obtener_o_calcular_significados(paquete, df_cache)
    paquete["significados_por_k"] = significados_por_k
    paquete["stats_globales_perfil"] = stats_globales

    # Precalcular proyecciones PCA del corpus para que cambiar k en vivo sea instantáneo
    if df_cache is not None:
        cols = paquete["feature_cols"]
        X_all_raw = df_cache[cols].values
        X_all_scaled = paquete["scaler"].transform(paquete["imputer"].transform(X_all_raw))
        paquete["_X_all_pca"] = paquete["pca"].transform(X_all_scaled)
        paquete["_X_all_2d"] = paquete["pca_2d"].transform(X_all_scaled)

    return paquete, df_cache, df_meta


def evaluar_audio_estructurado(
    ruta_audio: Path,
    paquete: dict,
    k_elegido: int,
    df_cache,
    df_meta,
    feats_precalculadas: dict | None = None,
) -> dict:
    """Evalúa un audio y devuelve todos los resultados estructurados para GUI y CLI."""
    if not ruta_audio.exists():
        raise FileNotFoundError(f"No existe el archivo de audio: {ruta_audio}")

    feats = (
        feats_precalculadas
        if feats_precalculadas is not None
        else extraer_vector_audio(ruta_audio, df_cache=df_cache)
    )
    cols = paquete["feature_cols"]
    x_raw = np.array([[feats[c] for c in cols]], dtype=float)

    x_imp = paquete["imputer"].transform(x_raw)
    x_scaled = paquete["scaler"].transform(x_imp)
    x_pca = paquete["pca"].transform(x_scaled)
    x_2d = paquete["pca_2d"].transform(x_scaled)

    km = paquete["kmeans_por_k"][k_elegido]
    cluster_id = int(km.predict(x_pca)[0])

    distancias = np.linalg.norm(km.cluster_centers_ - x_pca[0], axis=1)
    orden_cercania = np.argsort(distancias)
    segundo_cluster_id = int(orden_cercania[1]) if len(orden_cercania) > 1 else None
    inv_dist = 1.0 / (distancias + 1e-9)
    afinidades = inv_dist / inv_dist.sum() * 100.0

    mejor_k = int(paquete["mejor_k"])
    es_automatico = k_elegido == mejor_k
    modo_txt = (
        f"Automático (k={k_elegido}, óptimo por Coeficiente de Silueta)"
        if es_automatico
        else f"Dinámico / Manual (k={k_elegido} elegido por el usuario; óptimo automático = {mejor_k})"
    )

    perfiles_k = paquete.get("significados_por_k", {}).get(k_elegido, {})
    stats_globales = paquete.get("stats_globales_perfil", {})
    perfil_asignado = perfiles_k.get(cluster_id)

    es_grabacion_vivo = (
        CARPETA_GRABACIONES.exists()
        and ruta_audio.resolve().parent == CARPETA_GRABACIONES.resolve()
    )
    origen_txt = "Grabación en vivo por micrófono" if es_grabacion_vivo else "Archivo WAV seleccionado"

    explicacion = None
    if perfil_asignado and stats_globales:
        explicacion = explicar_audio_clasificado(
            feats_audio=feats,
            cluster_id=cluster_id,
            segundo_cluster_id=segundo_cluster_id,
            perfiles_k=perfiles_k,
            stats_globales=stats_globales,
        )

    afinidades_ordenadas = []
    mapa_afinidad: dict[int, float] = {}
    for idx in orden_cercania:
        idx_int = int(idx)
        af_val = float(afinidades[idx_int])
        mapa_afinidad[idx_int] = af_val
        p_i = perfiles_k.get(idx_int, {})
        afinidades_ordenadas.append({
            "cluster_id": idx_int,
            "etiqueta_corta": p_i.get("etiqueta_corta", f"Clúster {idx_int}"),
            "titulo": p_i.get("titulo", f"Clúster {idx_int}"),
            "distancia": float(distancias[idx_int]),
            "afinidad_pct": af_val,
            "es_asignado": idx_int == cluster_id,
        })

    posthoc = {"acentos": None, "generos": None, "referencia_real": None}
    ruta_grafica_generada = None

    if df_cache is not None:
        if "_X_all_pca" in paquete and "_X_all_2d" in paquete:
            X_all_pca = paquete["_X_all_pca"]
            X_all_2d = paquete["_X_all_2d"]
        else:
            X_all_raw = df_cache[cols].values
            X_all_scaled = paquete["scaler"].transform(paquete["imputer"].transform(X_all_raw))
            X_all_pca = paquete["pca"].transform(X_all_scaled)
            X_all_2d = paquete["pca_2d"].transform(X_all_scaled)

        labels_all = km.predict(X_all_pca)

        if df_meta is not None:
            df_join = df_cache[["archivo"]].merge(df_meta, on="archivo", how="left")
            df_join["cluster"] = labels_all
            sub_meta = df_join[df_join["cluster"] == cluster_id]

            col_acento = "nationality_ref" if "nationality_ref" in sub_meta.columns else "acento_ref"
            col_genero = "gender_ref" if "gender_ref" in sub_meta.columns else "genero_ref"

            if col_acento in sub_meta.columns:
                dist_ac = (sub_meta[col_acento].value_counts(normalize=True) * 100).round(1)
                posthoc["acentos"] = ", ".join(f"{k}: {v}%" for k, v in dist_ac.items())
            if col_genero in sub_meta.columns:
                dist_gen = (sub_meta[col_genero].value_counts(normalize=True) * 100).round(1)
                posthoc["generos"] = ", ".join(f"{k}: {v}%" for k, v in dist_gen.items())

            fila_real = df_meta[df_meta["archivo"] == ruta_audio.name]
            if not fila_real.empty:
                r = fila_real.iloc[0]
                ac_real = r.get("nationality_ref", r.get("acento_ref", "-"))
                gen_real = r.get("gender_ref", r.get("genero_ref", "-"))
                posthoc["referencia_real"] = f"acento={ac_real}, género={gen_real}"

        # Gráfica PCA 2D ubicando el nuevo audio con leyendas semánticas
        fig, ax = plt.subplots(figsize=(9.2, 6.2))
        for i in range(k_elegido):
            mask = labels_all == i
            color = plt.cm.tab10(i % 10)
            if i in perfiles_k:
                lbl_leg = f"C{i}: {perfiles_k[i]['etiqueta_corta']} (n={mask.sum()})"
            else:
                lbl_leg = f"Clúster {i} (n={mask.sum()})"
            ax.scatter(
                X_all_2d[mask, 0],
                X_all_2d[mask, 1],
                s=16,
                alpha=0.45,
                color=color,
                label=lbl_leg,
            )

        resumen_asignado = (
            f"C{cluster_id}: {perfil_asignado['etiqueta_corta']}"
            if perfil_asignado
            else f"Clúster {cluster_id}"
        )
        ax.scatter(
            x_2d[0, 0],
            x_2d[0, 1],
            marker="*",
            s=380,
            color="red",
            edgecolor="black",
            linewidth=1.2,
            zorder=10,
            label=f"Audio probado -> {resumen_asignado}",
        )
        ax.set_title(
            f"'{ruta_audio.name}' en PCA 2D (K-Means k={k_elegido})\n"
            f"Asignado a {resumen_asignado}"
        )
        ax.set_xlabel("Componente Principal 1")
        ax.set_ylabel("Componente Principal 2")
        ax.legend(fontsize=8.2, loc="best")
        ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(RUTA_PLOT_PRUEBA, dpi=150)
        plt.close()
        ruta_grafica_generada = str(RUTA_PLOT_PRUEBA)

    return {
        "archivo": ruta_audio.name,
        "ruta_completa": str(ruta_audio),
        "origen": origen_txt,
        "es_grabacion_vivo": es_grabacion_vivo,
        "duracion_efectiva_s": feats["duracion_efectiva_s"],
        "k_elegido": k_elegido,
        "mejor_k": mejor_k,
        "es_automatico": es_automatico,
        "modo_texto": modo_txt,
        "cluster_id": cluster_id,
        "perfil_asignado": perfil_asignado,
        "perfiles_k": perfiles_k,
        "motivo": explicacion["motivo"] if explicacion else "",
        "detalle_dimensiones": explicacion["detalle_dimensiones"] if explicacion else [],
        "lineas_dimensiones": explicacion["lineas_dimensiones"] if explicacion else [],
        "afinidades_ordenadas": afinidades_ordenadas,
        "mapa_afinidad": mapa_afinidad,
        "posthoc": posthoc,
        "ruta_grafica": ruta_grafica_generada,
        "feats": feats,
    }


def predecir_audio(ruta_audio: Path, paquete: dict, k_elegido: int, df_cache, df_meta) -> str:
    """Versión en texto formateado para uso desde la terminal (CLI)."""
    res = evaluar_audio_estructurado(ruta_audio, paquete, k_elegido, df_cache, df_meta)
    cluster_id = res["cluster_id"]
    perfil_asignado = res["perfil_asignado"]

    lineas = [
        f"Archivo analizado: {res['archivo']} ({res['origen']})",
        f"Duración efectiva (sin silencios): {res['duracion_efectiva_s']} s",
        f"Modo de agrupamiento: {res['modo_texto']}",
        "",
    ]

    if perfil_asignado:
        lineas.extend([
            f">>> CLÚSTER ASIGNADO: Clúster {cluster_id} — {perfil_asignado['titulo']}",
            f"    Significado del grupo: {perfil_asignado['descripcion']}",
            "",
        ])
        if res["motivo"]:
            lineas.extend([
                "--- ¿Por qué esta voz pertenece a este clúster? ---",
                f"  {res['motivo']}",
                "",
                "--- Diagnóstico acústico de la voz (5 dimensiones vocales) ---",
                *res["lineas_dimensiones"],
            ])
    else:
        lineas.append(f">>> CLÚSTER ASIGNADO: Clúster {cluster_id}")

    lineas.extend([
        "",
        "--- Distancia y afinidad hacia todos los clústeres ---",
    ])
    for item in res["afinidades_ordenadas"]:
        marca = "  <-- ASIGNADO" if item["es_asignado"] else ""
        lineas.append(
            f"  Clúster {item['cluster_id']} [{item['etiqueta_corta']}]: "
            f"distancia = {item['distancia']:.3f} | afinidad = {item['afinidad_pct']:.1f}%{marca}"
        )

    ph = res["posthoc"]
    if ph["acentos"] or ph["generos"]:
        lineas.append("")
        lineas.append(
            f"--- Nota de validación externa post-hoc del Clúster {cluster_id} (no usada al clasificar) ---"
        )
        if ph["acentos"]:
            lineas.append(f"  Acentos en este grupo: {ph['acentos']}")
        if ph["generos"]:
            lineas.append(f"  Género en este grupo:  {ph['generos']}")
        if ph["referencia_real"]:
            lineas.append(f"  [Referencia real del archivo en dataset]: {ph['referencia_real']}")

    if res["ruta_grafica"]:
        lineas.append(f"\n[Gráfica guardada en]: {res['ruta_grafica']}")

    return "\n".join(lineas)


def abrir_archivo_so(ruta: Path) -> None:
    if not ruta.exists():
        try:
            from tkinter import messagebox
            messagebox.showinfo("No disponible aún", f"Todavía no existe: {ruta.name}")
        except ImportError:
            print(f"[AVISO] Todavía no existe: {ruta}")
        return
    sistema = platform.system()
    if sistema == "Darwin":
        subprocess.Popen(["open", str(ruta)])
    elif sistema == "Windows":
        subprocess.Popen(["start", str(ruta)], shell=True)
    else:
        subprocess.Popen(["xdg-open", str(ruta)])


# =============================================================================
# COMPONENTES VISUALES TKINTER (TARJETAS DINÁMICAS Y DASHBOARD CON FORMATO)
# =============================================================================
def _color_cluster(cid: int) -> str:
    return COLORES_CLUSTER[int(cid) % len(COLORES_CLUSTER)]


def _colores_badge_z(z_val: float) -> tuple[str, str]:
    """Devuelve (bg_hex, fg_hex) según si el rasgo es alto, equilibrado o bajo."""
    if z_val >= 0.35:
        return ("#3b2614", "#fdba74")  # Cálido / Alto
    if z_val <= -0.35:
        return ("#1e2e4a", "#93c5fd")  # Azul suave / Bajo
    return ("#193829", "#86efac")      # Verde suave / Equilibrado


def _columnas_para_k(k: int) -> int:
    return 2 if k in (2, 4) else 3


def lanzar_gui(paquete: dict, df_cache, df_meta) -> None:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError as exc:
        raise RuntimeError(
            "Tu instalación actual de Python no incluye soporte gráfico Tkinter (_tkinter).\n"
            "• En macOS (Homebrew) actívalo con: brew install python-tk@3.10\n"
            "• O graba / evalúa audios directamente desde la terminal con:\n"
            "    python3 probar_modelo.py --grabar 4\n"
            "    python3 probar_modelo.py dataset_no_supervisado/audios/audio_00001.wav"
        ) from exc

    grabador = GrabadorMicrofono(sr=SR_OBJETIVO)
    reproductor = ReproductorAudio()

    # Caché en memoria del último vector acústico para que cambiar k reclasifique al instante
    cache_audio: dict[str, object] = {"firma": None, "feats": None}
    estado_vista: dict[str, object] = {"modo": "catalogo", "ultimo_resultado": None}

    fuente_ui = "Helvetica Neue" if platform.system() == "Darwin" else "Segoe UI"

    root = tk.Tk()
    root.title("Agente No Supervisado — Grabación en Vivo, Clasificación e Interpretación Vocal")
    root.geometry("980x760")
    root.minsize(820, 620)

    ks_disponibles = sorted(paquete["kmeans_por_k"].keys())
    mejor_k = int(paquete["mejor_k"])
    var_k = tk.IntVar(value=mejor_k)
    var_ruta = tk.StringVar(value="")
    var_nivel = tk.DoubleVar(value=0.0)
    var_estado_mic = tk.StringVar(
        value=f"Listo para grabar (habla entre 2 y {int(MAX_GRABACION_S)} s)"
    )

    # -------------------------------------------------------------------------
    # PANEL SUPERIOR 1: FUENTE DE VOZ (SIN RECORTE DE ESTADO)
    # -------------------------------------------------------------------------
    frame_fuente = ttk.LabelFrame(
        root,
        text="1. Fuente de voz (Archivo WAV o Grabación en tiempo real)",
        padding=(12, 8),
    )
    frame_fuente.pack(fill="x", padx=12, pady=(10, 4))
    frame_fuente.columnconfigure(1, weight=1)

    ttk.Label(frame_fuente, text="Archivo (.wav):").grid(row=0, column=0, sticky="w", pady=3)
    ttk.Entry(frame_fuente, textvariable=var_ruta).grid(
        row=0, column=1, sticky="ew", padx=8, pady=3
    )

    def obtener_feats_con_cache(ruta: Path) -> dict:
        st = ruta.stat()
        firma = (str(ruta.resolve()), st.st_mtime_ns, st.st_size)
        if cache_audio["firma"] == firma and cache_audio["feats"] is not None:
            return cache_audio["feats"]  # type: ignore[return-value]
        feats = extraer_vector_audio(ruta, df_cache=df_cache)
        cache_audio["firma"] = firma
        cache_audio["feats"] = feats
        return feats

    def elegir_audio():
        inicial = str(
            CARPETA_GRABACIONES
            if CARPETA_GRABACIONES.exists()
            else BASE_DIR / "dataset_no_supervisado" / "audios"
        )
        ruta = filedialog.askopenfilename(
            initialdir=inicial if Path(inicial).exists() else str(BASE_DIR),
            title="Seleccionar archivo WAV",
            filetypes=[("Audio WAV", "*.wav"), ("Todos los archivos", "*.*")],
        )
        if ruta:
            var_ruta.set(ruta)
            ejecutar_prueba()

    def escuchar_audio_actual():
        ruta_str = var_ruta.get().strip()
        if not ruta_str:
            messagebox.showwarning("Sin audio", "Selecciona o graba primero un audio .wav.")
            return
        try:
            reproductor.reproducir(Path(ruta_str))
        except Exception as exc:
            messagebox.showerror("Error al reproducir", str(exc))

    frame_arch_btns = ttk.Frame(frame_fuente)
    frame_arch_btns.grid(row=0, column=2, sticky="e", pady=3)
    ttk.Button(frame_arch_btns, text="Examinar...", command=elegir_audio).pack(
        side="left", padx=(0, 6)
    )
    ttk.Button(frame_arch_btns, text="▶ Escuchar", command=escuchar_audio_actual).pack(
        side="left"
    )

    # Fila 1: Controles de micrófono + barra de nivel + estado con espacio completo
    ttk.Label(frame_fuente, text="Micrófono:").grid(row=1, column=0, sticky="w", pady=(6, 2))

    frame_mic_ctrl = ttk.Frame(frame_fuente)
    frame_mic_ctrl.grid(row=1, column=1, columnspan=2, sticky="ew", padx=8, pady=(6, 2))

    mapa_mics: dict[str, int | None] = {}
    var_mic = tk.StringVar(value="")
    combo_mic = ttk.Combobox(frame_mic_ctrl, textvariable=var_mic, state="readonly", width=28)
    combo_mic.pack(side="left")

    def recargar_microfonos():
        opciones = listar_microfonos()
        mapa_mics.clear()
        nombres = []
        for idx, etiqueta in opciones:
            mapa_mics[etiqueta] = idx
            nombres.append(etiqueta)
        combo_mic["values"] = nombres
        if nombres:
            var_mic.set(nombres[0])

    recargar_microfonos()
    ttk.Button(frame_mic_ctrl, text="↻", width=3, command=recargar_microfonos).pack(
        side="left", padx=(4, 8)
    )

    btn_grabar = ttk.Button(frame_mic_ctrl, text="🎙 Grabar voz")
    btn_grabar.pack(side="left", padx=(0, 8))

    barra_nivel = ttk.Progressbar(
        frame_mic_ctrl,
        orient="horizontal",
        length=110,
        mode="determinate",
        maximum=100.0,
        variable=var_nivel,
    )
    barra_nivel.pack(side="left", padx=(0, 10))
    ttk.Label(frame_mic_ctrl, textvariable=var_estado_mic).pack(
        side="left", fill="x", expand=True
    )

    # -------------------------------------------------------------------------
    # PANEL SUPERIOR 2: CONFIGURACIÓN DE CLÚSTERES (AUTOMÁTICO / DINÁMICO)
    # -------------------------------------------------------------------------
    frame_opts = ttk.LabelFrame(
        root,
        text="2. Modo de agrupamiento (cambiar k reclasifica el audio automáticamente)",
        padding=(12, 6),
    )
    frame_opts.pack(fill="x", padx=12, pady=4)

    ttk.Label(frame_opts, text="Número de clústeres (k):").pack(side="left")
    combo_k = ttk.Combobox(
        frame_opts,
        textvariable=var_k,
        values=ks_disponibles,
        state="readonly",
        width=6,
    )
    combo_k.pack(side="left", padx=8)
    lbl_modo = ttk.Label(
        frame_opts,
        text=f"(Modo Automático: k={mejor_k} óptimo por Silueta)",
    )
    lbl_modo.pack(side="left", padx=(0, 12))

    # -------------------------------------------------------------------------
    # ÁREA CENTRAL DESPLAZABLE (DASHBOARD VISUAL CON TARJETAS)
    # -------------------------------------------------------------------------
    frame_central = tk.Frame(
        root,
        bg=TEMA_UI["bg_canvas"],
        highlightbackground=TEMA_UI["border"],
        highlightthickness=1,
    )
    frame_central.pack(fill="both", expand=True, padx=12, pady=6)

    canvas = tk.Canvas(
        frame_central,
        bg=TEMA_UI["bg_canvas"],
        highlightthickness=0,
        bd=0,
    )
    scrollbar = ttk.Scrollbar(frame_central, orient="vertical", command=canvas.yview)
    canvas.configure(yscrollcommand=scrollbar.set)

    scrollbar.pack(side="right", fill="y")
    canvas.pack(side="left", fill="both", expand=True)

    contenedor_dash = tk.Frame(canvas, bg=TEMA_UI["bg_canvas"], padx=16, pady=14)
    win_id = canvas.create_window((0, 0), window=contenedor_dash, anchor="nw")

    def _actualizar_scrollregion(_event=None):
        canvas.configure(scrollregion=canvas.bbox("all"))

    contenedor_dash.bind("<Configure>", _actualizar_scrollregion)

    estado_ancho = {"valor": 900}

    def _al_redimensionar_canvas(event):
        canvas.itemconfig(win_id, width=event.width)
        nuevo_ancho = int(event.width)
        if abs(nuevo_ancho - estado_ancho["valor"]) >= 60:
            estado_ancho["valor"] = nuevo_ancho
            if estado_vista["modo"] == "resultado" and estado_vista["ultimo_resultado"] is not None:
                renderizar_vista_resultado(estado_vista["ultimo_resultado"], reset_scroll=False)  # type: ignore[arg-type]
            elif estado_vista["modo"] == "catalogo":
                renderizar_vista_catalogo(int(var_k.get()), reset_scroll=False)

    canvas.bind("<Configure>", _al_redimensionar_canvas)

    def _on_mousewheel(event):
        if platform.system() == "Darwin":
            pasos = int(-1 * event.delta) if abs(event.delta) < 120 else int(-1 * (event.delta / 120))
            if pasos != 0:
                canvas.yview_scroll(pasos, "units")
        else:
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", _on_mousewheel))
    canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))

    def _limpiar_dashboard(reset_scroll: bool = True):
        for w in contenedor_dash.winfo_children():
            w.destroy()
        if reset_scroll:
            canvas.yview_moveto(0.0)

    # -------------------------------------------------------------------------
    # CONSTRUCTOR DINÁMICO DE RECTÁNGULOS / TARJETAS DE CLÚSTERES
    # -------------------------------------------------------------------------
    def construir_seccion_tarjetas_clusters(
        padre: tk.Widget,
        perfiles_k: dict[int, dict],
        k_actual: int,
        cluster_asignado: int | None = None,
        mapa_afinidad: dict[int, float] | None = None,
    ) -> None:
        n_cols = _columnas_para_k(k_actual)
        ancho_util = max(680, canvas.winfo_width() - 36)
        wrap_tarjeta = max(215, (ancho_util // n_cols) - 44)

        modo_sub = (
            f"Modo Automático · k={k_actual} (óptimo por Silueta)"
            if k_actual == mejor_k
            else f"Modo Dinámico · k={k_actual} clústeres (óptimo automático = {mejor_k})"
        )

        hdr = tk.Frame(padre, bg=TEMA_UI["bg_canvas"])
        hdr.pack(fill="x", pady=(4, 10))
        tk.Label(
            hdr,
            text=f"Significado Acústico de los {k_actual} Clústeres",
            font=(fuente_ui, 14, "bold"),
            fg=TEMA_UI["text_primary"],
            bg=TEMA_UI["bg_canvas"],
        ).pack(side="left")
        tk.Label(
            hdr,
            text=modo_sub,
            font=(fuente_ui, 11),
            fg=TEMA_UI["text_muted"],
            bg=TEMA_UI["bg_canvas"],
        ).pack(side="right")

        grid_frame = tk.Frame(padre, bg=TEMA_UI["bg_canvas"])
        grid_frame.pack(fill="x")
        for col_idx in range(n_cols):
            grid_frame.grid_columnconfigure(col_idx, weight=1, uniform="tarjetas_k")

        cids = sorted(perfiles_k.keys())
        for pos, cid in enumerate(cids):
            fila = pos // n_cols
            col = pos % n_cols
            p = perfiles_k[cid]
            m = p["medias"]
            cats = p["categorias"]
            color_acento = _color_cluster(cid)
            es_ganador = cluster_asignado is not None and cid == cluster_asignado

            bg_card = TEMA_UI["bg_card_active"] if es_ganador else TEMA_UI["bg_card"]
            borde_color = color_acento if es_ganador else TEMA_UI["border"]
            grosor_borde = 2 if es_ganador else 1

            card = tk.Frame(
                grid_frame,
                bg=bg_card,
                highlightbackground=borde_color,
                highlightcolor=borde_color,
                highlightthickness=grosor_borde,
            )
            card.grid(row=fila, column=col, sticky="nsew", padx=6, pady=6)

            # Franja superior de color del clúster
            tk.Frame(card, bg=color_acento, height=5).pack(fill="x")

            cuerpo = tk.Frame(card, bg=bg_card, padx=14, pady=12)
            cuerpo.pack(fill="both", expand=True)

            # Cabecera de la tarjeta (Badge Clúster + Estado Asignado + Tamaño / Afinidad)
            fila_top = tk.Frame(cuerpo, bg=bg_card)
            fila_top.pack(fill="x")

            tk.Label(
                fila_top,
                text=f"CLÚSTER {cid}",
                font=(fuente_ui, 10, "bold"),
                fg="#ffffff",
                bg=color_acento,
                padx=8,
                pady=2,
            ).pack(side="left")

            if es_ganador:
                tk.Label(
                    fila_top,
                    text="★ ASIGNADO",
                    font=(fuente_ui, 9, "bold"),
                    fg=TEMA_UI["badge_assigned_fg"],
                    bg=TEMA_UI["badge_assigned_bg"],
                    padx=7,
                    pady=2,
                ).pack(side="left", padx=(6, 0))

            if mapa_afinidad and cid in mapa_afinidad:
                txt_der = f"Afinidad: {mapa_afinidad[cid]:.1f}%"
                color_der = color_acento if es_ganador else TEMA_UI["text_secondary"]
                peso_der = "bold"
            else:
                txt_der = f"{p['n_audios']} audios ({p['porcentaje_corpus']}%)"
                color_der = TEMA_UI["text_muted"]
                peso_der = "normal"

            tk.Label(
                fila_top,
                text=txt_der,
                font=(fuente_ui, 10, peso_der),
                fg=color_der,
                bg=bg_card,
            ).pack(side="right")

            # Título semántico del clúster
            tk.Label(
                cuerpo,
                text=p["titulo"],
                font=(fuente_ui, 12, "bold"),
                fg=TEMA_UI["text_primary"],
                bg=bg_card,
                justify="left",
                anchor="w",
                wraplength=wrap_tarjeta,
            ).pack(fill="x", pady=(10, 8))

            # Cuadrícula 2x2 de píldoras acústicas dentro del rectángulo
            chips_grid = tk.Frame(cuerpo, bg=bg_card)
            chips_grid.pack(fill="x", pady=(0, 8))
            chips_grid.grid_columnconfigure(0, weight=1, uniform="chip_col")
            chips_grid.grid_columnconfigure(1, weight=1, uniform="chip_col")

            datos_chips = [
                ("Tono", f"{cats['tono'].capitalize()} · ~{m['f0_mean']:.0f} Hz"),
                ("Timbre", f"{cats['timbre'].capitalize()} · ~{m['centroid_mean']:.0f} Hz"),
                ("Entonación", f"{cats['expresividad'].capitalize()} · Δ{m['f0_range']:.0f} Hz"),
                ("Energía", f"{cats['intensidad'].capitalize()} · RMS {m['rms_mean']:.3f}"),
            ]
            for idx_c, (nom_c, val_c) in enumerate(datos_chips):
                r_c, c_c = divmod(idx_c, 2)
                chip = tk.Frame(
                    chips_grid,
                    bg=TEMA_UI["bg_chip"],
                    padx=8,
                    pady=5,
                )
                chip.grid(row=r_c, column=c_c, sticky="nsew", padx=2, pady=2)
                tk.Label(
                    chip,
                    text=nom_c.upper(),
                    font=(fuente_ui, 8, "bold"),
                    fg=TEMA_UI["text_muted"],
                    bg=TEMA_UI["bg_chip"],
                    anchor="w",
                ).pack(fill="x")
                tk.Label(
                    chip,
                    text=val_c,
                    font=(fuente_ui, 10),
                    fg=TEMA_UI["text_secondary"],
                    bg=TEMA_UI["bg_chip"],
                    anchor="w",
                    justify="left",
                    wraplength=max(95, (wrap_tarjeta // 2) - 18),
                ).pack(fill="x")

            # Descripción en lenguaje natural + metainformación del corpus
            pie_extra = (
                f"Corpus de entrenamiento: {p['n_audios']} audios ({p['porcentaje_corpus']}%)."
                if mapa_afinidad
                else ""
            )
            texto_desc = p["descripcion"] + (f"\n{pie_extra}" if pie_extra else "")
            tk.Label(
                cuerpo,
                text=texto_desc,
                font=(fuente_ui, 10),
                fg=TEMA_UI["text_muted"],
                bg=bg_card,
                justify="left",
                anchor="w",
                wraplength=wrap_tarjeta,
            ).pack(fill="x")

    # -------------------------------------------------------------------------
    # VISTA 1: CATÁLOGO DE RECTÁNGULOS DINÁMICOS (SIN AUDIO O AL CONSULTAR)
    # -------------------------------------------------------------------------
    def renderizar_vista_catalogo(k_actual: int, reset_scroll: bool = True) -> None:
        estado_vista["modo"] = "catalogo"
        _limpiar_dashboard(reset_scroll=reset_scroll)

        perfiles_k = paquete.get("significados_por_k", {}).get(k_actual, {})
        if not perfiles_k:
            tk.Label(
                contenedor_dash,
                text="No se encontraron perfiles acústicos para este modelo.",
                font=(fuente_ui, 12),
                fg=TEMA_UI["text_primary"],
                bg=TEMA_UI["bg_canvas"],
            ).pack(pady=20)
            return

        construir_seccion_tarjetas_clusters(contenedor_dash, perfiles_k, k_actual)

        banner = tk.Frame(
            contenedor_dash,
            bg=TEMA_UI["bg_callout"],
            highlightbackground=TEMA_UI["border"],
            highlightthickness=1,
            padx=14,
            pady=10,
        )
        banner.pack(fill="x", pady=(12, 4))
        tk.Label(
            banner,
            text=(
                "💡 Pulsa '🎙 Grabar voz' para capturar tu voz en tiempo real o 'Examinar...' "
                "para clasificar un archivo .wav en uno de estos clústeres."
            ),
            font=(fuente_ui, 11),
            fg=TEMA_UI["text_secondary"],
            bg=TEMA_UI["bg_callout"],
            anchor="w",
            justify="left",
        ).pack(fill="x")

    # -------------------------------------------------------------------------
    # VISTA 2: DASHBOARD VISUAL DE RESULTADOS DEL ANÁLISIS DE VOZ
    # -------------------------------------------------------------------------
    def renderizar_vista_resultado(res: dict, reset_scroll: bool = True) -> None:
        estado_vista["modo"] = "resultado"
        estado_vista["ultimo_resultado"] = res
        _limpiar_dashboard(reset_scroll=reset_scroll)

        ancho_util = max(680, canvas.winfo_width() - 48)
        cid = int(res["cluster_id"])
        k_actual = int(res["k_elegido"])
        color_ganador = _color_cluster(cid)
        perfil = res["perfil_asignado"]

        # --- BLOQUE 1: TARJETA PRINCIPAL (HERO) DEL CLÚSTER ASIGNADO ---
        hero = tk.Frame(
            contenedor_dash,
            bg=TEMA_UI["bg_card_active"],
            highlightbackground=color_ganador,
            highlightcolor=color_ganador,
            highlightthickness=2,
        )
        hero.pack(fill="x", pady=(0, 12))

        tk.Frame(hero, bg=color_ganador, width=7).pack(side="left", fill="y")

        hero_body = tk.Frame(hero, bg=TEMA_UI["bg_card_active"], padx=16, pady=14)
        hero_body.pack(side="left", fill="both", expand=True)

        # Fila de píldoras de metadatos (archivo, duración, modo)
        meta_row = tk.Frame(hero_body, bg=TEMA_UI["bg_card_active"])
        meta_row.pack(fill="x", pady=(0, 8))

        icono_origen = "🎙" if res["es_grabacion_vivo"] else "📄"
        pills_meta = [
            f"{icono_origen} {res['archivo']} ({res['origen']})",
            f"⏱ {res['duracion_efectiva_s']} s efectivos",
            f"⚙ {'Modo Automático' if res['es_automatico'] else 'Modo Dinámico'} (k={k_actual})",
        ]
        for txt_p in pills_meta:
            tk.Label(
                meta_row,
                text=txt_p,
                font=(fuente_ui, 10),
                fg=TEMA_UI["text_secondary"],
                bg=TEMA_UI["bg_chip"],
                padx=9,
                pady=3,
            ).pack(side="left", padx=(0, 6))

        # Encabezado y título grande del clúster ganador
        tk.Label(
            hero_body,
            text=f"★ CLÚSTER ASIGNADO: CLÚSTER {cid}",
            font=(fuente_ui, 11, "bold"),
            fg=color_ganador,
            bg=TEMA_UI["bg_card_active"],
            anchor="w",
        ).pack(fill="x")

        titulo_hero = (
            perfil["titulo"] if perfil else f"Clúster {cid}"
        )
        tk.Label(
            hero_body,
            text=titulo_hero,
            font=(fuente_ui, 16, "bold"),
            fg="#ffffff",
            bg=TEMA_UI["bg_card_active"],
            anchor="w",
            justify="left",
            wraplength=ancho_util - 48,
        ).pack(fill="x", pady=(2, 6))

        if perfil:
            tk.Label(
                hero_body,
                text=perfil["descripcion"],
                font=(fuente_ui, 11),
                fg=TEMA_UI["text_secondary"],
                bg=TEMA_UI["bg_card_active"],
                anchor="w",
                justify="left",
                wraplength=ancho_util - 48,
            ).pack(fill="x", pady=(0, 10))

        # Caja "¿Por qué esta voz pertenece a este clúster?"
        if res["motivo"]:
            callout = tk.Frame(
                hero_body,
                bg=TEMA_UI["bg_callout"],
                highlightbackground=TEMA_UI["border"],
                highlightthickness=1,
            )
            callout.pack(fill="x")
            tk.Frame(callout, bg=color_ganador, width=4).pack(side="left", fill="y")
            callout_in = tk.Frame(callout, bg=TEMA_UI["bg_callout"], padx=12, pady=9)
            callout_in.pack(side="left", fill="both", expand=True)

            tk.Label(
                callout_in,
                text="¿Por qué esta voz pertenece a este clúster?",
                font=(fuente_ui, 11, "bold"),
                fg=TEMA_UI["text_primary"],
                bg=TEMA_UI["bg_callout"],
                anchor="w",
            ).pack(fill="x")
            tk.Label(
                callout_in,
                text=res["motivo"],
                font=(fuente_ui, 11),
                fg=TEMA_UI["text_secondary"],
                bg=TEMA_UI["bg_callout"],
                anchor="w",
                justify="left",
                wraplength=ancho_util - 72,
            ).pack(fill="x", pady=(2, 0))

        # --- BLOQUE 2: DIAGNÓSTICO ACÚSTICO EN LAS 5 DIMENSIONES VOCALES ---
        if res["detalle_dimensiones"]:
            card_dim = tk.Frame(
                contenedor_dash,
                bg=TEMA_UI["bg_card"],
                highlightbackground=TEMA_UI["border"],
                highlightthickness=1,
                padx=16,
                pady=12,
            )
            card_dim.pack(fill="x", pady=(0, 12))

            tk.Label(
                card_dim,
                text="Diagnóstico Acústico de la Voz (5 Dimensiones)",
                font=(fuente_ui, 13, "bold"),
                fg=TEMA_UI["text_primary"],
                bg=TEMA_UI["bg_card"],
                anchor="w",
            ).pack(fill="x", pady=(0, 8))

            tabla = tk.Frame(card_dim, bg=TEMA_UI["bg_card"])
            tabla.pack(fill="x")
            tabla.grid_columnconfigure(0, weight=2)
            tabla.grid_columnconfigure(1, weight=2)
            tabla.grid_columnconfigure(2, weight=3)
            tabla.grid_columnconfigure(3, weight=2)

            encabezados = [
                "DIMENSIÓN VOCAL",
                "NIVEL DETECTADO",
                "MEDICIÓN EN ESTA VOZ",
                f"PROMEDIO CLÚSTER {cid}",
            ]
            for col_i, h_txt in enumerate(encabezados):
                tk.Label(
                    tabla,
                    text=h_txt,
                    font=(fuente_ui, 9, "bold"),
                    fg=TEMA_UI["text_muted"],
                    bg=TEMA_UI["bg_chip"],
                    anchor="w",
                    padx=10,
                    pady=6,
                ).grid(row=0, column=col_i, sticky="ew", pady=(0, 2))

            iconos_dim = {
                "tono": "🎵",
                "timbre": "✨",
                "expresividad": "〰",
                "intensidad": "🔊",
                "articulacion": "🗣",
            }

            for idx_d, d_info in enumerate(res["detalle_dimensiones"], start=1):
                bg_fila = TEMA_UI["bg_card_alt"] if idx_d % 2 == 1 else TEMA_UI["bg_card"]
                icono = iconos_dim.get(d_info["clave"], "•")

                tk.Label(
                    tabla,
                    text=f"{icono}  {d_info['nombre']}",
                    font=(fuente_ui, 11, "bold"),
                    fg=TEMA_UI["text_primary"],
                    bg=bg_fila,
                    anchor="w",
                    padx=10,
                    pady=7,
                ).grid(row=idx_d, column=0, sticky="nsew")

                celda_badge = tk.Frame(tabla, bg=bg_fila, padx=10, pady=5)
                celda_badge.grid(row=idx_d, column=1, sticky="nsew")
                bg_b, fg_b = _colores_badge_z(float(d_info["z"]))
                tk.Label(
                    celda_badge,
                    text=d_info["nivel"],
                    font=(fuente_ui, 10, "bold"),
                    fg=fg_b,
                    bg=bg_b,
                    padx=8,
                    pady=2,
                ).pack(side="left")

                tk.Label(
                    tabla,
                    text=d_info["valor_audio"],
                    font=(fuente_ui, 11),
                    fg=TEMA_UI["text_secondary"],
                    bg=bg_fila,
                    anchor="w",
                    padx=10,
                    pady=7,
                ).grid(row=idx_d, column=2, sticky="nsew")

                tk.Label(
                    tabla,
                    text=d_info["ref_cluster"],
                    font=(fuente_ui, 10),
                    fg=TEMA_UI["text_muted"],
                    bg=bg_fila,
                    anchor="w",
                    padx=10,
                    pady=7,
                ).grid(row=idx_d, column=3, sticky="nsew")

        # --- BLOQUE 3: BARRAS VISUALES DE AFINIDAD Y DISTANCIA ---
        card_af = tk.Frame(
            contenedor_dash,
            bg=TEMA_UI["bg_card"],
            highlightbackground=TEMA_UI["border"],
            highlightthickness=1,
            padx=16,
            pady=12,
        )
        card_af.pack(fill="x", pady=(0, 14))

        tk.Label(
            card_af,
            text=f"Afinidad y Cercanía hacia los {k_actual} Clústeres",
            font=(fuente_ui, 13, "bold"),
            fg=TEMA_UI["text_primary"],
            bg=TEMA_UI["bg_card"],
            anchor="w",
        ).pack(fill="x", pady=(0, 8))

        max_af = max((it["afinidad_pct"] for it in res["afinidades_ordenadas"]), default=100.0)
        ancho_barra_max = 260

        for it in res["afinidades_ordenadas"]:
            c_i = int(it["cluster_id"])
            es_asig = bool(it["es_asignado"])
            col_i = _color_cluster(c_i)

            fila_af = tk.Frame(card_af, bg=TEMA_UI["bg_card"], pady=3)
            fila_af.pack(fill="x")

            peso_lbl = "bold" if es_asig else "normal"
            color_lbl = "#ffffff" if es_asig else TEMA_UI["text_secondary"]
            prefijo = "★ " if es_asig else "   "
            tk.Label(
                fila_af,
                text=f"{prefijo}Clúster {c_i} · {it['etiqueta_corta']}",
                font=(fuente_ui, 10, peso_lbl),
                fg=color_lbl,
                bg=TEMA_UI["bg_card"],
                width=38,
                anchor="w",
            ).pack(side="left")

            pista = tk.Canvas(
                fila_af,
                width=ancho_barra_max,
                height=14,
                bg=TEMA_UI["bg_chip"],
                highlightthickness=0,
                bd=0,
            )
            pista.pack(side="left", padx=10)
            largo = max(8, int((it["afinidad_pct"] / max(max_af, 1e-6)) * ancho_barra_max))
            pista.create_rectangle(0, 0, largo, 14, fill=col_i, width=0)

            tk.Label(
                fila_af,
                text=f"{it['afinidad_pct']:.1f}%   (distancia: {it['distancia']:.2f})",
                font=(fuente_ui, 10, peso_lbl),
                fg=col_i if es_asig else TEMA_UI["text_muted"],
                bg=TEMA_UI["bg_card"],
                anchor="w",
            ).pack(side="left")

        # --- BLOQUE 4: CUADRÍCULA DINÁMICA DE TARJETAS DE LOS k CLÚSTERES ---
        if res["perfiles_k"]:
            construir_seccion_tarjetas_clusters(
                contenedor_dash,
                res["perfiles_k"],
                k_actual,
                cluster_asignado=cid,
                mapa_afinidad=res["mapa_afinidad"],
            )

        # --- BLOQUE 5: NOTA DISCRETA DE VALIDACIÓN POST-HOC ---
        ph = res["posthoc"]
        if ph["acentos"] or ph["generos"]:
            card_ph = tk.Frame(
                contenedor_dash,
                bg=TEMA_UI["bg_chip"],
                highlightbackground=TEMA_UI["border"],
                highlightthickness=1,
                padx=14,
                pady=10,
            )
            card_ph.pack(fill="x", pady=(12, 4))

            tk.Label(
                card_ph,
                text=(
                    f"Referencia externa post-hoc del Clúster {cid} en el dataset "
                    "(solo informativa, NO usada por el modelo)"
                ),
                font=(fuente_ui, 10, "bold"),
                fg=TEMA_UI["text_muted"],
                bg=TEMA_UI["bg_chip"],
                anchor="w",
            ).pack(fill="x")

            partes_ph = []
            if ph["generos"]:
                partes_ph.append(f"Género en este grupo: {ph['generos']}")
            if ph["acentos"]:
                partes_ph.append(f"Acentos en este grupo: {ph['acentos']}")
            if ph["referencia_real"]:
                partes_ph.append(f"Etiqueta real del archivo: {ph['referencia_real']}")

            tk.Label(
                card_ph,
                text="   |   ".join(partes_ph),
                font=(fuente_ui, 10),
                fg=TEMA_UI["text_muted"],
                bg=TEMA_UI["bg_chip"],
                anchor="w",
                justify="left",
                wraplength=ancho_util - 36,
            ).pack(fill="x", pady=(3, 0))

    # -------------------------------------------------------------------------
    # ACCIONES Y EVENTOS (INCLUYE RECLASIFICACIÓN AUTOMÁTICA AL CAMBIAR k)
    # -------------------------------------------------------------------------
    def actualizar_etiqueta_modo(k_actual: int) -> None:
        if k_actual == mejor_k:
            lbl_modo.config(text=f"(Modo Automático: k={mejor_k} óptimo por Silueta)")
        else:
            lbl_modo.config(text=f"(Modo Dinámico: k={k_actual} elegido; óptimo={mejor_k})")

    def mostrar_solo_catalogo():
        k_actual = int(var_k.get())
        actualizar_etiqueta_modo(k_actual)
        renderizar_vista_catalogo(k_actual, reset_scroll=True)

    def ejecutar_prueba(silencioso_si_vacio: bool = False):
        ruta_str = var_ruta.get().strip()
        k_actual = int(var_k.get())
        actualizar_etiqueta_modo(k_actual)

        if not ruta_str:
            if not silencioso_si_vacio:
                messagebox.showwarning(
                    "Falta audio",
                    "Primero graba tu voz con el micrófono o selecciona un archivo .wav.",
                )
            else:
                renderizar_vista_catalogo(k_actual, reset_scroll=True)
            return

        ruta_obj = Path(ruta_str)
        if not ruta_obj.exists():
            if not silencioso_si_vacio:
                messagebox.showerror("Archivo no encontrado", f"No existe: {ruta_obj}")
            else:
                renderizar_vista_catalogo(k_actual, reset_scroll=True)
            return

        try:
            feats = obtener_feats_con_cache(ruta_obj)
            res = evaluar_audio_estructurado(
                ruta_obj,
                paquete,
                k_actual,
                df_cache,
                df_meta,
                feats_precalculadas=feats,
            )
            renderizar_vista_resultado(res, reset_scroll=True)
        except Exception as exc:
            messagebox.showerror("Error en el análisis", str(exc))

    def al_cambiar_k(*_args):
        k_actual = int(var_k.get())
        actualizar_etiqueta_modo(k_actual)
        ruta_str = var_ruta.get().strip()
        if ruta_str and Path(ruta_str).exists():
            # Reclasifica inmediatamente el audio actual con el nuevo número de clústeres
            ejecutar_prueba(silencioso_si_vacio=True)
        else:
            renderizar_vista_catalogo(k_actual, reset_scroll=True)

    combo_k.bind("<<ComboboxSelected>>", al_cambiar_k)
    ttk.Button(
        frame_opts,
        text="Ver tarjetas de los k clústeres",
        command=mostrar_solo_catalogo,
    ).pack(side="left")

    def finalizar_grabacion_y_analizar():
        btn_grabar.config(text="🎙 Grabar voz")
        var_nivel.set(0.0)
        try:
            ruta_grabada = grabador.detener_y_guardar(CARPETA_GRABACIONES)
            var_ruta.set(str(ruta_grabada))
            var_estado_mic.set(f"Guardado: {ruta_grabada.name}")
            ejecutar_prueba()
        except Exception as exc:
            var_estado_mic.set("Grabación descartada")
            messagebox.showwarning("Grabación no válida", str(exc))

    def actualizar_indicador_grabacion():
        if not grabador.grabando:
            return
        dur, nivel = grabador.estado_actual()
        var_nivel.set(nivel)
        var_estado_mic.set(f"🔴 Grabando... {dur:.1f} s / {int(MAX_GRABACION_S)} s")
        if dur >= MAX_GRABACION_S:
            finalizar_grabacion_y_analizar()
            return
        root.after(100, actualizar_indicador_grabacion)

    def alternar_grabacion():
        if not grabador.grabando:
            reproductor.detener()
            dev_idx = mapa_mics.get(var_mic.get(), None)
            try:
                grabador.iniciar(device=dev_idx)
            except Exception as exc:
                messagebox.showerror("No se pudo iniciar el micrófono", str(exc))
                return
            btn_grabar.config(text="⏹ Detener y analizar")
            var_estado_mic.set("🔴 Grabando... 0.0 s — habla ahora")
            root.after(100, actualizar_indicador_grabacion)
        else:
            finalizar_grabacion_y_analizar()

    btn_grabar.config(command=alternar_grabacion)

    # --- Barra inferior de acciones ---
    frame_btns = ttk.Frame(root, padding=(12, 6))
    frame_btns.pack(fill="x")
    ttk.Button(frame_btns, text="Analizar audio actual", command=ejecutar_prueba).pack(
        side="left", padx=4
    )
    ttk.Button(
        frame_btns,
        text="Abrir mapa PCA 2D",
        command=lambda: abrir_archivo_so(RUTA_PLOT_PRUEBA),
    ).pack(side="left", padx=4)
    ttk.Button(
        frame_btns,
        text="Abrir carpeta de grabaciones",
        command=lambda: (
            CARPETA_GRABACIONES.mkdir(parents=True, exist_ok=True),
            abrir_archivo_so(CARPETA_GRABACIONES),
        ),
    ).pack(side="right", padx=4)
    ttk.Button(
        frame_btns,
        text="Abrir carpeta de gráficas",
        command=lambda: abrir_archivo_so(CARPETA_RESULTADOS),
    ).pack(side="right", padx=4)

    def al_cerrar():
        grabador.cancelar()
        reproductor.detener()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", al_cerrar)
    renderizar_vista_catalogo(mejor_k, reset_scroll=True)
    root.mainloop()


def grabar_desde_cli(segundos: float) -> Path:
    if segundos < MIN_GRABACION_S or segundos > 30.0:
        raise ValueError(f"Indica una duración entre {MIN_GRABACION_S} y 30 segundos.")
    grabador = GrabadorMicrofono(sr=SR_OBJETIVO)
    print(f"[MICRÓFONO] Grabando durante {segundos:.1f} segundos... ¡Habla ahora!")
    grabador.iniciar()
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < segundos:
            time.sleep(0.1)
    finally:
        ruta = grabador.detener_y_guardar(CARPETA_GRABACIONES)
    print(f"[OK] Grabación guardada en: {ruta}\n")
    return ruta


def main():
    parser = argparse.ArgumentParser(
        description="Prueba de inferencia, grabación en vivo e interpretación semántica del modelo no supervisado."
    )
    parser.add_argument(
        "audio",
        nargs="?",
        help="Ruta al archivo .wav a evaluar (opcional; si se omite abre la GUI).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Número de clústeres k a usar (por defecto el óptimo automático).",
    )
    parser.add_argument(
        "--grabar",
        type=float,
        default=None,
        metavar="SEGUNDOS",
        help="Graba voz desde el micrófono durante N segundos y la clasifica de inmediato.",
    )
    parser.add_argument(
        "--listar-clusters",
        action="store_true",
        help="Muestra en consola el significado acústico de los clústeres del valor k indicado.",
    )
    args = parser.parse_args()

    paquete, df_cache, df_meta = cargar_recursos()
    k_usar = args.k if args.k is not None else int(paquete["mejor_k"])
    if k_usar not in paquete["kmeans_por_k"]:
        raise ValueError(
            f"k={k_usar} no disponible. Valores válidos: {sorted(paquete['kmeans_por_k'].keys())}"
        )

    if args.listar_clusters:
        perfiles_k = paquete.get("significados_por_k", {}).get(k_usar, {})
        print(formatear_catalogo_clusters(perfiles_k, k_usar, int(paquete["mejor_k"])))
        if not args.audio and args.grabar is None:
            return
        print("\n" + "=" * 72 + "\n")

    if args.grabar is not None:
        ruta_grabada = grabar_desde_cli(args.grabar)
        print(predecir_audio(ruta_grabada, paquete, k_usar, df_cache, df_meta))
    elif args.audio:
        print(predecir_audio(Path(args.audio), paquete, k_usar, df_cache, df_meta))
    else:
        lanzar_gui(paquete, df_cache, df_meta)


if __name__ == "__main__":
    main()

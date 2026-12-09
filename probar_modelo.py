import argparse
import platform
import subprocess
from pathlib import Path

import joblib
try:
    import librosa
except ImportError:
    librosa = None
import matplotlib
import numpy as np
import pandas as pd

from interpretar_clusters import (
    explicar_audio_clasificado,
    formatear_catalogo_clusters,
    obtener_o_calcular_significados,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
CARPETA_RESULTADOS = BASE_DIR / "resultados_no_supervisado"
RUTA_MODELO = CARPETA_RESULTADOS / "modelo_no_supervisado.joblib"
CSV_CACHE = CARPETA_RESULTADOS / "cache_caracteristicas.csv"
CSV_META = BASE_DIR / "dataset_no_supervisado" / "metadata_referencia.csv"
RUTA_PLOT_PRUEBA = CARPETA_RESULTADOS / "prueba_ultimo_audio.png"

SR_OBJETIVO = 16000


def extraer_vector_audio(ruta_audio: Path, df_cache: pd.DataFrame | None = None) -> dict:
    if librosa is None:
        if df_cache is not None and "archivo" in df_cache.columns:
            coincidencia = df_cache[df_cache["archivo"] == ruta_audio.name]
            if not coincidencia.empty and ruta_audio.exists():
                return coincidencia.iloc[0].to_dict()
        raise ImportError(
            "Se requiere 'librosa' para analizar archivos de audio nuevos. "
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
    return paquete, df_cache, df_meta


def predecir_audio(ruta_audio: Path, paquete: dict, k_elegido: int, df_cache, df_meta) -> str:
    if not ruta_audio.exists():
        raise FileNotFoundError(f"No existe el archivo de audio: {ruta_audio}")

    feats = extraer_vector_audio(ruta_audio, df_cache=df_cache)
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
    modo_txt = (
        f"Automático (k={k_elegido}, óptimo por Coeficiente de Silueta)"
        if k_elegido == mejor_k
        else f"Dinámico / Manual (k={k_elegido} elegido por el usuario; óptimo automático = {mejor_k})"
    )

    perfiles_k = paquete.get("significados_por_k", {}).get(k_elegido, {})
    stats_globales = paquete.get("stats_globales_perfil", {})
    perfil_asignado = perfiles_k.get(cluster_id)

    lineas = [
        f"Archivo analizado: {ruta_audio.name}",
        f"Duración efectiva (sin silencios): {feats['duracion_efectiva_s']} s",
        f"Modo de agrupamiento: {modo_txt}",
        "",
    ]

    if perfil_asignado:
        lineas.extend([
            f">>> CLÚSTER ASIGNADO: Clúster {cluster_id} — {perfil_asignado['titulo']}",
            f"    Significado del grupo: {perfil_asignado['descripcion']}",
            "",
        ])
        if stats_globales:
            explicacion = explicar_audio_clasificado(
                feats_audio=feats,
                cluster_id=cluster_id,
                segundo_cluster_id=segundo_cluster_id,
                perfiles_k=perfiles_k,
                stats_globales=stats_globales,
            )
            lineas.extend([
                "--- ¿Por qué este audio pertenece a este clúster? ---",
                f"  {explicacion['motivo']}",
                "",
                "--- Diagnóstico acústico del audio (5 dimensiones vocales) ---",
                *explicacion["lineas_dimensiones"],
            ])
    else:
        lineas.append(f">>> CLÚSTER ASIGNADO: Clúster {cluster_id}")

    lineas.extend([
        "",
        "--- Distancia y afinidad hacia todos los clústeres ---",
    ])
    for idx in orden_cercania:
        idx_int = int(idx)
        marca = "  <-- ASIGNADO" if idx_int == cluster_id else ""
        etiqueta_cl = (
            f" [{perfiles_k[idx_int]['etiqueta_corta']}]"
            if idx_int in perfiles_k
            else ""
        )
        lineas.append(
            f"  Clúster {idx_int}{etiqueta_cl}: "
            f"distancia = {distancias[idx_int]:.3f} | afinidad = {afinidades[idx_int]:.1f}%{marca}"
        )

    # Comparación contra el corpus entrenado y generación de gráfica PCA 2D
    if df_cache is not None:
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

            lineas.append("")
            lineas.append(f"--- Nota de validación externa post-hoc del Clúster {cluster_id} (no usada al clasificar) ---")
            if col_acento in sub_meta.columns:
                dist_ac = (sub_meta[col_acento].value_counts(normalize=True) * 100).round(1)
                lineas.append("  Acentos en este grupo: " + ", ".join(f"{k}: {v}%" for k, v in dist_ac.items()))
            if col_genero in sub_meta.columns:
                dist_gen = (sub_meta[col_genero].value_counts(normalize=True) * 100).round(1)
                lineas.append("  Género en este grupo:  " + ", ".join(f"{k}: {v}%" for k, v in dist_gen.items()))

            fila_real = df_meta[df_meta["archivo"] == ruta_audio.name]
            if not fila_real.empty:
                r = fila_real.iloc[0]
                ac_real = r.get("nationality_ref", r.get("acento_ref", "-"))
                gen_real = r.get("gender_ref", r.get("genero_ref", "-"))
                lineas.append(f"  [Referencia real del archivo en dataset]: acento={ac_real}, género={gen_real}")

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
        lineas.append(f"\n[Gráfica guardada en]: {RUTA_PLOT_PRUEBA}")

    return "\n".join(lineas)


def abrir_archivo_so(ruta: Path) -> None:
    if not ruta.exists():
        try:
            from tkinter import messagebox
            messagebox.showinfo("Sin gráfico", "Primero analiza un archivo de audio.")
        except ImportError:
            print("[AVISO] Primero analiza un archivo de audio.")
        return
    sistema = platform.system()
    if sistema == "Darwin":
        subprocess.Popen(["open", str(ruta)])
    elif sistema == "Windows":
        subprocess.Popen(["start", str(ruta)], shell=True)
    else:
        subprocess.Popen(["xdg-open", str(ruta)])


def lanzar_gui(paquete: dict, df_cache, df_meta) -> None:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
    except ImportError as exc:
        raise RuntimeError(
            "Tu instalación actual de Python no incluye soporte gráfico Tkinter (_tkinter).\n"
            "• En macOS (Homebrew) actívalo con: brew install python-tk@3.10\n"
            "• O evalúa audios directamente desde la terminal con:\n"
            "    python3 probar_modelo.py dataset_no_supervisado/audios/audio_00001.wav\n"
            "    python3 probar_modelo.py dataset_no_supervisado/audios/audio_00001.wav --k 4"
        ) from exc

    root = tk.Tk()
    root.title("Prueba del Agente No Supervisado — Clasificación e Interpretación Vocal")
    root.geometry("860x640")

    ks_disponibles = sorted(paquete["kmeans_por_k"].keys())
    mejor_k = int(paquete["mejor_k"])
    var_k = tk.IntVar(value=mejor_k)
    var_ruta = tk.StringVar(value="")

    frame_top = ttk.Frame(root, padding=12)
    frame_top.pack(fill="x")

    ttk.Label(frame_top, text="Archivo de audio (.wav):").grid(row=0, column=0, sticky="w")
    ttk.Entry(frame_top, textvariable=var_ruta, width=64).grid(row=0, column=1, padx=6)

    def elegir_audio():
        inicial = str(BASE_DIR / "dataset_no_supervisado" / "audios")
        ruta = filedialog.askopenfilename(
            initialdir=inicial if Path(inicial).exists() else str(BASE_DIR),
            title="Seleccionar archivo WAV",
            filetypes=[("Audio WAV", "*.wav"), ("Todos los archivos", "*.*")],
        )
        if ruta:
            var_ruta.set(ruta)

    ttk.Button(frame_top, text="Examinar...", command=elegir_audio).grid(row=0, column=2)

    frame_opts = ttk.Frame(root, padding=(12, 4))
    frame_opts.pack(fill="x")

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
        text=f"(Automático: k={mejor_k} óptimo por Silueta)",
    )
    lbl_modo.pack(side="left", padx=(0, 12))

    txt_salida = tk.Text(root, wrap="word", font=("Menlo", 11), padx=10, pady=10)
    txt_salida.pack(fill="both", expand=True, padx=12, pady=8)

    def mostrar_catalogo_k(*_args):
        k_actual = int(var_k.get())
        if k_actual == mejor_k:
            lbl_modo.config(text=f"(Modo Automático: k={mejor_k} óptimo por Silueta)")
        else:
            lbl_modo.config(text=f"(Modo Dinámico: k={k_actual} elegido; óptimo={mejor_k})")

        perfiles_k = paquete.get("significados_por_k", {}).get(k_actual, {})
        if perfiles_k:
            catalogo = formatear_catalogo_clusters(perfiles_k, k_actual, mejor_k)
            txt_salida.delete("1.0", "end")
            txt_salida.insert(
                "end",
                catalogo + "\n\nSelecciona un archivo .wav y pulsa 'Analizar audio' para clasificarlo.",
            )

    combo_k.bind("<<ComboboxSelected>>", mostrar_catalogo_k)
    ttk.Button(
        frame_opts,
        text="Ver significado de los k clústeres",
        command=mostrar_catalogo_k,
    ).pack(side="left")

    def ejecutar_prueba():
        ruta_str = var_ruta.get().strip()
        if not ruta_str:
            messagebox.showwarning("Falta audio", "Selecciona primero un archivo de audio .wav.")
            return
        txt_salida.delete("1.0", "end")
        txt_salida.insert("end", "Extrayendo características acústicas e interpretando clúster...\n")
        root.update_idletasks()
        try:
            reporte = predecir_audio(Path(ruta_str), paquete, int(var_k.get()), df_cache, df_meta)
            txt_salida.delete("1.0", "end")
            txt_salida.insert("end", reporte)
        except Exception as exc:
            messagebox.showerror("Error en la prueba", str(exc))

    frame_btns = ttk.Frame(root, padding=(12, 6))
    frame_btns.pack(fill="x")
    ttk.Button(frame_btns, text="Analizar audio", command=ejecutar_prueba).pack(side="left", padx=4)
    ttk.Button(
        frame_btns,
        text="Abrir mapa PCA 2D",
        command=lambda: abrir_archivo_so(RUTA_PLOT_PRUEBA),
    ).pack(side="left", padx=4)
    ttk.Button(
        frame_btns,
        text="Abrir carpeta de gráficas",
        command=lambda: abrir_archivo_so(CARPETA_RESULTADOS),
    ).pack(side="right", padx=4)

    mostrar_catalogo_k()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(
        description="Prueba de inferencia e interpretación semántica para el modelo no supervisado."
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
        if not args.audio:
            return
        print("\n" + "=" * 72 + "\n")

    if args.audio:
        print(predecir_audio(Path(args.audio), paquete, k_usar, df_cache, df_meta))
    else:
        lanzar_gui(paquete, df_cache, df_meta)


if __name__ == "__main__":
    main()

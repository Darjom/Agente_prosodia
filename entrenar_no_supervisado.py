import os
import time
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
    formatear_catalogo_clusters,
    generar_significados_todos_k,
)
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.metrics.cluster import contingency_matrix
from sklearn.preprocessing import StandardScaler

# Backend sin ventana para guardar gráficas sin bloquear la terminal en macOS
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# CONFIGURACIÓN GENERAL
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
CARPETA_AUDIOS = BASE_DIR / "dataset_no_supervisado" / "audios"
CSV_META = BASE_DIR / "dataset_no_supervisado" / "metadata_referencia.csv"
CARPETA_SALIDA = BASE_DIR / "resultados_no_supervisado"
CSV_CACHE = CARPETA_SALIDA / "cache_caracteristicas.csv"

SR_OBJETIVO = 16000
K_MIN = 2
K_MAX = 8
VARIANZA_PCA = 0.90
SEMILLA = 42


# =============================================================================
# 1. EXTRACCIÓN DE VECTORES ACÚSTICOS GLOBALES
# =============================================================================
def extraer_vector_audio(ruta_audio: Path) -> dict | None:
    if librosa is None:
        raise ImportError(
            "Se requiere 'librosa' para extraer vectores desde archivos .wav. "
            "Instala las dependencias con: pip install -r requirements.txt"
        )
    try:
        y, sr = librosa.load(str(ruta_audio), sr=SR_OBJETIVO, mono=True)
        y, _ = librosa.effects.trim(y, top_db=25)
        if len(y) < int(SR_OBJETIVO * 0.5):
            return None

        # Normalización de pico para reducir sesgo por ganancia de micrófono
        pico = float(np.max(np.abs(y)))
        if pico > 0:
            y = y / pico

        # 1) Frecuencia fundamental (F0 / pitch) con pYIN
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

        # 2) Contorno de intensidad (RMS) y tasa de cruces por cero (ZCR)
        rms = librosa.feature.rms(y=y)[0]
        zcr = librosa.feature.zero_crossing_rate(y=y)[0]

        # 3) Descriptores espectrales
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]

        # 4) 13 coeficientes MFCC y sus derivadas (delta-MFCC)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        if mfccs.shape[1] < 9:
            return None
        delta_mfccs = librosa.feature.delta(mfccs)

        feats = {
            "archivo": ruta_audio.name,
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
    except Exception as exc:
        print(f"[AVISO] Error procesando {ruta_audio.name}: {exc}")
        return None


def cargar_o_extraer_caracteristicas() -> pd.DataFrame:
    if CSV_CACHE.exists():
        print(f"[CACHÉ] Cargando características existentes desde {CSV_CACHE.name}")
        return pd.read_csv(CSV_CACHE)

    archivos = sorted(CARPETA_AUDIOS.glob("*.wav"))
    if not archivos:
        raise FileNotFoundError(
            f"No se encontraron archivos .wav en {CARPETA_AUDIOS}"
        )

    n_nucleos = os.cpu_count() or 4
    print(
        f"[EXTRACCIÓN] Procesando {len(archivos)} audios en paralelo "
        f"usando {n_nucleos} núcleos de CPU..."
    )
    t0 = time.perf_counter()
    resultados = Parallel(n_jobs=-1, backend="loky", verbose=5)(
        delayed(extraer_vector_audio)(ruta) for ruta in archivos
    )
    registros = [r for r in resultados if r is not None]
    df_feat = pd.DataFrame(registros).sort_values("archivo").reset_index(drop=True)
    df_feat.to_csv(CSV_CACHE, index=False)
    print(
        f"[OK] {len(df_feat)} vectores ({df_feat.shape[1] - 1} variables) "
        f"extraídos en {time.perf_counter() - t0:.1f} s y guardados en caché."
    )
    return df_feat


# =============================================================================
# 2. MÉTRICAS EXTERNAS POST-HOC (ACIERTO HÚNGARO Y PUREZA SIN ENTRENAR CON ETIQUETAS)
# =============================================================================
def evaluar_correspondencia_externa(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    cm = contingency_matrix(y_true, y_pred)
    total = float(np.sum(cm))

    # Pureza (%): suma del grupo mayoritario en cada clúster
    pureza_pct = float(np.sum(np.max(cm, axis=0)) / total * 100.0)

    # Acierto óptimo 1 a 1 mediante algoritmo húngaro (linear_sum_assignment)
    filas, cols = linear_sum_assignment(-cm)
    acierto_hungaro_pct = float(cm[filas, cols].sum() / total * 100.0)

    ari = float(adjusted_rand_score(y_true, y_pred))
    nmi = float(normalized_mutual_info_score(y_true, y_pred))

    return {
        "acierto_hungaro_pct": acierto_hungaro_pct,
        "pureza_pct": pureza_pct,
        "ari": ari,
        "nmi": nmi,
        "matriz": cm,
        "filas_opt": filas,
        "cols_opt": cols,
    }


# =============================================================================
# 3. GENERACIÓN DE GRÁFICAS DE RENDIMIENTO Y PORCENTAJE DE ACIERTO
# =============================================================================
def graficar_varianza_pca(pca_full: PCA, n_comp_sel: int) -> None:
    var_ind = pca_full.explained_variance_ratio_ * 100.0
    var_acum = np.cumsum(var_ind)
    comps = np.arange(1, len(var_ind) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(comps, var_ind, alpha=0.55, label="Varianza individual (%)")
    ax.plot(comps, var_acum, "o-", color="#d62728", linewidth=2, label="Varianza acumulada (%)")
    ax.axhline(VARIANZA_PCA * 100, color="#2ca02c", linestyle="--", label=f"Umbral {int(VARIANZA_PCA*100)}%")
    ax.axvline(n_comp_sel, color="#1f77b4", linestyle=":", label=f"{n_comp_sel} componentes seleccionados")
    ax.set_title("Análisis de Componentes Principales (PCA): Varianza Explicada")
    ax.set_xlabel("Componente Principal")
    ax.set_ylabel("Porcentaje de Varianza (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3)
    ax.legend(loc="center right")
    plt.tight_layout()
    plt.savefig(CARPETA_SALIDA / "01_varianza_pca.png", dpi=150)
    plt.close()


def graficar_rendimiento_interno(df_metricas: pd.DataFrame) -> None:
    km = df_metricas[df_metricas["algoritmo"] == "K-Means"]
    ag = df_metricas[df_metricas["algoritmo"] == "Jerarquico_Ward"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # 1) Método del codo (Inercia K-Means)
    axes[0, 0].plot(km["k"], km["inercia"], "o-", color="#1f77b4", linewidth=2)
    axes[0, 0].set_title("Método del Codo (Inercia - K-Means)")
    axes[0, 0].set_xlabel("Número de clústeres (k)")
    axes[0, 0].set_ylabel("Inercia (SSE)")
    axes[0, 0].grid(alpha=0.3)

    # 2) Coeficiente de Silueta (más alto es mejor)
    axes[0, 1].plot(km["k"], km["silhouette"], "o-", label="K-Means", linewidth=2)
    axes[0, 1].plot(ag["k"], ag["silhouette"], "s--", label="Jerárquico (Ward)", linewidth=2)
    axes[0, 1].set_title("Coeficiente de Silueta (↑ mejor)")
    axes[0, 1].set_xlabel("Número de clústeres (k)")
    axes[0, 1].set_ylabel("Silhouette Score")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # 3) Índice de Davies-Bouldin (más bajo es mejor)
    axes[1, 0].plot(km["k"], km["davies_bouldin"], "o-", label="K-Means", linewidth=2)
    axes[1, 0].plot(ag["k"], ag["davies_bouldin"], "s--", label="Jerárquico (Ward)", linewidth=2)
    axes[1, 0].set_title("Índice de Davies-Bouldin (↓ mejor)")
    axes[1, 0].set_xlabel("Número de clústeres (k)")
    axes[1, 0].set_ylabel("Davies-Bouldin")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # 4) Índice de Calinski-Harabasz (más alto es mejor)
    axes[1, 1].plot(km["k"], km["calinski_harabasz"], "o-", label="K-Means", linewidth=2)
    axes[1, 1].plot(ag["k"], ag["calinski_harabasz"], "s--", label="Jerárquico (Ward)", linewidth=2)
    axes[1, 1].set_title("Índice de Calinski-Harabasz (↑ mejor)")
    axes[1, 1].set_xlabel("Número de clústeres (k)")
    axes[1, 1].set_ylabel("Calinski-Harabasz")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle("Rendimiento Interno del Agrupamiento No Supervisado", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(CARPETA_SALIDA / "02_rendimiento_metricas_internas.png", dpi=150)
    plt.close()


def graficar_silueta_y_pca2d(
    X_pca: np.ndarray,
    X_2d: np.ndarray,
    labels: np.ndarray,
    k: int,
    nombre_archivo: str,
    titulo_extra: str,
    perfiles_k: dict[int, dict] | None = None,
) -> None:
    sil_avg = silhouette_score(X_pca, labels)
    sil_vals = silhouette_samples(X_pca, labels)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Panel izquierdo: diagrama de silueta por muestra
    y_lower = 10
    for i in range(k):
        vals_i = np.sort(sil_vals[labels == i])
        size_i = vals_i.shape[0]
        y_upper = y_lower + size_i
        color = plt.cm.tab10(i % 10)
        ax1.fill_betweenx(np.arange(y_lower, y_upper), 0, vals_i, facecolor=color, edgecolor=color, alpha=0.75)
        ax1.text(-0.05, y_lower + 0.5 * size_i, f"C{i}", fontsize=9, fontweight="bold")
        y_lower = y_upper + 10

    ax1.axvline(x=sil_avg, color="red", linestyle="--", label=f"Promedio = {sil_avg:.3f}")
    ax1.set_title(f"Perfil de Silueta por Clúster (k={k})")
    ax1.set_xlabel("Valor del coeficiente de silueta")
    ax1.set_ylabel("Clúster")
    ax1.set_yticks([])
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.25)

    # Panel derecho: proyección PCA 2D
    for i in range(k):
        mask = labels == i
        color = plt.cm.tab10(i % 10)
        if perfiles_k and i in perfiles_k:
            etiqueta_leg = f"C{i}: {perfiles_k[i]['etiqueta_corta']} (n={mask.sum()})"
        else:
            etiqueta_leg = f"Clúster {i} (n={mask.sum()})"
        ax2.scatter(X_2d[mask, 0], X_2d[mask, 1], s=18, alpha=0.75, color=color, label=etiqueta_leg)
        cx, cy = X_2d[mask, 0].mean(), X_2d[mask, 1].mean()
        ax2.scatter(cx, cy, marker="X", s=160, color="black", edgecolor="white", linewidth=1.2)

    ax2.set_title(f"Proyección PCA 2D ({titulo_extra})")
    ax2.set_xlabel("Componente Principal 1")
    ax2.set_ylabel("Componente Principal 2")
    ax2.legend(fontsize=8, loc="best")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(CARPETA_SALIDA / nombre_archivo, dpi=150)
    plt.close()


def graficar_dendrograma(X_pca: np.ndarray) -> None:
    Z = linkage(X_pca, method="ward")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=45, leaf_font_size=9, ax=ax)
    ax.set_title("Dendrograma de Clusterización Jerárquica Aglomerativa (Enlace de Ward)")
    ax.set_xlabel("Conglomerados fusionados (últimos 30 nodos)")
    ax.set_ylabel("Distancia euclidiana (Ward)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(CARPETA_SALIDA / "04_dendrograma_ward.png", dpi=150)
    plt.close()


def graficar_porcentaje_acierto_externo(df_ext: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    objetivos = df_ext["referencia"].unique()
    for ax, ref in zip(axes, objetivos):
        sub = df_ext[df_ext["referencia"] == ref]
        etiquetas = [f"{r['algoritmo']}\n(k={int(r['k'])})" for _, r in sub.iterrows()]
        x = np.arange(len(etiquetas))
        ancho = 0.35

        b1 = ax.bar(x - ancho / 2, sub["acierto_hungaro_pct"], ancho, label="Acierto óptimo 1-a-1 (%)", color="#1f77b4")
        b2 = ax.bar(x + ancho / 2, sub["pureza_pct"], ancho, label="Pureza de clústeres (%)", color="#ff7f0e")

        for barra in list(b1) + list(b2):
            h = barra.get_height()
            ax.text(barra.get_x() + barra.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        ax.set_title(f"Correspondencia Post-Hoc vs. {ref}")
        ax.set_xticks(x)
        ax.set_xticklabels(etiquetas, fontsize=8.5)
        ax.set_ylabel("Porcentaje (%)")
        ax.set_ylim(0, 108)
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Porcentaje de Acierto y Pureza Post-Hoc (Etiquetas NO usadas en el entrenamiento)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(CARPETA_SALIDA / "05_porcentaje_acierto_externo.png", dpi=150)
    plt.close()


def graficar_matrices_correspondencia(matrices_info: list[dict]) -> None:
    n = len(matrices_info)
    fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 5.2))
    if n == 1:
        axes = [axes]

    for ax, info in zip(axes, matrices_info):
        cm = info["cm"]
        clases = info["clases"]
        cols_ord = info["cols_ord"]
        cm_ord = cm[:, cols_ord]
        pct = cm_ord / cm_ord.sum(axis=1, keepdims=True) * 100.0

        im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        ax.set_title(f"{info['titulo']}\nAcierto 1-a-1: {info['acierto']:.1f}% | Pureza: {info['pureza']:.1f}%", fontsize=10.5)
        ax.set_xlabel("Clúster asignado (ordenado por correspondencia óptima)")
        ax.set_ylabel("Etiqueta real de referencia")
        ax.set_xticks(np.arange(len(cols_ord)))
        ax.set_xticklabels([f"C{c}" for c in cols_ord])
        ax.set_yticks(np.arange(len(clases)))
        ax.set_yticklabels(clases)

        for i in range(cm_ord.shape[0]):
            for j in range(cm_ord.shape[1]):
                val_pct = pct[i, j]
                val_cnt = cm_ord[i, j]
                color_txt = "white" if val_pct > 55 else "black"
                ax.text(j, i, f"{val_cnt}\n({val_pct:.1f}%)", ha="center", va="center", color=color_txt, fontsize=9)

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% por clase real")

    plt.tight_layout()
    plt.savefig(CARPETA_SALIDA / "06_matriz_correspondencia.png", dpi=150)
    plt.close()


# =============================================================================
# 4. PIPELINE PRINCIPAL DE ENTRENAMIENTO Y EVALUACIÓN
# =============================================================================
def main() -> None:
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    df_feat = cargar_o_extraer_caracteristicas()

    cols_num = [c for c in df_feat.columns if c not in ("archivo", "duracion_efectiva_s")]
    X_raw = df_feat[cols_num].values

    # Imputación + Estandarización (sin etiquetas)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(imputer.fit_transform(X_raw))

    # PCA completo para curva de varianza + PCA seleccionado (90%) + PCA 2D
    pca_full = PCA(random_state=SEMILLA).fit(X_scaled)
    pca = PCA(n_components=VARIANZA_PCA, random_state=SEMILLA)
    X_pca = pca.fit_transform(X_scaled)
    pca_2d = PCA(n_components=2, random_state=SEMILLA)
    X_2d = pca_2d.fit_transform(X_scaled)

    print(
        f"[PCA] {X_scaled.shape[1]} variables -> {X_pca.shape[1]} componentes "
        f"({pca.explained_variance_ratio_.sum()*100:.2f}% de varianza explicada)."
    )
    graficar_varianza_pca(pca_full, X_pca.shape[1])

    # Barrido de k en K-Means y Clusterización Jerárquica (Ward)
    filas_metricas = []
    etiquetas_km = {}
    etiquetas_agg = {}
    modelos_km = {}

    for k in range(K_MIN, K_MAX + 1):
        # K-Means
        km = KMeans(n_clusters=k, n_init=20, random_state=SEMILLA)
        lbl_km = km.fit_predict(X_pca)
        etiquetas_km[k] = lbl_km
        modelos_km[k] = km
        filas_metricas.append({
            "algoritmo": "K-Means",
            "k": k,
            "silhouette": silhouette_score(X_pca, lbl_km),
            "davies_bouldin": davies_bouldin_score(X_pca, lbl_km),
            "calinski_harabasz": calinski_harabasz_score(X_pca, lbl_km),
            "inercia": km.inertia_,
        })

        # Clusterización Jerárquica Aglomerativa (Ward)
        agg = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
        lbl_agg = agg.fit_predict(X_pca)
        etiquetas_agg[k] = lbl_agg
        filas_metricas.append({
            "algoritmo": "Jerarquico_Ward",
            "k": k,
            "silhouette": silhouette_score(X_pca, lbl_agg),
            "davies_bouldin": davies_bouldin_score(X_pca, lbl_agg),
            "calinski_harabasz": calinski_harabasz_score(X_pca, lbl_agg),
            "inercia": np.nan,
        })

    df_metricas = pd.DataFrame(filas_metricas)
    df_metricas.to_csv(CARPETA_SALIDA / "metricas_internas.csv", index=False)
    print("\n=== MÉTRICAS INTERNAS (SIN ETIQUETAS) ===")
    print(df_metricas.sort_values("silhouette", ascending=False).to_string(index=False))

    # Gráficas de rendimiento interno y dendrograma
    graficar_rendimiento_interno(df_metricas)
    graficar_dendrograma(X_pca)

    # Mejor K-Means según Coeficiente de Silueta
    mejor_km_row = df_metricas[df_metricas["algoritmo"] == "K-Means"].sort_values("silhouette", ascending=False).iloc[0]
    mejor_k = int(mejor_km_row["k"])
    modelo_km_optimo = modelos_km[mejor_k]
    lbl_optimo = etiquetas_km[mejor_k]

    # Interpretación semántica automática para todos los valores de k entrenados
    significados_por_k, stats_globales_perfil, df_significados = generar_significados_todos_k(
        df_feat, etiquetas_km
    )
    df_significados.to_csv(CARPETA_SALIDA / "significado_clusters_por_k.csv", index=False)

    graficar_silueta_y_pca2d(
        X_pca, X_2d, lbl_optimo, mejor_k,
        nombre_archivo="03_silueta_y_pca2d_optimo.png",
        titulo_extra=f"K-Means óptimo k={mejor_k}",
        perfiles_k=significados_por_k.get(mejor_k),
    )

    # Perfil acústico descriptivo por clúster
    df_perfil = df_feat.copy()
    df_perfil["cluster_optimo"] = lbl_optimo
    cols_resumen = ["f0_mean", "f0_std", "rms_mean", "zcr_mean", "centroid_mean", "mfcc_1_mean", "mfcc_2_mean"]
    resumen_clusters = df_perfil.groupby("cluster_optimo")[cols_resumen].mean().round(3)
    resumen_clusters["significado"] = [
        significados_por_k[mejor_k][cid]["titulo"] for cid in resumen_clusters.index
    ]
    resumen_clusters.to_csv(CARPETA_SALIDA / "perfil_acustico_clusters.csv")
    print(f"\n=== PERFIL ACÚSTICO PROMEDIO POR CLÚSTER (K-Means k={mejor_k}) ===")
    print(resumen_clusters.to_string())
    print("\n" + formatear_catalogo_clusters(significados_por_k[mejor_k], mejor_k, mejor_k))

    # =========================================================================
    # 5. EVALUACIÓN EXTERNA POST-HOC (SOLO PARA MEDIR PORCENTAJE DE ACIERTO)
    # =========================================================================
    if CSV_META.exists():
        df_meta = pd.read_csv(CSV_META)
        df_eval = df_feat[["archivo"]].merge(df_meta, on="archivo", how="left")

        col_acento = (
            "nationality_ref" if "nationality_ref" in df_eval.columns
            else ("acento_ref" if "acento_ref" in df_eval.columns else None)
        )
        col_genero = (
            "gender_ref" if "gender_ref" in df_eval.columns
            else ("genero_ref" if "genero_ref" in df_eval.columns else None)
        )

        filas_ext = []
        matrices_plot = []

        if col_acento and df_eval[col_acento].notna().all():
            y_acento = df_eval[col_acento].astype(str).values
            clases_acento = sorted(np.unique(y_acento))
            k_acento = len(clases_acento)

            if k_acento in etiquetas_km:
                graficar_silueta_y_pca2d(
                    X_pca, X_2d, etiquetas_km[k_acento], k_acento,
                    nombre_archivo=f"03b_silueta_y_pca2d_k{k_acento}_acentos.png",
                    titulo_extra=f"K-Means k={k_acento} (N° de acentos)",
                    perfiles_k=significados_por_k.get(k_acento),
                )
                for nombre_alg, mapa_lbl in [("K-Means", etiquetas_km), ("Jerarquico_Ward", etiquetas_agg)]:
                    ev = evaluar_correspondencia_externa(y_acento, mapa_lbl[k_acento])
                    filas_ext.append({
                        "referencia": "Acento Regional",
                        "algoritmo": nombre_alg,
                        "k": k_acento,
                        "acierto_hungaro_pct": ev["acierto_hungaro_pct"],
                        "pureza_pct": ev["pureza_pct"],
                        "ari": ev["ari"],
                        "nmi": ev["nmi"],
                    })
                    if nombre_alg == "K-Means":
                        matrices_plot.append({
                            "titulo": f"K-Means (k={k_acento}) vs. Acento Regional",
                            "cm": ev["matriz"],
                            "clases": clases_acento,
                            "cols_ord": ev["cols_opt"],
                            "acierto": ev["acierto_hungaro_pct"],
                            "pureza": ev["pureza_pct"],
                        })

        if col_genero and df_eval[col_genero].notna().all():
            y_genero = df_eval[col_genero].astype(str).values
            clases_genero = sorted(np.unique(y_genero))
            k_genero = len(clases_genero)

            if k_genero in etiquetas_km:
                for nombre_alg, mapa_lbl in [("K-Means", etiquetas_km), ("Jerarquico_Ward", etiquetas_agg)]:
                    ev = evaluar_correspondencia_externa(y_genero, mapa_lbl[k_genero])
                    filas_ext.append({
                        "referencia": "Género / Rango Tonal",
                        "algoritmo": nombre_alg,
                        "k": k_genero,
                        "acierto_hungaro_pct": ev["acierto_hungaro_pct"],
                        "pureza_pct": ev["pureza_pct"],
                        "ari": ev["ari"],
                        "nmi": ev["nmi"],
                    })
                    if nombre_alg == "K-Means":
                        matrices_plot.append({
                            "titulo": f"K-Means (k={k_genero}) vs. Género / Rango Tonal",
                            "cm": ev["matriz"],
                            "clases": clases_genero,
                            "cols_ord": ev["cols_opt"],
                            "acierto": ev["acierto_hungaro_pct"],
                            "pureza": ev["pureza_pct"],
                        })

        if filas_ext:
            df_ext = pd.DataFrame(filas_ext)
            df_ext.to_csv(CARPETA_SALIDA / "evaluacion_externa_posthoc.csv", index=False)
            print("\n=== EVALUACIÓN EXTERNA POST-HOC (PORCENTAJE DE ACIERTO Y PUREZA) ===")
            print(df_ext.to_string(index=False))
            graficar_porcentaje_acierto_externo(df_ext)
            graficar_matrices_correspondencia(matrices_plot)

    # Guardar pipeline completo listo para inferencia en Tkinter
    ruta_modelo = CARPETA_SALIDA / "modelo_no_supervisado.joblib"
    joblib.dump(
        {
            "imputer": imputer,
            "scaler": scaler,
            "pca": pca,
            "pca_2d": pca_2d,
            "kmeans_optimo": modelo_km_optimo,
            "kmeans_por_k": modelos_km,
            "mejor_k": mejor_k,
            "feature_cols": cols_num,
            "perfil_acustico": resumen_clusters,
            "significados_por_k": significados_por_k,
            "stats_globales_perfil": stats_globales_perfil,
        },
        ruta_modelo,
    )
    print(f"\n[LISTO] Modelo guardado en: {ruta_modelo}")
    print(f"[LISTO] Gráficas y reportes CSV guardados en: {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()

from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics.cluster import contingency_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
CARPETA_SALIDA = BASE_DIR / "resultados_no_supervisado"
RUTA_MODELO = CARPETA_SALIDA / "modelo_no_supervisado.joblib"
CSV_CACHE = CARPETA_SALIDA / "cache_caracteristicas.csv"
CSV_META = BASE_DIR / "dataset_no_supervisado" / "metadata_referencia.csv"


def evaluar_posthoc_completo(y_true: np.ndarray, y_pred_clusters: np.ndarray) -> dict:
    clases = sorted(np.unique(y_true))
    clusters_unicos = np.unique(y_pred_clusters)

    # Matriz de contingencia y emparejamiento óptimo 1-a-1 (algoritmo húngaro)
    cm = contingency_matrix(y_true, y_pred_clusters)
    filas, cols = linear_sum_assignment(-cm)
    mapa = {clusters_unicos[c]: clases[r] for r, c in zip(filas, cols)}

    y_pred_mapeado = np.array([mapa[c] for c in y_pred_clusters])

    return {
        "exactitud_pct": accuracy_score(y_true, y_pred_mapeado) * 100.0,
        "sensibilidad_recall_pct": recall_score(y_true, y_pred_mapeado, average="macro", zero_division=0) * 100.0,
        "precision_pct": precision_score(y_true, y_pred_mapeado, average="macro", zero_division=0) * 100.0,
        "f1_score_pct": f1_score(y_true, y_pred_mapeado, average="macro", zero_division=0) * 100.0,
        "reporte": classification_report(y_true, y_pred_mapeado, digits=4, zero_division=0),
    }


def main():
    paquete = joblib.load(RUTA_MODELO)
    df_feat = pd.read_csv(CSV_CACHE)
    df_meta = pd.read_csv(CSV_META)
    df_eval = df_feat[["archivo"]].merge(df_meta, on="archivo", how="left")

    cols = paquete["feature_cols"]
    X_raw = df_feat[cols].values
    X_scaled = paquete["scaler"].transform(paquete["imputer"].transform(X_raw))
    X_pca = paquete["pca"].transform(X_scaled)

    col_acento = "nationality_ref" if "nationality_ref" in df_eval.columns else "acento_ref"
    col_genero = "gender_ref" if "gender_ref" in df_eval.columns else "genero_ref"

    objetivos = []
    if col_acento in df_eval.columns:
        objetivos.append(("Acento Regional", df_eval[col_acento].astype(str).values))
    if col_genero in df_eval.columns:
        objetivos.append(("Género / Rango Tonal", df_eval[col_genero].astype(str).values))

    filas_resumen = []
    textos_reporte = []

    for nombre_ref, y_true in objetivos:
        k = len(np.unique(y_true))

        # 1) K-Means ya entrenado
        lbl_km = paquete["kmeans_por_k"][k].predict(X_pca)
        # 2) Clusterización Jerárquica (Ward)
        lbl_agg = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward").fit_predict(X_pca)

        for nombre_alg, etiquetas in [("K-Means", lbl_km), ("Jerarquico_Ward", lbl_agg)]:
            res = evaluar_posthoc_completo(y_true, etiquetas)
            filas_resumen.append({
                "Referencia_PostHoc": nombre_ref,
                "Algoritmo": nombre_alg,
                "k": k,
                "Exactitud (%)": round(res["exactitud_pct"], 2),
                "Sensibilidad / Recall (%)": round(res["sensibilidad_recall_pct"], 2),
                "Precisión (%)": round(res["precision_pct"], 2),
                "F1-score (%)": round(res["f1_score_pct"], 2),
            })
            textos_reporte.append(
                f"=== {nombre_alg} (k={k}) vs. {nombre_ref} ===\n{res['reporte']}\n"
            )

    df_res = pd.DataFrame(filas_resumen)
    ruta_csv = CARPETA_SALIDA / "metricas_obligatorias_posthoc.csv"
    df_res.to_csv(ruta_csv, index=False)

    ruta_txt = CARPETA_SALIDA / "reporte_detallado_clases.txt"
    ruta_txt.write_text("\n".join(textos_reporte), encoding="utf-8")

    print("\n=== TABLA PARA EL INFORME (EXACTITUD, SENSIBILIDAD Y F1-SCORE POST-HOC) ===")
    print(df_res.to_string(index=False))
    print(f"\n[OK] Tabla guardada en: {ruta_csv}")
    print(f"[OK] Reporte por clase guardado en: {ruta_txt}")

    # Gráfica comparativa lista para el informe
    fig, axes = plt.subplots(1, len(objetivos), figsize=(6.5 * len(objetivos), 5.2))
    if len(objetivos) == 1:
        axes = [axes]

    metricas_cols = ["Exactitud (%)", "Sensibilidad / Recall (%)", "F1-score (%)"]
    colores = ["#1f77b4", "#2ca02c", "#ff7f0e"]

    for ax, (nombre_ref, _) in zip(axes, objetivos):
        sub = df_res[df_res["Referencia_PostHoc"] == nombre_ref]
        x = np.arange(len(sub))
        ancho = 0.25

        for idx, (col, color) in enumerate(zip(metricas_cols, colores)):
            vals = sub[col].values
            barras = ax.bar(x + (idx - 1) * ancho, vals, ancho, label=col, color=color)
            for b in barras:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        ax.set_title(f"{nombre_ref} (k={int(sub['k'].iloc[0])})")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Algoritmo"].values)
        ax.set_ylabel("Porcentaje (%)")
        ax.set_ylim(0, 108)
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Métricas Post-Hoc del Modelo No Supervisado (Exactitud, Sensibilidad y F1-score)",
        fontsize=12.5,
        fontweight="bold",
    )
    plt.tight_layout()
    ruta_img = CARPETA_SALIDA / "07_metricas_obligatorias_posthoc.png"
    plt.savefig(ruta_img, dpi=150)
    plt.close()
    print(f"[OK] Gráfica guardada en: {ruta_img}")


if __name__ == "__main__":
    main()

"""Motor de interpretación acústica y prosódica para clústeres no supervisados.

Traduce los vectores acústicos (F0, RMS, ZCR, descriptores espectrales) de cada
clúster y de cualquier audio individual en etiquetas semánticas y explicaciones
en lenguaje natural, sin utilizar etiquetas externas (100% no supervisado).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Columnas base utilizadas para perfilar las 5 dimensiones de la voz
COLS_PERFIL = [
    "f0_mean",
    "f0_med",
    "f0_std",
    "f0_range",
    "centroid_mean",
    "rolloff_mean",
    "bandwidth_mean",
    "rms_mean",
    "rms_std",
    "zcr_mean",
    "voiced_ratio",
]

NOMBRES_DIMENSIONES = {
    "tono": "Tono vocal",
    "timbre": "Timbre espectral",
    "expresividad": "Entonación / expresividad",
    "intensidad": "Intensidad / energía",
    "articulacion": "Articulación / sonoridad",
}


def calcular_estadisticas_globales(df_feat: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Calcula media y desviación estándar global del corpus para normalizar Z-scores."""
    stats: dict[str, dict[str, float]] = {}
    for col in COLS_PERFIL:
        if col in df_feat.columns:
            serie = pd.to_numeric(df_feat[col], errors="coerce").dropna()
            media = float(serie.mean()) if len(serie) > 0 else 0.0
            std = float(serie.std()) if len(serie) > 1 else 1.0
            if std <= 1e-9:
                std = 1.0
            stats[col] = {"mean": media, "std": std}
    return stats


def _z(valor: float, col: str, stats: dict[str, dict[str, float]]) -> float:
    if np.isnan(valor) or col not in stats:
        return 0.0
    return (float(valor) - stats[col]["mean"]) / stats[col]["std"]


def calcular_z_dimensiones(
    valores: dict[str, float],
    stats: dict[str, dict[str, float]],
) -> dict[str, float]:
    """Resume las variables acústicas en 5 puntajes Z correspondientes a las dimensiones vocales."""
    z_tono = float(np.mean([
        _z(valores.get("f0_mean", np.nan), "f0_mean", stats),
        _z(valores.get("f0_med", np.nan), "f0_med", stats),
    ]))
    z_expresividad = float(np.mean([
        _z(valores.get("f0_std", np.nan), "f0_std", stats),
        _z(valores.get("f0_range", np.nan), "f0_range", stats),
    ]))
    z_timbre = float(np.mean([
        _z(valores.get("centroid_mean", np.nan), "centroid_mean", stats),
        _z(valores.get("rolloff_mean", np.nan), "rolloff_mean", stats),
        _z(valores.get("bandwidth_mean", np.nan), "bandwidth_mean", stats),
    ]))
    z_intensidad = float(
        0.7 * _z(valores.get("rms_mean", np.nan), "rms_mean", stats)
        + 0.3 * _z(valores.get("rms_std", np.nan), "rms_std", stats)
    )
    # Mayor ZCR y menor voiced_ratio implica articulación más consonántica/fricativa
    z_articulacion = float(
        0.65 * _z(valores.get("zcr_mean", np.nan), "zcr_mean", stats)
        - 0.35 * _z(valores.get("voiced_ratio", np.nan), "voiced_ratio", stats)
    )
    return {
        "tono": z_tono,
        "timbre": z_timbre,
        "expresividad": z_expresividad,
        "intensidad": z_intensidad,
        "articulacion": z_articulacion,
    }


def categorizar_dimensiones(z_dims: dict[str, float]) -> dict[str, dict[str, str]]:
    """Convierte los puntajes Z de las 5 dimensiones en etiquetas legibles."""
    zt = z_dims["tono"]
    if zt <= -1.05:
        tono = {"nivel": "muy grave", "frase": "Voz muy grave", "corto": "muy grave"}
    elif zt <= -0.35:
        tono = {"nivel": "grave", "frase": "Voz grave", "corto": "grave"}
    elif zt < 0.35:
        tono = {"nivel": "medio", "frase": "Voz de tono medio", "corto": "tono medio"}
    elif zt < 1.05:
        tono = {"nivel": "agudo", "frase": "Voz aguda", "corto": "aguda"}
    else:
        tono = {"nivel": "muy agudo", "frase": "Voz muy aguda", "corto": "muy aguda"}

    zb = z_dims["timbre"]
    if zb <= -0.95:
        timbre = {"nivel": "oscuro / muy cálido", "frase": "timbre oscuro/cálido", "corto": "timbre oscuro"}
    elif zb <= -0.30:
        timbre = {"nivel": "cálido / opaco", "frase": "timbre cálido", "corto": "timbre cálido"}
    elif zb < 0.30:
        timbre = {"nivel": "equilibrado", "frase": "timbre equilibrado", "corto": "timbre equilibrado"}
    elif zb < 0.95:
        timbre = {"nivel": "brillante / claro", "frase": "timbre brillante", "corto": "timbre brillante"}
    else:
        timbre = {"nivel": "muy brillante", "frase": "timbre muy brillante", "corto": "timbre muy brillante"}

    ze = z_dims["expresividad"]
    if ze <= -0.95:
        expr = {"nivel": "muy estable / plana", "frase": "entonación muy estable", "corto": "entonación plana"}
    elif ze <= -0.30:
        expr = {"nivel": "estable", "frase": "entonación estable", "corto": "entonación estable"}
    elif ze < 0.30:
        expr = {"nivel": "moderada", "frase": "entonación moderada", "corto": "entonación moderada"}
    elif ze < 0.95:
        expr = {"nivel": "expresiva", "frase": "entonación expresiva", "corto": "expresiva"}
    else:
        expr = {"nivel": "muy expresiva / modulada", "frase": "alta expresividad melódica", "corto": "muy expresiva"}

    zi = z_dims["intensidad"]
    if zi <= -0.85:
        inten = {"nivel": "suave / baja energía", "frase": "energía suave", "corto": "energía suave"}
    elif zi <= -0.30:
        inten = {"nivel": "moderada-suave", "frase": "volumen moderado-bajo", "corto": "volumen suave"}
    elif zi < 0.30:
        inten = {"nivel": "media", "frase": "energía media", "corto": "energía media"}
    elif zi < 0.85:
        inten = {"nivel": "intensa / proyectada", "frase": "voz proyectada/intensa", "corto": "voz intensa"}
    else:
        inten = {"nivel": "muy intensa / enfática", "frase": "energía muy intensa", "corto": "muy intensa"}

    za = z_dims["articulacion"]
    if za <= -0.85:
        artic = {"nivel": "muy sonora y fluida", "frase": "habla muy vocalizada", "corto": "muy sonora"}
    elif za <= -0.30:
        artic = {"nivel": "sonora / suave", "frase": "articulación sonora suave", "corto": "sonora"}
    elif za < 0.30:
        artic = {"nivel": "estándar", "frase": "articulación estándar", "corto": "articulación media"}
    elif za < 0.85:
        artic = {"nivel": "marcada / fricativa", "frase": "articulación consonántica marcada", "corto": "fricativa"}
    else:
        artic = {"nivel": "alta fricción / sibilante", "frase": "alta fricción consonántica", "corto": "sibilante"}

    return {
        "tono": tono,
        "timbre": timbre,
        "expresividad": expr,
        "intensidad": inten,
        "articulacion": artic,
    }


def _construir_titulo_y_etiqueta(
    z_dims: dict[str, float],
    cats: dict[str, dict[str, str]],
) -> tuple[str, str, list[str]]:
    """Construye título semántico, etiqueta corta (para leyendas) y dimensiones dominantes."""
    secundarias = ["timbre", "expresividad", "intensidad", "articulacion"]
    # Pequeña prioridad perceptual a timbre y expresividad frente a ZCR/RMS en caso de empate
    pesos_prioridad = {"timbre": 1.15, "expresividad": 1.10, "intensidad": 1.0, "articulacion": 0.95}
    ordenadas = sorted(
        secundarias,
        key=lambda d: abs(z_dims[d]) * pesos_prioridad[d],
        reverse=True,
    )
    dim1, dim2 = ordenadas[0], ordenadas[1]

    titulo = f"{cats['tono']['frase']}, {cats[dim1]['frase']} y {cats[dim2]['frase']}"
    etiqueta_corta = f"Voz {cats['tono']['corto']} · {cats[dim1]['corto']}"
    rasgos_clave = ["tono", dim1, dim2]
    return titulo, etiqueta_corta, rasgos_clave


def _desambiguar_perfiles(perfiles: dict[int, dict]) -> None:
    """Garantiza que si dos clústeres coinciden en rasgos (incluso en distinto orden), se diferencien."""
    # 1) Desambiguar títulos completos (agrupando por conjunto de rasgos del título)
    grupos_titulo: dict[frozenset[str], list[int]] = {}
    for cid, info in perfiles.items():
        clave_semantica = frozenset(
            f"{d}:{info['categorias'][d]}" for d in info["rasgos_clave"]
        )
        grupos_titulo.setdefault(clave_semantica, []).append(cid)

    etiquetas_comparativas = {
        "tono": ("tono más grave", "tono más agudo"),
        "timbre": ("timbre más cálido", "timbre más brillante"),
        "expresividad": ("entonación más contenida", "mayor modulación tonal"),
        "intensidad": ("volumen más suave", "mayor proyección energética"),
        "articulacion": ("mayor sonoridad vocálica", "mayor fricción consonántica"),
    }

    for _, cids in grupos_titulo.items():
        if len(cids) <= 1:
            continue
        # Buscar la dimensión con mayor dispersión entre los clústeres empatados
        mejor_dim = max(
            NOMBRES_DIMENSIONES.keys(),
            key=lambda d: max(perfiles[c]["z_dims"][d] for c in cids)
            - min(perfiles[c]["z_dims"][d] for c in cids),
        )
        ordenados = sorted(cids, key=lambda c: perfiles[c]["z_dims"][mejor_dim])
        bajo_txt, alto_txt = etiquetas_comparativas[mejor_dim]
        for idx, cid in enumerate(ordenados):
            if idx == 0:
                matiz = bajo_txt
            elif idx == len(ordenados) - 1:
                matiz = alto_txt
            else:
                f0_val = perfiles[cid]["medias"]["f0_mean"]
                matiz = f"intermedio ~{f0_val:.0f} Hz"
            perfiles[cid]["titulo"] = f"{perfiles[cid]['titulo']} ({matiz})"

    # 2) Desambiguar etiquetas cortas para gráficas
    grupos_cortos: dict[str, list[int]] = {}
    for cid, info in perfiles.items():
        grupos_cortos.setdefault(info["etiqueta_corta"], []).append(cid)

    cortos_comp = {
        "tono": ("más grave", "más aguda"),
        "timbre": ("más cálida", "más brillante"),
        "expresividad": ("estable", "expresiva"),
        "intensidad": ("suave", "intensa"),
        "articulacion": ("sonora", "fricativa"),
    }

    for _, cids in grupos_cortos.items():
        if len(cids) <= 1:
            continue
        mejor_dim = max(
            NOMBRES_DIMENSIONES.keys(),
            key=lambda d: max(perfiles[c]["z_dims"][d] for c in cids)
            - min(perfiles[c]["z_dims"][d] for c in cids),
        )
        ordenados = sorted(cids, key=lambda c: perfiles[c]["z_dims"][mejor_dim])
        bajo_c, alto_c = cortos_comp[mejor_dim]
        for idx, cid in enumerate(ordenados):
            if idx == 0:
                matiz = bajo_c
            elif idx == len(ordenados) - 1:
                matiz = alto_c
            else:
                matiz = f"~{perfiles[cid]['medias']['f0_mean']:.0f}Hz"
            perfiles[cid]["etiqueta_corta"] = f"{perfiles[cid]['etiqueta_corta']} ({matiz})"


def generar_significados_k(
    df_feat: pd.DataFrame,
    labels: np.ndarray,
    k: int,
    stats_globales: dict[str, dict[str, float]] | None = None,
) -> dict[int, dict]:
    """Genera el perfil semántico y acústico de cada clúster (0..k-1) para un valor de k."""
    if stats_globales is None:
        stats_globales = calcular_estadisticas_globales(df_feat)

    total = max(len(df_feat), 1)
    perfiles: dict[int, dict] = {}

    for cid in range(k):
        sub = df_feat.loc[labels == cid]
        n_audios = int(len(sub))
        pct = round(n_audios / total * 100.0, 1)

        medias = {
            col: float(pd.to_numeric(sub[col], errors="coerce").mean())
            if col in sub.columns and n_audios > 0
            else np.nan
            for col in COLS_PERFIL
        }

        z_dims = calcular_z_dimensiones(medias, stats_globales)
        cats = categorizar_dimensiones(z_dims)
        titulo, etiqueta_corta, rasgos_clave = _construir_titulo_y_etiqueta(z_dims, cats)

        descripcion = (
            f"Agrupa voces de tono {cats['tono']['nivel']} (~{medias['f0_mean']:.0f} Hz), "
            f"con {cats['timbre']['frase']} (centroide ~{medias['centroid_mean']:.0f} Hz), "
            f"{cats['expresividad']['frase']} (rango F0 ~{medias['f0_range']:.0f} Hz), "
            f"{cats['intensidad']['frase']} (RMS {medias['rms_mean']:.3f}) y "
            f"{cats['articulacion']['frase']}."
        )

        perfiles[cid] = {
            "cluster_id": cid,
            "k": k,
            "n_audios": n_audios,
            "porcentaje_corpus": pct,
            "titulo": titulo,
            "etiqueta_corta": etiqueta_corta,
            "descripcion": descripcion,
            "rasgos_clave": rasgos_clave,
            "categorias": {d: cats[d]["nivel"] for d in NOMBRES_DIMENSIONES},
            "z_dims": {d: round(v, 3) for d, v in z_dims.items()},
            "medias": {col: round(val, 4) if not np.isnan(val) else np.nan for col, val in medias.items()},
        }

    _desambiguar_perfiles(perfiles)
    return perfiles


def generar_significados_todos_k(
    df_feat: pd.DataFrame,
    etiquetas_por_k: dict[int, np.ndarray],
) -> tuple[dict[int, dict[int, dict]], dict[str, dict[str, float]], pd.DataFrame]:
    """Calcula los significados para todos los valores k entrenados y devuelve además tabla resumen."""
    stats_globales = calcular_estadisticas_globales(df_feat)
    significados_por_k: dict[int, dict[int, dict]] = {}
    filas_csv: list[dict] = []

    for k in sorted(etiquetas_por_k.keys()):
        perfiles_k = generar_significados_k(df_feat, etiquetas_por_k[k], k, stats_globales)
        significados_por_k[k] = perfiles_k
        for cid in sorted(perfiles_k.keys()):
            p = perfiles_k[cid]
            m = p["medias"]
            filas_csv.append({
                "k": k,
                "cluster": cid,
                "n_audios": p["n_audios"],
                "porcentaje_corpus": p["porcentaje_corpus"],
                "etiqueta_corta": p["etiqueta_corta"],
                "significado_titulo": p["titulo"],
                "tono_nivel": p["categorias"]["tono"],
                "timbre_nivel": p["categorias"]["timbre"],
                "expresividad_nivel": p["categorias"]["expresividad"],
                "intensidad_nivel": p["categorias"]["intensidad"],
                "articulacion_nivel": p["categorias"]["articulacion"],
                "f0_mean_hz": round(m["f0_mean"], 1),
                "f0_range_hz": round(m["f0_range"], 1),
                "centroid_mean_hz": round(m["centroid_mean"], 1),
                "rms_mean": round(m["rms_mean"], 4),
                "zcr_mean": round(m["zcr_mean"], 4),
                "descripcion": p["descripcion"],
            })

    df_resumen = pd.DataFrame(filas_csv)
    return significados_por_k, stats_globales, df_resumen


def obtener_o_calcular_significados(
    paquete: dict,
    df_cache: pd.DataFrame | None,
) -> tuple[dict[int, dict[int, dict]], dict[str, dict[str, float]]]:
    """Obtiene los significados desde el modelo .joblib o los calcula al vuelo si es un modelo previo."""
    if "significados_por_k" in paquete and "stats_globales_perfil" in paquete:
        return paquete["significados_por_k"], paquete["stats_globales_perfil"]

    if df_cache is None:
        return {}, {}

    cols = paquete["feature_cols"]
    X_raw = df_cache[cols].values
    X_scaled = paquete["scaler"].transform(paquete["imputer"].transform(X_raw))
    X_pca = paquete["pca"].transform(X_scaled)

    etiquetas_por_k = {
        int(k): km.predict(X_pca)
        for k, km in paquete["kmeans_por_k"].items()
    }
    significados_por_k, stats_globales, _ = generar_significados_todos_k(df_cache, etiquetas_por_k)
    return significados_por_k, stats_globales


def explicar_audio_clasificado(
    feats_audio: dict[str, float],
    cluster_id: int,
    segundo_cluster_id: int | None,
    perfiles_k: dict[int, dict],
    stats_globales: dict[str, dict[str, float]],
) -> dict[str, object]:
    """Interpreta las 5 dimensiones del audio probado y explica por qué cayó en su clúster."""
    z_audio = calcular_z_dimensiones(feats_audio, stats_globales)
    cats_audio = categorizar_dimensiones(z_audio)
    perfil_ganador = perfiles_k[cluster_id]
    m_cl = perfil_ganador["medias"]

    f0_a = feats_audio.get("f0_mean", np.nan)
    f0_r = feats_audio.get("f0_range", np.nan)
    f0_s = feats_audio.get("f0_std", np.nan)
    cent_a = feats_audio.get("centroid_mean", np.nan)
    rms_a = feats_audio.get("rms_mean", np.nan)
    zcr_a = feats_audio.get("zcr_mean", np.nan)
    voiced_a = feats_audio.get("voiced_ratio", np.nan)

    texto_tono = (
        f"{f0_a:.1f} Hz -> {cats_audio['tono']['nivel'].capitalize()} "
        f"(ref. clúster: {m_cl['f0_mean']:.1f} Hz)"
        if not np.isnan(f0_a)
        else "No detectado (audio sin tramas sonoras suficientes)"
    )
    texto_expr = (
        f"rango {f0_r:.1f} Hz, desv. {f0_s:.1f} Hz -> {cats_audio['expresividad']['nivel'].capitalize()} "
        f"(ref. clúster: {m_cl['f0_range']:.1f} Hz)"
        if not np.isnan(f0_r)
        else "No disponible"
    )
    texto_timbre = (
        f"centroide {cent_a:.0f} Hz -> {cats_audio['timbre']['nivel'].capitalize()} "
        f"(ref. clúster: {m_cl['centroid_mean']:.0f} Hz)"
    )
    texto_intensidad = (
        f"RMS {rms_a:.4f} -> {cats_audio['intensidad']['nivel'].capitalize()} "
        f"(ref. clúster: {m_cl['rms_mean']:.4f})"
    )
    texto_artic = (
        f"{voiced_a * 100:.1f}% sonoro, ZCR {zcr_a:.4f} -> {cats_audio['articulacion']['nivel'].capitalize()} "
        f"(ref. clúster: {m_cl['voiced_ratio'] * 100:.1f}% sonoro)"
    )

    lineas_dimensiones = [
        f"  1. Tono vocal (F0):         {texto_tono}",
        f"  2. Timbre / Brillo:         {texto_timbre}",
        f"  3. Entonación / Expresiv.:  {texto_expr}",
        f"  4. Intensidad / Volumen:    {texto_intensidad}",
        f"  5. Articulación / Sonorid.: {texto_artic}",
    ]

    detalle_dimensiones = [
        {
            "clave": "tono",
            "nombre": "Tono vocal (F0)",
            "nivel": cats_audio["tono"]["nivel"].capitalize(),
            "z": round(z_audio["tono"], 2),
            "valor_audio": f"{f0_a:.1f} Hz" if not np.isnan(f0_a) else "No detectado",
            "ref_cluster": f"{m_cl['f0_mean']:.1f} Hz",
        },
        {
            "clave": "timbre",
            "nombre": "Timbre / Brillo espectral",
            "nivel": cats_audio["timbre"]["nivel"].capitalize(),
            "z": round(z_audio["timbre"], 2),
            "valor_audio": f"Centroide {cent_a:.0f} Hz",
            "ref_cluster": f"{m_cl['centroid_mean']:.0f} Hz",
        },
        {
            "clave": "expresividad",
            "nombre": "Entonación / Expresividad",
            "nivel": cats_audio["expresividad"]["nivel"].capitalize(),
            "z": round(z_audio["expresividad"], 2),
            "valor_audio": (
                f"Rango {f0_r:.1f} Hz (desv. {f0_s:.1f} Hz)"
                if not np.isnan(f0_r)
                else "No disponible"
            ),
            "ref_cluster": f"Rango {m_cl['f0_range']:.1f} Hz",
        },
        {
            "clave": "intensidad",
            "nombre": "Intensidad / Volumen",
            "nivel": cats_audio["intensidad"]["nivel"].capitalize(),
            "z": round(z_audio["intensidad"], 2),
            "valor_audio": f"RMS {rms_a:.4f}",
            "ref_cluster": f"RMS {m_cl['rms_mean']:.4f}",
        },
        {
            "clave": "articulacion",
            "nombre": "Articulación / Sonoridad",
            "nivel": cats_audio["articulacion"]["nivel"].capitalize(),
            "z": round(z_audio["articulacion"], 2),
            "valor_audio": f"{voiced_a * 100:.1f}% sonoro · ZCR {zcr_a:.4f}",
            "ref_cluster": f"{m_cl['voiced_ratio'] * 100:.1f}% sonoro",
        },
    ]

    # Seleccionar las 2 dimensiones donde el audio está más alineado con el clúster ganador
    z_ganador = perfil_ganador["z_dims"]
    if segundo_cluster_id is not None and segundo_cluster_id in perfiles_k:
        z_segundo = perfiles_k[segundo_cluster_id]["z_dims"]
        # Ventaja = cuánto más cerca está el audio del clúster ganador que del segundo clúster
        dims_ordenadas = sorted(
            NOMBRES_DIMENSIONES.keys(),
            key=lambda d: abs(z_audio[d] - z_segundo[d]) - abs(z_audio[d] - z_ganador[d]),
            reverse=True,
        )
    else:
        dims_ordenadas = sorted(
            NOMBRES_DIMENSIONES.keys(),
            key=lambda d: -abs(z_audio[d] - z_ganador[d]),
            reverse=True,
        )

    d1, d2 = dims_ordenadas[0], dims_ordenadas[1]
    motivo = (
        f"El audio se clasificó en el Clúster {cluster_id} ({perfil_ganador['etiqueta_corta']}) "
        f"principalmente por su {NOMBRES_DIMENSIONES[d1].lower()} ({cats_audio[d1]['nivel']}) "
        f"y su {NOMBRES_DIMENSIONES[d2].lower()} ({cats_audio[d2]['nivel']})"
    )
    if segundo_cluster_id is not None and segundo_cluster_id in perfiles_k:
        p2 = perfiles_k[segundo_cluster_id]
        motivo += (
            f", rasgos que lo acercan más a este grupo que al Clúster {segundo_cluster_id} "
            f"({p2['etiqueta_corta']})."
        )
    else:
        motivo += "."

    return {
        "lineas_dimensiones": lineas_dimensiones,
        "detalle_dimensiones": detalle_dimensiones,
        "motivo": motivo,
        "categorias_audio": {d: cats_audio[d]["nivel"] for d in NOMBRES_DIMENSIONES},
    }


def formatear_catalogo_clusters(perfiles_k: dict[int, dict], k: int, mejor_k: int) -> str:
    """Devuelve un resumen legible con el significado de todos los clústeres del k seleccionado."""
    modo = "MODO AUTOMÁTICO (k óptimo por Silueta)" if k == mejor_k else "MODO DINÁMICO (k elegido por el usuario)"
    lineas = [
        f"=== SIGNIFICADO DE LOS CLÚSTERES PARA k={k} — {modo} ===",
        "",
    ]
    for cid in sorted(perfiles_k.keys()):
        p = perfiles_k[cid]
        lineas.extend([
            f"• Clúster {cid}: {p['titulo']}",
            f"  Tamaño en entrenamiento: {p['n_audios']} audios ({p['porcentaje_corpus']}% del dataset)",
            f"  Interpretación: {p['descripcion']}",
            "",
        ])
    return "\n".join(lineas).rstrip()

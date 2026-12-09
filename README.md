# Agente de Aprendizaje No Supervisado — Análisis Prosódico y Acústico de Voz

Prototipo en Python para el agrupamiento exploratorio de grabaciones de voz sin etiquetas mediante extracción de vectores acústico-prosódicos (`F0/pYIN`, energía `RMS`, `ZCR`, descriptores espectrales, `MFCC` y `delta-MFCC`), reducción de dimensionalidad con **PCA** y clustering con **K-Means** y **Clusterización Jerárquica (Ward)**.

Incluye interfaces gráficas en **Tkinter** para evaluar archivos `.wav` y analizar voz desde el micrófono (grabación integrada y modo en vivo).

---

## 1. Requisitos previos

* **Python 3.10 o superior** (obligatorio por compatibilidad de sintaxis y dependencias).
  * Puedes verificar tu versión ejecutando `python --version` (Windows) o `python3 --version` (macOS/Linux).
* **Micrófono habilitado** (únicamente para la aplicación de grabación y análisis en vivo `app_voz_vivo.py`).
* **Conexión a internet** solo si deseas volver a descargar el dataset con `data.py`. Si la carpeta `resultados_no_supervisado/` ya contiene el modelo entrenado (`.joblib`), las aplicaciones de prueba funcionan **100% sin conexión**.

---

## 2. Estructura del proyecto

```text
Agente_No_Supervisado/
├── data.py                             # Descarga y curación del subconjunto balanceado (.wav)
├── entrenar_no_supervisado.py          # Extracción paralela, PCA, K-Means, Jerárquico y gráficas
├── calcular_metricas_obligatorias.py   # Cálculo post-hoc de Exactitud, Sensibilidad y F1-score
├── probar_modelo.py                    # Interfaz gráfica / CLI para probar archivos .wav
├── app_voz_vivo.py                     # Interfaz gráfica con grabadora y análisis en vivo por micrófono
├── requirements.txt                    # Dependencias del proyecto
├── dataset_no_supervisado/
│   ├── audios/                         # Grabaciones .wav anonimizadas (16 kHz, mono)
│   └── metadata_referencia.csv         # Metadatos separados (solo para validación post-hoc)
└── resultados_no_supervisado/
    ├── modelo_no_supervisado.joblib    # Pipeline guardado (Imputer + Scaler + PCA + K-Means)
    ├── cache_caracteristicas.csv       # Caché de vectores acústicos extraídos
    ├── metricas_internas.csv           # Silueta, Inercia, Davies-Bouldin y Calinski-Harabasz
    ├── metricas_obligatorias_posthoc.csv
    └── *.png                           # Gráficas de rendimiento, dendrograma y PCA 2D

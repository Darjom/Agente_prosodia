# Agente de Aprendizaje No Supervisado — Análisis Prosódico y Acústico de Voz

Prototipo en Python para el agrupamiento exploratorio e interpretación semántica de grabaciones de voz sin etiquetas mediante extracción de vectores acústico-prosódicos (`F0/pYIN`, energía `RMS`, `ZCR`, descriptores espectrales, `MFCC` y `delta-MFCC`), reducción de dimensionalidad con **PCA** y clustering con **K-Means** y **Clusterización Jerárquica (Ward)**.

Incluye interfaz gráfica en **Tkinter** (y modo por consola) para:
- Evaluar archivos `.wav` o **grabar voz en tiempo real desde el micrófono**.
- Clasificar la voz tanto en **Modo Automático** (`k` óptimo según Coeficiente de Silueta) como en **Modo Dinámico** (`k` elegido por el usuario entre `2` y `8`).
- Explicar el **significado acústico y prosódico** de cada clúster en 5 dimensiones vocales (tono, timbre, entonación/expresividad, intensidad y articulación).

---

## 1. Requisitos previos y configuración

* **Python 3.10 o superior**.
* **En macOS (Homebrew)**, para habilitar la ventana gráfica Tkinter:
  ```bash
  brew install python-tk@3.10
  ```
* **Instalación en entorno virtual**:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install --upgrade pip
  pip install -r requirements.txt
  ```

---

## 2. Estructura del proyecto

```text
Agente_prosodia/
├── data.py                             # Descarga y curación del subconjunto balanceado (.wav)
├── entrenar_no_supervisado.py          # Extracción paralela, PCA, K-Means, Jerárquico y gráficas
├── interpretar_clusters.py             # Motor de interpretación acústico-prosódica (5 dimensiones)
├── metricas.py                         # Cálculo post-hoc de Exactitud, Sensibilidad y F1-score
├── probar_modelo.py                    # GUI (con grabadora en vivo) y CLI para clasificar voces
├── requirements.txt                    # Dependencias del proyecto
├── grabaciones_prueba/                 # Audios .wav grabados en vivo desde la interfaz (ignorado en Git)
├── dataset_no_supervisado/
│   ├── audios/                         # Grabaciones .wav anonimizadas (16 kHz, mono)
│   └── metadata_referencia.csv         # Metadatos separados (solo para validación post-hoc)
└── resultados_no_supervisado/
    ├── modelo_no_supervisado.joblib    # Pipeline guardado (Imputer + Scaler + PCA + K-Means + Significados)
    ├── significado_clusters_por_k.csv  # Significado acústico de cada clúster para k=2..8
    ├── perfil_acustico_clusters.csv    # Promedios acústicos del k óptimo
    ├── cache_caracteristicas.csv       # Caché de vectores acústicos extraídos
    ├── metricas_internas.csv           # Silueta, Inercia, Davies-Bouldin y Calinski-Harabasz
    ├── metricas_obligatorias_posthoc.csv
    └── *.png                           # Gráficas de rendimiento, dendrograma y PCA 2D
```

---

## 3. Uso rápido

* **Abrir la interfaz gráfica (con grabación de micrófono y carga de `.wav`)**:
  ```bash
  python probar_modelo.py
  ```
* **Grabar 4 segundos desde la terminal y clasificar la voz**:
  ```bash
  python probar_modelo.py --grabar 4
  ```
* **Evaluar un archivo `.wav` en modo automático (`k=2`) o dinámico (`--k 4`)**:
  ```bash
  python probar_modelo.py dataset_no_supervisado/audios/audio_00001.wav
  python probar_modelo.py dataset_no_supervisado/audios/audio_00155.wav --k 4 --listar-clusters
  ```

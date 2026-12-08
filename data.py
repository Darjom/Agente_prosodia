import hashlib
import io
from collections import defaultdict
from pathlib import Path

import librosa
import pandas as pd
import soundfile as sf
from datasets import Audio, load_dataset

# Configuración
REPO_ID = "GianDiego/latam-spanish-speech-orpheus-tts-24khz"
PAISES_OBJETIVO = {"ar", "cl", "co", "pe"}  # Puedes agregar "ve" si deseas
MUESTRAS_POR_GRUPO = 150  # 150 por (país, género) -> 300 por país -> 1.200 total
SR_OBJETIVO = 16000

CARPETA_AUDIOS = Path("dataset_no_supervisado/audios")
CSV_META = Path("dataset_no_supervisado/metadata_referencia.csv")
CARPETA_AUDIOS.mkdir(parents=True, exist_ok=True)

# streaming=True evita esperar a descargar todo antes de empezar a procesar
ds = load_dataset(REPO_ID, split="train", streaming=True)
# Evita requerir torchcodec/FFmpeg; devuelve los bytes crudos del WAV
ds = ds.cast_column("audio", Audio(decode=False))

conteo = defaultdict(int)
grupos_esperados = len(PAISES_OBJETIVO) * 2  # m y f por país
hashes_vistos = set()
registros = []
indice = 1

print("Conectando y extrayendo subconjunto balanceado...")

for fila in ds:
    pais = str(fila["nationality"]).strip().lower()
    genero = str(fila["gender"]).strip().lower()

    if pais not in PAISES_OBJETIVO or genero not in {"m", "f"}:
        continue

    clave = (pais, genero)
    if conteo[clave] >= MUESTRAS_POR_GRUPO:
        continue

    raw_bytes = fila["audio"].get("bytes")
    if not raw_bytes:
        continue

    # Decodificar desde memoria con soundfile y remuestrear a 16 kHz
    y, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR_OBJETIVO:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR_OBJETIVO)

    if len(y) < SR_OBJETIVO * 0.8:
        continue

    digest = hashlib.sha256(y.tobytes()).hexdigest()
    if digest in hashes_vistos:
        continue
    hashes_vistos.add(digest)

    nombre_archivo = f"audio_{indice:05d}.wav"
    sf.write(CARPETA_AUDIOS / nombre_archivo, y, SR_OBJETIVO, subtype="PCM_16")

    registros.append({
        "archivo": nombre_archivo,
        "file_id_original": fila["file_id"],
        "nationality_ref": pais,
        "gender_ref": genero,
        "speaker_id_ref": fila["speaker_id"],
        "duracion_s": round(len(y) / SR_OBJETIVO, 3),
        "sha256": digest,
    })

    conteo[clave] += 1
    indice += 1

    if indice % 100 == 0:
        print(f"Guardados: {len(registros)} audios | Avance: {dict(conteo)}")

    # Detenerse apenas todos los grupos alcancen la cuota
    if len(conteo) == grupos_esperados and all(v >= MUESTRAS_POR_GRUPO for v in conteo.values()):
        break

pd.DataFrame(registros).to_csv(CSV_META, index=False)
print("\nDescarga y curación finalizadas.")
print("Resumen por (país, género):", dict(conteo))
print(f"Audios listos en: {CARPETA_AUDIOS}")
print(f"Metadatos de referencia en: {CSV_META}")
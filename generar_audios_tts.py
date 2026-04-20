"""
generar_audios_tts.py
=====================
Genera audios WAV desde dataset_vosk.csv usando Edge TTS.

Voces usadas (verificadas como funcionales en Edge TTS):
  es-ES-AlvaroNeural   — hombre, voz natural estándar
  es-ES-ElviraNeural   — mujer, voz natural estándar

El script filtra automáticamente las frases "shuffled" del dataset
(palabras mezcladas) que no tienen sentido para TTS.

Estructura de salida:
  audios_tts/
    gasto/
      0001_pague_noventa_euros_alvaro_p0.wav
      0001_pague_noventa_euros_alvaro_p0.txt   ← texto original
      0001_pague_noventa_euros_elvira_p0.wav
      ...
    ingreso/
      ...
    resultados_tts.csv   ← registro completo de todos los audios

Uso:
    pip install edge-tts pandas
    python generar_audios_tts.py

    # Solo las primeras N frases (prueba rápida):
    python generar_audios_tts.py --n 50

    # Solo una voz:
    python generar_audios_tts.py --voces AlvaroNeural

    # Con variaciones de velocidad (triplica el número de audios):
    python generar_audios_tts.py --velocidades

    # CSV propio:
    python generar_audios_tts.py --csv mi_dataset.csv
"""

import os
import re
import asyncio
import argparse
import unicodedata
from pathlib import Path

import pandas as pd
import edge_tts


# ══════════════════════════════════════════════════════════════
# CONFIGURACIÓN
# ══════════════════════════════════════════════════════════════

DATASET_PATH = Path("data/dataset_vosk.csv")
OUTPUT_DIR   = Path("audios_tts")

# Voces verificadas como funcionales
VOCES_DEFAULT = [
    "es-ES-AlvaroNeural",
    "es-ES-ElviraNeural",
]

# Velocidades opcionales (--velocidades)
VELOCIDADES_EXTRA = ["-10%", "+15%"]

# Concurrencia — Edge TTS acepta ~3 conexiones simultáneas sin errores
CONCURRENCIA = 3


# ══════════════════════════════════════════════════════════════
# FILTRO DE FRASES NATURALES
# El dataset contiene frases "shuffled" (augmentation con palabras
# mezcladas) que no sirven para TTS. Este filtro las descarta.
# ══════════════════════════════════════════════════════════════

_VERBOS_TX = re.compile(
    r'\b(pagué|cobré|gasté|recibí|ingresé|aboné|solté|percibí|desembolsé|perdí|'
    r'me\s+(?:pagaron|cobraron|ingresaron|dieron|quitaron|cargaron|abonaron|'
    r'transfirieron|llegaron|entraron|cayeron|cobró|costó|salió|'
    r'han\s+(?:pagado|cobrado|cargado|ingresado|abonado|transferido))|'
    r'he\s+(?:pagado|cobrado|gastado|ingresado|abonado|desembolsado|recibido|perdido)|'
    r'se\s+(?:fueron|me\s+fueron)|tuve\s+que\s+pagar)\b',
    re.IGNORECASE
)

_BUENOS_INICIOS = re.compile(
    r'^(me|le|se|he|pagué|cobré|gasté|recibí|ingresé|aboné|solté|percibí|'
    r'desembolsé|perdí|tuve|hoy|ayer|esta|este|entre|al|a\s+ver|pues|'
    r'la\s+verdad|creo|nos)\b',
    re.IGNORECASE
)

_NUMS = {
    'cero','uno','dos','tres','cuatro','cinco','seis','siete','ocho','nueve',
    'diez','cien','mil','euros',
}


def es_frase_natural(texto: str) -> bool:
    """Devuelve True si la frase es legible y apta para TTS."""
    t = texto.strip()
    tokens = t.split()
    if len(tokens) < 3:
        return False
    if not _BUENOS_INICIOS.match(t):
        return False
    if not _VERBOS_TX.search(t):
        return False
    # Rechazar si las 3 primeras palabras son casi todas numéricas (shuffled)
    primeras = [p.strip('.,') for p in tokens[:3]]
    if sum(1 for p in primeras if p.lower() in _NUMS) >= 2:
        return False
    return True


# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════

def limpiar_nombre(texto: str, max_chars: int = 45) -> str:
    """Convierte texto en nombre de fichero válido."""
    texto = unicodedata.normalize('NFD', texto)
    texto = ''.join(c for c in texto if unicodedata.category(c) != 'Mn')
    texto = texto.lower()
    texto = re.sub(r'[^\w\s]', '', texto)
    texto = re.sub(r'\s+', '_', texto.strip())
    return texto[:max_chars]


def sufijo_voz(voz: str) -> str:
    return voz.replace('es-ES-', '').replace('Neural', '').lower()


def sufijo_vel(vel: str) -> str:
    return vel.replace('+', 'p').replace('-', 'm').replace('%', '')


# ══════════════════════════════════════════════════════════════
# GENERACIÓN
# ══════════════════════════════════════════════════════════════

async def generar_uno(
    texto: str,
    ruta: Path,
    voz: str,
    velocidad: str,
    sem: asyncio.Semaphore,
) -> bool:
    """Genera un WAV. Devuelve True si OK."""
    if ruta.exists():
        return True
    try:
        async with sem:
            c = edge_tts.Communicate(text=texto, voice=voz, rate=velocidad)
            await c.save(str(ruta))
        return True
    except Exception as e:
        print(f"\n  ERROR {ruta.name}: {e}")
        return False


async def main(args):
    dataset_path = Path(args.csv)
    output_dir   = Path(args.output)
    max_n        = args.n
    voces        = [
        v if v.startswith('es-ES-') else f'es-ES-{v}'
        for v in args.voces.split(',')
    ]
    velocidades = ['+0%'] + (VELOCIDADES_EXTRA if args.velocidades else [])

    # ── Cargar y filtrar dataset ───────────────────────────────
    print(f"Cargando {dataset_path}...", end=' ', flush=True)
    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=['oracion', 'etiqueta'])
    df = df[df['etiqueta'].isin(['gasto', 'ingreso'])]
    df = df.drop_duplicates(subset='oracion')
    print(f"{len(df)} frases totales")

    print("Filtrando frases naturales...", end=' ', flush=True)
    df['natural'] = df['oracion'].apply(es_frase_natural)
    df_nat = df[df['natural']].copy()
    print(f"{len(df_nat)} aptas ({len(df)-len(df_nat)} shuffled descartadas)")

    if len(df_nat) == 0:
        print("No hay frases aptas. Revisa el dataset.")
        return

    # Limitar si se especificó --n (estratificado)
    if max_n:
        n_cada = max_n // 2
        df_nat = pd.concat([
            df_nat[df_nat['etiqueta'] == 'gasto'].head(n_cada),
            df_nat[df_nat['etiqueta'] == 'ingreso'].head(n_cada),
        ]).sample(frac=1, random_state=42)

    total_audios = len(df_nat) * len(voces) * len(velocidades)
    print(f"\nFrases a procesar  : {len(df_nat)}")
    print(f"Voces              : {', '.join(voces)}")
    print(f"Velocidades        : {', '.join(velocidades)}")
    print(f"Audios totales     : {total_audios}")

    # ── Crear carpetas ─────────────────────────────────────────
    for etiq in ['gasto', 'ingreso']:
        (output_dir / etiq).mkdir(parents=True, exist_ok=True)

    # ── Preparar tareas ────────────────────────────────────────
    tareas = []
    for idx, row in enumerate(df_nat.itertuples(), 1):
        base    = f"{idx:04d}_{limpiar_nombre(row.oracion)}"
        carpeta = output_dir / row.etiqueta

        # Guardar texto original en .txt
        txt = carpeta / f"{base}.txt"
        if not txt.exists():
            txt.write_text(row.oracion, encoding='utf-8')

        for voz in voces:
            for vel in velocidades:
                nombre = f"{base}_{sufijo_voz(voz)}_{sufijo_vel(vel)}.wav"
                tareas.append((row.oracion, row.etiqueta, carpeta / nombre, voz, vel))

    # ── Ejecutar ───────────────────────────────────────────────
    sem         = asyncio.Semaphore(CONCURRENCIA)
    completados = 0
    errores     = 0
    registro    = []

    print(f"\nGenerando audios...\n")

    LOTE = 10
    for i in range(0, len(tareas), LOTE):
        lote     = tareas[i:i + LOTE]
        resultados = await asyncio.gather(*[
            generar_uno(txt, ruta, voz, vel, sem)
            for txt, etiq, ruta, voz, vel in lote
        ])

        for j, ok in enumerate(resultados):
            txt, etiq, ruta, voz, vel = lote[j]
            if ok:
                completados += 1
            else:
                errores += 1
            registro.append({
                'archivo':  str(ruta),
                'etiqueta': etiq,
                'texto':    txt,
                'voz':      voz,
                'velocidad': vel,
                'ok':       ok,
            })

        total_proc = i + len(lote)
        pct  = total_proc / len(tareas) * 100
        barra = '█' * int(pct / 5) + '░' * (20 - int(pct / 5))
        print(f"\r  [{barra}] {total_proc}/{len(tareas)}"
              f"  OK:{completados}  ERR:{errores}", end='', flush=True)

    print()

    # ── Guardar registro ───────────────────────────────────────
    pd.DataFrame(registro).to_csv(output_dir / 'resultados_tts.csv', index=False)

    # ── Resumen ────────────────────────────────────────────────
    print(f"\n{'='*52}")
    print(f"  COMPLETADO")
    print(f"{'='*52}")
    print(f"  Audios generados : {completados}")
    print(f"  Errores          : {errores}")
    print(f"  Carpeta          : {output_dir.resolve()}")
    if errores:
        tasa = errores / len(tareas) * 100
        print(f"\n  Tasa de error: {tasa:.1f}%")
        if tasa > 20:
            print("  Consejo: reduce --n o baja CONCURRENCIA en el script si hay muchos errores.")
    print(f"\n  Para evaluar el pipeline:")
    print(f"  python evaluar_audios_tts.py")
    print(f"{'='*52}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Genera audios TTS desde dataset')
    parser.add_argument('--csv',     default=str(DATASET_PATH),
                        help='Ruta al CSV (default: data/dataset_vosk.csv)')
    parser.add_argument('--output',  default=str(OUTPUT_DIR),
                        help='Carpeta de salida (default: audios_tts/)')
    parser.add_argument('--n',       type=int, default=None,
                        help='Número máximo de frases (default: todas)')
    parser.add_argument('--voces',   default=','.join(VOCES_DEFAULT),
                        help='Voces separadas por coma (default: Alvaro,Elvira)')
    parser.add_argument('--velocidades', action='store_true',
                        help='Generar también versiones lenta y rápida')
    asyncio.run(main(parser.parse_args()))
"""
evaluar_audios_tts.py
=====================
Evalúa el pipeline completo WAV → Vosk → modelo con los audios
generados por generar_audios_tts.py.

Mide:
  WER       — qué tan bien Vosk transcribe los audios TTS
  Precisión — si el modelo clasifica bien gasto/ingreso
  Importe   — si el extractor regex detecta el importe correcto

Uso:
    # Evaluar todos (necesita Docker corriendo)
    python evaluar_audios_tts.py

    # Prueba rápida con 50 audios
    python evaluar_audios_tts.py --n 50

    # Solo voz Alvaro
    python evaluar_audios_tts.py --voz Alvaro
"""

import os
import sys
import re
import csv
import argparse
import requests
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import extraer_importe

AUDIOS_DIR   = Path('audios_tts')
SERVIDOR_URL = 'http://localhost:8000'


# ══════════════════════════════════════════════════════════════
# WER
# ══════════════════════════════════════════════════════════════

def normalizar(texto: str) -> str:
    texto = texto.lower().strip()
    texto = re.sub(r'[^\w\s]', '', texto)
    return re.sub(r'\s+', ' ', texto)


def wer(ref: str, hip: str) -> float:
    r = normalizar(ref).split()
    h = normalizar(hip).split()
    if not r:
        return 0.0 if not h else 1.0
    n, m = len(r), len(h)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i][j] = dp[i-1][j-1] if r[i-1] == h[j-1] else 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    return dp[n][m] / n


# ══════════════════════════════════════════════════════════════
# EVALUACIÓN DE UN AUDIO
# ══════════════════════════════════════════════════════════════

def evaluar_audio(ruta: Path, etiqueta_real: str, texto_real: str, servidor: str) -> dict:
    try:
        with open(ruta, 'rb') as f:
            resp = requests.post(
                f'{servidor}/analizar',
                files={'audio': ('audio.wav', f, 'audio/wav')},
                timeout=30,
            )
        resp.raise_for_status()
        datos = resp.json()
    except requests.exceptions.ConnectionError:
        return {'error': 'conexion', 'ruta': str(ruta)}
    except Exception as e:
        return {'error': str(e), 'ruta': str(ruta)}

    transcripcion = datos.get('transcripcion', '')
    transacciones = datos.get('transacciones', [])
    consolidado   = datos.get('consolidado', {})

    etiqueta_pred = None
    confianza     = 0.0
    if transacciones:
        etiqueta_pred = (consolidado or {}).get('etiqueta_neta') or transacciones[0]['etiqueta']
        confianza     = transacciones[0]['confianza']

    wer_val      = wer(texto_real, transcripcion) if transcripcion else 1.0
    importe_real = extraer_importe(texto_real)
    importe_pred = None
    if consolidado and consolidado.get('total') is not None:
        importe_pred = abs(consolidado['total'])
    elif transacciones and transacciones[0].get('importe'):
        importe_pred = transacciones[0]['importe']

    importe_ok = None
    if importe_real is not None and importe_pred is not None:
        importe_ok = abs(importe_pred - importe_real) / max(importe_real, 0.01) < 0.02
    elif importe_real is None and importe_pred is None:
        importe_ok = True

    return {
        'ruta':          str(ruta),
        'etiqueta_real': etiqueta_real,
        'etiqueta_pred': etiqueta_pred,
        'etiqueta_ok':   etiqueta_pred == etiqueta_real,
        'confianza':     confianza,
        'texto_real':    texto_real,
        'transcripcion': transcripcion,
        'wer':           round(wer_val, 3),
        'importe_real':  importe_real,
        'importe_pred':  importe_pred,
        'importe_ok':    importe_ok,
        'error':         None,
    }


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main(args):
    audios_dir = Path(args.dir)
    servidor   = args.servidor.rstrip('/')

    # Verificar servidor
    print(f"Verificando servidor en {servidor}...", end=' ', flush=True)
    try:
        r = requests.get(f'{servidor}/health', timeout=5)
        print('OK' if r.status_code == 200 else f'Error {r.status_code}')
    except Exception as e:
        print(f'No disponible: {e}')
        print('Arranca Docker con: docker-compose up')
        return

    # Leer registro
    registro = audios_dir / 'resultados_tts.csv'
    if not registro.exists():
        print(f'No se encontró {registro}')
        print('Ejecuta primero: python generar_audios_tts.py')
        return

    df = pd.read_csv(registro)
    df = df[df['ok'] == True].copy()

    if args.voz:
        df = df[df['voz'].str.lower().str.contains(args.voz.lower())]
        print(f"Filtrando por voz '{args.voz}': {len(df)} audios")

    if args.n:
        df = df.head(args.n)

    print(f"Evaluando {len(df)} audios...\n")

    resultados = []
    for i, row in enumerate(df.itertuples(), 1):
        ruta = Path(row.archivo)
        if not ruta.exists():
            continue

        r = evaluar_audio(ruta, row.etiqueta, row.texto, servidor)

        if r.get('error') == 'conexion':
            print('\nError de conexión. Abortando.')
            break

        resultados.append(r)

        if i % 10 == 0 or i == len(df):
            ok_n  = sum(1 for x in resultados if x.get('etiqueta_ok'))
            wer_m = sum(x.get('wer', 1) for x in resultados) / len(resultados)
            print(f'\r  {i}/{len(df)}  clf={ok_n/len(resultados)*100:.1f}%  WER={wer_m:.3f}',
                  end='', flush=True)

    print()

    if not resultados:
        print('Sin resultados.')
        return

    df_res = pd.DataFrame(resultados)
    out    = audios_dir / 'evaluacion_resultados.csv'
    df_res.to_csv(out, index=False)

    # Métricas
    n           = len(df_res)
    clf_acc     = df_res['etiqueta_ok'].mean() * 100
    wer_medio   = df_res['wer'].mean()
    wer_mediana = df_res['wer'].median()
    conf_ok     = df_res[df_res['etiqueta_ok']]['confianza'].mean()
    imp_df      = df_res['importe_ok'].dropna()
    imp_acc     = imp_df.mean() * 100 if len(imp_df) else 0

    print(f"\n{'='*58}")
    print(f"  RESULTADOS  TTS → Vosk → Modelo")
    print(f"{'='*58}")
    print(f"  Audios evaluados         : {n}")

    print(f"\n  Transcripción (Vosk)")
    desc = 'excelente' if wer_medio < 0.1 else 'bueno' if wer_medio < 0.25 else 'regular' if wer_medio < 0.4 else 'malo'
    print(f"    WER medio              : {wer_medio:.3f}  ({desc})")
    print(f"    WER mediana            : {wer_mediana:.3f}")
    print(f"    Perfectas (WER=0)      : {(df_res['wer']==0).sum()} ({(df_res['wer']==0).mean()*100:.1f}%)")

    print(f"\n  Clasificación")
    print(f"    Precisión              : {clf_acc:.1f}%")
    print(f"    Confianza media (✓)    : {conf_ok:.1f}%")

    print(f"\n  Importe (regex)")
    print(f"    Precisión              : {imp_acc:.1f}%  ({len(imp_df)} frases con importe)")

    # Por voz
    voces_unicas = df_res['ruta'].apply(
        lambda r: next((v for v in ['alvaro','elvira','abril','arnau'] if v in r.lower()), 'otra')
    )
    if voces_unicas.nunique() > 1:
        print(f"\n  Por voz")
        print(f"    {'Voz':<12} {'Precisión':>10} {'WER':>8}")
        print(f"    {'─'*12} {'─'*10} {'─'*8}")
        for voz in sorted(voces_unicas.unique()):
            mask = voces_unicas == voz
            sub  = df_res[mask]
            print(f"    {voz:<12} {sub['etiqueta_ok'].mean()*100:>9.1f}% {sub['wer'].mean():>8.3f}")

    # Fallos
    fallos = df_res[~df_res['etiqueta_ok']].head(8)
    if len(fallos):
        print(f"\n  Fallos de clasificación (muestra)")
        print(f"    {'REAL':<10} {'PRED':<10} {'WER':>6}  TEXTO")
        print(f"    {'─'*10} {'─'*10} {'─'*6}  {'─'*30}")
        for _, r in fallos.iterrows():
            print(f"    {str(r['etiqueta_real']):<10} {str(r['etiqueta_pred']):<10} "
                  f"{r['wer']:>6.3f}  {str(r['texto_real'])[:38]}")

    print(f"\n  Resultados guardados en: {out}")
    print(f"{'='*58}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evalúa el pipeline con audios TTS')
    parser.add_argument('--dir',      default=str(AUDIOS_DIR))
    parser.add_argument('--servidor', default=SERVIDOR_URL)
    parser.add_argument('--n',        type=int, default=None)
    parser.add_argument('--voz',      default=None, help='Filtrar por voz (Alvaro/Elvira)')
    main(parser.parse_args())
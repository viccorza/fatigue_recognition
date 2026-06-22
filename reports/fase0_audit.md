# Fase 0 — Reporte de Auditoría y Splits

## 1. Integridad CSV ↔ disco
- Filas en `mapping.csv`: **1001**
- Imágenes en disco: **1001**
- Faltantes en disco: **0**
- Extra en disco (no en CSV): **0**

## 2. Balance
**Por clase:** confusion=197, distraction=204, fatigue=192, joy=203, neutral=205

**Por origen:** real_CAS_normalized=395, synthetic_CAS_anonymized=606

**Sujetos totales:** 46 ({'real_CAS_normalized': 6, 'synthetic_CAS_anonymized': 40})

**Clase × origen:**

| clase | real | synthetic |
|---|---|---|
| fatigue | 72 | 120 |
| confusion | 77 | 120 |
| joy | 81 | 122 |
| distraction | 81 | 123 |
| neutral | 84 | 121 |

## 3. Calidad
- Sujetos sin clase `fatigue`: **0**
- Grupos de duplicados exactos: **1**
- Dimensiones encontradas: {'(1920, 1080)': 295, '(1620, 1080)': 32, '(1280, 720)': 68, '(1024, 1024)': 606}

## 4. Splits (disjuntos por sujeto, estratificados por origen)

| split | sujetos | real | synth | imágenes | fatigue(+) | no-fatigue(−) | fatigue(+) real |
|---|---|---|---|---|---|---|---|
| train | 32 | 4 | 28 | 750 | 147 | 603 | 63 |
| val | 7 | 1 | 6 | 129 | 26 | 103 | 8 |
| test | 7 | 1 | 6 | 122 | 19 | 103 | 1 |

## 5. Gate de validación
- **Sin solape de sujetos entre splits:** ✅ SÍ
- Sin faltantes en disco: ✅

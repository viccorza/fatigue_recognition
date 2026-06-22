# Plan de Desarrollo — Pipeline de Detección de Fatiga Facial

> Documento de planificación modular con gate de validación por fase.
> Basado en `CLAUDE.md` y en la auditoría inicial del dataset `fatigue/`.
> Estado: **Fase 0 COMPLETADA y validada** (ver `reports/fase0_audit.md`). Siguiente: Fase 1 (`preprocess.py`).

---

## 1. Contexto y decisiones tomadas

### 1.1 Objetivo
Construir y evaluar modelos de detección de fatiga a partir de expresiones faciales, en dos fases incrementales:
1. **FER estático (baseline & SOTA):** clasificación de características espaciales globales.
2. **Action Units y anatomía facial (fase avanzada):** análisis de microexpresiones (EAR, AU12, AU26).

### 1.2 Naturaleza del problema (decidido)
- El dataset global comprende **5 categorías**: el estado objetivo `fatigue`, **3 CAS adicionales** (`confusion`, `joy`, `distraction`) y un estado **`neutral` / línea base**.
- La subcarpeta `fatigue/` dentro de `fatigue_recognition/` ya está incluida dentro del dataset completo.
- Objetivo final: **un clasificador independiente por cada CAS** (esquema *one-vs-rest*); los CAS son 4 (`fatigue`, `confusion`, `joy`, `distraction`) → 4 clasificadores.
- Para el detector de **fatiga**:
  - **Positivo:** `fatigue`.
  - **Negativo:** `neutral` + `confusion` + `joy` + `distraction`.
  - Esto da contraste fácil (cara alerta normal) y difícil (otros estados que se parecen a la fatiga).
- El **pipeline es único y reutilizable** para todos los CAS; lo único que cambia por clasificador es qué etiqueta es el positivo.

### 1.3 Hallazgos de la auditoría inicial (carpeta `fatigue/`)
| Aspecto | Valor |
|---|---|
| Imágenes | 192 (183 `.png` + 9 `.jpg`) |
| Clase presente | solo `fatigue` (192/192) — los negativos (`neutral` + `confusion` + `joy` + `distraction`) vendrán del dataset completo |
| Sujetos únicos | 46 |
| Origen | 72 reales (`real_CAS_normalized`) + 120 sintéticas (`synthetic_CAS_anonymized`) |
| Resoluciones | mixtas: 1024×1024 (PNG), 1280×720 (JPG) |
| Metadatos | `mapping_fatigue.csv` con `original_path`, `new_person`, `canonical_emotion`, `sequence` |

### 1.4 Riesgos identificados y mitigaciones
1. **Fuga de identidad:** hay frames secuenciales por sujeto → split **disjunto por sujeto a nivel global**.
2. **Desbalance positivo/negativo:** fatiga quedará en minoría → ponderación de clase / muestreo balanceado para proteger el *recall* (Falsos Negativos).
3. **Confound real vs. sintético:** balancear la proporción real/sintético entre positivos y negativos para que el modelo no aprenda el dominio en vez de la fatiga. **Confirmado en Fase 0:** la resolución revela el origen (sintético = siempre 1024×1024; real = 1920×1080 / 1620×1080 / 1280×720). El resize a 224×224 de `preprocess.py` lo mitiga parcialmente; en Fase 4 se evalúa por origen para descartar que el modelo aprenda el dominio.

---

## 2. Estructura de repositorio propuesta

```
fatigue_recognition/
├── data/
│   ├── raw/                      # dataset original (4 CAS + neutral)
│   ├── processed/                # tensores 224x224 normalizados
│   └── splits/                   # train/val/test por sujeto (.csv)
├── preprocess.py                 # SOLO ROI + normalización (mandato CLAUDE.md)
├── datasets.py                   # Dataset/DataLoader + augmentation
├── models/                       # arquitecturas (fase 1 y 2)
├── train.py                      # entrenamiento (separado del preprocesado)
├── evaluate.py                   # métricas + matriz de confusión
├── analyze_aus.py                # Fase 2: EAR, AU12, AU26
├── configs/                      # hiperparámetros por experimento (YAML)
└── reports/                      # métricas, validaciones, figuras
```

---

## 3. Fases del plan (con gate de validación)

### Fase 0 — Auditoría y splits *(gate de datos)*
- **Entrada:** dataset completo (`fatigue`, `confusion`, `joy`, `distraction`, `neutral`; 5 categorías).
- Auditoría: conteo por clase / sujeto / origen (real-sintético); duplicados; mapa sujeto↔estados.
- Definición del problema de fatiga: positivo = `fatigue`; negativo = `neutral` + `confusion` + `joy` + `distraction`.
- **Split disjunto por sujeto a nivel global** (un sujeto cae en el mismo split en todos los estados).
- **✅ Validación:** ningún sujeto compartido entre splits; tabla de balance positivo/negativo y real/sintético por split; artefactos versionados en `data/splits/`.
- **RESULTADO (ejecutado con `scripts/audit_split.py`, seed=42, 70/15/15 por sujeto):**
  - Integridad: 1001 filas CSV = 1001 imágenes en disco (0 faltantes, 0 extra). 1 grupo de duplicados exactos (benigno: mismo sujeto/clase `person210/confusion`).
  - Balance por clase: fatigue=192, confusion=197, joy=203, distraction=204, neutral=205. Origen: real=395 (6 sujetos), synthetic=606 (40 sujetos). Todos los sujetos tienen ≥1 imagen de fatiga.
  - Splits: **train** 32 suj (4 real / 28 synth), 750 img, fatiga+ 147 / neg 603 · **val** 7 suj (1 real / 6 synth), 129 img, fatiga+ 26 / neg 103 · **test** 7 suj (1 real / 6 synth), 122 img, fatiga+ 19 / neg 103.
  - **Gate: ✅ sin solape de sujetos entre splits.**

### Fase 1 — `preprocess.py` (ROI + normalización)
- Script **independiente** del entrenamiento (mandato CLAUDE.md).
- Detección facial: **RetinaFace MobileNet-0.25** (default) / **Haar Cascade** (fallback CPU).
- Recorte ROI (rostro/ojos/cuello/hombros) → **resize estricto a 224×224** → normalización 0–255 → 0.0–1.0.
- Aumento geométrico definido en la fase de dataset (no aquí).
- **✅ Validación:** imprimir shapes de entrada y salida y confirmar `(224, 224, 3)`; guardar muestras visuales del ROI; reportar tasa de fallos de detección facial.

### Fase 2 — `datasets.py` (carga + augmentation)
- DataLoaders sobre los splits de Fase 0.
- **Ponderación de clase / muestreo balanceado** para proteger el recall de fatiga.
- Albumentations: `ShiftScaleRotate`, `HorizontalFlip`, `RandomBrightnessContrast` (**solo train**).
- **✅ Validación:** visualizar un batch aumentado; confirmar que val/test no se aumentan; verificar shapes y balance efectivo por batch.

### Fase 3 — Modelos baseline FER estático
- **Edge:** MobileNetV2 + Channel Attention (objetivo de inferencia ~33–38 ms).
- **SOTA:** ViT-Base / Swin (parches 16×16).
- Transfer learning desde pesos preentrenados (dataset reducido).
- **✅ Validación:** curvas de entrenamiento sin overfitting severo; comparación Edge vs SOTA en igualdad de split.

### Fase 4 — Evaluación rigurosa
- Métricas: Accuracy, Precision, Recall, F1 + **matriz de confusión**, con foco explícito en **Falsos Negativos** (fatigado clasificado como no-fatigado = peor caso).
- Desglose por sujeto y por origen (real vs. sintético).
- **✅ Validación:** reporte que confirme separación de fatiga frente a `neutral` (fácil) y frente a los otros CAS (difícil) por separado.

### Fase 5 — Action Units y anatomía facial (fase avanzada)
- Extracción con **OpenFace 3.0** (GCN multitarea).
- **EAR** con la fórmula del CLAUDE.md, umbral < 0.25 → ojo cerrado:
  `EAR = (||P2 - P6|| + ||P3 - P5||) / (2 * ||P1 - P4||)`.
- **AU12** (Lip Corner Puller) y **AU26** (Mouth Drop / bostezo).
- **✅ Validación:** correlacionar EAR/AUs con la etiqueta de fatiga; validar EAR contra casos de ojo abierto/cerrado conocidos.

### Fase 6 — Integración y reporte final
- Fusión de señales espaciales (Fase 1/3) + anatómicas (Fase 5).
- Comparativa final de todos los modelos en el test set bloqueado, minimizando FN.
- **Extensión natural:** repetir Fases 0–4 cambiando el positivo para construir los otros 3 clasificadores CAS (`confusion`, `joy`, `distraction`).

---

## 4. Métricas clave (transversal)
- Accuracy, Precision, Recall, F1-Score.
- Prioridad absoluta: **minimizar Falsos Negativos** (ignorar a una persona fatigada es el peor escenario).
- Reporte siempre con matriz de confusión y desglose por origen (real/sintético).

## 5. Próximo paso
Recibir el dataset completo (`fatigue`, `confusion`, `joy`, `distraction`, `neutral`) e indicar su ubicación → arrancar **Fase 0** (auditoría + splits). No se genera código de modelos hasta validar la Fase 0.

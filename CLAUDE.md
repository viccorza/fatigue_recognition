# Reglas Arquitectónicas y de Desarrollo: Pipeline de Detección de Fatiga Facial

## 🎯 Objetivo del Proyecto
Desarrollar y evaluar modelos de detección de fatiga a partir de expresiones faciales. El desarrollo se divide en dos fases incrementales:
1. Baseline con FER Estático: Clasificación de características espaciales globales a partir de imágenes estáticas.
2. Fase Avanzada con Action Units (AUs): Análisis anatómico y de microexpresiones (Fatiga, Parpadeos, Bostezos).

---

## 🛠️ 1. Protocolo de Preprocesamiento y Extracción de ROI (Mandatorio)
Dado que el dataset original contiene resoluciones mixtas y ruido de fondo, todo script de ingestión de datos debe implementar el siguiente pipeline estricto antes de alimentar cualquier arquitectura:

* Detección Facial y Alineación (ROI): Localizar el bounding box del rostro utilizando RetinaFace MobileNet-0.25 (para entornos de múltiples tareas) o Haar Cascade Classifiers (para ejecución rápida en CPU).
* Recorte y Escalado Espacial: Recortar la región aislada del rostro/ojos/cuello/hombros y redimensionarla estrictamente a tensores de 224x224 píxeles.
* Normalización de Canales: Escalar todos los rangos de píxeles de 0-255 a valores de punto flotante 0.0-1.0 utilizando división matricial estándar.
* Aumento Geométrico: Para mejorar la robustez del modelo ante cambios de iluminación, oclusiones o inclinaciones de cabeza, integrar transformaciones como ShiftScaleRotate, HorizontalFlip y RandomBrightnessContrast.

---

## 🧠 2. Estrategia de Evolución de Modelos

### Fase 1: FER Estático (Baseline & SOTA)
* Enfoque de Alta Precisión (SOTA): Implementar Vision Transformers (ViT-Base / Swin) dividiendo las imágenes en parches de 16x16. Esto es ideal para evaluar el contexto global a largo plazo (ej. correlacionar la caída de los ojos con cambios en la boca).
* Alternativa Ligera (Edge Devices): Desplegar EfficientFace o MobileNetV2 con mecanismos de Atención por Canales (Channel Attention) para lograr una inferencia rápida (~33-38ms).

### Fase 2: Action Units y Anatomía Facial (Fase Avanzada)
* Análisis Holístico: Transicionar a la extracción de grafos estructurales de microexpresiones utilizando OpenFace 3.0 (GCN Multitarea unificado).
* Parámetro Objetivo - Eye Aspect Ratio (EAR): Un umbral matemático menor a 0.25 indicará el estado de "ojo cerrado". La fórmula euclidiana de puntos clave a calcular es: EAR = (||P2 - P6|| + ||P3 - P5||) / (2 * ||P1 - P4||).
* Parámetro Objetivo - Lip Corner Puller (AU12): Aislar para detectar cambios en las comisuras.
* Parámetro Objetivo - Mouth Drop (AU26): Indicador primario de bostezo o relajación mandibular extrema.

---

## 💻 3. Comandos y Directivas para el Agente (Claude Code)
Al trabajar en este repositorio, el agente autónomo debe seguir estas directivas:
1. Prioridad de Modularidad: Comienza siempre construyendo (o modificando) un script base llamado `preprocess.py` que se encargue exclusivamente de la extracción del ROI y la normalización. No combines el preprocesamiento con el entrenamiento en el mismo script.
2. Validación de Tensores: Imprime siempre las formas (shapes) de los tensores de entrada y salida después de la extracción del ROI para garantizar que sean de 224x224.
3. Métricas Clave: Al evaluar los modelos, prioriza registrar Accuracy, Precision, Recall y F1-Score, prestando especial atención a los Falsos Negativos (ignorar a un estudiante fatigado es el peor escenario).
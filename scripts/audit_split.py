"""
Fase 0 — Auditoría del dataset CAS_merged y generación de splits disjuntos por sujeto.

Este script NO entrena ni preprocesa imágenes (eso es responsabilidad de preprocess.py).
Se limita a:
  1. Auditar integridad (CSV <-> filesystem, duplicados, dimensiones, balance).
  2. Generar splits train/val/test DISJUNTOS POR SUJETO, estratificados por origen
     (real vs sintético), de forma determinista (seed fijo).
  3. Escribir un reporte de auditoría y las tablas de balance para validar el gate de Fase 0.

Salidas:
  - reports/fase0_audit.json
  - reports/fase0_audit.md
  - data/splits/{train,val,test}.csv
  - data/splits/split_summary.csv

Uso:
  python scripts/audit_split.py
"""

import csv
import json
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

# --- Configuración ---------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "CAS_merged"
MAPPING_CSV = DATASET_DIR / "mapping.csv"
SPLITS_DIR = ROOT / "data" / "splits"
REPORTS_DIR = ROOT / "reports"

SEED = 42                       # coincide con el seed del dataset (summary.json)
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / val / test (a nivel de SUJETO)
TARGET_CLASS = "fatigue"        # positivo del primer clasificador (one-vs-rest)
CLASSES = ["fatigue", "confusion", "joy", "distraction", "neutral"]


def norm_relpath(new_path: str) -> str:
    """El CSV usa separadores Windows ('\\'); normalizar a POSIX."""
    return new_path.replace("\\", "/")


def load_rows():
    with open(MAPPING_CSV, newline="") as f:
        return list(csv.DictReader(f))


def audit(rows):
    """Auditoría de integridad. Devuelve un dict serializable."""
    report = {}

    # --- 1. CSV <-> filesystem -------------------------------------------
    csv_paths = {norm_relpath(r["new_path"]) for r in rows}
    missing = sorted(p for p in csv_paths if not (DATASET_DIR / p).exists())

    disk_paths = {
        str(p.relative_to(DATASET_DIR)).replace("\\", "/")
        for p in DATASET_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    }
    extra = sorted(disk_paths - csv_paths)

    report["integridad"] = {
        "filas_csv": len(rows),
        "imagenes_en_disco": len(disk_paths),
        "faltantes_en_disco": missing,
        "extra_en_disco_no_en_csv": extra,
    }

    # --- 2. Balance por clase / origen / sujeto --------------------------
    per_class = Counter(r["canonical_emotion"] for r in rows)
    per_source = Counter(r["source_dataset"] for r in rows)
    class_x_source = defaultdict(Counter)
    subj_source = {}
    subj_class = defaultdict(Counter)
    for r in rows:
        s = r["new_person"]
        subj_source[s] = r["source_dataset"]
        subj_class[s][r["canonical_emotion"]] += 1
        class_x_source[r["canonical_emotion"]][r["source_dataset"]] += 1

    report["balance"] = {
        "por_clase": dict(per_class),
        "por_origen": dict(per_source),
        "clase_x_origen": {k: dict(v) for k, v in class_x_source.items()},
        "num_sujetos": len(subj_source),
        "sujetos_por_origen": {
            src: sum(1 for v in subj_source.values() if v == src)
            for src in per_source
        },
    }

    # --- 3. Sujetos sin la clase objetivo --------------------------------
    sin_target = sorted(s for s in subj_class if subj_class[s][TARGET_CLASS] == 0)
    report["sujetos_sin_target"] = {"clase": TARGET_CLASS, "sujetos": sin_target}

    # --- 4. Duplicados exactos (hash de contenido) -----------------------
    hashes = defaultdict(list)
    for r in rows:
        p = DATASET_DIR / norm_relpath(r["new_path"])
        if p.exists():
            h = hashlib.md5(p.read_bytes()).hexdigest()
            hashes[h].append(r["new_path"])
    duplicados = {h: paths for h, paths in hashes.items() if len(paths) > 1}
    report["duplicados_exactos"] = {
        "num_grupos": len(duplicados),
        "grupos": duplicados,
    }

    # --- 5. Dimensiones (cabecera, sin decodificar pixeles) --------------
    dims = Counter()
    try:
        from PIL import Image
        for r in rows:
            p = DATASET_DIR / norm_relpath(r["new_path"])
            if p.exists():
                with Image.open(p) as im:
                    dims[im.size] += 1
    except ImportError:
        dims["PIL_no_disponible"] = len(rows)
    report["dimensiones"] = {str(k): v for k, v in dims.items()}

    return report, subj_source, subj_class


def make_splits(subj_source, subj_class):
    """Split DISJUNTO POR SUJETO, estratificado por origen, determinista."""
    rng = random.Random(SEED)
    assignment = {}  # subject -> split

    by_source = defaultdict(list)
    for s, src in subj_source.items():
        by_source[src].append(s)

    for src, subjects in by_source.items():
        subjects = sorted(subjects)          # orden estable antes de barajar
        rng.shuffle(subjects)
        n = len(subjects)
        n_train = round(n * SPLIT_RATIOS[0])
        n_val = round(n * SPLIT_RATIOS[1])
        # garantizar al menos 1 sujeto en val y test si hay material suficiente
        if n >= 3:
            n_train = min(n_train, n - 2)
            n_val = max(n_val, 1)
        for i, s in enumerate(subjects):
            if i < n_train:
                assignment[s] = "train"
            elif i < n_train + n_val:
                assignment[s] = "val"
            else:
                assignment[s] = "test"
    return assignment


def write_splits(rows, assignment, subj_source):
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["split", "new_person", "source_dataset", "canonical_emotion",
                  "is_fatigue", "new_path", "sequence"]

    buckets = defaultdict(list)
    for r in rows:
        split = assignment[r["new_person"]]
        buckets[split].append({
            "split": split,
            "new_person": r["new_person"],
            "source_dataset": r["source_dataset"],
            "canonical_emotion": r["canonical_emotion"],
            "is_fatigue": int(r["canonical_emotion"] == TARGET_CLASS),
            "new_path": norm_relpath(r["new_path"]),
            "sequence": r["sequence"],
        })

    for split, items in buckets.items():
        with open(SPLITS_DIR / f"{split}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(items)

    # --- tabla resumen de balance por split ------------------------------
    summary_rows = []
    for split in ["train", "val", "test"]:
        items = buckets[split]
        subjects = {it["new_person"] for it in items}
        n_real = sum(1 for s in subjects if subj_source[s] == "real_CAS_normalized")
        n_syn = len(subjects) - n_real
        n_pos = sum(it["is_fatigue"] for it in items)
        n_neg = len(items) - n_pos
        pos_real = sum(1 for it in items if it["is_fatigue"] and it["source_dataset"] == "real_CAS_normalized")
        summary_rows.append({
            "split": split,
            "sujetos": len(subjects),
            "sujetos_real": n_real,
            "sujetos_synthetic": n_syn,
            "imagenes": len(items),
            "fatigue_pos": n_pos,
            "no_fatigue_neg": n_neg,
            "fatigue_pos_real": pos_real,
        })

    with open(SPLITS_DIR / "split_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    return buckets, summary_rows


def validate(buckets, assignment):
    """Gate de Fase 0: ningún sujeto compartido entre splits."""
    subs = {sp: {it["new_person"] for it in items} for sp, items in buckets.items()}
    overlaps = {}
    splits = list(subs)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            inter = subs[splits[i]] & subs[splits[j]]
            if inter:
                overlaps[f"{splits[i]}∩{splits[j]}"] = sorted(inter)
    return {"sin_solape_sujetos": not overlaps, "solapes": overlaps}


def write_md_report(report, summary_rows, validation):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    L = []
    L.append("# Fase 0 — Reporte de Auditoría y Splits\n")
    integ = report["integridad"]
    L.append("## 1. Integridad CSV ↔ disco")
    L.append(f"- Filas en `mapping.csv`: **{integ['filas_csv']}**")
    L.append(f"- Imágenes en disco: **{integ['imagenes_en_disco']}**")
    L.append(f"- Faltantes en disco: **{len(integ['faltantes_en_disco'])}**")
    L.append(f"- Extra en disco (no en CSV): **{len(integ['extra_en_disco_no_en_csv'])}**\n")

    bal = report["balance"]
    L.append("## 2. Balance")
    L.append("**Por clase:** " + ", ".join(f"{k}={v}" for k, v in bal["por_clase"].items()))
    L.append("\n**Por origen:** " + ", ".join(f"{k}={v}" for k, v in bal["por_origen"].items()))
    L.append(f"\n**Sujetos totales:** {bal['num_sujetos']} "
             f"({bal['sujetos_por_origen']})\n")
    L.append("**Clase × origen:**\n")
    L.append("| clase | real | synthetic |")
    L.append("|---|---|---|")
    for c in CLASSES:
        cs = bal["clase_x_origen"].get(c, {})
        L.append(f"| {c} | {cs.get('real_CAS_normalized', 0)} | {cs.get('synthetic_CAS_anonymized', 0)} |")

    L.append("\n## 3. Calidad")
    L.append(f"- Sujetos sin clase `{report['sujetos_sin_target']['clase']}`: "
             f"**{len(report['sujetos_sin_target']['sujetos'])}**")
    L.append(f"- Grupos de duplicados exactos: **{report['duplicados_exactos']['num_grupos']}**")
    L.append(f"- Dimensiones encontradas: {report['dimensiones']}\n")

    L.append("## 4. Splits (disjuntos por sujeto, estratificados por origen)\n")
    L.append("| split | sujetos | real | synth | imágenes | fatigue(+) | no-fatigue(−) | fatigue(+) real |")
    L.append("|---|---|---|---|---|---|---|---|")
    for s in summary_rows:
        L.append(f"| {s['split']} | {s['sujetos']} | {s['sujetos_real']} | {s['sujetos_synthetic']} "
                 f"| {s['imagenes']} | {s['fatigue_pos']} | {s['no_fatigue_neg']} | {s['fatigue_pos_real']} |")

    L.append("\n## 5. Gate de validación")
    ok = validation["sin_solape_sujetos"]
    L.append(f"- **Sin solape de sujetos entre splits:** {'✅ SÍ' if ok else '❌ NO'}")
    if not ok:
        L.append(f"  - Solapes: {validation['solapes']}")
    L.append(f"- Sin faltantes en disco: {'✅' if not integ['faltantes_en_disco'] else '❌'}")
    L.append("")
    (REPORTS_DIR / "fase0_audit.md").write_text("\n".join(L))


def main():
    print(f"[Fase 0] Dataset: {DATASET_DIR}")
    rows = load_rows()
    report, subj_source, subj_class = audit(rows)

    assignment = make_splits(subj_source, subj_class)
    buckets, summary_rows = write_splits(rows, assignment, subj_source)
    validation = validate(buckets, assignment)

    report["splits"] = summary_rows
    report["validacion"] = validation
    (REPORTS_DIR).mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "fase0_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    write_md_report(report, summary_rows, validation)

    # --- consola ---------------------------------------------------------
    print(f"  Filas CSV: {report['integridad']['filas_csv']} | "
          f"en disco: {report['integridad']['imagenes_en_disco']} | "
          f"faltantes: {len(report['integridad']['faltantes_en_disco'])} | "
          f"extra: {len(report['integridad']['extra_en_disco_no_en_csv'])}")
    print(f"  Duplicados exactos (grupos): {report['duplicados_exactos']['num_grupos']}")
    print(f"  Dimensiones: {report['dimensiones']}")
    print("  Splits:")
    for s in summary_rows:
        print(f"    {s['split']:5s}: {s['sujetos']:2d} sujetos "
              f"(real={s['sujetos_real']}, synth={s['sujetos_synthetic']}) | "
              f"{s['imagenes']:4d} img | fatigue+={s['fatigue_pos']:3d} neg={s['no_fatigue_neg']:3d}")
    print(f"  GATE sin solape de sujetos: {'OK ✅' if validation['sin_solape_sujetos'] else 'FALLA ❌'}")
    print(f"  Reportes -> {REPORTS_DIR}/fase0_audit.(json|md)")
    print(f"  Splits   -> {SPLITS_DIR}/(train|val|test).csv + split_summary.csv")


if __name__ == "__main__":
    main()

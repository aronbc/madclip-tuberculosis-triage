import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

RAW_DIR = Path("data/raw_tbx11k")
OUT_BASE = Path("data/processed_cascade")
SEED_BASE = Path("MadCLIP/dataset/fewshot_seed")

SHOTS = [1, 2, 4, 8, 16]
NUM_SEEDS = 3  # iterate 0, 1, 2


def parse_supervisely_split(split_dir: Path):
    img_dir = split_dir / "img"
    ann_dir = split_dir / "ann"
    if not img_dir.exists() or not ann_dir.exists():
        raise FileNotFoundError(f"No se encontraron las carpetas img/ y ann/ dentro de {split_dir}")

    records = []
    tag_stats = Counter()

    for img_path in sorted(img_dir.glob("*.png")):
        ann_path = ann_dir / f"{img_path.name}.json"
        if not ann_path.exists():
            continue

        with open(ann_path, "r", encoding="utf-8") as f:
            ann_data = json.load(f)

        tags = [t["name"] for t in ann_data.get("tags", [])]
        if not tags:
            tag_stats["sin_etiqueta"] += 1
            continue

        tag_set = set(tags)
        if "healthy" in tag_set:
            label = "health"
            tag_stats["healthy"] += 1
        elif "sick_but_non-tb" in tag_set:
            label = "sick"
            tag_stats["sick_but_non-tb"] += 1
        elif "active_tb" in tag_set or "active&latent_tb" in tag_set:
            label = "active_tb"
            tag_stats["active_tb (incl. active&latent)"] += 1
        elif "latent_tb" in tag_set:
            label = "latent_tb"
            tag_stats["latent_tb"] += 1
        else:
            # Excluir uncertain_tb para mantener etiquetas limpias y cajas confirmadas
            tag_stats["uncertain_tb (excluida)"] += 1
            continue

        size_info = ann_data.get("size", {})
        width = int(size_info.get("width", 512))
        height = int(size_info.get("height", 512))

        bboxes = []
        for obj in ann_data.get("objects", []):
            if obj.get("geometryType") == "rectangle":
                pts = obj.get("points", {}).get("exterior", [])
                if len(pts) == 2:
                    (x1, y1), (x2, y2) = pts[0], pts[1]
                    bboxes.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))

        clean_name = img_path.name.replace(" ", "_")
        records.append({
            "clean_name": clean_name,
            "img_path": img_path,
            "label": label,
            "bboxes": bboxes,
            "width": width,
            "height": height,
        })

    return records, tag_stats


def save_mask(bboxes, width, height, out_path: Path):
    mask = np.zeros((height, width), dtype=np.uint8)
    for x1, y1, x2, y2 in bboxes:
        ix1 = max(0, int(round(x1)))
        iy1 = max(0, int(round(y1)))
        ix2 = min(width, int(round(x2)))
        iy2 = min(height, int(round(y2)))
        mask[iy1:iy2, ix1:ix2] = 255
    cv2.imwrite(str(out_path), mask)


def build_filter_dataset(filter_name: str, train_recs: list, test_recs: list,
                         good_labels: set, ungood_labels: set, use_masks: bool):
    root = OUT_BASE / f"{filter_name}_AD"
    if root.exists():
        shutil.rmtree(root)

    splits = {"valid": train_recs, "test": test_recs}
    counts = {}

    for split_name, recs in splits.items():
        good_dir = root / split_name / "good" / "img"
        ungood_img_dir = root / split_name / "Ungood" / "img"
        ungood_mask_dir = root / split_name / "Ungood" / "anomaly_mask"

        good_dir.mkdir(parents=True, exist_ok=True)
        ungood_img_dir.mkdir(parents=True, exist_ok=True)
        if use_masks:
            ungood_mask_dir.mkdir(parents=True, exist_ok=True)

        n_good, n_ungood = 0, 0
        for r in recs:
            if r["label"] in good_labels:
                shutil.copy2(r["img_path"], good_dir / r["clean_name"])
                n_good += 1
            elif r["label"] in ungood_labels:
                shutil.copy2(r["img_path"], ungood_img_dir / r["clean_name"])
                if use_masks:
                    save_mask(r["bboxes"], r["width"], r["height"], ungood_mask_dir / r["clean_name"])
                n_ungood += 1
        counts[split_name] = (n_good, n_ungood)

    # Generar archivos fewshot_seed desde 'valid'
    seed_dir = SEED_BASE / filter_name
    seed_dir.mkdir(parents=True, exist_ok=True)
    good_files = sorted(os.listdir(root / "valid" / "good" / "img"))
    ungood_files = sorted(os.listdir(root / "valid" / "Ungood" / "img"))

    for shot in SHOTS:
        seed_file = seed_dir / f"my{shot}-shot.txt"
        lines = []
        for it in range(NUM_SEEDS):
            rng = random.Random(1000 + shot * 10 + it)
            n_sample = rng.sample(good_files, shot)
            a_sample = rng.sample(ungood_files, shot)
            lines.append(f"n-{it}: " + " ".join(n_sample))
            lines.append(f"a-{it}: " + " ".join(a_sample))
        with open(seed_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    print(f"[{filter_name}] Listo -> valid(good={counts['valid'][0]}, ungood={counts['valid'][1]}) | "
          f"test(good={counts['test'][0]}, ungood={counts['test'][1]})")


def save_visual_verification():
    # Guarda una imagen de control con 4 radiografías de TB y sus máscaras superpuestas
    img_dir = OUT_BASE / "TB_Filter1_Det_AD" / "valid" / "Ungood" / "img"
    mask_dir = OUT_BASE / "TB_Filter1_Det_AD" / "valid" / "Ungood" / "anomaly_mask"
    samples = sorted(os.listdir(img_dir))[:4]
    panels = []
    for name in samples:
        img = cv2.imread(str(img_dir / name))
        mask = cv2.imread(str(mask_dir / name), cv2.IMREAD_GRAYSCALE)
        overlay = img.copy()
        overlay[mask > 0] = (0, 0, 255)  # Resaltar lesión en rojo
        blended = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(blended, contours, -1, (0, 255, 0), 2)
        panels.append(cv2.resize(blended, (256, 256)))
    if panels:
        grid = np.hstack(panels)
        out_img = OUT_BASE / "verificacion_mascaras_tb.png"
        cv2.imwrite(str(out_img), grid)
        print(f"\nImagen de verificación visual guardada en: {out_img}")


def main():
    train_recs, train_stats = parse_supervisely_split(RAW_DIR / "train")
    test_recs, test_stats = parse_supervisely_split(RAW_DIR / "val")

    overlap = {r["clean_name"] for r in train_recs} & {r["clean_name"] for r in test_recs}
    assert len(overlap) == 0, f"Fuga de datos detectada: {len(overlap)} imágenes repetidas"

    print("=== Distribución original TBX11K ===")
    print("Train (pool few-shot):", dict(train_stats))
    print("Val   (test cerrado):  ", dict(test_stats))
    print(f"Verificación de fuga de datos OK (0 solapamientos).\n")

    # 1. Filtro 1 Cascada: Sin TB (Sanos + Otra enfermedad) vs Con TB (Activa + Latente)
    build_filter_dataset(
        "TB_Filter1_Det", train_recs, test_recs,
        good_labels={"health", "sick"}, ungood_labels={"active_tb", "latent_tb"}, use_masks=True
    )

    # 2. Ablación Filtro 1: Solo Sanos vs Con TB
    build_filter_dataset(
        "TB_Filter1_OnlyHealth", train_recs, test_recs,
        good_labels={"health"}, ungood_labels={"active_tb", "latent_tb"}, use_masks=True
    )

    # 3. Filtro 2 Cascada: TB Latente vs TB Activa
    build_filter_dataset(
        "TB_Filter2_Stage", train_recs, test_recs,
        good_labels={"latent_tb"}, ungood_labels={"active_tb"}, use_masks=True
    )

    # 4. Filtro 3 Cascada: Sano vs Otra enfermedad (sin bounding boxes)
    build_filter_dataset(
        "TB_Filter3_NonTB", train_recs, test_recs,
        good_labels={"health"}, ungood_labels={"sick"}, use_masks=False
    )

    save_visual_verification()


if __name__ == "__main__":
    main()
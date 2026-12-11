import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
MADCLIP_DIR = PROJECT_ROOT / "MadCLIP"
DATA_ROOT = PROJECT_ROOT / "data/processed_cascade"
SAMPLE_DIR = PROJECT_ROOT / "sample_images"
CKPT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
NORM_BOUNDS_PATH = RESULTS_DIR / "norm_bounds.json"

if str(MADCLIP_DIR) not in sys.path:
    sys.path.insert(0, str(MADCLIP_DIR))

from CLIP.adapter_shared import CLIP_Inplanted
from CLIP.clip import create_model
from loss import Loss_detection
from Prompt.promptChooser import PromptChooser

st.set_page_config(
    page_title="Triaje Jerárquico de Tuberculosis | MadCLIP",
    page_icon="🫁",
    layout="wide",
)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

TF_IMAGE = transforms.Compose([
    transforms.Resize((240, 240), Image.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
    ),
])


def _load_single_stage(ckpt_path: Path, obj_name: str, text_mood: str):
    args = SimpleNamespace(
        model_name="ViT-L-14-336",
        pretrain="openai",
        obj=obj_name,
        img_size=240,
        features_list=[6, 12, 18, 24],
        learning_rate=0.001,
        text_mood=text_mood,
        contrast_mood="yes",
        dec_type="mean",
        loss_type="sigmoid",
        visionA="MFCFC",
    )

    clip_model = create_model(
        model_name=args.model_name,
        img_size=args.img_size,
        device=DEVICE,
        pretrained=args.pretrain,
        require_pretrained=True,
    ).to(DEVICE).eval()

    model = CLIP_Inplanted(args, clip_model=clip_model).to(DEVICE).eval()
    loss_det = Loss_detection(
        args=args,
        device=DEVICE,
        loss_type=args.loss_type,
        dec_type=args.dec_type,
        lr=args.learning_rate,
    )
    text_chooser = PromptChooser(clip_model, args, DEVICE).to(DEVICE)

    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    model.normal_det_adapters.load_state_dict(checkpoint["normal_det_adapters"])
    model.abnormal_det_adapters.load_state_dict(checkpoint["abnormal_det_adapters"])

    if text_mood == "fix":
        text_chooser.text_features_fix = checkpoint["text_features_fix"].to(DEVICE)
    elif text_mood == "learnable_all":
        text_chooser.prompt_maker_normal.load_state_dict(checkpoint["prompt_maker_normal"])
        text_chooser.prompt_maker_abnormal.load_state_dict(checkpoint["prompt_maker_abnormal"])
    else:
        text_chooser.prompt_maker_abnormal.load_state_dict(checkpoint["prompt_maker_abnormal"])

    text_chooser.eval()
    with torch.no_grad():
        text_features = text_chooser()

    return model, loss_det, text_features


@torch.no_grad()
def _forward_raw(model, loss_det, text_features, tensor_imgs: torch.Tensor, has_masks: bool):
    with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
        _, det_model, seg_model = model(tensor_imgs, text_features)

        det_b = 0
        for layer_out in det_model:
            det_b += loss_det.validation(layer_out)
        det_raw = det_b.detach().cpu().numpy().astype(np.float32)

        if has_masks:
            layer_maps = []
            for seg_out in seg_model:
                seg_sync = loss_det.sync_AS(seg_out)
                amap = 0.5 * (1.0 - seg_sync[:, 0, :, :]) + 0.5 * seg_sync[:, 1, :, :]
                layer_maps.append(amap.detach().cpu().numpy())
            smap = np.mean(np.stack(layer_maps), axis=0).astype(np.float32)
            seg_raw = smap.reshape(smap.shape[0], -1).max(axis=1)
            return det_raw, seg_raw, smap

    return det_raw, None, None


def compute_and_save_bounds(stage1, stage2, samples_per_class: int | None = 50, batch_size: int = 32) -> dict:
    m1, ld1, tf1 = stage1
    m2, ld2, tf2 = stage2

    folders = [
        DATA_ROOT / "TB_Etapa2_NonTB_AD/test/good/img",
        DATA_ROOT / "TB_Etapa2_NonTB_AD/test/Ungood/img",
        DATA_ROOT / "TB_Etapa1_Det_AD/test/Ungood/img",
    ]
    ref_paths = []
    for folder in folders:
        if folder.exists():
            files = sorted(folder.glob("*.png"))
            if samples_per_class is not None and len(files) > samples_per_class:
                idx = np.linspace(0, len(files) - 1, samples_per_class, dtype=int)
                files = [files[i] for i in idx]
            ref_paths.extend(files)

    if len(ref_paths) < 6:
        return {"d1_min": 0.0, "d1_max": 4.0, "s1_min": 0.0, "s1_max": 1.0, "d2_min": 0.0, "d2_max": 4.0}

    d1_all, s1_all, d2_all = [], [], []
    for i in range(0, len(ref_paths), batch_size):
        batch = torch.stack([TF_IMAGE(Image.open(p).convert("RGB")) for p in ref_paths[i : i + batch_size]]).to(DEVICE)
        d1_b, s1_b, _ = _forward_raw(m1, ld1, tf1, batch, has_masks=True)
        d2_b, _, _ = _forward_raw(m2, ld2, tf2, batch, has_masks=False)
        d1_all.extend(d1_b.tolist())
        s1_all.extend(s1_b.tolist())
        d2_all.extend(d2_b.tolist())

    bounds = {
        "d1_min": float(np.min(d1_all)),
        "d1_max": float(np.max(d1_all)),
        "s1_min": float(np.min(s1_all)),
        "s1_max": float(np.max(s1_all)),
        "d2_min": float(np.min(d2_all)),
        "d2_max": float(np.max(d2_all)),
        "n_ref": len(ref_paths),
    }
    NORM_BOUNDS_PATH.write_text(json.dumps(bounds, indent=2), encoding="utf-8")
    return bounds


@st.cache_resource(show_spinner="Cargando modelos MadCLIP (Etapa 1 y Etapa 2)...")
def load_cascade_pipeline():
    e1_ckpt = CKPT_DIR / "etapa1_tb_det_fix.pth"
    e2_ckpt = CKPT_DIR / "etapa2_nontb_learnable.pth"
    if not e1_ckpt.exists() or not e2_ckpt.exists():
        raise FileNotFoundError(
            "Faltan los checkpoints 'etapa1_tb_det_fix.pth' o 'etapa2_nontb_learnable.pth' en checkpoints/."
        )

    m1, ld1, tf1 = _load_single_stage(e1_ckpt, "TB_Etapa1_Det", "fix")
    m2, ld2, tf2 = _load_single_stage(e2_ckpt, "TB_Etapa2_NonTB", "learnable_all")

    if NORM_BOUNDS_PATH.exists():
        bounds = json.loads(NORM_BOUNDS_PATH.read_text(encoding="utf-8"))
    else:
        bounds = compute_and_save_bounds((m1, ld1, tf1), (m2, ld2, tf2), samples_per_class=50)

    return (m1, ld1, tf1), (m2, ld2, tf2), bounds


def predict_single_xray(pil_img: Image.Image, stage1, stage2, bounds: dict):
    m1, ld1, tf1 = stage1
    m2, ld2, tf2 = stage2

    x = TF_IMAGE(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)
    d1_raw, s1_raw, smap = _forward_raw(m1, ld1, tf1, x, has_masks=True)
    d2_raw, _, _ = _forward_raw(m2, ld2, tf2, x, has_masks=False)

    d1_norm = np.clip((d1_raw[0] - bounds["d1_min"]) / (1e-8 + bounds["d1_max"] - bounds["d1_min"]), 0.0, 1.0)
    s1_norm = np.clip((s1_raw[0] - bounds["s1_min"]) / (1e-8 + bounds["s1_max"] - bounds["s1_min"]), 0.0, 1.0)
    p_tb = float(0.5 * d1_norm + 0.5 * s1_norm)

    p_nontb = float(
        np.clip((d2_raw[0] - bounds["d2_min"]) / (1e-8 + bounds["d2_max"] - bounds["d2_min"]), 0.0, 1.0)
    )

    probs_3class = {
        "Normal": float((1.0 - p_tb) * (1.0 - p_nontb)),
        "Otra Enf. (No-TB)": float((1.0 - p_tb) * p_nontb),
        "Tuberculosis": p_tb,
    }
    return p_tb, p_nontb, probs_3class, smap[0]


def render_red_overlay(
    pil_img: Image.Image,
    anomaly_map: np.ndarray,
    show_overlay: bool,
    max_alpha: float = 0.55,
    percentile_cutoff: float = 75.0,
) -> np.ndarray:
    """Tiñe en rojo translúcido solo las zonas de anomalía detectadas, sin puntos ni contornos."""
    rgb = np.array(pil_img.convert("RGB"), dtype=np.float32)
    if not show_overlay:
        return rgb.astype(np.uint8)

    h, w = rgb.shape[:2]
    amap_resized = cv2.resize(anomaly_map, (w, h), interpolation=cv2.INTER_CUBIC)
    amap_norm = (amap_resized - amap_resized.min()) / (1e-8 + amap_resized.max() - amap_resized.min())

    cutoff = np.percentile(amap_norm, percentile_cutoff)
    intensity = np.clip((amap_norm - cutoff) / (1e-8 + 1.0 - cutoff), 0.0, 1.0)
    intensity = np.power(intensity, 1.25)

    alpha_mask = (intensity * max_alpha)[..., None]
    red_layer = np.zeros_like(rgb)
    red_layer[..., 0] = 235.0
    red_layer[..., 1] = 28.0
    red_layer[..., 2] = 36.0

    blended = rgb * (1.0 - alpha_mask) + red_layer * alpha_mask
    return np.clip(blended, 0, 255).astype(np.uint8)


# ==============================================================================
# INTERFAZ DE USUARIO (STREAMLIT)
# ==============================================================================
st.title("🫁 Sistema Jerárquico de Detección y Localización de Tuberculosis")
st.caption(
    "Arquitectura MadCLIP en Cascada de 2 Etapas (ViT-L/14-336, k=16 Few-Shot) · "
    "Clasificación en 3 Clases Clínicas: Normal | Otra Enfermedad (No-TB) | Tuberculosis"
)

stage1, stage2, bounds = load_cascade_pipeline()

with st.sidebar:
    st.header("Configuración del Sistema")
    st.info(f"**Hardware activo:** `{DEVICE}`\n\n**Escala calibrada:** `{bounds.get('n_ref', 150)} imgs`")

    th_e1 = st.slider(
        "Umbral Etapa 1 — Tuberculosis (TB_Etapa1_Det)",
        min_value=0.1000,
        max_value=0.9900,
        value=0.9417,
        step=0.0005,
        format="%.4f",
        help="Valor calibrado por Youden en TBX11K: 0.9417",
    )
    th_e2 = st.slider(
        "Umbral Etapa 2 — Otra Enf. No-TB (TB_Etapa2_NonTB)",
        min_value=0.1000,
        max_value=0.9900,
        value=0.3329,
        step=0.0005,
        format="%.4f",
        help="Valor calibrado por Youden en TBX11K: 0.3329",
    )
    alpha_overlay = st.slider(
        "Intensidad del Sombreado Rojo",
        min_value=0.20,
        max_value=0.85,
        value=0.55,
        step=0.05,
    )
    force_show_overlay = st.checkbox(
        "Mostrar sombreado rojo aunque el resultado sea Normal",
        value=False,
        help="Por defecto en casos normales no se pinta nada; activa esto solo para inspección.",
    )

    if st.button("Recalibrar escala exacta (1,800 imgs)", use_container_width=True):
        with st.spinner("Calculando extremos globales sobre las 1,800 imágenes de test..."):
            compute_and_save_bounds(stage1, stage2, samples_per_class=None, batch_size=32)
            st.cache_resource.clear()
            st.rerun()

    st.divider()
    st.markdown(
        "**Flujo de decisión:**\n"
        "1. **Etapa 1 (`fix`):** Evalúa signos de *Tuberculosis* y localiza lesiones.\n"
        "2. **Etapa 2 (`learnable_all`):** Si descarta TB, diferencia *Normal* vs. *Otra Enf. (No-TB)*."
    )
    st.warning(
        "Aviso: Prototipo académico de apoyo al triaje radiológico. "
        "No sustituye la interpretación de un médico radiólogo."
    )

tab_inferencia, tab_metricas = st.tabs([
    "🔬 Diagnóstico y Localización en Radiografía",
    "📊 Métricas de Validación (TBX11K & Chest-RSNA)",
])

with tab_inferencia:
    col_up, col_demo = st.columns([2, 1])
    with col_up:
        uploaded_file = st.file_uploader(
            "Sube una radiografía de tórax frontal (PNG, JPG, JPEG)",
            type=["png", "jpg", "jpeg"],
        )

    selected_pil = None
    source_label = ""

    with col_demo:
        st.markdown("**O prueba con una muestra del set de test:**")
        demo_choice = st.selectbox(
            "Muestra rápida (TBX11K test)",
            ["Ninguna", "Caso Tuberculosis (TB)", "Caso Otra Enf. (No-TB)", "Caso Normal"],
            label_visibility="collapsed",
        )
        if demo_choice != "Ninguna":
            demo_map = {
                "Caso Tuberculosis (TB)": DATA_ROOT / "TB_Etapa1_Det_AD/test/Ungood/img",
                "Caso Otra Enf. (No-TB)": DATA_ROOT / "TB_Etapa2_NonTB_AD/test/Ungood/img",
                "Caso Normal": DATA_ROOT / "TB_Etapa2_NonTB_AD/test/good/img",
            }
            prefix_map = {
                "Caso Tuberculosis (TB)": "tb*.png",
                "Caso Otra Enf. (No-TB)": "s*.png",
                "Caso Normal": "h*.png",
            }
            target_dir = demo_map[demo_choice]
            if target_dir.exists():
                sample_files = sorted(target_dir.glob("*.png"))
            else:
                sample_files = sorted(SAMPLE_DIR.glob(prefix_map[demo_choice]))

            if sample_files:
                sample_idx = st.number_input(
                    f"Índice de muestra (1 - {len(sample_files)})",
                    min_value=1,
                    max_value=len(sample_files),
                    value=1,
                    step=1,
                )
                chosen_file = sample_files[int(sample_idx) - 1]
                selected_pil = Image.open(chosen_file).convert("RGB")
                source_label = f"{demo_choice} ({chosen_file.name})"

    if uploaded_file is not None:
        selected_pil = Image.open(uploaded_file).convert("RGB")
        source_label = f"Archivo cargado: {uploaded_file.name}"

    if selected_pil is not None:
        st.caption(f"Analizando: **{source_label}**")
        with st.spinner("Ejecutando cascada diagnóstica de 2 etapas..."):
            p_tb, p_nontb, probs_3class, amap = predict_single_xray(selected_pil, stage1, stage2, bounds)

            is_tb = p_tb >= th_e1
            is_nontb = (not is_tb) and (p_nontb >= th_e2)
            has_finding = is_tb or is_nontb

            if is_tb:
                cap_right = "2. Localización de Tuberculosis (Sombreado Rojo)"
            elif is_nontb:
                cap_right = "2. Localización de Anomalía Pulmonar No-TB (Sombreado Rojo)"
            elif force_show_overlay:
                cap_right = "2. Inspección de Activación Interna (Modo Manual)"
            else:
                cap_right = "2. Sin hallazgos patológicos (Radiografía Normal)"

            overlay_img = render_red_overlay(
                selected_pil,
                amap,
                show_overlay=(has_finding or force_show_overlay),
                max_alpha=alpha_overlay,
            )

        if is_tb:
            st.error(
                f"### 🚨 Resultado: TUBERCULOSIS DETECTADA (Etapa 1)\n"
                f"Puntaje Etapa 1: **{p_tb:.4f}** (Umbral: `{th_e1:.4f}`). "
                f"Las regiones sospechosas se resaltan en rojo."
            )
        elif is_nontb:
            st.warning(
                f"### ⚠️ Resultado: OTRA ENFERMEDAD PULMONAR (NO-TB) (Etapa 1 → Etapa 2)\n"
                f"Etapa 1 descartó TB (**{p_tb:.4f}** < `{th_e1:.4f}`), pero Etapa 2 detectó "
                f"anomalía pulmonar no tuberculosa (**{p_nontb:.4f}** ≥ `{th_e2:.4f}`)."
            )
        else:
            st.success(
                f"### ✅ Resultado: RADIOGRAFÍA NORMAL (Etapa 1 → Etapa 2)\n"
                f"Sin hallazgos de TB (**{p_tb:.4f}** < `{th_e1:.4f}`) ni otras patologías "
                f"pulmonares (**{p_nontb:.4f}** < `{th_e2:.4f}`)."
            )

        c1, c2 = st.columns(2)
        with c1:
            st.image(selected_pil, caption="1. Radiografía Original", use_container_width=True)
        with c2:
            st.image(overlay_img, caption=cap_right, use_container_width=True)

        st.subheader("Distribución de Probabilidad por Clase Diagnóstica")
        m1_col, m2_col, m3_col = st.columns(3)
        m1_col.metric("Normal", f"{probs_3class['Normal']:.2%}")
        m2_col.metric("Otra Enf. (No-TB)", f"{probs_3class['Otra Enf. (No-TB)']:.2%}")
        m3_col.metric("Tuberculosis", f"{probs_3class['Tuberculosis']:.2%}")

        df_probs = pd.DataFrame({
            "Clase": list(probs_3class.keys()),
            "Probabilidad": list(probs_3class.values()),
        }).set_index("Clase")
        st.bar_chart(df_probs)
    else:
        st.info("Sube una radiografía o selecciona una muestra de prueba en la parte superior para iniciar.")

with tab_metricas:
    st.subheader("Tabla de Métricas por Clase Diagnóstica (TBX11K — 1,800 imágenes)")
    csv_3c = RESULTS_DIR / "metricas_3clases.csv"
    if csv_3c.exists():
        st.dataframe(pd.read_csv(csv_3c, keep_default_na=False), use_container_width=True, hide_index=True)
    else:
        st.warning("Aún no se ha generado 'results/metricas_3clases.csv'.")

    fig_3c = RESULTS_DIR / "resultados_3clases_tbx11k.png"
    if fig_3c.exists():
        st.image(
            str(fig_3c),
            caption="Matriz de Confusión 3x3 y Curvas ROC Conjuntas (TBX11K)",
            use_container_width=True,
        )

    st.subheader("Comparativa frente a Baseline y Validación Externa Zero-Shot (Chest-RSNA)")
    csv_comp = RESULTS_DIR / "comparacion_paper_vs_tbx11k.csv"
    if csv_comp.exists():
        st.dataframe(pd.read_csv(csv_comp, keep_default_na=False), use_container_width=True, hide_index=True)
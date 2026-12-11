# Sistema Jerárquico de Detección y Localización de Tuberculosis (MadCLIP)

Prototipo clínico en cascada de dos etapas basado en MadCLIP (ViT-L/14-336, k=16 Few-Shot) para triaje de radiografías de tórax en tres clases (**Normal**, **Otra Enfermedad No-TB** y **Tuberculosis**) con localización débilmente supervisada.

## Estructura del Proyecto
- `app.py`: Interfaz web interactiva del prototipo funcional (Streamlit).
- `MadCLIP/`: Código fuente de la arquitectura multimodal y adaptadores.
- `checkpoints/`: Pesos entrenados del sistema.
- `scripts/`: Scripts de preparación de datos, entrenamiento y evaluación.
- `notebooks/`: Notebooks de preparación (`01`), entrenamiento (`02`) y evaluación (`03`).
- `results/`: Tablas de métricas y matriz de confusión.
- `sample_images/`: Radiografías de muestra para pruebas rápidas.

## Instalación y Ejecución
1. Clonar el repositorio e ingresar a la carpeta:
   ```bash
   git clone https://github.com/aronbc/madclip-tuberculosis-triage.git
   cd madclip-tuberculosis-triage
   ```
2. Crear y activar el entorno virtual (Windows):
   ```powershell
   python -m venv venv_madclip
   .\venv_madclip\Scripts\activate
   ```
3. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
4. Descargar los pesos de la Etapa 2 (`etapa2_nontb_learnable.pth`, 407 MB) desde [Google Drive](https://drive.google.com/drive/folders/1aP-l3tGgL4KTYU5qNI-W6J2W4W8TOS3r?usp=sharing) y colocarlos dentro de la carpeta `checkpoints/` (junto a `etapa1_tb_det_fix.pth`).
5. Ejecutar el prototipo funcional:
   ```bash
   streamlit run app.py
   ```

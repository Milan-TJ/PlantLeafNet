"""
PlantLeafNet - Section 4: Gradio Web Demo
Interactive plant disease detection with confidence thresholding
and result explanation.

Run on Colab:
    !python app/app.py

Or launch with public URL (share with your mentor):
    !python app/app.py --share
"""

import sys
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import gradio as gr

# Add src to path so we can import models
sys.path.append(str(Path(__file__).parent.parent / "src"))
from models import build_model

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CKPT_DIR    = Path("outputs/checkpoints")
NUM_CLASSES = 38
IMAGE_SIZE  = 224
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# PlantVillage class names — must match sorted() order used in training
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

DISPLAY_NAMES = {c: c.replace("___", " — ").replace("_", " ") for c in CLASS_NAMES}

DISEASE_INFO = {
    "Apple___Apple_scab":           {"severity":"Moderate",  "description":"Fungal disease causing dark scaly lesions on leaves and fruit.",         "action":"Apply fungicide. Remove infected leaves. Improve air circulation."},
    "Apple___Black_rot":            {"severity":"High",      "description":"Fungal disease causing black sunken lesions on fruit and leaf spots.",    "action":"Prune infected branches. Apply copper-based fungicide."},
    "Apple___Cedar_apple_rust":     {"severity":"Moderate",  "description":"Fungal disease with orange spots on leaves; requires two host plants.",   "action":"Remove nearby juniper/cedar trees. Apply fungicide in spring."},
    "Apple___healthy":              {"severity":"None",      "description":"Plant appears healthy with no visible disease symptoms.",                  "action":"Continue regular monitoring and preventive care."},
    "Blueberry___healthy":          {"severity":"None",      "description":"Plant appears healthy.",                                                   "action":"Continue regular monitoring."},
    "Cherry_(including_sour)___Powdery_mildew": {"severity":"Moderate","description":"Fungal disease producing white powdery coating on leaves.","action":"Apply sulphur-based fungicide. Improve air circulation."},
    "Cherry_(including_sour)___healthy": {"severity":"None","description":"Plant appears healthy.","action":"Continue regular monitoring."},
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {"severity":"High","description":"Fungal disease causing rectangular grey lesions on leaves.","action":"Apply fungicide. Rotate crops. Use resistant varieties."},
    "Corn_(maize)___Common_rust_":  {"severity":"Moderate",  "description":"Fungal disease with brick-red pustules on both leaf surfaces.",           "action":"Apply fungicide early. Plant resistant hybrids."},
    "Corn_(maize)___Northern_Leaf_Blight": {"severity":"High","description":"Fungal disease with long cigar-shaped grey-green lesions.",             "action":"Apply fungicide. Use resistant varieties. Rotate crops."},
    "Corn_(maize)___healthy":       {"severity":"None",      "description":"Plant appears healthy.",                                                   "action":"Continue regular monitoring."},
    "Grape___Black_rot":            {"severity":"High",      "description":"Fungal disease causing black shrivelled fruit and leaf lesions.",          "action":"Remove mummified fruit. Apply fungicide from bud break."},
    "Grape___Esca_(Black_Measles)": {"severity":"High",      "description":"Complex fungal disease causing tiger-stripe leaf patterns and fruit spots.","action":"Prune infected wood. No cure — manage vine health."},
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {"severity":"Moderate","description":"Fungal disease with angular dark spots on leaves.","action":"Apply fungicide. Improve canopy management."},
    "Grape___healthy":              {"severity":"None",      "description":"Plant appears healthy.",                                                   "action":"Continue regular monitoring."},
    "Orange___Haunglongbing_(Citrus_greening)": {"severity":"Critical","description":"Bacterial disease spread by psyllid insects. No cure — kills trees.","action":"Remove infected trees immediately. Control psyllid populations."},
    "Peach___Bacterial_spot":       {"severity":"Moderate",  "description":"Bacterial disease causing water-soaked spots on leaves and fruit.",        "action":"Apply copper bactericide. Avoid overhead irrigation."},
    "Peach___healthy":              {"severity":"None",      "description":"Plant appears healthy.",                                                   "action":"Continue regular monitoring."},
    "Pepper,_bell___Bacterial_spot":{"severity":"Moderate",  "description":"Bacterial disease causing water-soaked lesions on leaves and fruit.",      "action":"Apply copper bactericide. Use disease-free seed."},
    "Pepper,_bell___healthy":       {"severity":"None",      "description":"Plant appears healthy.",                                                   "action":"Continue regular monitoring."},
    "Potato___Early_blight":        {"severity":"Moderate",  "description":"Fungal disease with dark concentric rings on older leaves.",               "action":"Apply fungicide. Remove infected leaves. Ensure crop rotation."},
    "Potato___Late_blight":         {"severity":"Critical",  "description":"Water mould causing rapid decay. Historically caused the Irish Famine.",   "action":"Apply fungicide immediately. Destroy infected tubers. Improve drainage."},
    "Potato___healthy":             {"severity":"None",      "description":"Plant appears healthy.",                                                   "action":"Continue regular monitoring."},
    "Raspberry___healthy":          {"severity":"None",      "description":"Plant appears healthy.",                                                   "action":"Continue regular monitoring."},
    "Soybean___healthy":            {"severity":"None",      "description":"Plant appears healthy.",                                                   "action":"Continue regular monitoring."},
    "Squash___Powdery_mildew":      {"severity":"Moderate",  "description":"Fungal disease producing white powdery coating on leaf surfaces.",         "action":"Apply potassium bicarbonate or sulphur spray."},
    "Strawberry___Leaf_scorch":     {"severity":"Moderate",  "description":"Fungal disease causing purple blotches and leaf margin scorch.",           "action":"Apply fungicide. Remove infected leaves. Avoid wetting foliage."},
    "Strawberry___healthy":         {"severity":"None",      "description":"Plant appears healthy.",                                                   "action":"Continue regular monitoring."},
    "Tomato___Bacterial_spot":      {"severity":"Moderate",  "description":"Bacterial disease causing small water-soaked spots on leaves and fruit.",  "action":"Apply copper bactericide. Use disease-free transplants."},
    "Tomato___Early_blight":        {"severity":"Moderate",  "description":"Fungal disease with dark concentric rings (target spots) on lower leaves.","action":"Remove infected leaves. Apply fungicide. Ensure proper plant spacing."},
    "Tomato___Late_blight":         {"severity":"Critical",  "description":"Water mould causing rapid decay of leaves, stems, and fruit.",             "action":"Remove infected plants. Apply copper fungicide. Avoid overhead irrigation."},
    "Tomato___Leaf_Mold":           {"severity":"Moderate",  "description":"Fungal disease with yellow patches above and olive mould below leaves.",   "action":"Improve ventilation. Apply fungicide. Reduce humidity."},
    "Tomato___Septoria_leaf_spot":  {"severity":"Moderate",  "description":"Fungal disease with small circular spots with dark borders.",              "action":"Remove infected leaves. Apply fungicide. Avoid overhead watering."},
    "Tomato___Spider_mites Two-spotted_spider_mite": {"severity":"Moderate","description":"Pest infestation causing stippled yellowing leaves and webbing.","action":"Apply miticide or neem oil. Increase humidity. Introduce predatory mites."},
    "Tomato___Target_Spot":         {"severity":"Moderate",  "description":"Fungal disease with concentric ring lesions on leaves and fruit.",         "action":"Apply fungicide. Improve air circulation. Rotate crops."},
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {"severity":"Critical","description":"Viral disease spread by whiteflies causing leaf curling and yellowing.","action":"Control whitefly populations. Remove infected plants. Use resistant varieties."},
    "Tomato___Tomato_mosaic_virus": {"severity":"High",      "description":"Viral disease causing mosaic leaf discolouration and distortion.",         "action":"Remove infected plants. Disinfect tools. Use resistant varieties."},
    "Tomato___healthy":             {"severity":"None",      "description":"Plant appears healthy.",                                                   "action":"Continue regular monitoring."},
}

SEVERITY_COLORS = {
    "None":    "#27ae60",
    "Moderate":"#f39c12",
    "High":    "#e67e22",
    "Critical":"#e74c3c",
}

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def load_models() -> dict:
    loaded = {}
    for name in ["efficientnet_b0", "mobilenet_v2"]:
        ckpt_path = CKPT_DIR / f"{name}_best.pth"
        if not ckpt_path.exists():
            print(f"Warning: {ckpt_path} not found")
            continue
        try:
            model = build_model(name, num_classes=NUM_CLASSES, pretrained=False)
            ckpt  = torch.load(ckpt_path, map_location=DEVICE)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(DEVICE).eval()
            loaded[name] = model
            print(f"Loaded {name} ✓")
        except Exception as e:
            print(f"Failed to load {name}: {e}")
    return loaded

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
TRANSFORM = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2(),
])

def preprocess(pil_image: Image.Image) -> torch.Tensor:
    arr = np.array(pil_image.convert("RGB"))
    return TRANSFORM(image=arr)["image"].unsqueeze(0).to(DEVICE)

@torch.no_grad()
def predict(image: Image.Image, model: nn.Module, threshold: float):
    tensor = preprocess(image)
    probs  = torch.softmax(model(tensor), dim=1).squeeze().cpu().numpy()
    top5   = np.argsort(probs)[::-1][:5]

    top5_conf  = {DISPLAY_NAMES[CLASS_NAMES[i]]: float(probs[i]) for i in top5}
    top_class  = CLASS_NAMES[top5[0]]
    top_conf   = float(probs[top5[0]])

    if top_conf < threshold:
        html = f"""<div style='padding:16px;background:#fff3cd;border-radius:8px;
                   border-left:4px solid #ffc107'>
                   <h3 style='margin:0 0 8px'>⚠️ Low Confidence ({top_conf*100:.1f}%)</h3>
                   <p style='margin:0'>Confidence below threshold of {threshold*100:.0f}%.
                   Try a clearer, closer image of the leaf.</p></div>"""
        return f"Uncertain ({top_conf*100:.1f}%)", top5_conf, html

    info    = DISEASE_INFO.get(top_class, {"severity":"See specialist",
              "description":"Consult an agronomist.","action":"Document and seek expert advice."})
    sev_col = SEVERITY_COLORS.get(info["severity"], "#8e44ad")
    icon    = "✅" if "healthy" in top_class else "🔴"

    html = f"""
    <div style='padding:16px;border-radius:8px;border:1px solid #ddd;font-family:sans-serif'>
        <h3 style='margin:0 0 12px'>{icon} {DISPLAY_NAMES[top_class]}</h3>
        <p style='margin:0 0 8px'><strong>Confidence:</strong> {top_conf*100:.2f}%</p>
        <p style='margin:0 0 8px'><strong>Severity:</strong>
            <span style='background:{sev_col};color:white;padding:2px 10px;
            border-radius:12px;font-size:13px'>{info["severity"]}</span></p>
        <p style='margin:0 0 8px'><strong>What it is:</strong> {info["description"]}</p>
        <div style='background:#f8f9fa;padding:10px;border-radius:6px;margin-top:8px'>
            <strong>Recommended action:</strong><br>{info["action"]}
        </div>
    </div>"""
    return DISPLAY_NAMES[top_class], top5_conf, html

# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
def build_demo(models: dict) -> gr.Blocks:
    choices = list(models.keys())
    if not choices:
        raise RuntimeError("No models loaded.")

    with gr.Blocks(title="PlantLeafNet", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🌿 PlantLeafNet — Plant Disease Detection\n"
                    "Upload a leaf image to detect disease across 38 classes (14 crops).")

        with gr.Row():
            with gr.Column(scale=1):
                img_in      = gr.Image(type="pil", label="Leaf image")
                model_drop  = gr.Dropdown(choices=choices, value=choices[0], label="Model")
                threshold   = gr.Slider(0.3, 0.99, value=0.7, step=0.05,
                                        label="Confidence threshold")
                btn         = gr.Button("🔍 Detect Disease", variant="primary")

            with gr.Column(scale=1):
                lbl_out  = gr.Label(label="Prediction")
                conf_out = gr.Label(num_top_classes=5, label="Top-5 probabilities")
                expl_out = gr.HTML(label="Explanation")

        def run(img, mdl, thr):
            if img is None:
                return "No image", {}, "<p>Please upload an image first.</p>"
            return predict(img, models[mdl], thr)

        for trigger in [btn.click, img_in.change]:
            trigger(fn=run, inputs=[img_in, model_drop, threshold],
                    outputs=[lbl_out, conf_out, expl_out])

        gr.Markdown("---\n**EfficientNetB0:** 99.79% val acc &nbsp;|&nbsp; "
                    "**MobileNetV2:** 99.35% val acc &nbsp;|&nbsp; "
                    "PlantVillage dataset · 54,306 images · 38 classes")
    return demo

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share",    action="store_true")
    parser.add_argument("--port",     type=int, default=7860)
    parser.add_argument("--ckpt_dir", type=str, default="outputs/checkpoints")
    args = parser.parse_args()

    CKPT_DIR = Path(args.ckpt_dir)
    models   = load_models()
    demo     = build_demo(models)
    demo.launch(server_port=args.port, share=args.share, show_error=True)

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from torchvision import models, transforms
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler


@st.cache_resource
def load_models():
    """Load embeddings, labels, and train classifiers for cross-modal consistency verification."""
    base_dir = Path(__file__).resolve().parent

    def resolve_model_path(filename: str) -> Path:
        candidates = [
            base_dir / "Model Training" / filename,
            base_dir / filename,
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Could not find model file: {filename}")

    # Load training data and labels
    with open(resolve_model_path("X_img.pkl"), "rb") as f:
        X_img_train = pickle.load(f)
    
    with open(resolve_model_path("X_text.pkl"), "rb") as f:
        X_text_train = pickle.load(f)
    
    with open(resolve_model_path("X_combined.pkl"), "rb") as f:
        X_combined_train = pickle.load(f)
    
    with open(resolve_model_path("y.pkl"), "rb") as f:
        y_labels = pickle.load(f)

    # Convert lists to numpy arrays
    X_img_train = np.array(X_img_train, dtype=np.float32)
    X_text_train = np.array(X_text_train, dtype=np.float32)
    X_combined_train = np.array(X_combined_train, dtype=np.float32)
    y_labels = np.array(y_labels)

    # Train classifiers on the embeddings
    clf_img = SVC(kernel='rbf', probability=True)
    clf_text = SVC(kernel='rbf', probability=True)
    clf_combined = SVC(kernel='rbf', probability=True)
    
    clf_img.fit(X_img_train, y_labels)
    clf_text.fit(X_text_train, y_labels)
    clf_combined.fit(X_combined_train, y_labels)

    # Load embedding models
    image_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    image_model = torch.nn.Sequential(*list(image_model.children())[:-1])
    image_model.eval()

    text_model = SentenceTransformer("all-MiniLM-L6-v2")

    image_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    return clf_img, clf_text, clf_combined, image_model, text_model, image_transform


def get_image_embedding(image: Image.Image, image_model, image_transform) -> np.ndarray:
    """Generate image embedding using pretrained ResNet18 backbone."""
    image_tensor = image_transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        features = image_model(image_tensor)
    embedding = features.flatten().cpu().numpy()
    
    # Ensure embedding is 512D (ResNet18 output)
    if len(embedding) != 512:
        # Adapt embedding to 512D if necessary
        if len(embedding) > 512:
            embedding = embedding[:512]
        else:
            embedding = np.pad(embedding, (0, 512 - len(embedding)), mode='constant')
    
    return embedding.astype(np.float32)


def get_text_embedding(text: str, text_model) -> np.ndarray:
    """Generate text embedding using SentenceTransformer and adapt to 512D."""
    embedding = text_model.encode(text)
    embedding = np.array(embedding, dtype=np.float32)
    
    # SentenceTransformer produces 384D embeddings, adapt to 512D to match training data
    if len(embedding) != 512:
        if len(embedding) > 512:
            embedding = embedding[:512]
        else:
            # Pad with zeros to reach 512D
            embedding = np.pad(embedding, (0, 512 - len(embedding)), mode='constant')
    
    return embedding.astype(np.float32)


def predict_image_only(image: Image.Image, clf_img, image_model, image_transform):
    img_emb = get_image_embedding(image, image_model, image_transform)
    pred = clf_img.predict([img_emb])[0]
    confidence = clf_img.predict_proba([img_emb]).max()
    return pred, img_emb, confidence


def predict_text_only(text: str, clf_text, text_model):
    text_emb = get_text_embedding(text, text_model)
    pred = clf_text.predict([text_emb])[0]
    confidence = clf_text.predict_proba([text_emb]).max()
    return pred, text_emb, confidence


def predict_combined(img_emb: np.ndarray, text_emb: np.ndarray, clf_combined):
    combined_emb = np.concatenate([img_emb, text_emb])
    pred = clf_combined.predict([combined_emb])[0]
    confidence = clf_combined.predict_proba([combined_emb]).max()
    return pred, confidence


def label_to_description(label: int) -> str:
    """Convert label to human-readable description."""
    descriptions = {
        0: "Class 0",
        1: "Class 1"
    }
    return descriptions.get(label, f"Unknown (Class {label})")


def main():
    st.set_page_config(page_title="Cross-Modal Consistency Verification", layout="wide")

    st.title("Cross-Modal Consistency Verification System")
    st.write(
        "This application demonstrates whether machine learning predictions remain "
        "consistent across image, text, and combined modalities using trained classifiers."
    )

    st.sidebar.header("About")
    st.sidebar.info(
        "Upload an image or enter text to see if both modalities produce consistent predictions. "
        "The system uses trained SVM classifiers on image embeddings, text embeddings, and combined embeddings."
    )

    try:
        (
            clf_img,
            clf_text,
            clf_combined,
            image_model,
            text_model,
            image_transform,
        ) = load_models()
    except Exception as exc:
        st.error(f"Failed to load models: {exc}")
        st.stop()

    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    text_input = st.text_input("Enter caption text")

    image = None
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict"):
        has_image = image is not None
        has_text = bool(text_input.strip())

        if not has_image and not has_text:
            st.warning("Please provide an image, text, or both before prediction.")
            st.stop()

        pred_img = None
        pred_text = None
        pred_combined = None
        img_emb = None
        text_emb = None
        conf_img = None
        conf_text = None
        conf_combined = None

        if has_image:
            pred_img, img_emb, conf_img = predict_image_only(
                image=image,
                clf_img=clf_img,
                image_model=image_model,
                image_transform=image_transform,
            )
            st.write(f"🖼️ **Image Prediction**: {label_to_description(pred_img)} (Confidence: {conf_img:.2%})")

        if has_text:
            pred_text, text_emb, conf_text = predict_text_only(
                text=text_input,
                clf_text=clf_text,
                text_model=text_model,
            )
            st.write(f"📝 **Text Prediction**: {label_to_description(pred_text)} (Confidence: {conf_text:.2%})")

        if has_image and has_text:
            pred_combined, conf_combined = predict_combined(
                img_emb=img_emb,
                text_emb=text_emb,
                clf_combined=clf_combined,
            )
            st.write(f"🔗 **Combined Prediction**: {label_to_description(pred_combined)} (Confidence: {conf_combined:.2%})")

            st.subheader("Consistency Check")
            if pred_img == pred_text == pred_combined:
                st.success("✅ Consistent Across All Modalities!")
                consistency_status = "Consistent"
            else:
                st.error("❌ Inconsistency Detected")
                consistency_status = "Inconsistent"

            st.subheader("Results Summary")
            results_df = pd.DataFrame(
                {
                    "Modality": ["Image", "Text", "Combined"],
                    "Prediction": [label_to_description(pred_img), label_to_description(pred_text), label_to_description(pred_combined)],
                    "Confidence": [f"{conf_img:.2%}", f"{conf_text:.2%}", f"{conf_combined:.2%}"]
                }
            )
            st.table(results_df)

            st.subheader("Detailed Analysis")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.write(f"**Image → Class {pred_img}**")
                st.write(f"Confidence: {conf_img:.2%}")
            
            with col2:
                st.write(f"**Text → Class {pred_text}**")
                st.write(f"Confidence: {conf_text:.2%}")
            
            with col3:
                st.write(f"**Combined → Class {pred_combined}**")
                st.write(f"Confidence: {conf_combined:.2%}")

        else:
            st.subheader("Single Modality Results")
            if has_image:
                st.write(f"**Image Prediction**: {label_to_description(pred_img)}")
                st.write(f"Confidence: {conf_img:.2%}")
            if has_text:
                st.write(f"**Text Prediction**: {label_to_description(pred_text)}")
                st.write(f"Confidence: {conf_text:.2%}")


if __name__ == "__main__":
    main()

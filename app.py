import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

# Cache model loading
@st.cache_resource
def load_my_model():
    return load_model('intel_scene_model.h5')

model = load_my_model()

# Class labels
class_names = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

# Sidebar
st.sidebar.title("🧭 Navigation")
st.sidebar.markdown("Upload multiple images to classify them using a pre-trained deep learning model.")
st.sidebar.markdown("Model: **ResNet50 + Custom Layers**")
st.sidebar.markdown("Input size: **150x150 pixels**")

# Main title
st.title("🏞️ Intel Scene Classifier")
st.markdown("Upload one or more images and get predictions with confidence scores.")

# File uploader
uploaded_files = st.file_uploader("📁 Upload image(s)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if uploaded_files:
    st.subheader(f"📸 {len(uploaded_files)} image(s) uploaded")
    cols = st.columns(3)

    correct = 0
    for i, uploaded_file in enumerate(uploaded_files):
        try:
            # Load and preprocess image
            img = Image.open(uploaded_file).convert("RGB")
            img_resized = img.resize((150, 150))
            img_array = image.img_to_array(img_resized)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            # Predict
            pred_probs = model.predict(img_array)
            pred_class_idx = np.argmax(pred_probs)
            pred_class = class_names[pred_class_idx]
            confidence = float(pred_probs[0][pred_class_idx]) * 100

            # Color-coded confidence
            if confidence > 80:
                conf_color = "🟢"
            elif confidence > 50:
                conf_color = "🟡"
            else:
                conf_color = "🔴"

            # Display in grid
            with cols[i % 3]:
                st.image(img, caption=f"**{uploaded_file.name}**", use_column_width=True)
                st.markdown(f"**Prediction:** `{pred_class.capitalize()}`")
                st.markdown(f"**Confidence:** {conf_color} `{confidence:.2f}%`")
                st.markdown("---")

        except Exception as e:
            st.error(f"⚠️ Error processing {uploaded_file.name}: {e}")

    st.success("✅ Batch prediction completed!")

    # Summary stats
    st.markdown("### 📊 Summary")
    st.markdown(f"- Total images processed: **{len(uploaded_files)}**")
    st.markdown("- Confidence indicators: 🟢 High | 🟡 Medium | 🔴 Low")

# Footer
st.markdown("---")
st.caption("Built with ❤️ using Streamlit and TensorFlow")

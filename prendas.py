# ==========================================
# SMART CLOTHES EXPLORER AI
# Smart Regions Center 2026
# Alfredo Díaz
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import cv2
import tensorflow as tf
import os
import random

from streamlit_drawable_canvas import st_canvas
from PIL import Image, ImageOps
from io import BytesIO
from gtts import gTTS

# ------------------------------------------
# CONFIGURACIÓN
# ------------------------------------------

st.set_page_config(
    page_title="Smart Clothes Explorer AI",
    page_icon="👕",
    layout="wide"
)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# ------------------------------------------
# ESTILOS
# ------------------------------------------

st.markdown("""
<style>

.main {
    background-color:#F5FAFF;
}

.title-main{
    text-align:center;
    color:#0056D2;
    font-size:48px;
    font-weight:bold;
}

.subtitle-main{
    text-align:center;
    color:#555555;
    font-size:22px;
}

.card{
    background:white;
    padding:20px;
    border-radius:20px;
    box-shadow:0px 4px 12px rgba(0,0,0,0.1);
    margin-bottom:15px;
}

.result-card{
    background:#E8FFF0;
    padding:25px;
    border-radius:20px;
    text-align:center;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:40px;
    font-size:14px;
}

</style>
""", unsafe_allow_html=True)

# ------------------------------------------
# SESIÓN
# ------------------------------------------

if "score" not in st.session_state:
    st.session_state.score = 0

# ------------------------------------------
# DICCIONARIO
# ------------------------------------------

vocabulario = {
    0: ("T-Shirt", "Camiseta"),
    1: ("Pants", "Pantalón"),
    2: ("Pullover", "Saco"),
    3: ("Dress", "Vestido"),
    4: ("Coat", "Abrigo"),
    5: ("Sandal", "Sandalia"),
    6: ("Shirt", "Camisa"),
    7: ("Sneaker", "Tenis"),
    8: ("Bag", "Bolso"),
    9: ("Boot", "Bota")
}

# ------------------------------------------
# MODELO
# ------------------------------------------

model = None
emb_model = None


def to_rgb(x):
    x_rgb = np.zeros((x.shape[0], 28, 28, 3))

    for i in range(3):
        x_rgb[..., i] = x[..., 0]

    return x_rgb.reshape(-1, 28, 28, 3)


def prepara_img(image_array):
    img = cv2.resize(image_array, (28, 28))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.reshape(-1, 28, 28, 1)

    return to_rgb(img)


@st.cache_resource
def load_model():

    global model
    global emb_model

    if model is None:

        with open("modelo.json", "r") as model_file:
            loaded_model = model_file.read()

        model = tf.keras.models.model_from_json(
            loaded_model
        )

        model.load_weights("modelo.h5")

        emb_model = tf.keras.models.Model(
            model.input,
            model.get_layer('embedding').output
        )

    return model, emb_model


# ------------------------------------------
# TTS
# ------------------------------------------

def generar_audio(texto):

    archivo = "audio.mp3"

    tts = gTTS(
        text=texto,
        lang="en"
    )

    tts.save(archivo)

    return archivo


# ------------------------------------------
# PREDICCIÓN
# ------------------------------------------

def predict_class(img, umbral):

    global model
    global emb_model

    model, emb_model = load_model()

    predictions = model.predict(img, verbose=0)

    predictions = predictions.ravel()

    clase = int(predictions.argmax())

    probabilidad = 100 * predictions[clase]

    if probabilidad < umbral:

        st.warning(
            f"No estoy seguro de la respuesta. "
            f"Probabilidad obtenida: {probabilidad:.2f}%"
        )

        return

    english, spanish = vocabulario[clase]

    st.session_state.score += 10

    progreso = min(
        st.session_state.score / 100,
        1.0
    )

    st.markdown(f"""
    <div class="result-card">

    <h1>🎉 ¡Excelente trabajo!</h1>

    <h2>🇺🇸 English</h2>

    <h1>{english}</h1>

    <h2>🇨🇴 Español</h2>

    <h1>{spanish}</h1>

    </div>
    """, unsafe_allow_html=True)

    archivo_audio = generar_audio(english)

    st.audio(archivo_audio)

    pred_df = pd.DataFrame(
        predictions,
        columns=["Probabilidad"]
    )

    st.subheader("Probabilidades")

    st.bar_chart(pred_df)

    mensajes = [
        "🌟 ¡Fantástico!",
        "🏆 ¡Excelente trabajo!",
        "🚀 ¡Sigue aprendiendo!",
        "👏 ¡Muy bien!",
        "🎉 ¡Lo hiciste genial!"
    ]

    st.success(random.choice(mensajes))

    st.metric(
        "⭐ Puntos acumulados",
        st.session_state.score
    )

    st.progress(progreso)

    if st.session_state.score >= 50:
        st.balloons()
        st.success(
            "🥇 Insignia Explorador de Inglés"
        )


# ------------------------------------------
# ENCABEZADO
# ------------------------------------------

st.markdown(
"""
<div class='title-main'>
👕 Smart Clothes Explorer AI
</div>
""",
unsafe_allow_html=True
)

st.markdown(
"""
<div class='subtitle-main'>
Aprende Inglés Dibujando con Inteligencia Artificial
</div>
""",
unsafe_allow_html=True
)

# ------------------------------------------
# INTRODUCCIÓN PEDAGÓGICA
# ------------------------------------------

st.markdown("""
### 🤖 Material Educativo con Inteligencia Artificial

Este recurso educativo ayuda a niños y niñas
a aprender palabras relacionadas con prendas de vestir en inglés.

Utiliza:

✅ Aprendizaje Activo

✅ Metodologías Kinestésicas

✅ Aprendizaje Visual

✅ Dibujo Creativo

✅ Inteligencia Artificial

✅ Pronunciación Guiada

### 🎯 Instrucciones

1. Observa el ejemplo.
2. Dibuja la prenda.
3. Presiona ANALIZAR.
4. La IA intentará reconocerla.
5. Escucha la pronunciación.
6. Repite la palabra en voz alta.
""")

# ------------------------------------------
# SIDEBAR
# ------------------------------------------

with st.sidebar:

    st.header("📚 Mi Progreso")

    st.metric(
        "⭐ Puntos",
        st.session_state.score
    )

    st.info(
        "Cada respuesta correcta suma 10 puntos."
    )

# ------------------------------------------
# UMBRAL
# ------------------------------------------

umbral = st.slider(
    "Nivel mínimo de confianza (%)",
    0,
    100,
    50
)

# ------------------------------------------
# TABS
# ------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "🖍️ Dibujar",
    "📂 Subir Imagen",
    "📸 Cámara"
])

# ==========================================
# TAB DIBUJO
# ==========================================

with tab1:

    st.subheader(
        "Dibuja la prenda observando el ejemplo"
    )

    st.image(
        "https://complex-valued-neural-networks.readthedocs.io/en/latest/_images/code_examples_fashion_mnist_22_0.png",
        width=250
    )

    canvas_result = st_canvas(
        fill_color="white",
        stroke_width=18,
        stroke_color="white",
        background_color="black",
        width=500,
        height=500,
        drawing_mode="freedraw",
        key="canvas"
    )

    if canvas_result.image_data is not None:

        if st.button(
            "🤖 Analizar Dibujo",
            type="primary"
        ):

            image_array = canvas_result.image_data.astype(
                np.uint8
            )

            img = prepara_img(image_array)

            predict_class(
                img,
                umbral
            )

# ==========================================
# TAB ARCHIVO
# ==========================================

with tab2:

    archivo = st.file_uploader(
        "Selecciona una imagen",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if archivo is not None:

        file_bytes = archivo.getvalue()

        image_stream = BytesIO(file_bytes)

        image_pil = Image.open(image_stream)

        image_pil = ImageOps.invert(image_pil)

        imagen_array = np.array(
            image_pil,
            dtype=np.uint8
        )

        st.image(imagen_array)

        img = prepara_img(imagen_array)

        if st.button(
            "🤖 Analizar Imagen",
            type="primary"
        ):
            predict_class(
                img,
                umbral
            )

# ==========================================
# TAB CÁMARA
# ==========================================

with tab3:

    foto = st.camera_input(
        "Tomar fotografía"
    )

    if foto is not None:

        bytes_data = foto.getvalue()

        image_stream = BytesIO(bytes_data)

        image_pil = Image.open(image_stream)

        image_pil = ImageOps.invert(image_pil)

        imagen_array = np.array(
            image_pil,
            dtype=np.uint8
        )

        st.image(
            imagen_array,
            width=300
        )

        img = prepara_img(
            imagen_array
        )

        if st.button(
            "🤖 Analizar Fotografía",
            type="primary"
        ):
            predict_class(
                img,
                umbral
            )

# ------------------------------------------
# FOOTER
# ------------------------------------------

st.markdown("""
<hr>

<div class="footer">

🏛️ Smart Regions Center 2026

Inteligencia Artificial para la Educación

Universidad Autónoma de Bucaramanga - UNAB

</div>
""", unsafe_allow_html=True)

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from io import BytesIO
from gtts import gTTS
import random
import os

# ---------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------

st.set_page_config(
    page_title="Smart Clothes Explorer AI",
    page_icon="👕",
    layout="wide"
)

# ---------------------------------------------------
# ESTILOS
# ---------------------------------------------------

st.markdown("""
<style>

.main-title{
    text-align:center;
    font-size:52px;
    font-weight:bold;
    color:#0D47A1;
}

.sub-title{
    text-align:center;
    font-size:20px;
    color:#555;
}

.info-card{
    background:#EAF4FF;
    padding:20px;
    border-radius:15px;
    margin-bottom:15px;
}

.result-card{
    background:#E8F5E9;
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

# ---------------------------------------------------
# PUNTOS
# ---------------------------------------------------

if "score" not in st.session_state:
    st.session_state.score = 0

# ---------------------------------------------------
# VOCABULARIO
# ---------------------------------------------------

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

# ---------------------------------------------------
# MODELO
# ---------------------------------------------------

@st.cache_resource
def cargar_modelo():

    with open("modelo.json", "r") as json_file:
        modelo_json = json_file.read()

    modelo = tf.keras.models.model_from_json(modelo_json)

    modelo.load_weights("modelo.h5")

    return modelo

modelo = cargar_modelo()

# ---------------------------------------------------
# UTILIDADES
# ---------------------------------------------------

def to_rgb(x):

    x_rgb = np.zeros((x.shape[0], 28, 28, 3))

    for i in range(3):
        x_rgb[..., i] = x[..., 0]

    return x_rgb.reshape(-1, 28, 28, 3)

def preparar_imagen(imagen):

    imagen = imagen.convert("L")

    imagen = ImageOps.invert(imagen)

    imagen = imagen.resize((28, 28))

    imagen = np.array(imagen)

    imagen = imagen.reshape(-1, 28, 28, 1)

    imagen = to_rgb(imagen)

    return imagen

def generar_audio(texto):

    archivo = "audio.mp3"

    tts = gTTS(
        text=texto,
        lang="en"
    )

    tts.save(archivo)

    return archivo

# ---------------------------------------------------
# TÍTULO
# ---------------------------------------------------

st.markdown(
"""
<div class='main-title'>
👕 Smart Clothes Explorer AI
</div>
""",
unsafe_allow_html=True
)

st.markdown(
"""
<div class='sub-title'>
Aprende Inglés Dibujando con Inteligencia Artificial
</div>
""",
unsafe_allow_html=True
)

# ---------------------------------------------------
# INTRODUCCIÓN
# ---------------------------------------------------

st.markdown("""
<div class='info-card'>

### 🤖 Material Educativo con Inteligencia Artificial

Este recurso educativo ayuda a niños y niñas a aprender
vocabulario de prendas de vestir en inglés mediante:

✅ Aprendizaje Activo

✅ Metodologías Kinestésicas

✅ Aprendizaje Visual

✅ Dibujo Creativo

✅ Inteligencia Artificial

✅ Pronunciación Guiada

### 🎯 Instrucciones

1. Observa una prenda.
2. Dibuja la prenda.
3. Toma una foto o súbela.
4. Presiona Analizar.
5. Escucha la pronunciación.
6. Repite la palabra.

</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

with st.sidebar:

    st.header("⭐ Mi Progreso")

    st.metric(
        "Puntos",
        st.session_state.score
    )

    st.caption(
        "Obtén 10 puntos por cada identificación."
    )

# ---------------------------------------------------
# CONFIANZA
# ---------------------------------------------------

umbral = st.slider(
    "Confianza mínima (%)",
    0,
    100,
    50
)

# ---------------------------------------------------
# TABS
# ---------------------------------------------------

tab1, tab2 = st.tabs([
    "📂 Subir Imagen",
    "📸 Cámara"
])

# ---------------------------------------------------
# SUBIR IMAGEN
# ---------------------------------------------------

with tab1:

    archivo = st.file_uploader(
        "Sube un dibujo o fotografía",
        type=["png", "jpg", "jpeg"]
    )

    if archivo:

        imagen = Image.open(archivo)

        st.image(
            imagen,
            caption="Imagen cargada",
            width=300
        )

        if st.button("🤖 Analizar Imagen"):

            img = preparar_imagen(imagen)

            predicciones = modelo.predict(
                img,
                verbose=0
            )[0]

            clase = np.argmax(predicciones)

            confianza = predicciones[clase] * 100

            if confianza < umbral:

                st.warning(
                    f"Confianza baja: {confianza:.2f}%"
                )

            else:

                english, spanish = vocabulario[clase]

                st.session_state.score += 10

                st.markdown(f"""
                <div class='result-card'>

                <h1>🎉 Excelente trabajo</h1>

                <h2>🇺🇸 {english}</h2>

                <h2>🇨🇴 {spanish}</h2>

                </div>
                """, unsafe_allow_html=True)

                audio = generar_audio(english)

                st.audio(audio)

                st.metric(
                    "Confianza",
                    f"{confianza:.2f}%"
                )

                st.bar_chart(
                    pd.DataFrame(
                        predicciones,
                        columns=["Probabilidad"]
                    )
                )

# ---------------------------------------------------
# CÁMARA
# ---------------------------------------------------

with tab2:

    foto = st.camera_input(
        "Tomar fotografía"
    )

    if foto:

        imagen = Image.open(
            BytesIO(
                foto.getvalue()
            )
        )

        st.image(
            imagen,
            width=300
        )

        if st.button("🤖 Analizar Fotografía"):

            img = preparar_imagen(imagen)

            predicciones = modelo.predict(
                img,
                verbose=0
            )[0]

            clase = np.argmax(predicciones)

            confianza = predicciones[clase] * 100

            if confianza < umbral:

                st.warning(
                    f"Confianza baja: {confianza:.2f}%"
                )

            else:

                english, spanish = vocabulario[clase]

                st.session_state.score += 10

                st.markdown(f"""
                <div class='result-card'>

                <h1>🎉 Excelente trabajo</h1>

                <h2>🇺🇸 {english}</h2>

                <h2>🇨🇴 {spanish}</h2>

                </div>
                """, unsafe_allow_html=True)

                audio = generar_audio(
                    english
                )

                st.audio(audio)

                st.metric(
                    "Confianza",
                    f"{confianza:.2f}%"
                )

# ---------------------------------------------------
# MENSAJE MOTIVACIONAL
# ---------------------------------------------------

mensajes = [
    "🌟 Sigue aprendiendo",
    "🚀 Muy bien",
    "👏 Excelente trabajo",
    "🏆 Vas por buen camino",
    "🎉 Sigue practicando"
]

st.info(
    random.choice(mensajes)
)

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

st.markdown("""
<hr>

<div class='footer'>

🏛️ Smart Regions Center 2026

Inteligencia Artificial para la Educación

Universidad Autónoma de Bucaramanga

</div>
""", unsafe_allow_html=True)

import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import random
import os

from PIL import Image, ImageOps
from io import BytesIO
from gtts import gTTS
from streamlit_drawable_canvas import st_canvas


# --------------------------------------------------
# CONFIGURACIÓN
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Clothes Explorer AI",
    page_icon="👕",
    layout="wide"
)

# --------------------------------------------------
# ESTILOS
# --------------------------------------------------

st.markdown("""
<style>

.main-title{
    font-size:48px;
    font-weight:bold;
    text-align:center;
    color:#0D47A1;
}

.sub-title{
    font-size:22px;
    text-align:center;
    color:#555;
}

.info-card{
    background:#E3F2FD;
    border-radius:15px;
    padding:20px;
    margin-bottom:15px;
}

.result-card{
    background:#E8F5E9;
    border-radius:15px;
    padding:20px;
    text-align:center;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:40px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# PUNTAJE
# --------------------------------------------------

if "score" not in st.session_state:
    st.session_state.score = 0

# --------------------------------------------------
# VOCABULARIO
# --------------------------------------------------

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

# --------------------------------------------------
# MODELO
# --------------------------------------------------

@st.cache_resource
def cargar_modelo():

    with open("modelo.json", "r") as f:
        modelo_json = f.read()

    modelo = tf.keras.models.model_from_json(
        modelo_json
    )

    modelo.load_weights("modelo.h5")

    return modelo


modelo = cargar_modelo()

# --------------------------------------------------
# UTILIDADES
# --------------------------------------------------

def to_rgb(x):

    x_rgb = np.zeros(
        (x.shape[0], 28, 28, 3)
    )

    for i in range(3):
        x_rgb[..., i] = x[..., 0]

    return x_rgb


def preparar_imagen(imagen):

    imagen = imagen.convert("L")

    imagen = ImageOps.invert(imagen)

    imagen = imagen.resize((28, 28))

    arr = np.array(imagen)

    arr = arr.reshape(
        -1,
        28,
        28,
        1
    )

    return to_rgb(arr)


def generar_audio(texto):

    archivo = "audio.mp3"

    tts = gTTS(
        text=texto,
        lang="en"
    )

    tts.save(archivo)

    return archivo


def mostrar_resultado(predicciones):

    clase = np.argmax(predicciones)

    confianza = predicciones[clase] * 100

    english, spanish = vocabulario[clase]

    st.session_state.score += 10

    st.markdown(
        f"""
        <div class='result-card'>

        <h1>🎉 Excelente trabajo</h1>

        <h2>🇺🇸 {english}</h2>

        <h2>🇨🇴 {spanish}</h2>

        <p>Confianza IA: {confianza:.2f}%</p>

        </div>
        """,
        unsafe_allow_html=True
    )

    audio = generar_audio(english)

    st.audio(audio)

    st.bar_chart(
        pd.DataFrame(
            predicciones,
            columns=["Probabilidad"]
        )
    )

# --------------------------------------------------
# ENCABEZADO
# --------------------------------------------------

col_logo, col_title = st.columns(
    [1,4]
)

with col_logo:

    if os.path.exists(
        "assets/logo.jpg"
    ):

        st.image(
            "assets/logo.jpg",
            width=180
        )

with col_title:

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

st.markdown("""
<div class='info-card'>

### 🤖 Material Educativo

Este recurso educativo utiliza Inteligencia Artificial
para enseñar vocabulario relacionado con prendas de vestir.

### 🎯 Actividad

1. Observa una prenda.
2. Dibuja la prenda.
3. Analiza el dibujo.
4. Escucha la pronunciación.
5. Aprende inglés jugando.

### 🧠 Metodologías

✅ Aprendizaje Activo

✅ Aprendizaje Visual

✅ Aprendizaje Kinestésico

✅ Gamificación

✅ Inteligencia Artificial Educativa

</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("⭐ Mi Progreso")

    st.metric(
        "Puntos",
        st.session_state.score
    )

    progreso = min(
        st.session_state.score / 100,
        1.0
    )

    st.progress(progreso)

# --------------------------------------------------
# TABS
# --------------------------------------------------

tab0, tab1, tab2 = st.tabs(
    [
        "🖍️ Dibujar",
        "📂 Subir Imagen",
        "📸 Tomar Foto"
    ]
)

# ==================================================
# DIBUJAR
# ==================================================

with tab0:

    st.subheader(
        "🖍️ Observa y Dibuja"
    )

    st.markdown("""
    ### 🎯 Tu reto

    Observa las prendas de vestir de la imagen.

    Escoge una de ellas.

    Dibújala en el área negra.

    Luego presiona:

    🤖 Analizar Dibujo

    para que la Inteligencia Artificial intente
    reconocerla.
    """)

    col1, col2 = st.columns([1,2])

    with col1:

        if os.path.exists(
            "assets/fasion_mnist.png"
        ):

            st.image(
                "assets/fasion_mnist.png",
                caption="Prendas de referencia",
                use_container_width=True
            )

        else:

            st.warning(
                "No se encontró assets/fasion_mnist.png"
            )

            st.write(
                "Archivos encontrados en assets/:",
                os.listdir("assets")
                if os.path.isdir("assets")
                else "La carpeta assets no existe"
            )

        st.info("""
        💡 Consejo:

        Trata de ocupar gran parte
        del espacio de dibujo.

        Los dibujos claros generan
        mejores resultados.
        """)

    with col2:

        canvas = st_canvas(
            fill_color="white",
            stroke_width=28,
            stroke_color="white",
            background_color="black",
            width=450,
            height=450,
            drawing_mode="freedraw",
            key="canvas"
        )

        if st.button(
            "🤖 Analizar Dibujo",
            type="primary"
        ):

            try:

                image_data = getattr(
                    canvas,
                    "image_data",
                    None
                )

                if image_data is None:

                    st.warning(
                        "Realiza un dibujo primero."
                    )

                else:

                    image_array = image_data.astype(
                        np.uint8
                    )

                    imagen = Image.fromarray(
                        image_array
                    )

                    img = preparar_imagen(
                        imagen
                    )

                    pred = modelo.predict(
                        img,
                        verbose=0
                    )[0]

                    mostrar_resultado(
                        pred
                    )

                    st.balloons()

            except Exception as e:

                st.error(
                    f"Error Canvas: {e}"
                )

# ==================================================
# SUBIR IMAGEN
# ==================================================

with tab1:

    archivo = st.file_uploader(
        "Subir dibujo",
        type=["png","jpg","jpeg"]
    )

    if archivo:

        imagen = Image.open(
            archivo
        )

        st.image(
            imagen,
            width=300
        )

        if st.button(
            "Analizar Imagen"
        ):

            img = preparar_imagen(
                imagen
            )

            pred = modelo.predict(
                img,
                verbose=0
            )[0]

            mostrar_resultado(pred)

# ==================================================
# CÁMARA
# ==================================================

with tab2:

    foto = st.camera_input(
        "Toma una fotografía"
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

        if st.button(
            "Analizar Fotografía"
        ):

            img = preparar_imagen(
                imagen
            )

            pred = modelo.predict(
                img,
                verbose=0
            )[0]

            mostrar_resultado(pred)

# --------------------------------------------------
# MENSAJE MOTIVACIONAL
# --------------------------------------------------

mensajes = [
    "🌟 ¡Sigue practicando!",
    "🚀 ¡Lo estás haciendo muy bien!",
    "👏 ¡Excelente esfuerzo!",
    "🏆 ¡Cada día aprendes más!",
    "🎉 ¡Gran trabajo!"
]

st.info(
    random.choice(
        mensajes
    )
)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<hr>

<div class='footer'>

🏛️ Smart Regions Center 2026

Inteligencia Artificial para la Educación

</div>
""", unsafe_allow_html=True)

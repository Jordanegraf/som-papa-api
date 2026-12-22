import io
import pickle
from urllib.parse import urlparse
from urllib.request import urlopen
import numpy as np
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

app = FastAPI()

# Lo aprendido en Colab
som = pickle.load(open("som.pkl", "rb"))
matrizMM = np.loadtxt("matrizMM.txt", dtype=int)
TIPOS = ["tipoA", "tipoB", "tipoC"]  # sana, tizon temprano, tizon tardio

# Solo se descargan fotos desde el Storage de la app
SERVIDORES = ("firebasestorage.googleapis.com", ".supabase.co")


class Foto(BaseModel):
    url: str


# Misma funcion del notebook: foto -> 1x324
def representativo(im):
    I = np.array(im.convert("RGB").resize((256, 256)), np.float32)
    # Balance de luz: el color mediano del borde se vuelve gris
    marco = np.ones((256, 256), bool)
    marco[16:-16, 16:-16] = False
    fondo = np.median(I[marco], axis=0) + 1
    I = (I * fondo.mean() / fondo).clip(0, 255).astype(np.uint8)
    # Histograma de tono (H) y saturacion (S): 18x18 -> 1x324
    hsv = np.array(Image.fromarray(I).convert("HSV"))
    h, _, _ = np.histogram2d(hsv[..., 0].ravel(), hsv[..., 1].ravel(), bins=18, range=[[0, 256], [0, 256]])
    return np.sqrt(h.ravel() / h.sum())


@app.get("/")
def inicio():
    return {"estado": "activo", "tipos": TIPOS}


@app.post("/predict/")
def predict(foto: Foto):
    u = urlparse(foto.url)
    if u.scheme != "https" or not (u.hostname or "").endswith(SERVIDORES):
        raise HTTPException(400, "La URL debe ser del Storage de la app")
    try:
        im = Image.open(io.BytesIO(urlopen(foto.url, timeout=20).read()))
        neurona = som.winner(representativo(im))
    except Exception as e:
        raise HTTPException(400, f"No se pudo leer la imagen: {e}")
    return {"tipo": TIPOS[matrizMM[neurona]]}

"""Carregamento e inferência do classificador SentIA."""
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artefatos" / "modelo.joblib"

class ModeloIndisponivel(RuntimeError):
    pass

def carregar_modelo(caminho=MODEL_PATH):
    caminho = Path(caminho)
    if not caminho.is_file():
        raise ModeloIndisponivel("Modelo não encontrado. Consulte o README para treiná-lo.")
    try:
        pacote = joblib.load(caminho)  # Carregue somente artefatos confiáveis.
        if not isinstance(pacote, dict) or "pipeline" not in pacote:
            raise ValueError("Formato inválido")
        return pacote
    except Exception as exc:
        raise ModeloIndisponivel("Não foi possível carregar o modelo configurado.") from exc

def analisar(texto, pacote=None, limite=0.60):
    texto = (texto or "").strip()
    if not 3 <= len(texto) <= 500:
        raise ValueError("A avaliação deve ter entre 3 e 500 caracteres.")
    pacote = pacote or carregar_modelo()
    pipeline = pacote["pipeline"]
    probabilidades = pipeline.predict_proba([texto])[0]
    indice = max(range(len(probabilidades)), key=lambda i: probabilidades[i])
    confianca = float(probabilidades[indice])
    rotulo = str(pipeline.classes_[indice])
    return {
        "sentimento": rotulo if confianca >= limite else "inconclusivo",
        "confianca": confianca,
        "limite": limite,
        "modelo": pacote.get("versao", "não identificada"),
    }

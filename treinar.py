"""Treinamento offline. Padrão: CSV Olist; --demo usa corpus didático incluído."""
from pathlib import Path
import argparse, json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             f1_score, confusion_matrix, classification_report)
import joblib

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "dados" / "demo_reviews.csv"
OLIST = ROOT / "dados" / "olist_order_reviews_dataset.csv"
OUT = ROOT / "artefatos" / "modelo.joblib"

def preparar(df):
    df = df[["review_comment_message", "review_score"]].dropna().copy()
    df["texto"] = df["review_comment_message"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    df["nota"] = pd.to_numeric(df["review_score"], errors="coerce")
    df = df[df["nota"].isin([1, 2, 4, 5]) & df["texto"].str.len().ge(3)]
    df["sentimento"] = df["nota"].map({1: "negativo", 2: "negativo", 4: "positivo", 5: "positivo"})
    antes = len(df)
    df = df.drop_duplicates(subset="texto", keep="first")
    return df[["texto", "sentimento"]].reset_index(drop=True), antes-len(df)

def treinar(caminho=OLIST, demo=False):
    origem = DEMO if demo else Path(caminho)
    if not origem.is_file():
        raise FileNotFoundError(f"CSV não encontrado: {origem}. Baixe a base Olist conforme README.")
    raw = pd.read_csv(origem)
    dados, duplicados = preparar(raw)
    if dados["sentimento"].nunique() != 2 or dados["sentimento"].value_counts().min() < 5:
        raise ValueError("São necessárias duas classes com pelo menos cinco exemplos cada.")
    treino_val, teste = train_test_split(dados, test_size=.15, random_state=42, stratify=dados.sentimento)
    treino, validacao = train_test_split(treino_val, test_size=(.15/.85), random_state=42, stratify=treino_val.sentimento)
    pipe = Pipeline([("tfidf", TfidfVectorizer(strip_accents="unicode", lowercase=True,
            ngram_range=(1,2), min_df=1, max_features=100000)),
            ("classificador", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))])
    pipe.fit(treino.texto, treino.sentimento)
    # Validação é usada apenas para verificar o pipeline; limiar do produto permanece em 0,60.
    yv=pipe.predict(validacao.texto)
    yt=pipe.predict(teste.texto)
    macro=f1_score(teste.sentimento, yt, average="macro", zero_division=0)
    rec=precision_recall_fscore_support(teste.sentimento, yt, labels=["negativo","positivo"], zero_division=0)[1]
    maioritaria=treino.sentimento.value_counts(normalize=True).idxmax()
    baseline=f1_score(teste.sentimento, [maioritaria]*len(teste), average="macro", zero_division=0)
    relatorio={"origem": "corpus didático incluído" if demo else "Olist/Kaggle",
      "amostras_validas":len(dados),"duplicatas_removidas":duplicados,
      "particoes":{"treino":len(treino),"validacao":len(validacao),"teste":len(teste)},
      "seed":42,"f1_macro_teste":macro,"recall_negativo_teste":float(rec[0]),
      "f1_macro_baseline":baseline,"matriz_confusao_labels":["negativo","positivo"],
      "matriz_confusao":confusion_matrix(teste.sentimento,yt,labels=["negativo","positivo"]).tolist(),
      "classification_report":classification_report(teste.sentimento,yt,zero_division=0,output_dict=True),
      "f1_macro_validacao":float(f1_score(validacao.sentimento,yv,average="macro",zero_division=0)),
      "demo_nao_substitui_olist":bool(demo)}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    joblib.dump({"pipeline":pipe,"versao":"0.1.0-demo" if demo else "0.1.0","limite_confianca":.60,"origem":relatorio["origem"]},OUT)
    (ROOT/"relatorios"/"metricas_treinamento.json").write_text(json.dumps(relatorio,ensure_ascii=False,indent=2),encoding="utf-8")
    return relatorio

if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--csv",default=str(OLIST)); ap.add_argument("--demo",action="store_true")
    a=ap.parse_args(); result=treinar(a.csv,a.demo); print(json.dumps(result,ensure_ascii=False,indent=2))

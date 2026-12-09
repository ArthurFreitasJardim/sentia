import streamlit as st
from modelo import analisar, carregar_modelo, ModeloIndisponivel

st.set_page_config(page_title="SentIA | Análise de avaliações", page_icon="💬", layout="centered")
st.title("SentIA")
st.caption("Analisador demonstrativo de sentimento de avaliações em português")
st.info("Protótipo acadêmico. A inferência pode errar; não insira nomes, contatos ou outros dados pessoais. O texto é processado em memória e não é armazenado pelo aplicativo.")
try:
    pacote=carregar_modelo()
except ModeloIndisponivel as exc:
    st.error(str(exc)); st.stop()
texto=st.text_area("Escreva uma avaliação", max_chars=500, height=140, placeholder="Ex.: O produto chegou rápido e gostei da qualidade.")
st.caption(f"{len(texto.strip())}/500 caracteres · mínimo 3")
if st.button("Analisar avaliação", type="primary"):
    if not 3 <= len(texto.strip()) <= 500:
        st.warning("Digite uma avaliação com 3 a 500 caracteres.")
    else:
        resultado=analisar(texto,pacote)
        if resultado["sentimento"]=="inconclusivo":
            st.warning(f"Resultado inconclusivo (confiança {resultado['confianca']:.0%}).")
        else:
            st.success(f"Sentimento {resultado['sentimento']} · confiança {resultado['confianca']:.0%}")
st.divider()
st.caption("O modelo classifica apenas como positivo ou negativo. Ironia, ambiguidade, erros ortográficos e contexto podem afetar o resultado. A confiança é uma estimativa, não garantia de acerto. Consulte o README para dados, treinamento, testes e limitações.")

import streamlit as st
from transformers import pipeline

# 1. Título e Subtítulo
st.title("IA Local com Hugging Face 🤖")
st.write("Rodando um modelo de sentiment-analysis no seu PC.")

# 2. Cache para o modelo (Carrega apenas 1x)
@st.cache_resource
def load_model():
    # Usando um modelo leve para testes rápidos
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

model = load_model()

# 3. Entrada do Usuário
text = st.text_area("Digite o texto em inglês:", "I love running AI models locally!")

# 4. Inferência
if st.button("Analisar Sentimento"):
    if text:
        with st.spinner("Analisando..."):
            result = model(text)
            st.success(f"Resultado: {result[0]['label']} (Score: {result[0]['score']:.2f})")
    else:
        st.warning("Por favor, digite algum texto.")

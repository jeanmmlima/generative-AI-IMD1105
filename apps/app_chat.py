import torch
import streamlit as st
from langchain_huggingface import HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from transformers import pipeline, AutoTokenizer # Adicionado AutoTokenizer
import warnings
import os

# ==========================================
# 1. CONFIGURAÇÃO DA PÁGINA E INTERFACE UI
#pip install streamlit langchain langchain-huggingface transformers torch torchvision
# ==========================================
st.set_page_config(page_title="Tutor IA Local", page_icon="🤖", layout="centered")
st.title("Tutor IA Local com LangChain 🤖")
st.write("Uma aplicação de chat persistente rodando modelos do Hugging Face localmente.")

# Silencia avisos redundantes do Transformers no terminal
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

# 1. Cole seu token aqui para downloads mais rápidos e sem limites
os.environ["HF_TOKEN"] = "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"

# ==========================================
# 2. CARREGAMENTO DO MODELO (CACHEADO)
# ==========================================
@st.cache_resource
def load_local_llm():
    # 1. Escolha o modelo (Comece com o de 1.5B. O Mistral 7B pode ser pesado demais para o Mac dependendo da sua RAM)
    model_id = "Qwen/Qwen2.5-1.5B-Instruct" 
    
    # 2. Carrega o tokenizer explicitamente
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    # 3. Detecta o hardware correto (Garante uso da GPU do Mac)
    if torch.backends.mps.is_available():
        device = "mps"
        torch_dtype = torch.float16  # Mudado de bfloat16 para float16 (melhor para Mac)
    elif torch.cuda.is_available():
        device = "cuda"
        torch_dtype = torch.bfloat16
    else:
        device = "cpu"
        torch_dtype = torch.float32
        
    # Mensagem visual no terminal para você saber onde o modelo foi alocado
    print(f"\n>>> [INFO] Carregando o modelo no dispositivo: {device.upper()}\n")
    
    # 4. Criando o pipeline com configurações específicas de hardware
    pipe = pipeline(
        "text-generation",
        model=model_id,
        tokenizer=tokenizer, # Passando o tokenizer explicitamente
        torch_dtype=torch_dtype,
        # No Mac/CPU usamos o argumento 'device', na Nvidia usamos 'device_map'
        device=device if device != "cuda" else None,
        device_map="auto" if device == "cuda" else None,
        max_new_tokens=150,  # Reduzi para 150 para o primeiro teste ser bem rápido!
        max_length=None, 
        temperature=0.7,
        do_sample=True,
        return_full_text=False 
    )
    
    # Encapsulando o pipeline dentro do ecossistema LangChain
    return HuggingFacePipeline(pipeline=pipe)

llm = load_local_llm()

# ==========================================
# 3. GERENCIAMENTO DE HISTÓRICO E PROMPT (LANGCHAIN)
# ==========================================
# O StreamlitChatMessageHistory vincula o histórico do LangChain diretamente ao st.session_state
msgs = StreamlitChatMessageHistory(key="chat_messages")

# Se o histórico estiver vazio, adicionamos uma mensagem de boas-vindas opcional
if len(msgs.messages) == 0:
    msgs.add_ai_message("Olá! Eu sou seu tutor de Hugging Face. Como posso te ajudar hoje?")

# Definição do Prompt estruturado (System Message + Histórico + Nova Pergunta)
prompt = ChatPromptTemplate.from_messages([
    (
        "system", 
        "Você é um tutor especialista em Hugging Face e Inteligência Artificial. "
        "Responda sempre em português, de forma clara, didática e direta. "
        "Não repita a pergunta do usuário, apenas responda-a."
    ),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# Criação da Chain (Corrente) usando a sintaxe LCEL do LangChain
chain = prompt | llm

# Tornando a Chain capaz de lembrar e gerenciar o histórico automaticamente
conversational_chain = RunnableWithMessageHistory(
    chain,
    lambda session_id: msgs, # Função que retorna o gerenciador de mensagens
    input_messages_key="input",
    history_messages_key="history"
)

# ==========================================
# 4. RENDERIZAÇÃO DO CHAT NO STREAMLIT
# ==========================================
# Exibe todas as mensagens salvas no histórico na tela
for msg in msgs.messages:
    # mapeia o tipo de mensagem do LangChain para o visual do Streamlit ('human' ou 'ai')
    st.chat_message(msg.type).write(msg.content)

# Campo de entrada de texto do usuário
if user_input := st.chat_input("Digite sua dúvida aqui..."):
    
    # 1. Mostra imediatamente o que o usuário digitou na tela
    st.chat_message("human").write(user_input)
    
    # 2. Gera a resposta do modelo dentro de um bloco de carregamento (spinner)
    with st.spinner("Pensando..."):
        # Configuração necessária para o RunnableWithMessageHistory saber qual sessão atualizar
        config = {"configurable": {"session_id": "local_chat_session"}}
        
        # Invoca a chain passando a nova entrada
        response = conversational_chain.invoke({"input": user_input}, config)
        
        # Limpeza extra para garantir que tags residuais de chat (como <|im_end|>) não quebrem a UI
        clean_response = response.split("<|im_end|>")[0].strip()
        
        # 3. Mostra a resposta do Assistente na tela
        st.chat_message("ai").write(clean_response)

# Botão lateral para limpar o histórico da conversa se necessário
with st.sidebar:
    if st.button("Limpar Histórico de Chat"):
        msgs.clear()
        st.rerun()
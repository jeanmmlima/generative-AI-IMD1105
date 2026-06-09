

Repositório reúne exemplos de aplicações de Ia generativa com Streamlit para ensino de RAG 


As principais variantes do projeto são:
- `src/app_rag.py`: versão-base com Hugging Face para conversa e embeddings.
- `src/app_rag_hf_large.py`: variação com modelo de conversa Hugging Face maior, mantendo o embedding da versão-base.
- `src/app_rag_ollama.py`: variação com modelos locais servidos pelo Ollama.



## Requisitos

Recomendado:
- Python 3.11 ou 3.12
- Conda ou Miniconda
- Git

Opcional, mas útil:
- GPU CUDA para modelos Hugging Face maiores
- Ollama para execução local de modelos

## Preparando o Ambiente com Conda

As instruções abaixo assumem o uso de Miniconda. As referências oficiais estão em:
- Miniconda geral: https://www.anaconda.com/docs/getting-started/miniconda/install
- Linux: https://www.anaconda.com/docs/getting-started/miniconda/install/linux-install
- Windows: https://www.anaconda.com/docs/getting-started/miniconda/install/windows-gui-install

### Linux

1. Baixe o instalador do Miniconda para Linux.

Exemplo comum para Linux x86_64:

```bash
curl -O https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
```

2. Execute o instalador:

```bash
bash Miniconda3-latest-Linux-x86_64.sh
```

3. Aceite a licença, confirme o diretório e permita a inicialização do `conda`.

4. Feche e abra o terminal novamente. Se necessário:

```bash
source ~/.bashrc
```

5. Crie o ambiente virtual do projeto:

```bash
conda create -n rag-aula python=3.12 -y
```

6. Ative o ambiente:

```bash
conda activate rag-aula
```

7. Entre na pasta do projeto e instale os pacotes conforme a variante desejada.

Para a versão-base e a versão Hugging Face maior:

```bash
pip install -r requirements_rag.txt
```

Para a versão Ollama:

```bash
pip install -r requirements_ollama.txt
```

### Windows

Referência oficial:
- GUI: https://www.anaconda.com/docs/getting-started/miniconda/install/windows-gui-install
- CLI: https://www.anaconda.com/docs/getting-started/miniconda/install/windows-cli-install

Passo a passo recomendado:

1. Acesse `https://www.anaconda.com/download`.
2. Baixe o instalador do Miniconda para Windows 64-bit.
3. Execute o instalador.
4. Escolha `Just Me (Recommended)`.
5. Selecione uma pasta de instalação sem espaços, se possível.
6. Finalize a instalação.
7. Abra o `Anaconda Prompt` ou o `PowerShell`.

Crie o ambiente:

```powershell
conda create -n rag-aula python=3.12 -y
```

Ative o ambiente:

```powershell
conda activate rag-aula
```

Instale as dependências da variante desejada:

```powershell
pip install -r requirements_rag.txt
```

ou

```powershell
pip install -r requirements_ollama.txt
```

## Executando as Aplicações

Antes de rodar qualquer app, ative o ambiente:

```bash
conda activate rag-aula
```

### 1. Versão-base

```bash
streamlit run src/app_rag.py
```

### 2. Versão Hugging Face maior

Linux/macOS:

```bash
export HF_TOKEN=seu_token
streamlit run src/app_rag_hf_large.py
```

Windows PowerShell:

```powershell
$env:HF_TOKEN="seu_token"
streamlit run src/app_rag_hf_large.py
```

Se quiser trocar o modelo:

Linux/macOS:

```bash
export HF_CHAT_MODEL_ID=Qwen/Qwen3.5-9B
streamlit run src/app_rag_hf_large.py
```

Windows PowerShell:

```powershell
$env:HF_CHAT_MODEL_ID="Qwen/Qwen3.5-9B"
streamlit run src/app_rag_hf_large.py
```

### 3. Versão com Ollama

```bash
streamlit run src/app_rag_ollama.py
```

Antes disso, o Ollama precisa estar instalado e com os modelos baixados.

## Ollama

Documentação oficial:
- Quickstart: https://docs.ollama.com/quickstart
- Linux: https://docs.ollama.com/linux
- Windows: https://docs.ollama.com/windows
- FAQ: https://docs.ollama.com/faq

### O que é

Ollama é uma ferramenta para executar modelos localmente. No contexto deste projeto, ele é usado para:
- servir um modelo de conversa;
- servir um modelo de embeddings;
- disponibilizar esses modelos para o app Streamlit via API local.

Por padrão, o serviço roda em:

```text
http://localhost:11434
```

### Instalação no Linux

Segundo a documentação oficial, uma forma comum de instalar é:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Depois, verifique se o comando está disponível:

```bash
ollama --version
```

### Instalação no Windows

Segundo a documentação oficial, a forma mais simples é baixar e executar o instalador `OllamaSetup.exe` na página oficial do Windows:

```text
https://docs.ollama.com/windows
```

Após instalar:
- abra o Ollama;
- confirme que ele está em execução;
- teste o comando `ollama --version` no terminal.

### Baixando Modelos

Exemplos usados neste projeto:

```bash
ollama pull qwen3.5:latest
ollama pull qwen3-embedding:0.6b
```

Se quiser usar outras opções:

```bash
ollama list
```

ou consulte:

```text
https://ollama.com/library
```

### Variáveis de Ambiente Úteis para `app_rag_ollama.py`

Linux/macOS:

```bash
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_CHAT_MODEL=qwen3.5:latest
export OLLAMA_EMBEDDING_MODEL=qwen3-embedding:0.6b
export OLLAMA_REASONING=false
export OLLAMA_NUM_PREDICT=1024
streamlit run src/app_rag_ollama.py
```

Windows PowerShell:

```powershell
$env:OLLAMA_BASE_URL="http://localhost:11434"
$env:OLLAMA_CHAT_MODEL="qwen3.5:latest"
$env:OLLAMA_EMBEDDING_MODEL="qwen3-embedding:0.6b"
$env:OLLAMA_REASONING="false"
$env:OLLAMA_NUM_PREDICT="1024"
streamlit run src/app_rag_ollama.py
```

## PDFs de Entrada

Os arquivos PDF usados pelo RAG devem ficar em:

```text
src/RAG FILES/
```

Ao iniciar a aplicação:
- os PDFs são lidos;
- o conteúdo é dividido em chunks;
- a base vetorial é criada ou recarregada;
- o usuário pode fazer perguntas sobre os documentos.


Esse notebook:
- explica `app_rag.py` por blocos;
- destaca apenas as diferenças de `app_rag_hf_large.py`;
- introduz o uso do Ollama e compara sua versão com as anteriores.

## Observações

- Modelos Hugging Face maiores podem exigir bastante memória.
- Em Windows, Linux e WSL, o comportamento de GPU pode variar conforme os drivers.
- Em modelos Ollama com reasoning, pode ser necessário ajustar `OLLAMA_REASONING` e `OLLAMA_NUM_PREDICT`.

## Referências

- Streamlit: https://docs.streamlit.io/
- LangChain: https://python.langchain.com/docs/introduction/
- Chroma: https://docs.trychroma.com/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/index
- Qwen 3.5: https://huggingface.co/docs/transformers/model_doc/qwen3_5
- Ollama: https://docs.ollama.com/

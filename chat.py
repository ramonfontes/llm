# chat.py
import json, numpy as np, faiss
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama

print("⚙️ Carregando FAISS e mensagens...")
messages = json.load(open("messages.json", encoding="utf-8"))
embeddings = np.load("embeddings.npy")
index = faiss.read_index("index.faiss")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

llm = Llama(
    model_path="./Mistral-7B-Instruct-v0.3.Q4_K_M.gguf",
    n_ctx=2048,
    n_threads=8,
    n_gpu_layers=20,
    verbose=False
)

def truncate_text(text, max_chars=300):
    return text[:max_chars] + "..." if len(text) > max_chars else text

def rag_response(question, k=3):
    q_emb = embed_model.encode([question], normalize_embeddings=True)
    D, I = index.search(q_emb, k)
    context = "\n".join([truncate_text(messages[i]) for i in I[0]])

    prompt = f"""Baseando-se nas mensagens abaixo, responda de forma direta e útil:

{context}

Pergunta: {question}
Resposta:"""

    prompt = f"""Responda à pergunta com base nas mensagens do grupo abaixo.
Se não souber, diga "Não encontrei essa informação no histórico".
Responda em apenas uma frase curta e direta.

Mensagens relevantes:
{context}

Pergunta: {question}
Resposta:"""

    resp = llm(prompt=prompt, max_tokens=40, temperature=0.3, stop=["Pergunta:", "\n\n"])
    return resp['choices'][0]['text'].strip()

# Loop de chat
print("🤖 Assistente do grupo iniciado! Digite 'sair' para encerrar.\n")
while True:
    pergunta = input("🗨️  Você: ").strip()
    if pergunta.lower() in ["sair", "exit", "quit"]:
        break
    resposta = rag_response(pergunta)
    print("\n--- 🤖 Resposta ---")
    print(resposta, "\n")

# preparar.py
import re, os, json, numpy as np
from sentence_transformers import SentenceTransformer
import faiss

def clean_line(line):
    line = re.sub(r"<Media omitted>", "", line)
    line = re.sub(r"\.vcf", "", line)
    line = re.sub(r"http\S+", "", line)
    return line.strip()

def parse_simple_txt(file_path):
    messages = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = clean_line(line.strip())
            if line:
                messages.append(line)
    return messages

def parse_whatsapp(file_path):
    messages = []
    if not os.path.exists(file_path):
        print(f"❌ Arquivo {file_path} não encontrado!")
        return []
    
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            cleaned = clean_line(line)
            if cleaned:
                messages.append(cleaned)
    return messages

print("📥 Lendo histórico...")
messages = parse_whatsapp("rag_data.txt")
print(f"✅ {len(messages)} mensagens carregadas")

# ---- Gerar embeddings ----
embed_model = SentenceTransformer("neuralmind/bert-base-portuguese-cased")
print("🧠 Gerando embeddings...")
embeddings = embed_model.encode(messages, normalize_embeddings=True)

# Ajuste de segurança para o Shape
if len(embeddings.shape) == 1:
    # Se for 1D (384,), transforma em 2D (1, 384)
    embeddings = embeddings.reshape(1, -1)

# ---- Criar índice FAISS ----
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

# ---- Salvar tudo ----
np.save("embeddings.npy", embeddings)
faiss.write_index(index, "index.faiss")

with open("messages.json", "w", encoding="utf-8") as f:
    json.dump(messages, f, ensure_ascii=False, indent=2)

print("💾 Dados salvos: messages.json, embeddings.npy, index.faiss")

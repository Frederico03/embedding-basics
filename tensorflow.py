import gensim.downloader as api
import numpy as np

# Carregar embeddings pré-treinados (dim=100, pode usar 50, 100, 200, 300)
print("🔄 Baixando GloVe...")
model = api.load("glove-wiki-gigaword-100")

# Selecionar as N palavras mais frequentes do vocabulário
num_words = 500  # escolha quantas palavras você quer exportar
words = list(model.key_to_index.keys())[:num_words]

# Criar embeddings para essas palavras
embeddings = np.array([model[word] for word in words])

# --- Salvar vectors.tsv ---
with open("vectors.tsv", "w", encoding="utf-8") as f:
    for vector in embeddings:
        f.write("\t".join([f"{x:.6f}" for x in vector]) + "\n")

# --- Salvar metadata.tsv ---
with open("metadata.tsv", "w", encoding="utf-8") as f:
    f.write("Word\n")  # cabeçalho
    for word in words:
        f.write(word + "\n")

print("✅ Arquivos 'vectors.tsv' e 'metadata.tsv' gerados com sucesso!")

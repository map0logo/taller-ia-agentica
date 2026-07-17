# Ejemplo conceptual: extracción de logits con Hugging Face
from dotenv import load_dotenv
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import HfApi

load_dotenv()

# 1. Configuración y Carga del Modelo
model_id = "Qwen/Qwen3-8B"

print("🔄 Cargando el modelo y el tokenizador de Hugging Face...")
print(f"   Modelo seleccionado: {model_id}")

try:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    print("✅ Modelo y tokenizador cargados con éxito.\n")
except Exception as e:
    print(f"❌ Error al cargar el modelo: {e}")
    exit(1)

# 2. Tokenización de la Entrada
prompt = "Así nos dimos cuenta que"
print(f"📝 Prompt de entrada: '{prompt}'")

inputs = tokenizer(prompt, return_tensors="pt")
input_ids = inputs["input_ids"][0].tolist()

print(f"📊 Representación en tokens (IDs): {input_ids}")
print(f"📏 Longitud de la secuencia de entrada: {len(input_ids)} tokens\n")

# 3. Inferencia y obtención de Logits
print("🚀 Ejecutando pasada hacia adelante (forward pass)...")
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits  # Shape: (1, seq_len, vocab_size)
    logprobs = torch.log_softmax(logits, dim=-1)

print("✅ Inferencia completada.\n")

# 4. Mostrar dimensiones de los tensores resultantes
print("🧠 Dimensiones de los tensores generados:")
print(f"  • Shape de los Logits (escala no normalizada):    {list(logits.shape)}")
print(
    f"    └─ [Batch size: {logits.shape[0]}, Longitud secuencia: {logits.shape[1]}, Tamaño vocabulario: {logits.shape[2]}]"
)
print(f"  • Shape de los Logprobs (escala log-probabilidad): {list(logprobs.shape)}\n")

# 5. Demostración Práctica: ¿Qué significa esto?
# Tomamos el último token de la secuencia (el que predice la siguiente palabra)
last_token_logits = logits[0, -1, :]
# Aplicamos Softmax para convertir logits en probabilidades reales (0% a 100%)
probabilities = torch.softmax(last_token_logits, dim=-1)

# Extraemos las 5 predicciones más altas
top_k = 5
top_probs, top_indices = torch.topk(probabilities, k=top_k)

print(f"🔮 Siguientes tokens más probables después de '{prompt}':")
print("-" * 65)
for i in range(top_k):
    token_id = top_indices[i].item()
    token_str = tokenizer.decode([token_id])
    prob_percent = top_probs[i].item() * 100

    # Formateamos los espacios para que se vean representados en consola
    token_repr = (
        f"'{token_str}'" if token_str.strip() else f"'(espacio o carácter especial)'"
    )

    print(
        f"  Top {i + 1}: Token ID: {token_id:<6} | Representación: {token_repr:<25} | Probabilidad: {prob_percent:.2f}%"
    )
print("-" * 65)

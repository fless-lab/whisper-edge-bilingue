"""
Script to adapt the Whisper Tiny model to use the new 10k BPE tokenizer.
This involves resizing the embedding and output layers.
"""

from transformers import WhisperForConditionalGeneration, WhisperProcessor
import torch

def adapt_model_for_new_tokenizer(
    original_model_name: str = "openai/whisper-tiny",
    new_tokenizer_path: str = "models/tokenizer_fr_en_10k/tokenizer.json",
    output_dir: str = "models/whisper_tiny_adapted"
) -> str:
    """
    Load the original Whisper Tiny model and resize its token embeddings for the new tokenizer.
    Also updates the config's pad_token_id to be within the new vocab size.
    """
    print(f"📥 Chargement du modèle original : {original_model_name}")
    model = WhisperForConditionalGeneration.from_pretrained(original_model_name)
    
    print(f"📥 Chargement du nouveau tokenizer : {new_tokenizer_path}")
    from tokenizers import Tokenizer
    new_tokenizer = Tokenizer.from_file(new_tokenizer_path)
    new_vocab_size = new_tokenizer.get_vocab_size()
    print(f"   Nouvelle taille de vocabulaire : {new_vocab_size}")

    # Récupérer l'ancienne taille
    original_vocab_size = model.config.vocab_size
    print(f"   Ancienne taille de vocabulaire : {original_vocab_size}")

    # Mettre à jour le pad_token_id pour qu'il soit valide dans le nouveau vocabulaire
    # On le met à 0 (généralement le token de padding dans les tokenizers BPE)
    print("🔧 Mise à jour du pad_token_id dans la configuration...")
    model.config.pad_token_id = 0  # <-- CORRECTION ICI
    model.generation_config.pad_token_id = 0  # <-- Aussi dans generation_config

    # Redimensionner les embeddings
    print("🔧 Redimensionnement de la couche d'embedding...")
    model.resize_token_embeddings(new_vocab_size)

    # Initialiser les nouveaux poids intelligemment
    print("🧠 Initialisation intelligente des nouveaux poids...")
    with torch.no_grad():
        old_embed = model.model.decoder.embed_tokens.weight.data
        new_embed = model.model.decoder.embed_tokens.weight.data.clone()

        # Copier les poids des tokens existants
        min_size = min(original_vocab_size, new_vocab_size)
        new_embed[:min_size] = old_embed[:min_size]

        # Initialiser les nouveaux tokens (si vocab plus grand) avec la moyenne
        if new_vocab_size > original_vocab_size:
            new_embed[min_size:] = old_embed.mean(dim=0, keepdim=True)

        model.model.decoder.embed_tokens.weight.data = new_embed

    # Mettre à jour la configuration
    model.config.vocab_size = new_vocab_size

    # Sauvegarder le modèle adapté
    output_path = output_dir
    model.save_pretrained(output_path)
    print(f"✅ Modèle adapté sauvegardé dans : {output_path}")

    return output_path

if __name__ == "__main__":
    adapt_model_for_new_tokenizer()
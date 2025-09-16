from transformers import WhisperForConditionalGeneration, WhisperProcessor
import torch

def test_adapted_model(model_path: str = "models/whisper_tiny_adapted"):
    """Load and test the adapted model on a sample."""
    print("🧪 Chargement du modèle adapté...")
    model = WhisperForConditionalGeneration.from_pretrained(model_path)
    
    print(f"✅ Modèle chargé. Nouvelle taille de vocabulaire : {model.config.vocab_size}")
    print(f"✅ Taille de la couche d'embedding : {model.model.decoder.embed_tokens.weight.shape}")

if __name__ == "__main__":
    test_adapted_model()
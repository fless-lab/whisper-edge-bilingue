"""
Script to train a specialized BPE tokenizer for French and English.
Uses the corpus generated from OPUS-100 (or fallback sources).
"""

from tokenizers import ByteLevelBPETokenizer
from pathlib import Path
import os

def train_bilingual_tokenizer(
    corpus_file: str = "data/corpus/fr_en_corpus.txt",
    vocab_size: int = 10000,
    output_dir: str = "models/tokenizer_fr_en_10k"
) -> str:
    """
    Train a Byte-Pair Encoding (BPE) tokenizer on a bilingual FR/EN corpus.
    
    Args:
        corpus_file (str): Path to the text corpus file.
        vocab_size (int): Target vocabulary size.
        output_dir (str): Directory to save the trained tokenizer.
    
    Returns:
        str: Path to the saved tokenizer directory.
    """
    print(f"🔤 Entraînement du tokenizer BPE sur {corpus_file}...")
    print(f"   Objectif : {vocab_size} tokens FR/EN.")
    
    # Initialize a tokenizer
    tokenizer = ByteLevelBPETokenizer()

    # Customize training
    tokenizer.train(
        files=[corpus_file],
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=[
            "<|endoftext|>",
            "<|startoftranscript|>",
            "<|fr|>",  # Language token for French
            "<|en|>",  # Language token for English
            "<|transcribe|>",
            "<|translate|>",
            "<|notimestamps|>",
        ]
    )

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save tokenizer
    tokenizer.save_model(str(output_path))
    print(f"✅ Tokenizer sauvegardé dans : {output_path.resolve()}")

    # Also save as a single file for easy loading
    tokenizer.save(str(output_path / "tokenizer.json"))
    print(f"   Fichier tokenizer.json créé pour un chargement simplifié.")

    return str(output_path)

if __name__ == "__main__":
    train_bilingual_tokenizer()
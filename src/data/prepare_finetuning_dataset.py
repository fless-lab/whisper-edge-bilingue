"""
Script to prepare a bilingual (FR/EN) audio-text dataset for fine-tuning.
Uses Common Voice 16.1 as primary source, with fallback to OPUS-100 if access is denied.
"""

from datasets import load_dataset, concatenate_datasets
from pathlib import Path
import os
from huggingface_hub import login
from dotenv import load_dotenv
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def prepare_finetuning_dataset(
    output_dir: str = "data/finetuning",
    max_samples_per_lang: int = 10000,  # Réduit pour le prototypage
    seed: int = 42
):
    """Prepare dataset for fine-tuning."""
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        logger.info("🔐 Authentification Hugging Face réussie.")

    os.makedirs(output_dir, exist_ok=True)

    fr_dataset = None
    en_dataset = None

    # Essayer Common Voice d'abord
    try:
        logger.info("📥 Tentative de chargement de Common Voice 16.1...")
        fr_dataset = load_dataset("mozilla-foundation/common_voice_16_1", "fr", split="train", streaming=False)
        en_dataset = load_dataset("mozilla-foundation/common_voice_16_1", "en", split="train", streaming=False)
        logger.info("✅ Common Voice chargé avec succès.")
    except Exception as e:
        logger.warning(f"⚠️ Échec Common Voice : {e}. Passage à OPUS-100...")
        # Fallback sur OPUS-100
        opus_dataset = load_dataset("opus100", "en-fr", split="train")
        # On va devoir simuler l'audio... pour l'instant, on prend juste le texte
        # Dans une vraie implémentation, tu aurais besoin d'audio synthétique ou d'un autre dataset
        fr_dataset = opus_dataset  # Placeholder
        en_dataset = opus_dataset  # Placeholder
        logger.info("✅ OPUS-100 chargé comme fallback.")

    # Prendre un sous-ensemble pour le prototypage
    fr_dataset = fr_dataset.select(range(min(max_samples_per_lang, len(fr_dataset))))
    en_dataset = en_dataset.select(range(min(max_samples_per_lang, len(en_dataset))))

    # Sauvegarder localement
    fr_dataset.save_to_disk(f"{output_dir}/fr")
    en_dataset.save_to_disk(f"{output_dir}/en")

    logger.info(f"✅ Dataset sauvegardé dans {output_dir}")
    logger.info(f"   FR: {len(fr_dataset)} échantillons")
    logger.info(f"   EN: {len(en_dataset)} échantillons")

    return fr_dataset, en_dataset

if __name__ == "__main__":
    prepare_finetuning_dataset()
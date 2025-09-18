"""
Script to prepare a bilingual (FR/EN) text corpus for training a specialized tokenizer.
Uses multiple fallback strategies for dataset access.
"""

import os
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import login
from dotenv import load_dotenv
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def try_common_voice_access():
    """Try to access Common Voice with current token for French and English."""
    try:
        # Test access for French
        dataset_fr = load_dataset(
            "mozilla-foundation/common_voice_16_1",
            "fr",  # Use French configuration
            split="train",
            streaming=True
        )
        sample_fr = next(iter(dataset_fr))
        
        # Test access for English
        dataset_en = load_dataset(
            "mozilla-foundation/common_voice_16_1",
            "en",  # Use English configuration
            split="train",
            streaming=True
        )
        sample_en = next(iter(dataset_en))
        
        return True, None
    except Exception as e:
        return False, str(e)

def prepare_bilingual_corpus_alternative(
    output_dir: str = "data/corpus",
    output_filename: str = "fr_en_corpus.txt",
    target_samples_per_lang: int = 5000,
    seed: int = 42
) -> str:
    """
    Alternative method using public datasets for text corpus preparation.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    corpus_file_path = output_path / output_filename

    all_sentences = []
    
    logger.info("🔄 Trying alternative datasets...")
    
    # Alternative 1: Use OPUS datasets (public, no gating)
    try:
        logger.info("📥 Trying OPUS-100 dataset...")
        opus_dataset = load_dataset("opus100", "en-fr", split="train", streaming=True)
        
        fr_count = 0
        en_count = 0
        target_per_lang = target_samples_per_lang
        
        for sample in opus_dataset:
            if fr_count >= target_per_lang and en_count >= target_per_lang:
                break
                
            translation = sample.get("translation", {})
            
            # Get French sentence
            if fr_count < target_per_lang and "fr" in translation:
                fr_sentence = translation["fr"].strip()
                if fr_sentence and len(fr_sentence) > 10:  # Filter very short sentences
                    all_sentences.append(fr_sentence)
                    fr_count += 1
                    
            # Get English sentence
            if en_count < target_per_lang and "en" in translation:
                en_sentence = translation["en"].strip()
                if en_sentence and len(en_sentence) > 10:
                    all_sentences.append(en_sentence)
                    en_count += 1
                    
            if (fr_count + en_count) % 1000 == 0:
                logger.info(f"   📊 Collected {fr_count} FR + {en_count} EN sentences")
        
        logger.info(f"✅ OPUS-100: Collected {fr_count} FR + {en_count} EN = {len(all_sentences)} total sentences")
        
    except Exception as e:
        logger.warning(f"⚠️ OPUS-100 failed: {e}")
    
    # Alternative 2: Add more data from other sources if needed
    if len(all_sentences) < target_samples_per_lang * 2:
        try:
            logger.info("📥 Adding data from WMT datasets...")
            wmt_dataset = load_dataset("wmt14", "fr-en", split="train", streaming=True)
            
            needed = (target_samples_per_lang * 2) - len(all_sentences)
            count = 0
            
            for sample in wmt_dataset:
                if count >= needed:
                    break
                    
                translation = sample.get("translation", {})
                
                # Alternate between FR and EN
                if count % 2 == 0 and "fr" in translation:
                    sentence = translation["fr"].strip()
                elif "en" in translation:
                    sentence = translation["en"].strip()
                else:
                    continue
                    
                if sentence and len(sentence) > 10:
                    all_sentences.append(sentence)
                    count += 1
                    
            logger.info(f"✅ WMT14: Added {count} more sentences")
            
        except Exception as e:
            logger.warning(f"⚠️ WMT14 failed: {e}")
    
    # Alternative 3: Use pre-defined sample sentences if all else fails
    if len(all_sentences) < 1000:
        logger.warning("⚠️ Using fallback sample sentences...")
        fallback_sentences = generate_fallback_sentences()
        all_sentences.extend(fallback_sentences)
    
    # Save the corpus
    try:
        with open(corpus_file_path, "w", encoding="utf-8") as f:
            for sentence in all_sentences:
                f.write(sentence + "\n")
        logger.info(f"📄 Corpus saved to: {corpus_file_path.resolve()}")
        logger.info(f"📊 Final corpus size: {len(all_sentences)} sentences")
    except Exception as e:
        logger.error(f"❌ Error saving corpus: {e}")
        raise
    
    return str(corpus_file_path)

def generate_fallback_sentences():
    """Generate fallback sentences for basic tokenizer training."""
    
    fr_sentences = [
        "Bonjour, comment allez-vous aujourd'hui?",
        "Je suis très heureux de vous rencontrer.",
        "Pouvez-vous m'aider avec cette question?",
        "Il fait très beau temps aujourd'hui.",
        "J'aimerais commander un café, s'il vous plaît.",
        "Où se trouve la gare la plus proche?",
        "Merci beaucoup pour votre aide précieuse.",
        "Je ne comprends pas cette explication.",
        "Quelle heure est-il maintenant?",
        "Avez-vous des recommandations pour ce restaurant?",
    ] * 100  # Repeat for more samples
    
    en_sentences = [
        "Hello, how are you doing today?",
        "I am very happy to meet you.",
        "Can you help me with this question?",
        "The weather is very nice today.",
        "I would like to order a coffee, please.",
        "Where is the nearest train station?",
        "Thank you very much for your valuable help.",
        "I don't understand this explanation.",
        "What time is it now?",
        "Do you have any recommendations for this restaurant?",
    ] * 100  # Repeat for more samples
    
    return fr_sentences + en_sentences

def prepare_bilingual_text_corpus(
    output_dir: str = "data/corpus",
    output_filename: str = "fr_en_corpus.txt",
    target_samples_per_lang: int = 5000,
    seed: int = 42
) -> str:
    """
    Main function with fallback strategies.
    """
    # Load environment variables
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    
    if hf_token:
        logger.info("🔐 Authenticating with Hugging Face Hub...")
        login(token=hf_token, add_to_git_credential=False)
        
        # Test Common Voice access
        has_access, error = try_common_voice_access()
        if has_access:
            logger.info("✅ Common Voice access confirmed")
            return prepare_original_common_voice_corpus(output_dir, output_filename, target_samples_per_lang, seed)
        else:
            logger.warning(f"⚠️ Common Voice access denied: {error}")
            logger.info("🔄 Switching to alternative datasets...")
    else:
        logger.info("ℹ️ No HF_TOKEN found, using public datasets only")
    
    return prepare_bilingual_corpus_alternative(output_dir, output_filename, target_samples_per_lang, seed)

def prepare_original_common_voice_corpus(
    output_dir: str = "data/corpus",
    output_filename: str = "fr_en_corpus.txt",
    target_samples_per_lang: int = 5000,
    seed: int = 42
) -> str:
    """Original Common Voice implementation for French and English."""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    corpus_file_path = output_path / output_filename

    fr_sentences = []
    en_sentences = []

    logger.info(f"📥 Using Common Voice 16.1 (target: {target_samples_per_lang} samples per language)...")

    try:
        # Load French dataset
        logger.info("📥 Loading Common Voice French dataset...")
        fr_dataset = load_dataset(
            "mozilla-foundation/common_voice_16_1",
            "fr",
            split="train",
            streaming=True
        )
        fr_dataset = fr_dataset.shuffle(seed=seed, buffer_size=10000)

        # Load English dataset
        logger.info("📥 Loading Common Voice English dataset...")
        en_dataset = load_dataset(
            "mozilla-foundation/common_voice_16_1",
            "en",
            split="train",
            streaming=True
        )
        en_dataset = en_dataset.shuffle(seed=seed, buffer_size=10000)

        # Collect French sentences
        for sample in fr_dataset:
            if len(fr_sentences) >= target_samples_per_lang:
                break
            sentence = sample.get("sentence", "").strip()
            if sentence and len(sentence) > 10:  # Filter short sentences
                fr_sentences.append(sentence)
                if len(fr_sentences) % 1000 == 0:
                    logger.info(f"   🇫🇷 French: {len(fr_sentences)} / {target_samples_per_lang}")

        # Collect English sentences
        for sample in en_dataset:
            if len(en_sentences) >= target_samples_per_lang:
                break
            sentence = sample.get("sentence", "").strip()
            if sentence and len(sentence) > 10:
                en_sentences.append(sentence)
                if len(en_sentences) % 1000 == 0:
                    logger.info(f"   🇬🇧 English: {len(en_sentences)} / {target_samples_per_lang}")

    except Exception as e:
        logger.error(f"❌ Error with Common Voice: {e}")
        raise

    all_sentences = fr_sentences + en_sentences
    logger.info(f"✅ Total: {len(fr_sentences)} FR + {len(en_sentences)} EN = {len(all_sentences)} sentences")

    with open(corpus_file_path, "w", encoding="utf-8") as f:
        for sentence in all_sentences:
            f.write(sentence + "\n")
    
    logger.info(f"📄 Corpus saved to: {corpus_file_path.resolve()}")
    return str(corpus_file_path)

if __name__ == "__main__":
    try:
        corpus_path = prepare_bilingual_text_corpus()
        print(f"\n🎉 Corpus preparation completed successfully: {corpus_path}")
    except Exception as e:
        print(f"\n💥 Fatal error: {e}")
        exit(1)
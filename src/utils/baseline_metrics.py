import os
import time
import torch
from transformers import WhisperForConditionalGeneration, pipeline
import jiwer

# Correction du chemin vers le dossier samples
# Si le script est dans src/utils/, alors samples/ est à ../../samples/
sample_dir = os.path.join(os.path.dirname(__file__), "..", "..", "samples")

def get_model_size_mb(model_name="openai/whisper-tiny"):
    """Calculate the size of the model in MB."""
    print(f"📥 Loading model: {model_name}")
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    size_mb = (param_size + buffer_size) / (1024 ** 2)
    print(f"📏 Model size: {size_mb:.2f} MB")
    return size_mb

def calculate_wer_for_language(audio_paths, ground_truths, language_code):
    """Calculate WER for a given language using the pipeline."""
    print(f"🗣️ Calculating WER for language: {language_code}")
    pipe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny",
        generate_kwargs={"task": "transcribe", "language": f"<|{language_code}|>"}
    )
    
    hypotheses = []
    latencies = []
    
    for audio_path in audio_paths:
        # Vérification que le fichier existe avant de le traiter
        if not os.path.exists(audio_path):
            print(f"❌ Fichier audio non trouvé: {audio_path}")
            continue
            
        print(f"🎵 Traitement du fichier: {audio_path}")
        start_time = time.time()
        result = pipe(audio_path)
        end_time = time.time()
        
        hypotheses.append(result["text"])
        latencies.append(end_time - start_time)
    
    if not hypotheses:
        print("❌ Aucun fichier audio n'a pu être traité")
        return 0, 0, []
    
    wer = jiwer.wer(ground_truths, hypotheses)
    avg_latency = sum(latencies) / len(latencies)
    
    print(f"   Transcriptions: {hypotheses}")
    print(f"   WER: {wer:.4f} ({wer*100:.2f}%)")
    print(f"   Avg Latency: {avg_latency:.2f}s")
    
    return wer, avg_latency, hypotheses

def run_full_baseline():
    """Run the complete baseline measurement."""
    print("Starting Full Baseline Measurement for Whisper-Edge-Bilingue")
    print("="*70)
    
    # Affichage du chemin des samples pour debug
    print(f"📁 Chemin des samples: {sample_dir}")
    print(f"📁 Chemin absolu: {os.path.abspath(sample_dir)}")
    
    model_size = get_model_size_mb()
    
    test_samples = {
        "fr": {
            "audio_paths": [os.path.join(sample_dir, "sample_fr.wav")],
            "ground_truths": ["Bonjour, je m'appelle wolfgand et je suis allemon."]
        },
        "en": {
            "audio_paths": [os.path.join(sample_dir, "sample_en.flac")],
            "ground_truths": ["He hoped there would be stew for dinner, turnips and carrots and bruised potatoes and fat mutton pieces to be ladled out in thick, peppered flour-fat and sauce."]
        }
    }
    
    total_wer = 0
    total_latency = 0
    num_samples = 0
    
    # 3. Calculate WER and Latency for each language
    for lang, data in test_samples.items():
        wer, latency, _ = calculate_wer_for_language(data["audio_paths"], data["ground_truths"], lang)
        total_wer += wer * len(data["audio_paths"])
        total_latency += latency * len(data["audio_paths"])
        num_samples += len(data["audio_paths"])
    
    # 4. Calculate overall averages
    avg_wer = total_wer / num_samples if num_samples > 0 else 0
    avg_latency = total_latency / num_samples if num_samples > 0 else 0
    
    print("="*70)
    print("📊 FINAL BASELINE RESULTS")
    print(f"   Model Size: {model_size:.2f} MB")
    print(f"   Average WER: {avg_wer:.4f} ({avg_wer*100:.2f}%)")
    print(f"   Average Latency: {avg_latency:.2f} seconds")
    print("="*70)
    
    return model_size, avg_wer, avg_latency

if __name__ == "__main__":
    run_full_baseline()
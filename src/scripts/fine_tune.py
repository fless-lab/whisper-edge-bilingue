"""
Script to fine-tune the adapted Whisper Tiny model on bilingual FR/EN data.
Uses the Hugging Face Trainer for efficient training.
"""

from transformers import WhisperForConditionalGeneration, WhisperProcessor, TrainingArguments, Trainer
from datasets import load_from_disk
import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Custom data collator for speech-to-text."""
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # split inputs and labels since they have to be of different lengths
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        label_features = [{"input_ids": feature["labels"]} for feature in features]

        # collate the inputs and labels
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        # if bos token is appended in previous tokenization step,
        # cut bos token here as it's append later anyways
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

def fine_tune_model():
    """Fine-tune the adapted model."""
    print("🚀 Démarrage du fine-tuning...")

    # Charger le modèle et le processor adaptés
    model = WhisperForConditionalGeneration.from_pretrained("models/whisper_tiny_adapted")
    processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")  # On garde le processor audio original

    # Charger les datasets
    fr_dataset = load_from_disk("data/finetuning/fr")
    en_dataset = load_from_disk("data/finetuning/en")

    # TODO: Pré-traiter les datasets pour extraire les features audio et tokeniser les labels
    # Ceci est un placeholder. Tu devras implémenter la fonction de preprocessing.
    def preprocess_function(batch):
        # Ceci est un exemple simplifié. Tu devras l'adapter.
        audio_arrays = [audio["array"] for audio in batch["audio"]]
        input_features = processor(audio_arrays, sampling_rate=16000, return_tensors="pt").input_features
        labels = processor.tokenizer(batch["sentence"]).input_ids
        return {"input_features": input_features, "labels": labels}

    # Appliquer le preprocessing (à implémenter correctement)
    # fr_dataset = fr_dataset.map(preprocess_function, batched=True)
    # en_dataset = en_dataset.map(preprocess_function, batched=True)

    # Combiner les datasets
    # combined_dataset = concatenate_datasets([fr_dataset, en_dataset])

    # Pour l'instant, on simule un dataset
    combined_dataset = fr_dataset  # Placeholder

    # Définir les arguments d'entraînement
    training_args = TrainingArguments(
        output_dir="models/whisper_tiny_finetuned",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=1e-5,
        warmup_steps=500,
        max_steps=1000,  # Réduit pour le prototypage
        gradient_checkpointing=True,
        fp16=True,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=500,
        logging_steps=100,
        report_to="none",
        save_total_limit=2,
        remove_unused_columns=False,  # Important pour les datasets audio
    )

    # Créer le data collator
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    # Initialiser le Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=combined_dataset,  # Placeholder
        data_collator=data_collator,
    )

    # Lancer l'entraînement
    print("⏳ Lancement de l'entraînement...")
    trainer.train()

    # Sauvegarder le modèle fine-tuné
    trainer.save_model("models/whisper_tiny_finetuned")
    print("✅ Modèle fine-tuné sauvegardé dans models/whisper_tiny_finetuned")

if __name__ == "__main__":
    fine_tune_model()
from tokenizers import Tokenizer

def test_tokenizer(tokenizer_path: str = "models/tokenizer_fr_en_10k/tokenizer.json"):
    """Load and test the trained tokenizer on sample sentences."""
    print("🧪 Chargement du tokenizer...")
    tokenizer = Tokenizer.from_file(tokenizer_path)
    
    test_sentences = [
        "Bonjour, comment allez-vous aujourd'hui?",
        "The weather is beautiful in Paris.",
        "Nous finalisons le budget pour le projet Whisper-Edge-Bilingue.",
        "Machine learning on edge devices is the future.",
        "Je ne parle pas très bien anglais, désolé.",
    ]
    
    for sentence in test_sentences:
        encoded = tokenizer.encode(sentence)
        decoded = tokenizer.decode(encoded.ids)
        print(f"\n📝 Phrase: {sentence}")
        print(f"   🔢 Tokens: {encoded.tokens}")
        print(f"   🧮 IDs: {encoded.ids}")
        print(f"   📏 Nombre de tokens: {len(encoded.ids)}")
        print(f"   🔄 Décodée: {decoded}")

if __name__ == "__main__":
    test_tokenizer()
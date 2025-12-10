import argparse
import torch

# 🔧 фикс квантованного движка для ARM / CPU
if hasattr(torch, "backends") and hasattr(torch.backends, "quantized"):
    try:
        torch.backends.quantized.engine = "qnnpack"
    except Exception:
        # на всякий случай fallback, но qnnpack для ARM обычно есть
        pass

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", required=True, help="Language code, e.g. ru, en, de, es, fr")
    parser.add_argument(
        "--model",
        required=True,
        help=(
            "Model ID (this is what goes into `speaker=` in torch.hub.load), "
            "e.g. ru_v3, v4_ru, v5_ru, v3_en, v3_de, v3_es, v3_fr, ..."
        ),
    )
    args = parser.parse_args()

    language = args.lang
    model_id = args.model

    print(f"🔹 Loading Silero TTS: language={language}, model_id={model_id} ...")
    model, example_text = torch.hub.load(
        repo_or_dir="snakers4/silero-models",
        model="silero_tts",
        language=language,
        speaker=model_id,  # <-- здесь именно ID модели
    )

    print("🔹 Model loaded.")
    print(f"🔹 Example text from model: {example_text!r}")
    print(f"🔹 Number of available speakers: {len(model.speakers)}")
    print("🔹 Speakers list:")
    print(model.speakers)

if __name__ == "__main__":
    main()


# ru: ['aidar', 'baya', 'kseniya', 'xenia', 'random'] -> 🔹 Example text from model: 'В н+едрах т+ундры в+ыдры в г+етрах т+ырят в в+ёдра +ядра к+едров.'
# de: ['bernd_ungerer', 'eva_k', 'friedrich', 'hokuspokus', 'karlsson', 'random'] -> 🔹 Example text from model: 'Fischers Fritze fischt frische Fische, Frische Fische fischt Fischers Fritze.'
# en: 117 -> 🔹 Example text from model: 'Can you can a canned can into an un-canned can like a canner can can a canned can into an un-canned can?'

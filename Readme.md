# silero-tts-toolkit

Small command-line helpers for running [Silero TTS](https://github.com/snakers4/silero-models) on CPU.  
One script lists all available speakers for a given language/model, the other turns a text file into a WAV using Silero.

## Scripts

### `list_voices.py`
Lists available speakers for a Silero TTS language/model combo.

**Usage:**
```bash
python list_voices.py --lang ru --model v3_ru
python list_voices.py --lang en --model v3_en
```

### `tts_from_file.py` 
Generates a single WAV file from a plain text file using Silero TTS.

Edit the config at the top of the script:
```
TEXT_FILE   = "your_text_file.txt"
OUTPUT_FILE = "output.wav"

LANGUAGE = "en"
MODEL_ID = "v3_en"
SPEAKER  = "en_0"      # or any other speaker ID / "random"

SAMPLE_RATE = 48000
MAX_CHARS   = 350      # max characters per chunk
```

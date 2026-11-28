# SAWT RIM V2 — صوت ريم 🇲🇷

**Hassaniya neural text-to-speech | 66th Independence Day AI Challenge — Nouakchott AI Build**

[Listen to the submitted AI-generated speech](speech.wav) — 48.76 seconds, 24000 Hz. Synthetic narration of a historical speech, not the original recording or a claim of authentic presidential speech.

## Model and method
- Base: [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) at `3fc979d1cd72492cd679c5ac2611e0d7ac047ba1`.
- LoRA adapter: checkpoint 1500 total training steps, trained on a Colab T4. Original training template and actual saved configs are in `training/`.
- Dataset: `MauriAI-lab/hassaniya-read-speech-v1`; source revisions and dataset counts are included. Utterance-level holdout, not speaker-independent evaluation.
- Reference-conditioned TTS using a synthetic AI-generated reference. The final text was generated in one long-form request; OmniVoice may chunk internally. Selected take: approved; settings, seed, text and mastering are in `speech.json`.
- Pronunciation reviewed by the submitter; no objective accuracy or exact bitwise reproduction claimed. Experimental general Hassaniya adaptation.

## Run
Install compatible CUDA PyTorch first (see environment.json). Then:
```bash
pip install -r requirements.txt
python read_speech.py --hf-repo oubeida/sawt-rim-v2-hassaniya
```
For a private or alternative authorized reference use `--ref-audio path/to/reference.wav --ref-text path/to/reference.txt`. The approved reference is included. Optional mild mastering requires FFmpeg. If the seed was not recorded, repeat generation may differ. The supplied WAV is the actual approved output, not a regenerated copy. `--text` accepts new speech. Windows and Linux launchers accept the same flags. Inference needs the pinned upstream base; the LoRA adapter is not a standalone model.

## Files
- `speech.wav`, `speech.txt`, `speech.json`: final audio, actual synthesis text and generation parameters.
- `read_speech.py`, `requirements.txt`, `environment.json`, `run.sh`, `run.bat`: inference and environment.
- `training/`, `source_lock.json`: training provenance and source revisions.
- `adapter/`: trained adapter weights on Hugging Face only.

GitHub: https://github.com/oubeida-aryan/SAWT-RIM-V2  
Hugging Face: https://huggingface.co/oubeida/sawt-rim-v2-hassaniya

## Attribution and use restrictions
OmniVoice: https://github.com/k2-fsa/OmniVoice and https://huggingface.co/k2-fsa/OmniVoice. Dataset: https://huggingface.co/datasets/MauriAI-lab/hassaniya-read-speech-v1. Speech transcription/segmentation adapted from [Emin009](https://huggingface.co/Emin009/hassaniya-independence-day-speech-reader); only text was reused, not their checkpoint or generated recordings. Phonetic cues are experimental and require native review. Upstream code and weight/data license terms apply; do not treat this release as unrestricted commercial use. No unauthorized impersonation. The submitter is responsible for verifying competition and redistribution permissions.

# SAWT RIM V3 — صوت ريم

**AI-generated historical reconstruction, not an authentic archival recording.**

[Approved speech](speech.wav) — 47.51 seconds, 24 kHz mono. Same checkpoint-1500 LoRA adapter as V2; no further training. Archival reference from the target speech itself (not held out). Model-generated pauses, no inserted internal silence or tempo manipulation. Noise reduction and gain documented in `speech.json`.

## Reproduce
Install compatible PyTorch/torchaudio, FFmpeg and `pip install -r requirements.txt`. Supply an authorized reference WAV before denoising and its exact transcript (not distributed).

```bash
python read_speech.py --ref-audio reference.wav --ref-text reference.txt
```

Original reference unavailable in this release; identical voice reproduction requires it and matching runtime. Seeds do not guarantee bitwise reproducibility.

## Sources and limitations
- Base: https://huggingface.co/k2-fsa/OmniVoice (pinned revision 3fc979d1cd72492cd679c5ac2611e0d7ac047ba1); code: https://github.com/k2-fsa/OmniVoice
- Dataset: https://huggingface.co/datasets/MauriAI-lab/hassaniya-read-speech-v1
- Initial transcription: https://huggingface.co/Emin009/hassaniya-independence-day-speech-reader (later submitter corrections). No competitor model weights or audio used.
- Historical speech reference supplied by submitter; archive rights apply. Source recording and reference transcript not redistributed. Upstream model/data noncommercial terms apply. Pronunciation reviewed by submitter; no objective superiority claim.

[GitHub](https://github.com/oubeida-aryan/SAWT-RIM/tree/v3) · [Hugging Face](https://huggingface.co/oubeida/sawt-rim-hassaniya/tree/v3)

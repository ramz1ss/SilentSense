![SilentSense — Visual speech recognition](docs/waveform.jpg)

# SilentSense

Open-source lip reading and body motion analysis toolkit with optional local AI for silent video transcription. Privacy-first, offline-capable, no cloud APIs required.

[Download ZIP](https://github.com/ramz1ss/SilentSense/archive/refs/heads/main.zip) · [Windows setup](#windows-quick-start) · [Terminal setup](#terminal-setup) · [Test results](#what-we-tested)

**Estimate English speech from a silent video or inspect movement without AI.** Both tools run on your computer. The AI is experimental and can produce convincing words the speaker never said.

Built by [Ramzi](https://github.com/ramz1ss) · [@ramziss_](https://x.com/ramziss_) · [Apache-2.0 application code](LICENSE)

| Goal | Start here | Output |
| --- | --- | --- |
| Read lips in a saved English video | Start-Windows.cmd or lipread.py | Estimated TXT transcript and SRT subtitles |
| Inspect a camera feed or local video without AI | Open index.html in a browser | Two movement graphs, sample comparison and CSV |

The browser's **AI setup** button explains how to launch the desktop program. The browser itself never runs the speech model. Live webcam transcription is not supported.

## Inside Motion Studio

![SilentSense running in Chrome with simulated lip and torso motion, live charts and playback controls](docs/studio.jpg)

*Actual browser screenshot using the built-in simulation. The percentages measure pixel changes. To estimate words from a recording, use the desktop tool below.*

## Windows quick start

1. Install [64-bit Python 3.12](https://www.python.org/downloads/windows/) with the Python launcher and Tcl/Tk. Download this repository using **Code → Download ZIP** and extract the folder.
2. Double-click **Start-Windows.cmd**. It builds an isolated environment and installs the required Python packages. The first run needs internet access.
3. Read the [model terms](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx). The optional model is for **noncommercial research only**. Enter **y** if your use qualifies. The installer downloads about 203 MB of model files and verifies their SHA-256 checksums.
4. Choose a video. Start with a clear, steady, front-facing clip of one consenting English speaker, about 3–6 seconds long at 25–30 fps. Keep the whole face visible. Audio is ignored.
5. Read the estimate in the console. For `clip.mp4`, look beside the video for `clip.estimate.txt` and `clip.estimate.srt`. Open the SRT as a subtitle track in your player. Check every line with the speaker.

After setup, launch the same command file offline. No API key, paid service, account or GPU is required for inference. The project does not send videos to a server. Outputs remain on disk, so use a private local folder.

## Terminal setup

Use Python 3.12. Run these commands from the extracted project directory.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe model.py
.\.venv\Scripts\python.exe lipread.py "C:\Videos\clip.mp4"
```

**Linux or macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python model.py
python lipread.py "/path/to/clip.mp4"
```

Omit the video path for the Tk file picker. The command-line path works without Tk. Package wheel availability varies by platform. The Python pipeline was tested on Linux x86-64. Windows and macOS launchers have not been tested on native machines.

## How the AI reads lips

1. OpenCV samples the video at 25 frames per second using the reported frame rate. Use constant-frame-rate footage for accurate timing.
2. MediaPipe finds the eyes, nose and mouth. The program interpolates short detection gaps, smooths the landmarks and aligns an 88 × 88 grayscale crop around the mouth.
3. The quantized Auto-AVSR visual encoder runs on the CPU using ONNX Runtime. It estimates probabilities for text fragments across frames. Greedy CTC decoding collapses repeated predictions, removes blank symbols and joins fragments into words.
4. The program writes one approximate subtitle cue per six-second window. Words can split at boundaries. Short tails, missing faces and very still frames may be skipped or marked unclear. Multiple detected faces stop processing.

The model has no audio, speaker identity or conversation context. Similar-looking words, low resolution, cuts, profile views and silent facial movements can lead to invented text. Never use estimates as evidence or as a substitute for verified accessibility captions. Use only footage you have permission to process.

## What we tested

![AI test results showing two exact matches and three one-word errors across five pre-cropped clips](docs/results.svg)

Five unit tests cover decoding, timestamps, frame-rate conversion and missing or multiple faces. Run `python -m unittest -v` in the environment. These tests do not download weights.

For a model smoke test, the first five pre-cropped examples in the first [LRS3 test shard](https://huggingface.co/datasets/mattymchen/lrs3-test/tree/main/data) produced two exact sentences and three single-word errors. One estimate changed “humility” to “human”. This small check bypasses face detection and does not measure general accuracy. A separate raw presenter video produced garbled text and an unclear cue even though file export worked.

To reproduce the model check, obtain the first shard under the dataset terms and run the following after model setup.

```bash
python -m pip install pyarrow==17.0.0
python evaluate.py train-00000-of-00002-6d235766a16b101a.parquet
```

## Troubleshooting

- **No Python launcher** — install Python 3.12 with the launcher or run the terminal commands using the absolute path to your interpreter.
- **Missing model or checksum failure** — run `python model.py` again. If the host is blocked, copy the two original verified files into `models/` from a connected machine. Do not disable checksum verification.
- **Unreadable footage** — convert to a constant-frame-rate H.264 MP4. Try a tighter view of the face with even lighting.
- **Existing results** — move or rename the previous TXT and SRT first. The application refuses to overwrite them.
- **Motion only** — choose **Set regions** in the browser, draw around the lips and then the torso. These regions stay fixed. Pixel-change percentages do not indicate recognition confidence, emotion, honesty or intent.

## License and credits

SilentSense source code is released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Third-party packages and model files retain their own terms.

The optional [int8 ONNX export by eschmechel](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) derives from [Auto-AVSR by Ma et al.](https://github.com/mpc001/auto_avsr), via the [Amanvir checkpoint](https://huggingface.co/Amanvir/LRS3_V_WER19.1). The model card restricts weights to noncommercial research. They are excluded from this repository. The rounded alignment targets follow the Auto-AVSR MediaPipe mean face. See [upstream preprocessing](https://github.com/mpc001/auto_avsr/tree/main/preparation/detectors/mediapipe). Model and dataset permissions are separate from the application license.

Contributions are welcome. Include reproduction steps and tests. Do not commit recordings, transcripts, model weights or private information.

---

<p align="center"><strong>Made by <a href="https://github.com/ramz1ss">RAMZISS</a></strong></p>

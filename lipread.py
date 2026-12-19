"""Local English visual speech estimates. No audio is decoded."""
import argparse
import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort

import model

# Rounded eye, nose and mouth centers from the Auto-AVSR MediaPipe mean face.
REFERENCE = np.float32([[102, 94], [156, 94], [129, 136], [129, 158]])


def frames(path):
    source = cv2.VideoCapture(str(path))
    try:
        fps = source.get(cv2.CAP_PROP_FPS)
        if not source.isOpened() or not 1 <= fps <= 240:
            raise ValueError("Cannot open video. Try a constant-frame-rate MP4.")
        index = target = 0
        while True:
            ok, image = source.read()
            if not ok:
                break
            while round(target * fps / 25) == index:
                h, w = image.shape[:2]
                if max(h, w) > 800:
                    scale = 800 / max(h, w)
                    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                yield image
                target += 1
            index += 1
        if not target:
            raise ValueError("No video frames decoded.")
    finally:
        source.release()


def crops(images, detector):
    points = np.full((len(images), 4, 2), np.nan)
    gray = []
    for i, image in enumerate(images):
        gray.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        faces = detector.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).detections or []
        if len(faces) > 1:
            raise ValueError("Multiple faces detected. Crop to one consenting speaker.")
        if faces:
            h, w = image.shape[:2]
            points[i] = [(p.x*w, p.y*h) for p in faces[0].location_data.relative_keypoints[:4]]
    known = np.flatnonzero(np.isfinite(points[:, 0, 0]))
    if len(known) < .85 * len(images) or np.diff(np.r_[-1, known, len(images)]).max() > 7:
        return None
    for series in points.reshape(len(images), 8).T:
        series[:] = np.interp(np.arange(len(images)), known, series[known])
    patches = []
    for i, frame in enumerate(gray):
        margin = min(6, i, len(gray)-1-i)
        smooth = points[i-margin:i+margin+1].mean(axis=0)
        smooth += points[i].mean(axis=0) - smooth.mean(axis=0)
        matrix, _ = cv2.estimateAffinePartial2D(smooth, REFERENCE, method=cv2.LMEDS)
        if matrix is None or not np.isfinite(matrix).all():
            return None
        matrix[:, 2] = 44 - matrix[:, :2] @ smooth[3]
        patches.append(cv2.warpAffine(frame, matrix, (88, 88)))
    return (np.asarray(patches, dtype=np.float32) / 255 - .421) / .165


def decode(ids, tokens):
    previous = None
    parts = []
    for token in ids:
        if token != previous and token not in (0, len(tokens)-1):
            parts.append(tokens[token])
        previous = token
    return "".join(parts).replace("▁", " ").strip()


def stamp(frame):
    seconds, rest = divmod(frame, 25)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02},{rest*40:03}"


def transcribe(path):
    from itertools import islice

    model.check()
    tokens = json.loads((model.ROOT / "tokens.json").read_text(encoding="utf-8"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model.ROOT / "lipread_ctc.int8.onnx"),
                                   options, providers=["CPUExecutionProvider"])
    stream = frames(path)
    start = 0
    with mp.solutions.face_detection.FaceDetection(model_selection=0) as detector:
        while batch := list(islice(stream, 150)):
            end = start + len(batch)
            data = crops(batch, detector) if len(batch) >= 12 else None
            if data is None:
                text = "[insufficient visible speech]"
            elif np.abs(np.diff(data[:, 24:64, 16:72], axis=0)).mean() < .01:
                text = "[no visible movement]"
            else:
                scores = session.run(["log_probs"], {"video": data[None, None]})[0]
                text = decode(scores.argmax(-1).ravel(), tokens) or "[unclear]"
            yield start, end, text
            start = end
            del batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?")
    args = parser.parse_args()
    path = args.video
    if path is None:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        chosen = filedialog.askopenfilename(title="SilentSense • Choose an English video")
        root.destroy()
        if not chosen:
            return
        path = Path(chosen)
    if not path.is_file():
        parser.error("Choose a local video file.")
    txt, srt = (path.with_suffix(ext) for ext in (".estimate.txt", ".estimate.srt"))
    if txt.exists() or srt.exists():
        parser.error("Move previous estimates before running again. No files overwritten.")
    print("AI ESTIMATE • English • Check every line with the speaker.", flush=True)
    lines = []
    cues = []
    for i, (start, end, text) in enumerate(transcribe(path), 1):
        print(stamp(start), text, flush=True)
        lines.append(text)
        cues.append(f"{i}\n{stamp(start)} --> {stamp(end)}\n[AI estimate] {text}\n\n")
    with txt.open("x", encoding="utf-8") as output:
        output.write("AI ESTIMATE — UNVERIFIED\n" + "\n".join(lines) + "\n")
    with srt.open("x", encoding="utf-8") as output:
        output.writelines(cues)
    print("Saved", txt, "and", srt)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

"""
make_game_clips.py - makes the game's extra voice clips for speech_node, in the same Piper voice as
marco.wav and found_you.wav (en_US-bryce-medium):

    countdown.wav    "Ten" ... "One", one number per second, then "Ready or not, here I come!"
                     (said when the photo arrives; the search starts when it ends, ~11.5 s)
    show_face.wav    "I found someone! Look at me so I can see your face."  (start of the face check)
    look_at_me.wav   "Look at me, please!"  (repeated while no face is in view)

Run (any machine with Piper; it is not needed on the robot afterwards):
    pip install piper-tts
    python -m piper.download_voices en_US-bryce-medium        (writes en_US-bryce-medium.onnx here)
    python make_game_clips.py --model en_US-bryce-medium.onnx  (writes ../clips/*.wav)
then rebuild marco_audio (colcon build --symlink-install --packages-select marco_audio) so the new
clips are installed next to the others.
"""
import argparse
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "clips"
NUMBERS = ["Ten!", "Nine!", "Eight!", "Seven!", "Six!", "Five!", "Four!", "Three!", "Two!", "One!"]
COUNT_STEP_S = 1.0           # one number per second: the count takes as long as it says
END = "Ready or not, here I come!"
PHRASES = {
    "show_face": "I found someone! Look at me so I can see your face.",
    "look_at_me": "Look at me, please!",
}


def speak(model, text, python):
    """Piper's audio for text: (samples int16, rate)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.wav"
        subprocess.run([python, "-m", "piper", "-m", str(model), "-f", str(path), "--", text],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with wave.open(str(path), "rb") as w:
            rate = w.getframerate()
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return audio, rate


def trim(audio, rate, level=300, pad_s=0.03):
    """Cut the silence Piper leaves before and after the words."""
    loud = np.flatnonzero(np.abs(audio.astype(np.int32)) > level)
    if loud.size == 0:
        return audio
    pad = int(pad_s * rate)
    return audio[max(0, loud[0] - pad): loud[-1] + pad]


def save(name, audio, rate):
    path = OUT / f"{name}.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(audio.astype(np.int16).tobytes())
    print(f"{path}  {len(audio) / rate:.2f} s")


def countdown(model, python):
    words = []
    for text in NUMBERS + [END]:
        audio, rate = speak(model, text, python)
        words.append(trim(audio, rate))
    step = int(COUNT_STEP_S * rate)
    for text, w in zip(NUMBERS, words):
        if len(w) > step:
            sys.exit(f"'{text}' takes {len(w) / rate:.2f} s, longer than the {COUNT_STEP_S} s step")
    out = np.zeros(step * len(NUMBERS) + len(words[-1]), dtype=np.int16)
    for i, w in enumerate(words):                    # number i starts at i seconds, END at 10 s
        out[i * step: i * step + len(w)] = w
    return out, rate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Piper voice .onnx (en_US-bryce-medium.onnx)")
    ap.add_argument("--python", default=sys.executable, help="a Python that has piper-tts (default: this one)")
    args = ap.parse_args()
    save("countdown", *countdown(args.model, args.python))
    for name, text in PHRASES.items():
        audio, rate = speak(args.model, text, args.python)
        save(name, trim(audio, rate, pad_s=0.1), rate)


if __name__ == "__main__":
    main()

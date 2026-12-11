#!/usr/bin/env python3
"""Laptop teleop with voice lines: remote_teleop.py's WASD driving + number keys for Marco's voice.

Same window, keys and safety as remote_teleop.py (keep that file next to this one: it is
imported). The number keys ask the robot to play one of marco_audio's voice clips: the
Jetson's teleop_receiver.py publishes the clip name on /marco/speech/say, and speech_node
plays it through the mic board's speaker. Driving keys still work while Marco talks.

  1 marco       "Marco!"
  2 polo        "Polo!"
  3 found_you   "Found you!"
  4 show_face   "I found someone! Look at me so I can see your face."
  5 look_at_me  "Look at me, please!"
  6 countdown   "Ten ... One, ready or not, here I come!"  (12 s)
  7 sleepy      "I'm getting sleepy."

Needs on the robot: teleop_receiver.py from the same commit as this script (an older one
ignores voice packets) and speech_node (ros2 launch marco_audio marco_audio.launch.py).

  python3 voice_teleop.py <jetson-ip> [--port 9870]
  python3 voice_teleop.py <jetson-ip> --clips marco polo sleepy     other clips on keys 1, 2, 3...
"""
import argparse
import socket
import struct
import time
import tkinter as tk

from remote_teleop import RELEASE_DEBOUNCE_MS, LINK_TIMEOUT_S, RemoteTeleop

# Wire format, shared with teleop_receiver.py (network byte order).
# say: magic, session, say id, clip name (ASCII, NUL padded)
SAY_FMT = '!4sII32s'
SAY_MAGIC = b'P3SY'
SPEAKING = 0x8        # status flags bit: speech_node is playing a clip
SAY_SENDS = 3         # each say goes out this many times (one per tick); the receiver dedupes

DEFAULT_CLIPS = ['marco', 'polo', 'found_you', 'show_face', 'look_at_me', 'countdown', 'sleepy']


class VoiceTeleop(RemoteTeleop):

    def __init__(self, args):
        # Set before RemoteTeleop.__init__, which already calls update_status().
        self.voice_keys = {}
        for i, clip in enumerate(args.clips[:9], start=1):
            self.voice_keys[str(i)] = clip
            self.voice_keys[f'kp_{i}'] = clip      # number pad
        self.voice_down = set()   # voice keys held now (ignore X11 auto-repeat)
        self.say_id = 0
        self.say_pending = []     # [packet, sends left]
        self.last_said = None     # (clip, time sent)
        super().__init__(args)

        self.root.title(f'Marco voice teleop -> {args.host}:{args.port}')
        lines = '\n'.join(f'  {i}  {clip}' for i, clip in enumerate(args.clips[:9], start=1))
        tk.Label(self.root, text=f'Voice lines:\n{lines}', justify='left',
                 font=('monospace', 10)).pack(padx=12, pady=(0, 10), anchor='w')

    # ---- keys ---------------------------------------------------------------------------------
    def on_press(self, event):
        key = event.keysym.lower()
        clip = self.voice_keys.get(key)
        if clip is None:
            return super().on_press(event)
        job = self.release_jobs.pop(key, None)
        if job:       # auto-repeat while held: say it once only
            self.root.after_cancel(job)
            return
        if key in self.voice_down:
            return
        self.voice_down.add(key)
        self.say(clip)
        self.update_status()

    def on_release(self, event):
        key = event.keysym.lower()
        if key in self.voice_down:
            self.release_jobs[key] = self.root.after(
                RELEASE_DEBOUNCE_MS, self.voice_release, key)
        else:
            super().on_release(event)

    def voice_release(self, key):
        self.release_jobs.pop(key, None)
        self.voice_down.discard(key)

    # ---- network ------------------------------------------------------------------------------
    def say(self, clip):
        self.say_id += 1
        pkt = struct.pack(SAY_FMT, SAY_MAGIC, self.session, self.say_id, clip.encode('ascii'))
        self.say_pending.append([pkt, SAY_SENDS])
        self.last_said = (clip, time.monotonic())
        self.send_says()

    def send_says(self):
        for item in self.say_pending:
            try:
                self.sock.sendto(item[0], self.addr)
            except OSError:
                pass
            item[1] -= 1
        self.say_pending = [item for item in self.say_pending if item[1] > 0]

    def tick(self):
        self.send_says()      # repeats, in case UDP dropped the first copy
        super().tick()

    def update_status(self):
        super().update_status()
        link_ok = time.monotonic() - self.last_reply < LINK_TIMEOUT_S
        if link_ok and self.mux is not None and self.mux & SPEAKING:
            voice = 'voice: Marco is SPEAKING'
        else:
            voice = 'voice: quiet'
        if self.last_said:
            clip, at = self.last_said
            voice += f'   (last sent: {clip}, {time.monotonic() - at:.0f} s ago)'
        self.status.set(self.status.get() + '\n' + voice)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('host', help='Jetson IP or hostname')
    parser.add_argument('--port', type=int, default=9870)
    parser.add_argument('--rate', type=float, default=20.0, help='send rate (Hz)')
    parser.add_argument('--linear-speeds', type=float, nargs='+',
                        default=[0.1, 0.2, 0.3, 0.5])
    parser.add_argument('--angular-speeds', type=float, nargs='+',
                        default=[0.3, 0.6, 1.0])
    parser.add_argument('--clips', nargs='+', default=DEFAULT_CLIPS,
                        help='clip names (clips/<name>.wav on the robot) for keys 1-9, in order')
    args = parser.parse_args()
    for clip in args.clips:
        if not (1 <= len(clip) <= 32 and clip.isascii()):
            parser.error(f'bad clip name: {clip!r} (ASCII, at most 32 characters)')
    args.clips = [c.lower() for c in args.clips]
    args.host = socket.gethostbyname(args.host)

    app = VoiceTeleop(args)
    try:
        app.root.mainloop()
    except KeyboardInterrupt:
        app.quit()


if __name__ == '__main__':
    main()

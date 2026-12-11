"""The search loop as a state machine: events and time in, actions out. No ROS imports.

    IDLE --countdown--> COUNTDOWN (say the countdown clip, wait countdown_s and for the clip to end)
         --start-----------------------+
                                       v
                     SENSE ------------------------------------------> MOVE --+
                     settle: cancel the goal, let the robot stop             |
                     call:   camera on, say "Marco", wait for the clip to end|
                     listen: hear "Polo" (+ keyword-spotter delay)           |
                             no clear Polo -> call again (at most marco_max_calls)
                             look-only stop (see below): camera on for look_s, no "Marco"
                     update: camera off, wait for the belief map (its "sense_closed" summary,
                             sent once every sensor of the stop has been applied) |
                     decide: planner -> goal (or stay and sense again) ------+
          MOVE: drive for at most move_period_s (10 s in search_demo.yaml), or until arrived / failed -> SENSE
                An approach (or a face-check "closer" move) is not cut off at move_period_s: it
                drives to its goal and stops once (at most approach_max_s). 9 Dec: the robot stopped
                every 10 s on the way to a person the camera had already seen.
    any state: person close in front of the camera -> FOUND ("found you", stop)
               (with face_check: -> VERIFY first, see below)
               e-stop -> PAUSED (start resumes, once the e-stop is released)

    Explore first (marco_from_stop, marco_every_stops): stops before marco_from_stop only look (camera
           and thermal, look_s), and after it only every marco_every_stops-th stop calls "Marco"; the
           others only look. Audio was unreliable in the lab (9 Dec: no Polo in a whole round, ~20 s of
           calling per stop against 5-8 s of driving), so the robot covers ground with its eyes first and
           uses Marco / Polo as a fallback. A Polo heard at a look-only stop still counts (belief_node
           takes Polos while sensing). Defaults (1, 1) = call at every stop, as before.

    COUNTDOWN: hiding time after the phone app's photo (run_demo.sh sends "countdown"). The robot
           stands still and counts out loud (countdown_clip). "start" skips the rest, "stop" or the
           e-stop cancels it. When it ends the round starts (belief map reset, SETTLE).

    VERIFY (face_check on): the robot stays still, asks the person to look at it (face_prompt_clip)
           and face_node compares the faces in the camera with the reference photo
           (marco_face_detection/reference.jpg, uploaded from the phone app), one attempt at a time.
           While Marco is speaking only a match counts (the person is still turning round), and
           after face_prompt_every checks in a row with no face he asks again (face_reprompt_clip). face_matches_needed matching attempts -> FOUND ("found you").
           face_attempts attempts without that (no face in view counts as an attempt):
             - no face was ever in view (face_closer, 9 Dec: a person 1.5 m away, 15 checks, never a
               face; the right person was rejected): drive to face_closer_m from them, facing them
               (MOVE, mode "closer"), then check again (VERIFY). Once per person.
             - otherwise (a face that does not match, or already moved closer) -> this person
           is not the one: their spot is remembered (no face check for people within reject_radius_m
           of it for reject_forget_s, and belief_node is told "not here"), then back to SETTLE.
           Forgetting after a while gives a child who kept their face turned away another check.

The ROS node (search_manager.py) feeds events in (on_*) and calls tick() ten times a second;
both return the actions to carry out, in order:
    cancel_goal, send_goal {x, y, yaw (None = face the way it drives), mode, reason}, say {clip}, sensing {on}, reset_belief,
    face {on} (face_node checks faces while on), reject_person {x, y} (map frame), log {text, level}
"""
import math
from dataclasses import dataclass
from types import SimpleNamespace

IDLE, COUNTDOWN, SETTLE, CALL, LISTEN, UPDATE, MOVE, VERIFY, FOUND, PAUSED = (
    "IDLE", "COUNTDOWN", "SETTLE", "CALL", "LISTEN", "UPDATE", "MOVE", "VERIFY", "FOUND", "PAUSED")
SENSING = (SETTLE, CALL, LISTEN, UPDATE)
RUNNING = SENSING + (MOVE,)
ACTIVE = RUNNING + (VERIFY,)             # a round in progress (the e-stop pauses these)
PHASE = {IDLE: "IDLE", COUNTDOWN: "COUNTDOWN", SETTLE: "SENSE/settle", CALL: "SENSE/call", LISTEN: "SENSE/listen",
         UPDATE: "SENSE/update", MOVE: "MOVE", VERIFY: "VERIFY/face", FOUND: "FOUND", PAUSED: "PAUSED"}


@dataclass
class SearchConfig:
    move_period_s: float = 5.0          # drive at most this long, then stop and sense
    approach_max_s: float = 40.0        # ... but an approach / closer move drives to its goal, at most this long
    settle_s: float = 0.8               # after stopping, before calling (robot comes to rest)
    call_marco: bool = True
    marco_clip: str = "marco"
    found_clip: str = "found_you"
    speech_start_timeout_s: float = 1.5  # speech_node silent this long: listen anyway
    speech_max_s: float = 6.0
    listen_s: float = 3.0               # time for the child to answer after "Marco" ends
    marco_max_calls: int = 3            # call "Marco" up to this many times per stop until a clear Polo
    marco_from_stop: int = 1            # first stop (cycle) that calls "Marco"; earlier stops only look
    marco_every_stops: int = 1          # from then on, call at every Nth stop; the stops between only look
    look_s: float = 2.0                 # a look-only stop: camera (and thermal) on this long, no "Marco"
    polo_sure_confidence: float = 0.5   # a Polo with this direction confidence ends the calling
    polo_min_confidence: float = 0.15   # weaker sounds are not an answer at all (belief_node: same value)
    kws_delay_s: float = 1.3            # audio_node sends a keyword ~1.1 s after it was said
    belief_wait_s: float = 2.0          # wait this long for the belief map after sensing
    no_goal_pause_s: float = 1.0        # extra pause before calling again when there is no goal
    goal_ack_timeout_s: float = 8.0     # goto_point must report SENT within this
    max_failures: int = 3               # consecutive navigation failures before pausing
    found_distance_m: float = 1.6
    found_confidence: float = 0.5
    found_frames: int = 2               # consecutive camera frames with a close person
    reset_belief_on_start: bool = True
    # Face check before "found you" (face_node). Off = any close person is found, as before.
    face_check: bool = False
    face_attempts: int = 15             # face checks before giving up on this person
    face_matches_needed: int = 1        # matching checks needed for FOUND
    face_start_timeout_s: float = 8.0   # no answer from face_node at all this long: see face_unavailable_found
    face_unavailable_found: bool = True  # face_node silent: True = found anyway (logged), False = search on
    face_max_s: float = 40.0            # whole check at most this long, then treated as not a match
    reject_radius_m: float = 1.0        # a rejected person: no face check within this of their spot ...
    reject_forget_s: float = 60.0       # ... for this long (0 = for the rest of the round)
    wrong_person_clip: str = ""         # said after a failed face check ("" = say nothing)
    face_prompt_clip: str = ""          # said when a face check starts, e.g. "look at me" ("" = nothing)
    face_reprompt_clip: str = ""        # said again after face_prompt_every checks with no face ("" = nothing)
    face_prompt_every: int = 6          # checks in a row with no face before asking again (0 = never)
    face_closer: bool = True            # never saw a face: drive closer and check again (once per person)
    face_closer_m: float = 1.0          # ... to this far from them (only if they stood further than this + 0.15 m)
    # Hiding time before a round ("countdown" command, sent by run_demo.sh when a photo arrives)
    countdown_s: float = 10.0           # at least this long (0 = start at once)
    countdown_clip: str = ""            # said at the start of the countdown ("" = silent)
    countdown_speech_max_s: float = 5.0  # ... and the round waits for that clip to end, at most this longer


class SearchMachine:
    def __init__(self, config=None, plan=None):
        """plan(robot_pose) -> (goal or None, info dict); goal has .x .y .mode .reason."""
        self.cfg = config or SearchConfig()
        self.plan = plan
        self.state, self.since, self.reason = IDLE, 0.0, "waiting for start"
        self.cycle = 0
        self.failures = 0
        self.estop = False
        self.goal = None
        self.goal_sent_at = None
        self.goal_acked = False
        self.goal_mode = None            # mode of the goal the last status was about
        self.speech_active = False
        self.speech_seen = False
        self.settle_until = 0.0
        self.listen_until = 0.0
        self.sense_closed_at = 0.0
        self.belief_fresh = False
        self.close_count = 0
        self.calls = 0                   # "Marco" calls at this stop
        self.calling = False             # this stop calls "Marco" (False = a look-only stop)
        self.first_call_at = 0.0
        self.best_polo = None            # best Polo direction confidence heard at this stop
        self.last_plan = {}
        self.found = None
        self.candidate = None            # the close person being face-checked: {distance_m, confidence, xy}
        self.face_tries = 0
        self.face_matches = 0
        self.face_best = None            # smallest face distance seen in this check (lower = more alike)
        self.face_answered = False
        self.no_face_streak = 0          # face checks in a row with no face in view
        self.face_seen = False           # a face was in view at some check of this VERIFY
        self.face_closer_done = False    # already moved closer to this candidate
        self.pose = None                 # robot (x, y, yaw) in map at the last tick
        self.rejected = []               # (x, y, when) of people whose face did not match, this round
        self.now = 0.0                   # time of the last event or tick
        self._out = []

    # ---- helpers ------------------------------------------------------------------------------
    def _emit(self, kind, **data):
        self._out.append((kind, data))

    def _log(self, text, level="info"):
        self._emit("log", text=text, level=level)

    def _flush(self):
        out, self._out = self._out, []
        return out

    def _go(self, state, now, reason, pause=0.0):
        leaving_move = self.state == MOVE
        leaving_verify = self.state == VERIFY and state != VERIFY
        self.state, self.since, self.reason = state, now, reason
        self._log(f"{PHASE[state]}: {reason}", "warn" if state == PAUSED else "info")
        if leaving_move and self.goal is not None:
            self._emit("cancel_goal")
        if leaving_verify:
            self._emit("face", on=False)
        if state not in (MOVE,):
            self.goal = None
        if state == SETTLE:
            self.settle_until = now + self.cfg.settle_s + pause
            self.calls, self.best_polo = 0, None
        elif state == CALL:
            if self.calls == 0:          # first call of this stop: a new cycle, camera on
                self.cycle += 1
                self.calling = self.calls_at_stop(self.cycle)
                self.close_count = 0
                self.first_call_at = now
                self._emit("sensing", on=True)
            self.calls += 1
            self.speech_seen = False
            if self.calling:
                self._emit("say", clip=self.cfg.marco_clip)
        elif state == LISTEN:
            self.listen_until = now + (self.cfg.listen_s + self.cfg.kws_delay_s if self.calling
                                       else self.cfg.look_s)
        elif state == UPDATE:
            self._emit("sensing", on=False)
            self.sense_closed_at = now
            self.belief_fresh = False
        elif state == VERIFY:
            self._emit("sensing", on=False)
            self.face_tries, self.face_matches, self.face_best, self.face_answered = 0, 0, None, False
            self.no_face_streak = 0
            self.face_seen = False
            self._emit("face", on=True)
            if self.cfg.face_prompt_clip:
                self._say(self.cfg.face_prompt_clip)
        elif state == COUNTDOWN:
            self._emit("sensing", on=False)
            if self.cfg.countdown_clip:
                self._say(self.cfg.countdown_clip)
        elif state == FOUND:
            self._emit("sensing", on=False)
            self._emit("say", clip=self.cfg.found_clip)
        elif state in (IDLE, PAUSED):
            self._emit("sensing", on=False)

    def _say(self, clip):
        self._emit("say", clip=clip)     # speech_active follows speech_node's /marco/speech/active

    def _begin_round(self, now, reason):
        self.cycle, self.failures, self.found = 0, 0, None
        self.rejected, self.candidate, self.face_closer_done = [], None, False
        if self.cfg.reset_belief_on_start:
            self._emit("reset_belief")
        self._go(SETTLE, now, reason)

    def _fail(self, now, reason):
        self.failures += 1
        if self.failures >= self.cfg.max_failures:
            self._go(PAUSED, now, f"{reason} ({self.failures} times in a row): paused, send 'start' to retry")
        else:
            self._go(SETTLE, now, f"{reason}: sensing again")

    # ---- events -------------------------------------------------------------------------------
    def command(self, cmd, now):
        cmd = cmd.strip().lower()
        if cmd in ("start", "resume", "go"):
            if self.estop:
                self._log("cannot start: the e-stop is engaged (release it first)", "warn")
            elif self.state in (IDLE, FOUND):
                self._begin_round(now, "round started")
            elif self.state == COUNTDOWN:
                self._begin_round(now, "countdown skipped by the operator: round started")
            elif self.state == PAUSED:
                self.failures = 0
                self._go(SETTLE, now, "resumed")
            else:
                self._log("already searching")
        elif cmd == "countdown":
            if self.estop:
                self._log("cannot start the countdown: the e-stop is engaged (release it first)", "warn")
            elif self.state in (IDLE, FOUND):
                if self.cfg.countdown_s > 0:
                    self._go(COUNTDOWN, now, f"hiding time: counting for {self.cfg.countdown_s:g} s")
                else:
                    self._begin_round(now, "round started (no countdown)")
            elif self.state == COUNTDOWN:
                self._log("the countdown is already running")
            else:
                self._log("a round is running: countdown ignored (stop it first)")
        elif cmd == "stop":
            self._go(IDLE, now, "countdown cancelled by the operator" if self.state == COUNTDOWN
                     else "stopped by the operator")
        elif cmd == "pause":
            self._go(PAUSED, now, "paused by the operator")
        elif cmd == "reset":
            self._emit("reset_belief")
            self._log("belief map reset by the operator")
        else:
            self._log(f"unknown command '{cmd}' (start, countdown, stop, pause, reset)", "warn")
        return self._flush()

    def on_speech(self, active, now):
        self.speech_active = bool(active)
        if active and self.state == CALL:
            self.speech_seen = True
        return self._flush()

    def on_polo(self, confidence, onset, now):
        """A Polo from audio_node: direction confidence (0..1) and when the sound started."""
        if self.state not in (CALL, LISTEN) or onset < self.first_call_at - 0.3:
            return self._flush()             # not an answer to this stop's calls
        if confidence < self.cfg.polo_min_confidence:
            self._log(f"Polo too unclear to use (direction confidence {confidence:.2f})")
            return self._flush()
        self.best_polo = max(confidence, self.best_polo or 0.0)
        sure = confidence >= self.cfg.polo_sure_confidence
        self._log(f"Polo heard (direction confidence {confidence:.2f})" + ("" if sure else ": not sure"))
        return self._flush()

    def on_belief(self, trigger, stamp, now):
        if self.state == UPDATE and trigger == "sense_closed" and stamp >= self.sense_closed_at - 0.05:
            self.belief_fresh = True
        return self._flush()

    def active_rejections(self, now=None):
        """[(x, y)] of the people ruled out by a face check and not forgotten yet."""
        now = self.now if now is None else now
        keep = self.cfg.reject_forget_s
        return [(x, y) for x, y, t in self.rejected if keep <= 0 or now - t < keep]

    def is_rejected(self, xy, now=None):
        """True if a person at map xy is near someone whose face failed a check recently."""
        if xy is None:
            return False
        r = self.cfg.reject_radius_m
        return any((xy[0] - rx) ** 2 + (xy[1] - ry) ** 2 <= r * r for rx, ry in self.active_rejections(now))

    def on_person(self, close, distance, confidence, now, xy=None):
        """The closest person in front of the camera that is not a rejected one (search_manager
        picks it with is_rejected); xy = their map position, or None without TF."""
        self.now = now
        if self.state not in RUNNING:
            return self._flush()
        if not close or self.is_rejected(xy, now):
            self.close_count = 0
            return self._flush()
        self.close_count += 1
        if self.close_count >= self.cfg.found_frames:
            person = {"distance_m": round(distance, 2), "confidence": round(confidence, 2),
                      "xy": None if xy is None else [round(float(xy[0]), 2), round(float(xy[1]), 2)]}
            if self.cfg.face_check:
                self.candidate, self.face_closer_done = person, False
                self._go(VERIFY, now, f"person {distance:.1f} m in front of the camera "
                                      f"(confidence {confidence:.2f}): checking their face "
                                      f"(up to {self.cfg.face_attempts} tries)")
            else:
                self.found = person
                self._go(FOUND, now, f"person {distance:.1f} m in front of the camera "
                                     f"(confidence {confidence:.2f}): found you!")
        return self._flush()

    def on_face(self, match, faces, distance, now):
        """One face check from face_node: match (bool), faces (how many in the frame), distance
        (smallest face distance to the reference, None without a face)."""
        if self.state != VERIFY:
            return self._flush()
        c = self.cfg
        self.face_answered = True
        if self.speech_active and not match:
            return self._flush()             # Marco is still asking: they may not have turned yet
        self.face_tries += 1
        if distance is not None:
            self.face_best = distance if self.face_best is None else min(self.face_best, distance)
        if match:
            self.face_matches += 1
        self.no_face_streak = 0 if faces else self.no_face_streak + 1
        self.face_seen = self.face_seen or bool(faces)
        what = ("no face in view" if not faces else
                f"{faces} face(s), closest distance {'?' if distance is None else f'{distance:.2f}'}: "
                f"{'MATCH' if match else 'no match'}")
        self._log(f"face check {self.face_tries}/{c.face_attempts}: {what}")
        if self.face_matches >= c.face_matches_needed:
            self.found = dict(self.candidate or {}, face_distance=round(distance, 3) if distance is not None else None,
                              face_checks=self.face_tries)
            shown = "?" if distance is None else f"{distance:.2f}"
            self._go(FOUND, now, f"face matches the reference photo (distance {shown}, "
                                 f"check {self.face_tries}): found you!")
        elif self.face_tries >= c.face_attempts:
            self._no_match(now, f"no face match in {self.face_tries} checks")
        elif c.face_reprompt_clip and c.face_prompt_every > 0 and self.no_face_streak >= c.face_prompt_every:
            self.no_face_streak = 0
            self._log(f"no face in {c.face_prompt_every} checks: asking again")
            self._say(c.face_reprompt_clip)
        return self._flush()

    def _no_match(self, now, why):
        """The checks ran out without a match: move closer if no face was ever seen, else reject."""
        c, person = self.cfg, self.candidate or {}
        xy, pose = person.get("xy"), self.pose
        if (c.face_closer and not self.face_seen and not self.face_closer_done and xy is not None
                and pose is not None):
            dx, dy = pose[0] - xy[0], pose[1] - xy[1]
            d = math.hypot(dx, dy)
            if d > c.face_closer_m + 0.15:
                gx, gy = xy[0] + dx * c.face_closer_m / d, xy[1] + dy * c.face_closer_m / d
                goal = SimpleNamespace(x=gx, y=gy, yaw=math.atan2(xy[1] - gy, xy[0] - gx), mode="closer",
                                       reason=f"never saw a face {d:.1f} m away: moving to {c.face_closer_m:g} m "
                                              "to check again")
                self.face_closer_done = True
                self._start_move(now, goal, f"{why}, never saw a face: {goal.mode} -> ({gx:.2f}, {gy:.2f}): "
                                            f"{goal.reason}")
                return
        self._reject(now, why)

    def _start_move(self, now, goal, reason):
        self._go(MOVE, now, reason)
        self.goal, self.goal_sent_at, self.goal_acked = goal, now, False
        self._emit("send_goal", x=goal.x, y=goal.y, yaw=getattr(goal, "yaw", None), mode=goal.mode,
                   reason=goal.reason)

    def _reject(self, now, why):
        """The person being checked is not the one: remember where, then search on."""
        person = self.candidate or {}
        xy = person.get("xy")
        if xy is not None:
            self.rejected.append((xy[0], xy[1], now))
            self._emit("reject_person", x=xy[0], y=xy[1])
        best = ", never saw a face" if self.face_best is None else f", best distance {self.face_best:.2f}"
        where = "" if xy is None else f" at ({xy[0]:.2f}, {xy[1]:.2f})"
        self.candidate = None
        if self.cfg.wrong_person_clip:
            self._emit("say", clip=self.cfg.wrong_person_clip)
        self._go(SETTLE, now, f"{why}{best}: not the right person{where}, searching again",
                 pause=self.cfg.no_goal_pause_s)

    def on_goal_status(self, state, goal_xy, message, now):
        if self.state != MOVE or self.goal is None:
            return self._flush()
        if goal_xy is not None and (abs(goal_xy[0] - self.goal.x) > 0.15 or abs(goal_xy[1] - self.goal.y) > 0.15):
            return self._flush()             # about some other goal (e.g. someone at the goto prompt)
        self.goal_mode = self.goal.mode
        if state in ("ARRIVED", "FAILED", "BLOCKED", "CANCELED"):
            self.goal = None                 # finished: nothing left to cancel
        if state == "SENT":
            self.goal_acked = True
        elif state == "ARRIVED":
            self.failures = 0
            if self.goal_mode == "closer" and self.candidate is not None:
                self._go(VERIFY, now, "closer to the person: checking their face again "
                                      f"(up to {self.cfg.face_attempts} tries)")
            else:
                self._go(SETTLE, now, "arrived at the goal")
        elif state in ("FAILED", "BLOCKED") and self.goal_mode == "closer" and self.candidate is not None:
            self._reject(now, f"could not get closer ({state.lower()}: {message})")   # no retry loop
        elif state in ("FAILED", "BLOCKED"):
            self._fail(now, f"navigation {state.lower()}: {message}")
        elif state == "CANCELED":
            self._go(SETTLE, now, "goal cancelled outside the search (teleop, e-stop or another goal)")
        elif state in ("OBSTACLE", "DETOUR", "RECOVERING", "GOAL_IN_OBSTACLE"):
            self._log(f"navigation: {state} {message}")
        return self._flush()

    def on_mux(self, status, now):
        if status == "estop":
            if not self.estop:
                self.estop = True
                if self.state in ACTIVE:
                    self._go(PAUSED, now, "e-stop engaged")
                elif self.state == COUNTDOWN:
                    self._go(IDLE, now, "e-stop engaged: countdown cancelled")
        elif self.estop:
            self.estop = False
            self._log("e-stop released" + (": send 'start' to resume" if self.state == PAUSED else ""))
        return self._flush()

    # ---- time ---------------------------------------------------------------------------------
    def tick(self, now, robot_pose):
        """robot_pose: (x, y, yaw) in the map frame, or None if TF is not available."""
        c = self.cfg
        self.now = now
        if robot_pose is not None:
            self.pose = robot_pose
        if self.state == COUNTDOWN:
            waited = now - self.since
            if waited >= c.countdown_s and (not self.speech_active
                                            or waited >= c.countdown_s + c.countdown_speech_max_s):
                self._begin_round(now, "hiding time is up: round started")
        elif self.state == SETTLE and now >= self.settle_until:
            nxt = self.cycle + 1
            if self.calls_at_stop(nxt):
                why = "calling Marco"
            elif not c.call_marco:
                why = "looking"
            elif nxt < c.marco_from_stop:
                why = f"looking (exploring first: Marco from stop {c.marco_from_stop})"
            else:
                why = f"looking (Marco every {c.marco_every_stops} stops)"
            self._go(CALL, now, f"cycle {nxt}: {why}")
            if not self.calling:
                self._go(LISTEN, now, "camera on")
        elif self.state == CALL:
            waited = now - self.since
            if self.speech_seen and not self.speech_active:
                self._go(LISTEN, now, "Marco called: listening for Polo")
            elif not self.speech_seen and waited > c.speech_start_timeout_s:
                self._go(LISTEN, now, "speech_node did not report speaking: listening anyway")
            elif waited > c.speech_max_s:
                self._go(LISTEN, now, "Marco clip ran long: listening")
        elif self.state == LISTEN and now >= self.listen_until:
            best = self.best_polo
            if best is not None and best >= c.polo_sure_confidence:
                self._go(UPDATE, now, f"Polo heard (confidence {best:.2f}): updating the belief map")
            elif self.calling and self.calls < c.marco_max_calls:
                heard = "no Polo heard" if best is None else f"Polo not clear (confidence {best:.2f})"
                self._go(CALL, now, f"{heard}: calling Marco again ({self.calls + 1}/{c.marco_max_calls})")
            elif not self.calling:
                heard = "" if best is None else f" (Polo heard unprompted, confidence {best:.2f})"
                self._go(UPDATE, now, f"looking done{heard}: updating the belief map")
            else:
                heard = "no Polo" if best is None else f"only an unclear Polo (confidence {best:.2f})"
                self._go(UPDATE, now, f"{heard} after {self.calls} calls: carrying on with the camera")
        elif self.state == UPDATE and (self.belief_fresh or now - self.since >= c.belief_wait_s):
            self._decide(now, robot_pose)
        elif self.state == VERIFY:
            waited = now - self.since
            if not self.face_answered and waited > c.face_start_timeout_s:
                if c.face_unavailable_found:
                    self.found = dict(self.candidate or {}, face_checks=0)
                    self._go(FOUND, now, f"face_node did not answer in {c.face_start_timeout_s:g} s "
                                         "(is it running?): found you, WITHOUT a face check")
                else:
                    self._reject(now, f"face_node did not answer in {c.face_start_timeout_s:g} s")
            elif waited > c.face_max_s:
                self._no_match(now, f"face check took over {c.face_max_s:g} s ({self.face_tries} checks)")
        elif self.state == MOVE:
            driving = now - self.since
            through = self.goal is not None and getattr(self.goal, "mode", "") in ("approach", "closer")
            limit = c.approach_max_s if through else c.move_period_s
            if not self.goal_acked and now - self.goal_sent_at > c.goal_ack_timeout_s:
                self._fail(now, "navigation did not take the goal (is goto_point.py / nav.launch.py running?)")
            elif driving >= limit and getattr(self.goal, "mode", None) == "closer" and self.candidate is not None:
                self._reject(now, f"could not get closer in {limit:g} s")
            elif driving >= limit:
                if self.goal_acked:
                    self.failures = 0
                self._go(SETTLE, now, f"{limit:g} s of driving: stopping to sense")
        return self._flush()

    def _decide(self, now, robot_pose):
        note = "" if self.belief_fresh else " (belief map did not answer in time)"
        if robot_pose is None:
            self._fail(now, "no robot pose (TF map -> base_link)" + note)
            return
        goal, info = self.plan(robot_pose) if self.plan else (None, {"reason": "no planner"})
        self.last_plan = info
        if goal is None:
            self._go(SETTLE, now, f"no goal: {info.get('reason', '?')}{note}", pause=self.cfg.no_goal_pause_s)
            return
        self._start_move(now, goal, f"{goal.mode} -> ({goal.x:.2f}, {goal.y:.2f}): {goal.reason}{note}")

    def calls_at_stop(self, cycle):
        """Does stop number `cycle` (1 = the first of the round) call "Marco"? Explore first, see the top."""
        c = self.cfg
        if not c.call_marco or cycle < c.marco_from_stop:
            return False
        return (cycle - c.marco_from_stop) % max(1, c.marco_every_stops) == 0

    # ---- display ------------------------------------------------------------------------------
    def snapshot(self, now):
        return {
            "state": self.state, "phase": PHASE[self.state], "reason": self.reason,
            "cycle": self.cycle, "in_state_s": round(now - self.since, 1),
            "countdown_left_s": (round(max(0.0, self.cfg.countdown_s - (now - self.since)), 1)
                                 if self.state == COUNTDOWN else None),
            "marco_calls": self.calls, "calling": self.calling, "best_polo": self.best_polo,
            "goal": None if self.goal is None else {
                "xy": [round(self.goal.x, 2), round(self.goal.y, 2)], "mode": self.goal.mode,
                "acknowledged": self.goal_acked},
            "failures": self.failures, "estop": self.estop, "last_plan": self.last_plan,
            "found": self.found,
            "face": None if self.state != VERIFY else {
                "checks": self.face_tries, "of": self.cfg.face_attempts, "matches": self.face_matches,
                "best_distance": None if self.face_best is None else round(self.face_best, 3),
                "person": self.candidate},
            "rejected": [[round(x, 2), round(y, 2)] for x, y in self.active_rejections(now)],
        }

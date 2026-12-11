"""Search loop timing and transitions: no ROS needed."""
from types import SimpleNamespace

import pytest

from marco_search.state_machine import (CALL, FOUND, IDLE, LISTEN, MOVE, PAUSED, SETTLE, UPDATE,
                                        SearchConfig, SearchMachine)


def kinds(actions):
    return [k for k, _ in actions if k != "log"]


def machine(goal=(2.0, 0.0), **config):
    plan = lambda pose: ((SimpleNamespace(x=goal[0], y=goal[1], mode="explore", reason="test"), {})  # noqa: E731
                         if goal else (None, {"reason": "nothing"}))
    config.setdefault("marco_max_calls", 1)      # the timing tests below: one call per stop
    return SearchMachine(SearchConfig(**config), plan)


def run_to_move(m, t=0.0):
    assert kinds(m.command("start", t)) == ["reset_belief"]
    assert m.state == SETTLE
    a = m.tick(t + 1.0, (0, 0, 0))
    assert m.state == CALL and kinds(a) == ["sensing", "say"]
    m.on_speech(True, t + 1.2)
    m.on_speech(False, t + 2.2)
    m.tick(t + 2.3, (0, 0, 0))
    assert m.state == LISTEN
    a = m.tick(t + 2.3 + 3.0 + 1.3 + 0.01, (0, 0, 0))
    assert m.state == UPDATE and kinds(a) == ["sensing"]
    m.on_belief("sense_closed", t + 6.7, t + 6.7)
    a = m.tick(t + 6.8, (0, 0, 0))
    assert m.state == MOVE and kinds(a) == ["send_goal"]
    return t + 6.8


def test_full_cycle_stops_after_move_period():
    m = machine()
    t = run_to_move(m)
    m.on_goal_status("SENT", [2.0, 0.0], "", t + 0.5)
    assert m.tick(t + 4.9, (1, 0, 0)) == [] and m.state == MOVE
    a = m.tick(t + 5.0, (1.5, 0, 0))
    assert m.state == SETTLE and kinds(a) == ["cancel_goal"]


def test_arrival_starts_sensing_without_cancel():
    m = machine()
    t = run_to_move(m)
    a = m.on_goal_status("ARRIVED", [2.0, 0.0], "", t + 2)
    assert m.state == SETTLE and "cancel_goal" not in kinds(a)


def test_status_for_another_goal_is_ignored():
    m = machine()
    t = run_to_move(m)
    m.on_goal_status("ARRIVED", [9.0, 9.0], "", t + 1)
    assert m.state == MOVE


def test_repeated_navigation_failures_pause():
    m = machine()
    t = run_to_move(m)
    for k in range(3):
        m.on_goal_status("BLOCKED", [2.0, 0.0], "no path", t)
        if k < 2:
            assert m.state == SETTLE
            t = run_to_move_again(m, t + 1)
    assert m.state == PAUSED


def run_to_move_again(m, t):
    m.tick(t + 1.0, (0, 0, 0))
    m.on_speech(True, t + 1.1)
    m.on_speech(False, t + 2.0)
    m.tick(t + 2.1, (0, 0, 0))
    m.tick(t + 7.0, (0, 0, 0))
    m.on_belief("sense_closed", t + 7.0, t + 7.0)
    m.tick(t + 7.1, (0, 0, 0))
    assert m.state == MOVE
    return t + 7.1


def test_goal_not_acknowledged_counts_as_failure():
    m = machine()
    t = run_to_move(m)
    m.tick(t + 9.0, (0, 0, 0))
    assert m.state == SETTLE and m.failures == 1


def test_speech_node_missing_still_listens():
    m = machine()
    m.command("start", 0)
    m.tick(1.0, (0, 0, 0))
    m.tick(2.6, (0, 0, 0))
    assert m.state == LISTEN


def test_no_goal_senses_again():
    m = machine(goal=None)
    m.command("start", 0)
    m.tick(1.0, (0, 0, 0))
    m.on_speech(True, 1.1)
    m.on_speech(False, 2.0)
    m.tick(2.1, (0, 0, 0))
    m.tick(6.5, (0, 0, 0))
    m.tick(8.6, (0, 0, 0))                     # belief timeout
    assert m.state == SETTLE


def test_close_person_is_found_and_stops():
    m = machine()
    t = run_to_move(m)
    m.on_person(True, 1.2, 0.8, t + 1)
    assert m.state == MOVE
    a = m.on_person(True, 1.1, 0.8, t + 1.2)
    assert m.state == FOUND and kinds(a) == ["cancel_goal", "sensing", "say"]
    assert m.tick(t + 10, (0, 0, 0)) == [] and m.state == FOUND


def test_estop_pauses_and_blocks_start_until_released():
    m = machine()
    t = run_to_move(m)
    a = m.on_mux("estop", t + 1)
    assert m.state == PAUSED and "cancel_goal" in kinds(a)
    m.command("start", t + 2)
    assert m.state == PAUSED
    m.on_mux("idle", t + 3)
    m.command("start", t + 4)
    assert m.state == SETTLE


def test_stop_command_goes_idle():
    m = machine()
    run_to_move(m)
    a = m.command("stop", 10)
    assert m.state == IDLE and "cancel_goal" in kinds(a)


# ---- Marco / Polo retries (states.md: no answer within T -> call again, at most 3 times) ----------
LISTEN_END = 3.0 + 1.3 + 0.01      # listen_s + kws_delay_s in SearchConfig()


def call_and_listen(m, t):
    """From CALL: the clip plays (1 s), then the listen window runs out. Returns the time after."""
    assert m.state == CALL
    m.on_speech(True, t + 0.1)
    m.on_speech(False, t + 1.0)
    m.tick(t + 1.1, (0, 0, 0))
    assert m.state == LISTEN
    return t + 1.1


def start_calling(m, t=0.0):
    m.command("start", t)
    m.tick(t + 1.0, (0, 0, 0))
    return t + 1.0


def test_no_polo_calls_three_times_then_carries_on():
    m = machine(marco_max_calls=3)
    t = start_calling(m)
    says = 1
    for call in (1, 2, 3):
        t = call_and_listen(m, t)
        a = m.tick(t + LISTEN_END, (0, 0, 0))
        t += LISTEN_END
        says += kinds(a).count("say")
        assert m.calls == min(call + 1, 3)           # the next call has already started
        assert m.state == (CALL if call < 3 else UPDATE)
    assert says == 3 and m.cycle == 1                # three calls, still one stop
    assert "after 3 calls" in m.reason


def test_clear_polo_after_first_call_stops_calling():
    m = machine(marco_max_calls=3)
    t = call_and_listen(m, start_calling(m))
    m.on_polo(0.8, t + 0.5, t + 1.6)
    m.tick(t + LISTEN_END, (0, 0, 0))
    assert m.state == UPDATE and m.calls == 1


def test_unclear_polo_calls_again_and_counts_late_answers():
    m = machine(marco_max_calls=3)
    t = call_and_listen(m, start_calling(m))
    m.on_polo(0.3, t + 0.5, t + 1.6)                 # heard, but not sure
    a = m.tick(t + LISTEN_END, (0, 0, 0))
    assert m.state == CALL and kinds(a) == ["say"]   # camera stays on: no second "sensing"
    t += LISTEN_END
    m.on_polo(0.9, t - 0.5, t + 0.4)                 # late answer to the first call still counts
    t = call_and_listen(m, t)
    m.tick(t + LISTEN_END, (0, 0, 0))
    assert m.state == UPDATE and m.best_polo == 0.9


def test_too_weak_polo_and_polo_outside_sensing_are_ignored():
    m = machine(marco_max_calls=3)
    m.on_polo(0.9, 0.0, 0.0)                         # IDLE: ignored
    assert m.best_polo is None
    t = call_and_listen(m, start_calling(m, 10.0))
    m.on_polo(0.9, 5.0, t)                           # started before this stop's first call
    m.on_polo(0.05, t + 0.5, t + 1.6)                # below polo_min_confidence
    assert m.best_polo is None


def test_found_while_calling_again():
    m = machine(marco_max_calls=3)
    t = call_and_listen(m, start_calling(m))
    m.tick(t + LISTEN_END, (0, 0, 0))
    assert m.state == CALL
    m.on_person(True, 1.0, 0.9, t + LISTEN_END + 0.1)
    m.on_person(True, 1.0, 0.9, t + LISTEN_END + 0.3)
    assert m.state == FOUND


# ---- face check before "found you" (VERIFY) -------------------------------------------------------
from marco_search.state_machine import VERIFY  # noqa: E402


def close_person(m, t, xy=(2.0, 0.0)):
    """Two close frames: with face_check this starts VERIFY."""
    m.on_person(True, 1.0, 0.9, t, xy)
    return m.on_person(True, 1.0, 0.9, t + 0.2, xy)


def test_face_check_match_is_found():
    m = machine(face_check=True)
    t = run_to_move(m)
    a = close_person(m, t + 1)
    assert m.state == VERIFY and kinds(a) == ["cancel_goal", "sensing", "face"]
    assert [d for k, d in a if k == "face"] == [{"on": True}]
    assert m.on_face(False, 0, None, t + 2) and m.state == VERIFY     # no face in view: keep checking
    a = m.on_face(True, 1, 0.31, t + 2.5)
    assert m.state == FOUND and kinds(a) == ["face", "sensing", "say"]
    assert m.found["face_distance"] == 0.31 and m.found["face_checks"] == 2


def test_face_check_gives_up_after_the_attempts_and_ignores_that_person():
    m = machine(face_check=True, face_attempts=15)
    t = run_to_move(m)
    close_person(m, t + 1, xy=(2.0, 0.5))
    for i in range(14):
        m.on_face(False, 1, 0.8, t + 2 + i * 0.5)
        assert m.state == VERIFY
    a = m.on_face(False, 1, 0.7, t + 10)
    assert m.state == SETTLE
    assert kinds(a) == ["reject_person", "face"]
    assert [d for k, d in a if k == "reject_person"] == [{"x": 2.0, "y": 0.5}]
    assert "not the right person" in m.reason and m.active_rejections() == [(2.0, 0.5)]
    # back to searching: the same person (a little noise in where they are seen) no longer counts
    t = t + 12
    m.tick(t, (0, 0, 0))
    assert m.state == CALL
    close_person(m, t + 0.1, xy=(2.3, 0.3))
    assert m.state == CALL
    close_person(m, t + 0.5, xy=None)                 # no TF: cannot tell, so it is checked again
    assert m.state == VERIFY


def test_someone_else_is_still_checked_after_a_rejection():
    m = machine(face_check=True, face_attempts=2, face_closer=False)
    t = run_to_move(m)
    close_person(m, t + 1, xy=(2.0, 0.0))
    m.on_face(False, 0, None, t + 2)
    m.on_face(False, 0, None, t + 2.5)
    assert m.state == SETTLE
    m.tick(t + 5, (0, 0, 0))
    close_person(m, t + 5.1, xy=(-1.0, 3.0))
    assert m.state == VERIFY


def test_new_round_forgets_rejected_people():
    m = machine(face_check=True, face_attempts=1)
    t = run_to_move(m)
    close_person(m, t + 1)
    m.on_face(False, 1, 0.9, t + 2)
    assert m.rejected
    m.command("stop", t + 3)
    m.command("start", t + 4)
    assert m.rejected == []


def test_face_node_silent_falls_back_to_found_or_searches_on():
    m = machine(face_check=True)
    t = run_to_move(m)
    close_person(m, t + 1)
    m.tick(t + 1.2 + 7.9, (0, 0, 0))
    assert m.state == VERIFY
    m.tick(t + 1.2 + 8.1, (0, 0, 0))
    assert m.state == FOUND and "WITHOUT a face check" in m.reason

    m = machine(face_check=True, face_unavailable_found=False)
    t = run_to_move(m)
    close_person(m, t + 1)
    m.tick(t + 1.2 + 8.1, (0, 0, 0))
    assert m.state == SETTLE and m.active_rejections() == [(2.0, 0.0)] and "never saw a face" in m.reason


def test_slow_face_checks_time_out():
    m = machine(face_check=True, face_attempts=100, face_max_s=10.0)
    t = run_to_move(m)
    close_person(m, t + 1)
    m.on_face(False, 1, 0.9, t + 2)
    m.tick(t + 1.2 + 10.1, (0, 0, 0))
    assert m.state == SETTLE and "took over 10 s" in m.reason


def test_estop_during_face_check_pauses_and_switches_face_off():
    m = machine(face_check=True)
    t = run_to_move(m)
    close_person(m, t + 1)
    a = m.on_mux("estop", t + 2)
    assert m.state == PAUSED and "face" in kinds(a)
    assert m.on_face(True, 1, 0.2, t + 3) == [] and m.state == PAUSED   # late answers are ignored


def test_without_face_check_close_person_is_found_at_once():
    m = machine()
    t = run_to_move(m)
    close_person(m, t + 1)
    assert m.state == FOUND and m.found["xy"] == [2.0, 0.0]


def test_rejected_person_gets_another_check_after_reject_forget_s():
    m = machine(face_check=True, face_attempts=1, reject_forget_s=60.0, face_closer=False)
    t = run_to_move(m)
    close_person(m, t + 1)
    m.on_face(False, 0, None, t + 2)                  # rejected at t + 2 (never saw a face)
    m.tick(t + 4, (0, 0, 0))
    close_person(m, t + 30)
    assert m.state == CALL                            # still ruled out
    m.tick(t + 62.1, (0, 0, 0))
    assert m.active_rejections() == []
    close_person(m, t + 62.2)
    assert m.state == VERIFY                          # checked again


# ---- countdown before a round, and Marco asking for the face ---------------------------------
from marco_search.state_machine import COUNTDOWN  # noqa: E402


def says(actions):
    return [d["clip"] for k, d in actions if k == "say"]


def test_countdown_counts_out_loud_then_starts_the_round():
    m = machine(countdown_s=10.0, countdown_clip="countdown")
    a = m.command("countdown", 0.0)
    assert m.state == COUNTDOWN and says(a) == ["countdown"] and "reset_belief" not in kinds(a)
    m.on_speech(True, 0.1)
    m.tick(5.0, (0, 0, 0))
    assert m.state == COUNTDOWN and m.snapshot(5.0)["countdown_left_s"] == 5.0
    m.close_count = 0
    m.on_person(True, 1.0, 0.9, 6.0)                 # people in view while hiding are not "found"
    m.on_person(True, 1.0, 0.9, 6.2)
    m.tick(10.5, (0, 0, 0))
    assert m.state == COUNTDOWN                     # still saying "ready or not, here I come"
    m.on_speech(False, 12.5)
    a = m.tick(12.6, (0, 0, 0))
    assert m.state == SETTLE and kinds(a) == ["reset_belief"] and "hiding time is up" in m.reason


def test_countdown_does_not_wait_forever_for_speech():
    m = machine(countdown_s=10.0, countdown_clip="countdown", countdown_speech_max_s=5.0)
    m.command("countdown", 0.0)
    m.on_speech(True, 0.1)                           # speech_node never says it finished
    m.tick(14.9, (0, 0, 0))
    assert m.state == COUNTDOWN
    m.tick(15.0, (0, 0, 0))
    assert m.state == SETTLE


def test_countdown_start_skips_stop_and_estop_cancel():
    m = machine()
    m.command("countdown", 0.0)
    a = m.command("start", 3.0)
    assert m.state == SETTLE and "reset_belief" in kinds(a)
    m.command("countdown", 4.0)
    assert m.state == SETTLE                         # a round is running: ignored
    m = machine()
    m.command("countdown", 0.0)
    m.command("stop", 1.0)
    assert m.state == IDLE and "countdown cancelled" in m.reason
    m.command("countdown", 2.0)
    m.on_mux("estop", 3.0)
    assert m.state == IDLE and "e-stop" in m.reason
    m.command("countdown", 4.0)
    assert m.state == IDLE                           # e-stop still engaged


def test_zero_countdown_starts_at_once():
    m = machine(countdown_s=0.0)
    a = m.command("countdown", 0.0)
    assert m.state == SETTLE and "reset_belief" in kinds(a)


def test_face_check_asks_for_the_face_and_asks_again():
    m = machine(face_check=True, face_attempts=15, face_prompt_clip="show_face",
                face_reprompt_clip="look_at_me", face_prompt_every=3)
    t = run_to_move(m)
    a = close_person(m, t + 1)
    assert m.state == VERIFY and says(a) == ["show_face"]
    m.on_speech(True, t + 1.3)
    m.on_face(False, 0, None, t + 2)                 # Marco still asking: does not count
    m.on_face(False, 1, 0.8, t + 2.5)
    assert m.face_tries == 0
    m.on_speech(False, t + 5.5)
    said = []
    for i in range(3):                               # three checks with nobody facing the camera
        said += says(m.on_face(False, 0, None, t + 6 + i * 0.5))
    assert m.face_tries == 3 and said == ["look_at_me"]
    m.on_speech(True, t + 7.6)
    a = m.on_face(True, 1, 0.3, t + 8)               # a match counts even while Marco speaks
    assert m.state == FOUND


# ---- explore first (marco_from_stop / marco_every_stops, 9 Dec) -----------------------------------
def stop_kind(m, t):
    """Run one stop from SETTLE to MOVE. Returns ("call" | "look", time after, says)."""
    a = m.tick(t + 1.0, (0, 0, 0))
    says = kinds(a).count("say")
    t += 1.0
    if m.state == CALL:                              # a calling stop: clip, then listen
        t = call_and_listen(m, t)
        kind, t = "call", t + LISTEN_END
    else:                                            # a look-only stop goes straight to LISTEN
        assert m.state == LISTEN and "sensing" in kinds(a) and m.calling is False
        assert m.tick(t + 1.9, (0, 0, 0)) == [] and m.state == LISTEN   # look_s = 2.0
        kind, t = "look", t + 2.01
    a = m.tick(t, (0, 0, 0))
    says += kinds(a).count("say")
    assert m.state == UPDATE
    m.on_belief("sense_closed", t, t)
    m.tick(t + 0.1, (0, 0, 0))
    assert m.state == MOVE
    m.on_goal_status("SENT", [2.0, 0.0], "", t + 0.2)
    m.on_goal_status("ARRIVED", [2.0, 0.0], "", t + 1.0)
    m.tick(t + 1.1, (0, 0, 0))
    assert m.state == SETTLE
    return kind, t + 1.1, says


def test_explore_first_looks_then_calls_every_second_stop():
    m = machine(marco_from_stop=3, marco_every_stops=2)
    m.command("start", 0.0)
    t, pattern, says = 0.0, [], 0
    for _ in range(6):
        kind, t, s = stop_kind(m, t)
        pattern.append(kind)
        says += s
    assert pattern == ["look", "look", "call", "look", "call", "look"]
    assert says == 2                                 # "Marco" only at the calling stops
    assert m.cycle == 6


def test_default_still_calls_at_every_stop():
    m = machine()
    m.command("start", 0.0)
    t, pattern = 0.0, []
    for _ in range(3):
        kind, t, _ = stop_kind(m, t)
        pattern.append(kind)
    assert pattern == ["call", "call", "call"]


def test_unprompted_polo_at_a_look_stop_is_reported():
    m = machine(marco_from_stop=5)
    m.command("start", 0.0)
    m.tick(1.0, (0, 0, 0))
    assert m.state == LISTEN and not m.calling
    m.on_polo(0.3, 1.5, 2.0)                         # unclear: a sure one says "Polo heard" anyway
    m.tick(3.01, (0, 0, 0))
    assert m.state == UPDATE and "Polo heard unprompted" in m.reason


# ---- 9 Dec fixes: approach drives through, face check moves closer before rejecting -----------
def machine_mode(mode, goal=(2.0, 0.0), **config):
    plan = lambda pose: (SimpleNamespace(x=goal[0], y=goal[1], mode=mode, reason="test"), {})  # noqa: E731
    config.setdefault("marco_max_calls", 1)
    return SearchMachine(SearchConfig(**config), plan)


def test_approach_is_not_cut_off_at_the_move_period():
    m = machine_mode("approach", move_period_s=10.0, approach_max_s=40.0)
    t = run_to_move(m)
    m.on_goal_status("SENT", [2.0, 0.0], "", t + 0.5)
    m.tick(t + 15.0, (1, 0, 0))
    assert m.state == MOVE                            # an explore goal would have stopped at 10 s
    a = m.tick(t + 40.1, (1.5, 0, 0))
    assert m.state == SETTLE and kinds(a) == ["cancel_goal"]


def test_explore_still_stops_to_sense_at_the_move_period():
    m = machine_mode("explore", move_period_s=10.0)
    t = run_to_move(m)
    m.on_goal_status("SENT", [2.0, 0.0], "", t + 0.5)
    m.tick(t + 10.1, (1, 0, 0))
    assert m.state == SETTLE


def test_turn_goal_carries_its_heading():
    plan = lambda pose: (SimpleNamespace(x=0.0, y=0.0, yaw=1.0, mode="turn", reason="t"), {})  # noqa: E731
    m = SearchMachine(SearchConfig(marco_max_calls=1), plan)
    m.command("start", 0.0)
    m.tick(1.0, (0, 0, 0)); m.on_speech(True, 1.1); m.on_speech(False, 2.0)   # noqa: E702
    m.tick(2.1, (0, 0, 0)); m.tick(7.0, (0, 0, 0))                           # noqa: E702
    m.on_belief("sense_closed", 7.0, 7.0)
    a = m.tick(7.1, (0, 0, 0))
    goals = [d for k, d in a if k == "send_goal"]
    assert goals and goals[0]["yaw"] == 1.0 and goals[0]["mode"] == "turn"


def test_never_saw_a_face_moves_closer_then_checks_again():
    """9 Dec 21:40: a person 1.5 m away, 15 checks, never a face, rejected. Move to 1 m first."""
    m = machine(face_check=True, face_attempts=3, face_closer_m=1.0)
    t = run_to_move(m)
    m.tick(t + 0.5, (0.0, 0.0, 0.0))                  # robot at the origin
    close_person(m, t + 1, xy=(2.5, 0.0))
    for i in range(3):
        a = m.on_face(False, 0, None, t + 2 + i)
    assert m.state == MOVE and m.active_rejections() == []
    goal = [d for k, d in a if k == "send_goal"][0]
    assert goal["mode"] == "closer"
    assert (goal["x"], goal["y"]) == (pytest.approx(1.5), pytest.approx(0.0))
    assert goal["yaw"] == pytest.approx(0.0)          # facing the person
    m.on_goal_status("SENT", [1.5, 0.0], "", t + 5.5)
    m.tick(t + 5.5 + 15.0, (1.0, 0.0, 0.0))
    assert m.state == MOVE                            # not cut off at the move period
    a = m.on_goal_status("ARRIVED", [1.5, 0.0], "", t + 21)
    assert m.state == VERIFY and [d for k, d in a if k == "face"] == [{"on": True}]
    # still no face: now rejected (moves closer only once)
    for i in range(3):
        m.on_face(False, 0, None, t + 22 + i)
    assert m.state == SETTLE and m.active_rejections() == [(2.5, 0.0)]


def test_a_face_that_does_not_match_is_rejected_without_moving_closer():
    m = machine(face_check=True, face_attempts=2)
    t = run_to_move(m)
    m.tick(t + 0.5, (0.0, 0.0, 0.0))
    close_person(m, t + 1, xy=(2.5, 0.0))
    m.on_face(False, 1, 0.8, t + 2)
    m.on_face(False, 0, None, t + 3)
    assert m.state == SETTLE and m.active_rejections() == [(2.5, 0.0)]


def test_already_close_enough_is_rejected_without_moving():
    m = machine(face_check=True, face_attempts=1, face_closer_m=1.0)
    t = run_to_move(m)
    m.tick(t + 0.5, (0.0, 0.0, 0.0))
    close_person(m, t + 1, xy=(1.1, 0.0))
    m.on_face(False, 0, None, t + 2)
    assert m.state == SETTLE and m.active_rejections() == [(1.1, 0.0)]


def test_failing_to_get_closer_rejects_instead_of_looping():
    m = machine(face_check=True, face_attempts=1)
    t = run_to_move(m)
    m.tick(t + 0.5, (0.0, 0.0, 0.0))
    close_person(m, t + 1, xy=(2.5, 0.0))
    m.on_face(False, 0, None, t + 2)
    assert m.state == MOVE
    m.on_goal_status("BLOCKED", [1.5, 0.0], "no path", t + 3)
    assert m.state == SETTLE and m.active_rejections() == [(2.5, 0.0)] and m.failures == 0

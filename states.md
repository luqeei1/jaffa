## Naive initial design
How we are initially integrating and testing the integration of the sensor stack + the autonomous navigation. Snsors + map give us an idea of where to go. Feeds this to the navigation and nav2 + path planning happens so that we can go to that spot.

## State 1: Sense
Stop, then run the camera object detection and at the same time. Go to/towards the (perhaps can be limited by time or distance and plan a short path). Add to the belief map and plan path. Here, while stopped also run the marco polo element:

Terminate the state machine when the belief is certain we have found a person above a threshold and send a clear message (perhaps output from the speaker saying - "Person Found")

### Implementation of Matco Polo
Once stoppped, output "MArco" from the speakers, Then we wait to hear "Polo" respons and get the direction and feed this into the probabilistic belief map. 

Edge Cases;
    - In time T (perhaps 5s) if we dont hear a response (below a certain min confidence threshold), try output "Marco" again for a maximum of 3 times. 
        - If still nothing continue
    - If we are not fully sure (between min confidence)


## State 2: Drive
Plan an approproate path (perhaps limited by time or distance) then drive towards it using the appropriate navigation stack we have currently. Ensuring not to hit any obstacles.



                         "start"
            ┌──────┐  (resets belief)   ┌──────────────────────── SENSE ─────────────────────────┐
            │ IDLE │ ─────────────────► │                                                        │
            └──────┘                    │  ┌──────────┐  0.8 s          ┌──────────┐            │
                                        │  │  SETTLE  │ ──────────────► │   CALL   │◄────────┐  │
                ┌──────────────────────►│  │ cancel   │  (+1 s if the   │ say      │         │  │
                │                       │  │ goal,    │  last plan had  │ "Marco"  │         │  │
                │                       │  │ robot    │  no goal)       │ sensing  │         │  │
                │                       │  │ stops    │                 │ ON (1st) │         │  │
                │                       │  └──────────┘                 └────┬─────┘         │  │
                │                       │                   clip ends        │               │  │
                │                       │       (or 1.5 s silence / 6 s max) ▼               │  │
                │                       │                              ┌──────────┐          │  │
                │                       │                              │  LISTEN  │──────────┘  │
                │                       │                              │ 5.0 s    │ no Polo with│
                │                       │                              │ (3.7 s + │ conf ≥ 0.5  │
                │                       │                              │ 1.3 s    │ AND calls<3:│
                │                       │                              │ keyword  │ call again  │
                │                       │                              │ delay)   │             │
                │                       │                              └────┬─────┘             │
                │                       │     Polo conf ≥ 0.5, OR 3 calls made                  │
                │                       │                                   ▼                   │
                │                       │                              ┌──────────┐             │
                │                       │                              │  UPDATE  │ sensing OFF │
                │                       │                              │ belief   │ → belief_node│
                │                       │                              │ applies  │ applies the │
                │                       │                              │ evidence │ camera +    │
                │                       │                              └────┬─────┘ radar      │
                │                       │       belief map published, or 2 s timeout            │
                │                       │                                   ▼                   │
                │                       │                              planner: goal?           │
                │                       └──────────────────────────────────┬──────┬────────────┘
                │                                          no goal ────────┘      │ goal
                │                                          (back to SETTLE)       ▼
                │                                                         ┌──────────────┐
                │   ARRIVED, or 5 s of driving, or CANCELED               │     MOVE     │
                └─────────────────────────────────────────────────────────│ Nav2 drives  │
                    FAILED / BLOCKED / goal not taken within 8 s          │ to the goal  │
                    (3 failures in a row → PAUSED)                        └──────────────┘

   Any running state:  camera sees a person ≤ 1.6 m in front, 2 frames in a row ──► FOUND ("found you", stops)
                       e-stop ──► PAUSED (release the e-stop, then "start" ──► SETTLE)
                       "stop" ──► IDLE        "pause" ──► PAUSED



---


Phone: pick photo → LET'S PLAY → upload (must contain a face) → reference.jpg
          │
          ▼  run_demo.sh sees the new photo (only if no round is running)
   COUNTDOWN 10 s  (child hides; s = start now, x = cancel)
                   (the s key in run_demo.sh starts here too; n = start with no countdown)
          │  sends "start": belief map reset
          ▼
 ┌─► SENSE/settle   stop, let the robot come to rest            0.8 s
 │   SENSE/call     camera + thermal on, robot says "Marco"
 │   SENSE/listen   wait for "Polo" (+1.3 s keyword delay)       5 s
 │                  no clear Polo → call again (max 3 calls)
 │   SENSE/update   sensors off; belief map applies this stop's evidence:
 │                    Polo bearing + RealSense people/"nobody here" + thermal people/"nobody warm"
 │   decide         planner: explore / approach / look / scan → goal
 └── MOVE           drive to the goal for at most 10 s
          │
  at any point: a person ≤1.6 m in front of the RealSense
          ▼
   VERIFY/face      robot still, up to 15 face checks against the photo (~2 a second)
      match    → FOUND: robot says "found you", round over
      no match → that spot is ignored for 60 s, back to SENSE
   e-stop at any time → PAUSED (s resumes)
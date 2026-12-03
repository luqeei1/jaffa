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
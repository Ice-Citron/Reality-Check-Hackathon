# Analytical fastener policy

The entry point is `perception.policy:TrackedPolicy`. It uses the two side
camera views and joint positions to estimate the fixture and loose parts.
It tracks a grasped part from the measured palm pose until release.
The placement skills use gripper and height feedback to check grasps and
search for a seat when an insertion stops high.

The two checkpoints and their configs live in the model repository. [Model files and download links](WEIGHTS.md)

## Submit in EngineExchange

| Field | Value |
| --- | --- |
| GitHub repository | `https://github.com/Ice-Citron/Reality-Check-Hackathon` |
| Git revision | `feat/experiment1` or its commit SHA |
| Hugging Face model | `https://huggingface.co/RA-1-618/reality-check-perception-stage-a` |
| Model branch | `experiment-1` |
| Model revision | `4152a83341d521a051a68bd400b08d57557dc0cf` |

The judge mounts the model at `/weights`. The policy loads the Stage A and
side-camera crop checkpoints from `/weights/perception`. All motion and pose
code runs offline in the contestant image. [Pinned model snapshot](https://huggingface.co/RA-1-618/reality-check-perception-stage-a/tree/4152a83341d521a051a68bd400b08d57557dc0cf)

## How the policy selects a skill

`synth/tasks/` holds the part identities, instruction phrases and ordered
goals for each supported task. Public task IDs select their task directly.
For a task with multiple variants or an unfamiliar ID, the policy matches
the instruction to a stored phrase. An unmatched instruction produces a
stationary, open-gripper action.

The implementation comes from the team's `perception/` and `synth/`
packages at commit `6b6aa958a089718976c073d8ce805d144504109f`. The two
public task configurations retain the instructions and goals published in
the contestant pack. The remaining configurations come from team practice
tasks. The robot model uses the published UR12e link and palm dimensions.

# Reality Check Experiment 3

This branch is the code submission for Experiment 3. The organizer loads `policy.scripted_policy:RCScriptedPolicy` from the root manifest. Stage A and the side-crop model supply every visual pose estimate from the left and right cameras. A hover triggers a fresh side-camera estimate.

The `perception/` Python package comes from Sahana’s published revision `8b6f6850f31cbb4d3a9df3cec149ce4263255d0d`. Its original MIT and torchvision notices accompany the package. [Perception source](https://huggingface.co/Sahana16/rc-analytical-weights/tree/8b6f6850f31cbb4d3a9df3cec149ce4263255d0d/perception)

The motion planner and safety filter derive from the Botanical Mews scripted policy. The robot geometry carries the upstream notices in `policy/perception/licenses/`. [Planner asset provenance](https://huggingface.co/Stanleyhoo1/rc-scripted/blob/976dad6570f98183ce76411530520d5a1fc3dfcf/README.md)

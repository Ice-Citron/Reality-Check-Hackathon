"""Planner labels and text."""

PART = {"bolt_m30x100": "bolt_m30"}
SEAT = {"tray": "tray"}


def sub_instruction(phase):
    if phase in ("approach", "grasp", "lift"):
        return "pick up the bolt"
    return "place it in the tray"

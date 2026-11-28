"""Planner labels and text."""

PART = {k: k.split("x")[0] for k in
        ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m24",
         "nut_m30", "nut_m36", "washer_m33")}
SEAT = {"tray": "tray", "bore_m16": "hole_small", "bore_m24": "hole_medium",
        "bore_m30": "hole_large", "hex_m24": "pocket_small",
        "hex_m30": "pocket_medium", "hex_m36": "pocket_large"}


def sub_instruction(phase, part="bolt_m30x100", seat="tray", phrase=None):
    if phase in ("approach", "grasp", "lift"):
        return f"pick up the {phrase or part.split('_')[0]}"
    if seat == "tray":
        return "place it in the tray"
    kind, size = SEAT[seat].split("_")
    if kind == "hole":
        return f"insert it into the {size} hole"
    return f"seat it in the {size} hex pocket"

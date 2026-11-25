from pathlib import Path
import re
import sys

if len(sys.argv) != 2:
    raise SystemExit("Usage: python3 set_initial_angle.py ANGLE_IN_RADIANS")

angle = float(sys.argv[1])
world = Path("worlds/inverted_pendulum.wbt")
text = world.read_text()

text, n1 = re.subn(
    r'(jointParameters\s+HingeJointParameters\s*\{\s*position\s+)[-+0-9.eE]+',
    lambda m: m.group(1) + str(angle),
    text,
    count=1
)

text, n2 = re.subn(
    r'(endPoint\s+Solid\s*\{\s*translation\s+[^}]*?rotation\s+0\s+0\s+1\s+)[-+0-9.eE]+',
    lambda m: m.group(1) + str(angle),
    text,
    count=1
)

if n1 != 1 or n2 != 1:
    raise SystemExit("Could not safely update both initial-angle fields.")

world.write_text(text)
print(f"World initial angle set to {angle:.5f} radians.")

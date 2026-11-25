from controller import Supervisor

robot = Supervisor()
timestep = int(robot.getBasicTimeStep())

node = robot.getFromDef("PENDULUM_LINK")

if node is None:
    raise RuntimeError(
        "PENDULUM_LINK DEF not found. "
        "The endpoint needs a DEF identifier."
    )

print("Supervisor initialized.")
print("Node found:", node.getTypeName())

velocity = node.getVelocity()
print("Velocity vector:", velocity)
print("Linear velocity:", velocity[:3])
print("Angular velocity:", velocity[3:])

robot.step(timestep)

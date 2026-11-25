# Model Definition

This document must describe the exact simulated physical system. Do not rely on undocumented or assumed parameter values.

## 1. System configuration

- System type: [cart-pole / rotary pendulum / other]
- Coordinate convention: [define axes and positive directions]
- State vector: [define each state and its units]
- Input: [define actuator input and units]
- Output measurements: [define measured quantities and units]

## 2. Physical parameters

| Symbol | Description | Value | Unit | Source |
|---|---|---:|---|---|
| [TBD] | [TBD] | [TBD] | [TBD] | [TBD] |

## 3. Governing equations

Write the nonlinear equations of motion here. Define every symbol and sign convention.

```text
[Insert equations and define all variables]
```

## 4. Assumptions

List assumptions such as rigid links, friction model, actuator limits, sensor noise, and neglected dynamics. State why each is appropriate.

## 5. Numerical simulation

- Integrator: [TBD]
- Time step / tolerances: [TBD]
- Simulation duration: [TBD]
- Initial conditions: [TBD]
- Input / disturbance profile: [TBD]

## 6. Verification

Describe equilibrium checks, dimensional checks, limiting-case checks, comparison with a trusted reference, and any other validation performed. Record test results and links to scripts or figures.

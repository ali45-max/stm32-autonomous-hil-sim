# STM32F407 Bare-Metal VCU & 3D Autonomous Vehicle HIL Simulation

A Hardware-in-the-Loop (HIL) simulation and bare-metal embedded control architecture for an autonomous electric vehicle powered by an **STM32F407** microcontroller.

## System Architecture

- **Real-Time Embedded VCU (`50 µs` Loop):** Bare-metal C++ firmware running on STM32F407VGT6 without HAL abstractions, handling proportional DAC throttle (`PA4`), step/dir steering & braking actuation, and Hall-effect / quadrature encoder feedback.
- **Zero-Overhead OpenOCD SRAM Mailbox (`0x20010000`):** Deterministic memory-mapped IPC channel bridging the physical STM32 SRAM and the 3D host physics engine via OpenOCD (`mwb`/`mdw`) without UART serialization bottlenecks.
- **3D Digital Twin & Autonomy Stack:** Real-time 3D visualization, Extended Kalman Filter (EKF) sensor fusion, A* global path planning, MPC U-turn maneuvers, and precision perpendicular parking.

## Repository Structure

| File / Directory | Role & Technical Responsibility |
| :--- | :--- |
| `firmware/Src/main.cpp` | Bare-metal C++ STM32F407VGT6 `50 µs` VCU control loop, DAC/PWM actuation & SRAM mailbox |
| `firmware/*.ld` | STM32F407VGT6 Flash & RAM linker scripts defining SRAM memory layout |
| `main_sim.py` | Main 3D HIL simulation loop, vehicle dynamics, HUD telemetry, and blackbox recorder |
| `hw_bridge.py` | OpenOCD telnet bridge reading/writing the STM32 SRAM mailbox (`0x20010000`) |
| `autonomy_stack.py` | A* path planner, MPC trajectory tracker, U-turn, and perpendicular parking controller |
| `ekf_navigation.py` | Extended Kalman Filter (EKF) fusing wheel odometry, IMU, and GPS coordinates |
| `gps_map_engine.py` | OpenStreetMap (OSM) tile loader and local ENU coordinate projection engine |
| `digital_twin_analytics.py` | Real-time telemetry diagnostics, fault injection, and performance metrics |

## Key Controls (Simulation)

- **`T`**: Toggle Autonomous Mode (A* + MPC + Precision Parking)
- **`G`**: Toggle GPS / Map Navigation
- **`M` / `N`**: Switch Map View / Night Mode

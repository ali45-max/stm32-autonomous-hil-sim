



﻿# STM32F407 Bare-Metal VCU & 3D Autonomous Vehicle HIL Simulation

![MCU](https://img.shields.io/badge/VCU-STM32F407VGT6%20(50%C2%B5s%20Loop)-blue)
![IPC](https://img.shields.io/badge/HIL%20Bridge-OpenOCD%20SRAM%20Mailbox%20(0x20010000)-orange)
![Autonomy](https://img.shields.io/badge/Stack-EKF%20%2B%20A*%20%2B%20MPC%20%2B%20OSM%20HD--Map-success)

A Hardware-in-the-Loop (HIL) simulation and bare-metal embedded Vehicle Control Unit (VCU) architecture for an autonomous electric vehicle powered by an **STM32F407VGT6** microcontroller.

## Live HIL & Full-Stack Autonomy Demo

### End-to-End Mission: 4K HD-Map Routing (`A*`), MPC Kinematic U-Turn & Live STM32 Telemetry
- **Full-Stack Execution:** Interactive target selection on the 4K HD Navigation Map, global `A*` path planning, 360° LiDAR/SLAM obstacle-aware **MPC Kinematic U-Turn**, and live STM32F407 actuator oscilloscope telemetry (`PA4` DAC throttle, step/dir braking & steering).



https://github.com/user-attachments/assets/1ab0c8f5-2996-4b8d-a832-60c3dbe680e2

---

## HD-Map Vector Projection Validation (OSM vs. 4K Navigation Engine)

To verify local East-North-Up (ENU) coordinate projection and road topology extraction (`gps_map_engine.py`), real-world urban road networks from different cities were ingested and compared against reference cartography:

| Test Region | Reference Cartography | Generated 4K HD-Map Engine Output |
| :--- | :---: | :---: |
| **Ortaköy, Istanbul** (Coastal & Dense Urban) | ![Ortakoy Ref](assets/ortakoy_ref.jpg) | ![Ortakoy HD](assets/ortakoy_hdmap.png) |
| **Isartor / Munich** (Complex Multi-Way Intersections) | ![Munich Ref](assets/munich_ref.jpg) | ![Munich HD](assets/munich_hdmap.png) |

---

## System Architecture

- **Real-Time Embedded VCU (`50 µs` Loop — `firmware/Src/main.cpp`):** Bare-metal C++ firmware running on STM32F407VGT6 without HAL abstractions, handling proportional DAC throttle (`PA4`), step/dir steering & braking actuation, and Hall-effect / quadrature encoder feedback.
- **Zero-Overhead OpenOCD SRAM Mailbox (`0x20010000` — `hw_bridge.py`):** Deterministic memory-mapped IPC channel bridging the physical STM32 SRAM and the 3D host physics engine via OpenOCD (`mwb`/`mdw`) without UART serialization bottlenecks.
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

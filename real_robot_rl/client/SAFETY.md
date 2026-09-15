# Safety

This software can command a physical robot arm. **You** are responsible for
safe operation. The authors provide no warranty for injury or property damage.

## Before enabling hardware

1. Confirm a reachable **emergency stop** and that everyone near the workspace
   knows how to use it.
2. Clear the workspace; verify joint limits and collision risks for your mount.
3. Run software checks **without motion** first:
   - `python3 vlac_arx_singlearm_robot_service.py --dry-run ...`
   - `bash scripts/run_robot_service.sh --check-cameras` (after local camera config)
4. Prefer `--reset-user-confirmation-required` so an operator must press Enter
   before each episode starts.
5. Keep the service in a **foreground** terminal or tmux session with a human
   watching the arm.

## During rollouts

- Do not leave the robot unattended while accepting remote `chunk_step` calls.
- Reject or pause training if cameras fail, CAN drops, or motion looks wrong.
- Operator episode control (`1` success / `2` failure) is for labels, not an
  e-stop. Use the hardware e-stop for emergencies.
- On Ctrl-C the service homes/resets before exit and does **not** enter
  vendor `protect_mode()` (which can drop holding torque). Stand clear during
  shutdown motion.

## Network exposure

Connecting ZMQ or binding the instruction HTTP API over a non-loopback interface
allows network peers to send actions without authentication. The default pickle
codec also trusts the peer with code-execution capability. Use an isolated
trusted network and firewall rules, and never expose these ports to the public
internet.

## Data and credentials

Oopsie lab IDs and Hugging Face tokens are secrets. Store them in environment
variables or `config/robot.local.env`, never in git.

## Disclaimer

Use of this repository for real-world RL is at your own risk. Validate every
new policy on dry-run / low-speed settings before full-speed collection.

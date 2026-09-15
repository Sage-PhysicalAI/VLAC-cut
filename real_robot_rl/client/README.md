# ARX single-arm client

The robot-side service handles cameras, actions, reset confirmation and episode
recording. Run it on the ARX computer; DSRL and VLAC-Cut run on the GPU computer.

1. [Install and configure the client](docs/INSTALL.md).
2. Run the software checks below.
3. Follow the [three-service launch sequence](../README.md#launch) for real RL.

The ZMQ protocol does not authenticate peers. Pickle is required by this trainer
and can execute code supplied by a peer: use a trusted isolated network. Keep
credentials in environment variables or gitignored local configuration.
Read [SAFETY.md](SAFETY.md) before using hardware.

## Software checks

From `real_robot_rl/client`, with the client environment active:

```bash
python -m unittest discover -s tests -v
python examples/random_policy_dry_run.py
```

The second command starts and stops its own simulated service on localhost;
it does not instantiate the real controller. Keep port 17999 free.

## Reference

- [RPC protocol and observations](docs/protocol.md)
- [Video recording and Oopsie export](docs/recording.md)
- [Instruction changes and background operation](docs/operation.md)
- [Third-party notices](NOTICE)

`vlac_arx_singlearm_robot_service.py` coordinates RPC and episodes;
`arx_robot_controller.py` handles hardware/dry-run actions and cameras;
`rollout_recording.py` and `oopsie_rollout.py` handle recordings.
Tests, dry-run examples and diagnostic tools are included. Keep changes focused
and run the relevant tests; do not execute hardware motion in CI.

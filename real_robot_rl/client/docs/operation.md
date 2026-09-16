# Robot service operation

Run commands in this page from `real_robot_rl/client/`.

## Updating The Instruction

The service exposes a small HTTP API on loopback port `7001` by default. The
update is thread-safe and applies to subsequent `observe`, `reset`, `step`, and
`chunk_step` responses without restarting the robot service.

```bash
curl http://127.0.0.1:7001/instruction

curl -X PUT http://127.0.0.1:7001/instruction \
  -H 'Content-Type: application/json' \
  -d '{"instruction":"Move the red tube into the wooden rack"}'

curl -X POST http://127.0.0.1:7001/instruction \
  --data-binary 'Move the blue tube into the transparent rack'
```

`GET /health` provides a lightweight HTTP health check. Use
`--instruction-http-port 0` to disable this API. Deploy a non-loopback
`--instruction-http-host` only behind an authenticated trusted network boundary.

## Keeping The Service In tmux

Create a session from the client directory:

```bash
tmux new -s vlac_arx_service
```

Run the [ARX client launch command](../../README.md#2-robot-computer-arx-client)
inside that session. Keep the session attached for reset confirmation and episode
labels. If detached, reconnect with:

```bash
tmux attach -t vlac_arx_service
```

Stop the service with Ctrl-C in its terminal and wait for it to exit. Shutdown
homes the robot; keep the workspace clear. After the service exits, use `exit`
to close the tmux shell.

Runtime logs and camera previews are written under `logs/`, which is ignored by
git.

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

## Managing The Background Service

The service is usually run in tmux:

```bash
tmux attach -t vlac_arx_service
```

Stop it with:

```bash
tmux kill-session -t vlac_arx_service
```

Runtime logs and camera previews are written under `logs/`, which is ignored by
git.

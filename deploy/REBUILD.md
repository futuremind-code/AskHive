# Ask Hive VM Rebuild

This directory preserves sanitized machine-level configuration needed to rebuild Ask Hive after loss of the Ubuntu VM.

## Architecture

- FastAPI/Uvicorn runs in the Ubuntu VM on 127.0.0.1:8000.
- Caddy provides public HTTPS for askhive.duckdns.org.
- Ollama runs on the Windows host at <OLLAMA_HOST_IP>:11434.
- Model: qwen3:8b.
- Tested context: 4096.
- systemd service: askhive.service.

## Important

Git can restore committed project files only if the commits have been copied or pushed outside the failed VM.

Git does not restore VM configuration, secrets, logs, the Python virtual environment, VMware networking, Caddy runtime state, or the Windows Ollama installation.

## Recovery

1. Build or restore the Ubuntu VM.
2. Clone the Ask Hive repository from its off-machine Git remote.
3. Recreate the Python virtual environment and dependencies.
4. Run the complete regression suite.
5. Restore the systemd unit from deploy/askhive.service.example.
6. Restore or merge deploy/Caddyfile.example.
7. Verify connectivity to the Windows Ollama server.
8. Start Ask Hive and verify /health.
9. Test through Caddy.
10. Test externally from another internet connection.

Never commit credentials or secrets.

## Validation

Run the regression suite before deployment:

    .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v

Validate Caddy before reloading:

    sudo caddy validate --config /etc/caddy/Caddyfile
    sudo systemctl reload caddy

Verify services:

    systemctl is-active caddy
    systemctl is-active askhive.service
    curl -s http://127.0.0.1:8000/health

Verify Ollama on Windows:

    ollama ps

Expected proven model placement is qwen3:8b at 100% GPU with context 4096.

## Security checks

The stored Caddy configuration blocks common probes for environment files, repository metadata, cloud credential files, and PHP debug pages before they reach Uvicorn.

After recovery, confirm sensitive paths return 404 and do not appear in the Ask Hive Uvicorn journal.

## External testing

The VM may be unable to reach its own public WAN address because the local router does not provide NAT loopback.

Use Caddy locally with --resolve for internal HTTPS tests, then perform final public verification from another internet connection such as a phone on cellular data.

## Grounded-agent smoke tests

Test:

- Explain Hive witnesses, witness voting, block production, and governance.
- Who are the current active Hive witnesses?
- Write a short haiku about bees.

The first should use the protocol evidence contract, the second live Hive state, and the third no Hive retrieval tool.

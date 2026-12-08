# Ask Hive Disaster Recovery Guide

This guide describes how to rebuild Ask Hive after loss of the Ubuntu VM or application installation.

Repository: https://github.com/futuremind-code/AskHive.git

## Recovery principle

GitHub preserves committed and pushed Ask Hive source code, tests, static assets, documentation, and the pinned Python dependency list.

A replacement machine still needs its runtime environment recreated, including Ubuntu, Python, Ollama connectivity, systemd, Caddy, DuckDNS/network configuration, and any environment-specific settings.

Never commit passwords, private keys, API tokens, `.env` files, or other secrets.

## 1. Restore Ask Hive from GitHub

Clone the repository onto the replacement Ubuntu VM:

    cd ~
    git clone https://github.com/futuremind-code/AskHive.git
    cd AskHive
    git status -sb
    git log -5 --oneline

The production branch is `master`.

## 2. Rebuild the Python Environment

The known-working deployment uses Python 3.14.4.

Create the virtual environment and install the pinned dependencies:

    cd ~/AskHive
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

Verify the recovered environment:

    python --version
    python -c "import fastapi; print(fastapi.__version__)"
    uvicorn --version

The versions in `requirements.txt` were captured from the known-working Ask Hive environment.

## 3. Restore Ollama Connectivity

The reference deployment runs Ollama separately from the Ubuntu Ask Hive VM.

Ask Hive recognizes these environment variables:

- `ASKHIVE_OLLAMA_URL`
- `ASKHIVE_OLLAMA_MODEL`
- `ASKHIVE_EMBEDDING_MODEL`
- `ASKHIVE_HIVE_NODES`

The tested language model is Qwen3:8B.

Do not place private or machine-specific values in this document. Restore the appropriate values separately on the recovered system.

Before starting Ask Hive, verify that the replacement VM can reach the Ollama server and that the configured model is available.

## 4. Run the Regression Suite

Before making a recovered installation public:

    cd ~/AskHive
    .venv/bin/python -m unittest discover -s tests -p "test_*.py" -v

Do not deploy the recovered application until the important regression tests pass.

## 5. Restore the systemd Service

The known-working Ask Hive service is `askhive.service`.

Reference configuration:

    [Unit]
    Description=Ask Hive web application
    Wants=network-online.target
    After=network-online.target

    [Service]
    Type=simple
    User=jacobdev
    Group=jacobdev
    WorkingDirectory=/home/jacobdev/AskHive
    Environment=PYTHONUNBUFFERED=1
    ExecStart=/home/jacobdev/AskHive/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
    Restart=on-failure
    RestartSec=5
    TimeoutStopSec=30
    KillSignal=SIGTERM

    [Install]
    WantedBy=multi-user.target

On a replacement VM, adjust the username and paths if they differ from the reference deployment.

Install the service as:

    /etc/systemd/system/askhive.service

Then reload systemd and start Ask Hive:

    sudo systemctl daemon-reload
    sudo systemctl enable askhive.service
    sudo systemctl start askhive.service

Verify:

    systemctl is-active askhive.service
    systemctl status askhive.service --no-pager -l

The expected state is `active`.

The application listens locally on:

    127.0.0.1:8000

## 6. Verify the Local Application

Check the health endpoint:

    curl -s http://127.0.0.1:8000/health

Check the site:

    curl -I http://127.0.0.1:8000/

If the service fails, inspect its recent log:

    journalctl -u askhive.service -n 100 --no-pager

## 7. Restore Caddy and Public HTTPS

The production hostname is:

    askhive.duckdns.org

Caddy terminates public HTTPS and reverse-proxies Ask Hive to:

    127.0.0.1:8000

The production Caddy configuration also:

- Enables HTTP/1.1 and HTTP/2.
- Writes Ask Hive access logs to `/var/log/caddy/askhive-access.log`.
- Rotates the Ask Hive access log.
- Returns 404 for configured secret-file and scanner-probe paths.
- Proxies permitted requests to the local Ask Hive application.

Restore the known-good Ask Hive Caddy configuration in:

    /etc/caddy/Caddyfile

Validate it before reloading:

    sudo caddy validate --config /etc/caddy/Caddyfile

If validation succeeds:

    sudo systemctl reload caddy
    systemctl is-active caddy

Confirm that DuckDNS and any required router/firewall configuration point public traffic to the recovered server.

## 8. Verify the Public Site

Check public HTTPS:

    curl -I https://askhive.duckdns.org/

Then verify the chat API through the public hostname.

## 9. Verify Multi-Turn Memory

Use the same session ID for two public API requests.

First request:

    curl -s https://askhive.duckdns.org/api/chat -H "Content-Type: application/json" -d "{\"message\":\"Remember that my imaginary spaceship is named Firefly.\",\"session_id\":\"recovery_memory_test_0001\"}"

Second request:

    curl -s https://askhive.duckdns.org/api/chat -H "Content-Type: application/json" -d "{\"message\":\"What did I say my imaginary spaceship was named?\",\"session_id\":\"recovery_memory_test_0001\"}"

A successful recovery should allow the second response to identify `Firefly`.

## 10. Verify Hive Grounding

After general chat works, test representative Hive functionality:

- A named Hive account request
- A Hive protocol question
- A current-data retrieval question
- Post retrieval/search
- Corpus or timeframe analysis

Grounded requests should report the appropriate retrieval metadata rather than silently relying on ungrounded model knowledge.

## 11. Recovery Checklist

A recovery is complete when:

- [ ] Repository cloned and `master` checked out
- [ ] Python virtual environment recreated
- [ ] `requirements.txt` installed
- [ ] Ollama host is reachable
- [ ] Required Ollama model is available
- [ ] Environment configuration is restored
- [ ] Full regression suite passes
- [ ] `askhive.service` is active
- [ ] Local health check succeeds
- [ ] Caddy configuration validates
- [ ] Caddy is active
- [ ] Public HTTPS responds
- [ ] General chat works
- [ ] Multi-turn session memory works
- [ ] Hive account grounding works
- [ ] Hive protocol grounding works
- [ ] Post/corpus retrieval works

## 12. Routine Backup Discipline

GitHub protects only work that has been committed and pushed.

At stable development checkpoints:

    cd ~/AskHive
    git status --short
    git diff --check

After testing and committing deliberate changes:

    git push origin master
    git status -sb

For a fully synchronized checkout, `git status -sb` should not report the local branch as ahead of `origin/master`.

Keep secrets and machine-specific credentials outside Git.

A VM failure should be treated as a host rebuild rather than loss of Ask Hive, provided the latest stable work was committed and pushed and the external runtime configuration can be recreated.

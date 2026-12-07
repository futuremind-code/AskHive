# Ask Hive

**Ask Hive is an open-source AI assistant built for the Hive community.**

Ask Hive is designed to answer questions about Hive accounts, blockchain mechanics, content, and the Hive ecosystem while grounding Hive-specific answers in real data whenever possible.

Live site: https://askhive.duckdns.org

## Why Ask Hive?

General-purpose AI models can talk about Hive, but their built-in knowledge may be incomplete or outdated.

Ask Hive takes a different approach.

When a question requires Hive-specific information, the application can retrieve relevant evidence from Hive and provide that evidence to the language model as grounding context. Questions that do not require Hive data can still be handled as normal conversation.

The goal is simple:

> Use AI for reasoning and conversation, but use Hive itself as the source of truth when the answer can be grounded.

## What It Can Do

Ask Hive currently includes support for:

- Live Hive account information.
- Grounded explanations of Hive protocol concepts.
- Current Hive state retrieval for supported questions.
- Searching posts authored by Hive accounts.
- Analysis across a Hive account's post history.
- Conversational account context for follow-up questions.
- General AI conversation when Hive retrieval is unnecessary.
- Abuse protection for the public chat endpoint.

Grounding and retrieval capabilities are being expanded as the project develops.

## How It Works

Ask Hive combines a web application, deterministic Hive retrieval tools, and a locally hosted language model.

A simplified request flow looks like this:

    User
      |
      v
    Ask Hive web interface
      |
      v
    FastAPI application
      |
      +--> Hive retrieval / evidence tools
      |
      +--> Post search / corpus analysis
      |
      +--> Local language model
      |
      v
    Grounded response

The application decides whether a request needs Hive-specific evidence. Supported Hive questions are routed through retrieval and evidence-building code before the final response is generated.

## Current Architecture

The reference deployment currently uses:

- **FastAPI / Uvicorn** for the application server.
- **Caddy** for public HTTPS and reverse proxying.
- **Ollama** for local model serving.
- **Qwen3:8B** as the tested local language model.
- An Ubuntu virtual machine for the Ask Hive application.
- A separate Ollama host accessible from the application server.

The source code does not require the exact network layout used by the reference deployment.

See `deploy/REBUILD.md` for additional deployment and recovery information.

## Project Structure

    app/
        Main application, Hive retrieval, grounding, search,
        analysis, language-model integration, and abuse protection.

    static/
        Ask Hive web interface.

    tests/
        Regression tests for retrieval, routing, protocol knowledge,
        evidence contracts, and abuse protection.

    experiments/
        Development experiments used to validate Hive retrieval
        and tool-routing behavior.

    tools/
        Operational utilities.

    deploy/
        Sanitized example deployment and recovery configuration.

## Running Ask Hive

Ask Hive is currently developed around Python and a locally available Ollama server.

A deployment needs:

1. A Python environment with the required application dependencies.
2. Network access to an Ollama server.
3. The configured local model.
4. Network access to Hive infrastructure used by the retrieval layer.
5. A suitable application server and, for public deployment, an HTTPS reverse proxy.

The included deployment files are examples and should be adapted to the environment where Ask Hive is being run.

## Testing

Run the regression suite before deployment:

    .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v

The test suite covers important routing, Hive protocol, evidence, retrieval-agent, and abuse-protection behavior.

## Security

Ask Hive is intended to be publicly accessible, so security controls are treated as part of the project rather than only as deployment configuration.

The repository includes:

- Chat endpoint abuse protection.
- Example Caddy rules for blocking common secret-file probes.
- Ignore rules intended to prevent local secrets, databases, logs, virtual environments, and temporary files from entering Git.

Never commit credentials, private keys, API tokens, `.env` files, or other secrets.

Public deployments should review and adapt the included security configuration for their own environment.

## Transparency

Ask Hive is being made public because transparency matters.

Users should be able to inspect how Hive information is retrieved, how questions are routed, what code participates in grounding answers, and how the application operates.

Open development also makes it possible for others to identify problems, suggest improvements, and contribute better ways of connecting AI systems with Hive.

## Development Status

Ask Hive is under active development.

Retrieval coverage, grounding accuracy, corpus analysis, security controls, and the user experience are continuing to evolve.

Changes should be tested against the regression suite before deployment.

## Contributing

Issues, testing, code review, and contributions are welcome.

When contributing:

- Do not include credentials or private infrastructure details.
- Keep Hive-specific factual behavior grounded where practical.
- Add or update regression tests when changing retrieval or routing behavior.
- Preserve the distinction between grounded Hive answers and ordinary ungrounded conversation.

## License

Ask Hive is open-source software licensed under the MIT License.

Copyright (c) 2026 Jacob Donahue. See `LICENSE` for the full license text.

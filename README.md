# Alfred

Alfred is a personal AI assistant that runs from the command line. It answers
questions with a local or a cloud model, and it can call tools: a clock, a
calculator, and a notes file.

The agent loop, the tool system, and the provider interface are written by hand,
without an agent framework. The project is also a way to learn how an agent works.

Email, a stock portfolio, spaced-repetition reviews, project tracking, and
Telegram access are planned, but not built yet.

## Requirements

You need these tools installed:

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/), unless you use a cloud model

## Set up

1. Install the dependencies:

   ```sh
   uv sync
   ```

2. Create the secrets file:

   ```sh
   cp .env.example .env
   ```

   Ollama needs no key. For a cloud model, fill in the key listed in
   [Choose a model](#choose-a-model).

3. In `config.toml`, set `time_zone` and `notes_path` under `[tools]`.

4. If you use Ollama, pull the default model:

   ```sh
   ollama pull llama3.2
   ```

## Run

Alfred can call its tools before it answers, in both commands.

Ask one question:

```sh
uv run alfred ask "What day is it tomorrow?"
```

Chat over several turns. Type `/exit` to quit:

```sh
uv run alfred chat
```

`chat` prints the answer while the model writes it, and `ask` prints it when it's
complete. `chat` remembers the earlier turns, but it forgets the conversation when
you quit.

## Tools

The model decides when to call these tools:

| Tool | What it does | Asks for confirmation |
|---|---|---|
| `current_time` | Returns the date, time, and weekday in your time zone. | No |
| `calculate` | Evaluates an arithmetic expression. | No |
| `recall` | Reads the last 20 notes, up to about 8,000 characters. | No |
| `remember` | Adds a dated note to the notes file. | Yes |

Before a tool that asks for confirmation runs, Alfred shows the exact arguments
and waits for your answer. Without an interactive terminal, for example in a
script, Alfred refuses the call.

## Configuration

Alfred reads its settings from two files:

| File | Contents | Committed |
|---|---|---|
| `config.toml` | Non-secret settings. | Yes |
| `.env` | API keys. | No |

`config.toml` has these settings:

| Setting | Required | Description |
|---|---|---|
| `llm.provider` | Yes | `openai_compat` or `anthropic`. |
| `llm.model` | Yes | The model name, as the provider writes it. |
| `llm.base_url` | Yes | The endpoint URL. The `anthropic` provider ignores the value, but the setting must be present. |
| `tools.time_zone` | Yes | An IANA time zone, such as `Europe/Paris`. |
| `tools.notes_path` | No | The Markdown file that holds the notes. Without it, `recall` and `remember` are disabled. |

### Choose a model

Pick a provider, then set its key in `.env`:

| Model source | `llm.provider` | Key in `.env` |
|---|---|---|
| Ollama | `openai_compat` | None |
| OpenRouter, or another OpenAI-compatible endpoint | `openai_compat` | `API_KEY` |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` |

The model must support tool calling. Small local models, such as `llama3.2`,
sometimes answer without calling a tool they need.

## Development

Run these commands from the repository root:

| Task | Command |
|---|---|
| Run the tests | `make test` |
| Sort imports and format the code | `make fmt` |
| Check the code with Ruff | `uv run ruff check .` |
| Debug the chat | `make debug-chat` |
| Debug one question | `make debug-ask MSG="Your question"` |

The tests never call a real model. The debug commands listen on port 5678 for a
debugger that supports `debugpy`, such as VS Code. `debug-ask` waits for the
debugger before it starts.

The code in `src/alfred/` is split into these packages:

| Package | Contents |
|---|---|
| `core/` | The `LLMProvider` interface and the message types. |
| `llm/` | The OpenAI-compatible and Anthropic adapters. |
| `agent/` | The agent loop, the conversation, and the tool registry and runner. |
| `tools/` | The tools that the model can call. |
| `channels/` | The command line and its confirmation prompt. |

# Chat Budget

Keep a local llama.cpp chat request under its per-slot context limit without estimating token counts or asking a model to summarize your history. This command counts tokens using the running server's own tokenizer and template, reserves room for the reply, and writes a new request JSON. It only removes **whole older user turns**, so it never leaves a tool result behind without its call. The leading instructions and newest turn stay intact.

## Quickstart

Download `chat_budget.py`. Requires Python 3.8+ and a locally running llama-server with `POST /v1/chat/completions/input_tokens` (verified on b13433). It needs no extra Python packages.

With a file containing a text-only Chat Completions request:

```sh
python3 chat_budget.py request.json --server http://127.0.0.1:8080 --context 4096 --reserve 512 > fitted.json
```

Use the **per-slot** context size, which can differ from the server's total context pool. Use a different file for output; don't redirect onto the input file. If the input already has a positive `max_tokens` or `max_completion_tokens`, you can omit `--reserve`. Otherwise a supplied reserve becomes the output limit. The tool writes JSON to stdout, prints counts to stderr, and does not send a completion request. Submit `fitted.json` to your normal chat endpoint yourself.

## Behavior

- If the whole request already fits, history is not removed.
- If it is too large, the oldest user turn and all assistant/tool messages belonging to that turn are removed together, one turn at a time. The budget is checked again after each change. The process stops at the first fit.
- If the leading instructions and newest turn do not fit, it exits with code 2 and emits no request JSON. It also stops on unsupported inputs or server/counting errors rather than guessing.
- Supports text messages and already-completed function-call/result chains. Images, audio, and instruction messages inserted mid-conversation are not supported. It does not summarize old turns or alter their contents.
- Only an explicitly ported HTTP loopback IP is accepted. No redirects, proxies, or external network calls. Each counting request still sends the chat payload to your local server, which may log it. If local authentication is enabled, supply a bearer token in `LLAMA_BUDGET_TOKEN`; the program does not print it.

In a real llama-server check, an input with 207 tokens fit into 49 input tokens after dropping one old turn. Submitting the result reported the same 49 prompt tokens. Function-call grouping and failure cases were checked separately. See the [llama-server token-counting API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-v1chatcompletionsinput_tokens-token-counting).

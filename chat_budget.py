#!/usr/bin/env python3
"""Make a text-only llama-server chat request fit an explicit token budget."""
import argparse
import ipaddress
import json
import os
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

MAX_BYTES = 4 * 1024 * 1024
MAX_TURNS = 64

class BudgetError(ValueError):
    pass

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def endpoint(url):
    try:
        u = urlsplit(url)
        if not (u.scheme == "http" and u.hostname and ipaddress.ip_address(u.hostname).is_loopback
                and u.port and not (u.username or u.password or u.query or u.fragment)
                and u.path in ("", "/")):
            raise ValueError()
    except ValueError:
        raise BudgetError("use an HTTP loopback address with explicit port, e.g. http://127.0.0.1:8080")
    return url.rstrip("/") + "/v1/chat/completions/input_tokens"

def parse_request(q):
    if type(q) is not dict or type(q.get("messages")) is not list:
        raise BudgetError("expected a Chat Completions object with a messages array")
    head, turns, pending, all_ids = [], [], set(), set()
    for m in q["messages"]:
        if type(m) is not dict:
            raise BudgetError("each message must be an object")
        role = m.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise BudgetError("unsupported message role")
        if type(m.get("content")) is not str and not (role == "assistant" and m.get("content") is None and m.get("tool_calls")):
            raise BudgetError("only text messages and assistant function calls are supported")
        calls = m.get("tool_calls", [])
        if type(calls) is not list or (calls and role != "assistant"):
            raise BudgetError("invalid tool_calls")
        if role == "tool":
            call_id = m.get("tool_call_id")
            if type(call_id) is not str or call_id not in pending:
                raise BudgetError("tool result has no matching call in the same turn")
            pending.remove(call_id)
        elif pending:
            raise BudgetError("all calls must have results before the next non-tool message")
        if role in ("system", "developer"):
            if turns:
                raise BudgetError("cannot trim when instructions appear after the first user turn")
            head.append(m)
        elif role == "user":
            turns.append([m])
        elif not turns:
            raise BudgetError("assistant and tool messages must follow a user message")
        else:
            turns[-1].append(m)
        for call in calls:
            if (type(call) is not dict or call.get("type") != "function"
                    or type(call.get("function")) is not dict
                    or type(call["function"].get("arguments")) is not str
                    or type(call.get("id")) is not str or not call["id"] or call["id"] in all_ids):
                raise BudgetError("tool calls must have unique IDs and string function arguments")
            pending.add(call["id"])
            all_ids.add(call["id"])
    if pending or not turns:
        raise BudgetError("request needs at least one user turn and no unmatched tool calls")
    if len(turns) > MAX_TURNS:
        raise BudgetError("request has more than 64 user turns; trim separately first")
    return head, turns

def fit(q, count, context, reserve):
    head, turns = parse_request(q)
    limit = context - reserve
    for cut in range(len(turns)):
        messages = head + [m for turn in turns[cut:] for m in turn]
        candidate = dict(q, messages=messages)
        n = count(candidate)
        if cut == 0:
            original = n
        if n <= limit:
            return candidate, original, n, cut
    raise BudgetError(f"the latest turn and instructions need {n} input tokens; budget is {limit}; nothing written")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", help="Chat Completions JSON file, or - for stdin")
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--context", type=int, required=True, help="Per-slot context limit in tokens")
    p.add_argument("--reserve", type=int, help="Token allowance for output (default: request max_tokens)")
    args = p.parse_args()
    try:
        u = endpoint(args.server)
        if args.request == "-":
            raw = sys.stdin.buffer.read(MAX_BYTES+1)
        else:
            with open(args.request,"rb") as f:
                raw = f.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:
            raise BudgetError("request exceeds 4 MiB")
        q = json.loads(raw)
        if type(q) is not dict:
            raise BudgetError("expected a JSON object")
        if "max_tokens" in q and "max_completion_tokens" in q:
            raise BudgetError("use only one of max_tokens or max_completion_tokens")
        req_max = q.get("max_tokens", q.get("max_completion_tokens"))
        reserve = args.reserve if args.reserve is not None else req_max
        if (type(reserve) is not int or not 0 < reserve < args.context
                or (req_max is not None and (type(req_max) is not int or not 0 < req_max <= reserve))):
            raise BudgetError("set a positive output reserve below context and no smaller than the request output limit")
        if req_max is None:
            q["max_tokens"] = reserve
        headers={"Content-Type":"application/json"}
        token = os.environ.get("LLAMA_BUDGET_TOKEN")
        if token:
            if not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", token):
                raise BudgetError("LLAMA_BUDGET_TOKEN is not a valid bearer token")
            headers["Authorization"] = "Bearer " + token
        opener=build_opener(ProxyHandler({}),NoRedirect())
        def count(body):
            try:
                with opener.open(Request(u, json.dumps(body).encode(), headers),timeout=8) as response:
                    result=json.loads(response.read(65537))
                n=result.get("input_tokens") if type(result) is dict else None
                if type(n) is not int or n<0:
                    raise BudgetError("token counter returned no valid input_tokens")
                return n
            except HTTPError as e:
                raise BudgetError(f"local count endpoint returned HTTP {e.code}") from None
            except (OSError, URLError) as e:
                raise BudgetError(f"local count endpoint did not respond: {type(e).__name__}") from None
        result, original, tokens, cut=fit(q,count,args.context,reserve)
        print(f"{original} -> {tokens} input tokens; {reserve} reserved; removed {cut} oldest turn(s).", file=sys.stderr)
        print(json.dumps(result,ensure_ascii=True,indent=2))
        return 0
    except json.JSONDecodeError:
        print("chat_budget: invalid JSON",file=sys.stderr)
    except (OSError,ValueError) as e:
        print(f"chat_budget: {e}",file=sys.stderr)
    return 2

if __name__=="__main__":
    sys.exit(main())

#!/bin/sh
# PreToolUse hook for Bash: refuse any command that names a .env file
# (.env, training/.env, .env.local, ...). Those files hold API keys that
# Claude should never read. Words like .venv, process.env or os.environ pass.
cmd=$(jq -r '.tool_input.command // ""')
if printf '%s' "$cmd" | grep -qE '(^|[^A-Za-z0-9_.-])\.env([^A-Za-z0-9_]|$)'; then
  printf '%s\n' '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny","permissionDecisionReason":"Blocked: Claude may not run commands that touch .env files in this project (they hold API keys)."}}'
fi
exit 0

#!/bin/bash
# One on-demand large model at a time. Qualification evidence remains separate.
set -euo pipefail
ROOT="${HOME}/Models/real-agent-lab"
PYTHON="/opt/homebrew/bin/python3"
CTRL="${ROOT}/stack_controller.py"

invoke() { "$PYTHON" "$CTRL" "$@"; }

case "${1:-menu}" in
  status) invoke status ;;
  uncensored|inkling) invoke start uncensored ;;
  start) invoke start "${2:-uncensored}" ;;
  stop) invoke stop ;;
  menu)
    printf '\nLocal Model Start / Stop\n'
    printf 'Enter a number below, then press Enter. Opening this menu does not start a model.\n'
    printf '  1  Start Inkling 2 Mini Uncensored on-demand service\n'
    printf '  2  Show service status\n'
    printf '  3  Stop Inkling\n'
    printf '  0  Close this menu (leave services running)\n\n'
    read -r -p 'Enter choice [0-3]: ' choice
    case "$choice" in
      1) invoke start uncensored ;;
      2) invoke status ;;
      3) invoke stop ;;
      0|'') exit 0 ;;
      *) printf 'Invalid choice.\n' >&2; exit 2 ;;
    esac
    printf '\nClosing this window leaves the on-demand service available. Use option 3 to shut it down.\n'
    read -r -p 'Press Enter to close this window. ' _
    ;;
  *) printf 'Usage: %s [inkling|uncensored|status|stop|start]\n' "$0" >&2; exit 2 ;;
esac

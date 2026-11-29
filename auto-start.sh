#!/bin/bash
# Auto-launch gpudash on the first physical console.
#
# Add this line to the END of ~/.bashrc (adjust the path to your clone):
#   [ -f ~/gpudash/auto-start.sh ] && source ~/gpudash/auto-start.sh
#
# It deliberately does NOTHING over SSH or inside the GUI so it never hijacks
# your remote sessions -- it only takes over the login on tty1, which getty can
# log in automatically at boot (see README, "Start it at boot"). Logins on
# tty2..tty6 get a normal shell.

# Skip non-interactive shells.
case "$-" in
    *i*) ;;
    *) return 2>/dev/null || exit 0 ;;
esac

# Skip SSH sessions.
if [ -n "$SSH_CONNECTION" ] || [ -n "$SSH_TTY" ]; then
    return 2>/dev/null || exit 0
fi

# Only run on the first physical virtual console, not a GUI terminal.
_tty="$(tty 2>/dev/null)"
case "$_tty" in
    /dev/tty1) ;;
    *) return 2>/dev/null || exit 0 ;;
esac

# Machine-specific settings (console mode, host label, ...) live outside the
# repo so a `git pull` never touches them. Read only here, on tty1, so they do
# not leak into every interactive shell.
_gpudash_env="${GPUDASH_ENV_FILE:-$HOME/.config/gpudash/env}"
if [ -f "$_gpudash_env" ]; then
    set -a
    # shellcheck disable=SC1090
    . "$_gpudash_env"
    set +a
fi

# Hand the console to the dashboard. exec so quitting logs out cleanly.
exec python3 "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpudash.py"

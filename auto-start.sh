#!/bin/bash
# Auto-launch the gpudash on the physical console only.
#
# Add this line to the END of ~/.bashrc on the workstation:
#   [ -f ~/gpudash/auto-start.sh ] && source ~/gpudash/auto-start.sh
#
# It deliberately does NOTHING over SSH or inside the GUI so it never hijacks
# your remote sessions -- it only takes over a real login on tty1..tty6.

# Skip non-interactive shells.
case "$-" in
    *i*) ;;
    *) return 2>/dev/null || exit 0 ;;
esac

# Skip SSH sessions.
if [ -n "$SSH_CONNECTION" ] || [ -n "$SSH_TTY" ]; then
    return 2>/dev/null || exit 0
fi

# Only run on a physical virtual console (tty1..tty6), not a GUI terminal.
_tty="$(tty 2>/dev/null)"
case "$_tty" in
    /dev/tty[1-6]) ;;
    *) return 2>/dev/null || exit 0 ;;
esac

# Hand the console to the dashboard. exec so quitting logs out cleanly.
exec python3 "$HOME/gpudash/gpudash.py"

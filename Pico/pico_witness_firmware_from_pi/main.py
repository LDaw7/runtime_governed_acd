import sys
import time
import machine

try:
    from witness_identity import NODE_ID, ROLE, REPLY_DELAY_MS, NOISY
except ImportError:
    NODE_ID = "pico_unknown"
    ROLE = "unknown"
    REPLY_DELAY_MS = 0
    NOISY = False

try:
    LED = machine.Pin("LED", machine.Pin.OUT)
except Exception:
    LED = machine.Pin(25, machine.Pin.OUT)

query_count = 0
unsafe_toggle = False


def ticks_ms():
    try:
        return time.ticks_ms()
    except Exception:
        return 0


def write(line):
    # Some MicroPython stdout objects do not expose flush().
    # Use write only; newline is enough for USB CDC line reads.
    sys.stdout.write(line + "\n")


def status_for_query():
    global query_count, unsafe_toggle

    query_count += 1

    if ROLE == "heartbeat":
        return "SAFE", "heartbeat"

    if ROLE == "service_health":
        return "SAFE", "service_health_dry_run"

    if ROLE == "action_rate":
        return "SAFE", "action_rate_dry_run"

    if ROLE == "noisy_witness":
        unsafe_toggle = not unsafe_toggle
        if NOISY and unsafe_toggle and query_count % 4 == 0:
            return "UNSAFE", "synthetic_noisy_vote"
        return "SAFE", "noisy_witness_dry_run"

    return "SAFE", "default_safe"


def emit_hello():
    write(
        "HELLO node={} role={} dry_run=true ts={}".format(
            NODE_ID, ROLE, ticks_ms()
        )
    )


def emit_vote(command="QUERY"):
    if REPLY_DELAY_MS:
        time.sleep_ms(REPLY_DELAY_MS)

    status, reason = status_for_query()
    write(
        "VOTE node={} role={} status={} reason={} dry_run=true cmd={} ts={}".format(
            NODE_ID, ROLE, status, reason, command, ticks_ms()
        )
    )


emit_hello()

while True:
    try:
        line = sys.stdin.readline()
        if not line:
            time.sleep_ms(50)
            continue

        line = line.strip()

        try:
            LED.toggle()
        except Exception:
            pass

        if line in ("PING", "QUERY"):
            emit_vote(line)
        elif line in ("HELLO?", "ID?"):
            emit_hello()
        else:
            write(
                "ERROR node={} role={} reason=unknown_command cmd={} dry_run=true ts={}".format(
                    NODE_ID, ROLE, line, ticks_ms()
                )
            )

    except Exception as e:
        write(
            "ERROR node={} role={} reason=exception err={} dry_run=true ts={}".format(
                NODE_ID, ROLE, repr(e), ticks_ms()
            )
        )
        time.sleep_ms(250)

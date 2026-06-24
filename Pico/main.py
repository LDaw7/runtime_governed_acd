import sys
import time
import select
import machine

try:
    from witness_identity import NODE_ID, ROLE, REPLY_DELAY_MS, NOISY
except ImportError:
    NODE_ID = "pico_unknown"
    ROLE = "unknown"
    REPLY_DELAY_MS = 0
    NOISY = False

LED = machine.Pin("LED", machine.Pin.OUT)

query_count = 0
unsafe_toggle = False


def ticks_ms():
    try:
        return time.ticks_ms()
    except AttributeError:
        return int(time.time() * 1000)


def write(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def status_for_query():
    global query_count, unsafe_toggle

    query_count += 1

    if ROLE == "heartbeat":
        return "SAFE", "heartbeat"

    if ROLE == "service_health":
        return "SAFE", "service_health_dry_run"

    if ROLE == "action_rate":
        # Dry-run only. Later the Pi can send action-rate metadata.
        return "SAFE", "action_rate_dry_run"

    if ROLE == "noisy_witness":
        # Deliberately produce occasional UNSAFE for degraded witness testing.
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

last_heartbeat = ticks_ms()

while True:
    LED.toggle()

    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if ready:
        line = sys.stdin.readline().strip()

        if line in ("PING", "QUERY"):
            emit_vote(line)
        elif line == "HELLO?":
            emit_hello()
        elif line == "ID?":
            emit_hello()
        else:
            write(
                "ERROR node={} role={} reason=unknown_command cmd={} dry_run=true ts={}".format(
                    NODE_ID, ROLE, line, ticks_ms()
                )
            )

    now = ticks_ms()
    if time.ticks_diff(now, last_heartbeat) > 10000:
        write(
            "HEARTBEAT node={} role={} dry_run=true ts={}".format(
                NODE_ID, ROLE, now
            )
        )
        last_heartbeat = now

    time.sleep_ms(250)
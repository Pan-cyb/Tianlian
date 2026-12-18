"""Reconnect once after a missing Cartesian planning reply; never execute."""

import time


def request_cartesian_path(node, service, payload, spin_until_complete, *,
                           timeout=30., first_timeout=3., record=None):
    name = "/compute_cartesian_path"
    for attempt in (1, 2):
        client = node.create_client(service, name)
        started = time.monotonic()
        reply_timeout = min(first_timeout, timeout) if attempt == 1 else timeout
        try:
            if not client.wait_for_service(timeout_sec=5.):
                raise RuntimeError(f"Service unavailable: {name}")
            future = client.call_async(payload)
            spin_until_complete(node, future, timeout_sec=reply_timeout)
            if future.done():
                result = future.result()
                if result is None:
                    raise RuntimeError(f"Empty Cartesian planning response: {name}")
                if record:
                    record(dict(service=name, attempt=attempt, event="request_finished",
                                elapsed_s=time.monotonic()-started))
                return result
            future.cancel()
            if record:
                record(dict(service=name, attempt=attempt, event="reply_timeout",
                            timeout_s=reply_timeout, elapsed_s=time.monotonic()-started))
        finally:
            node.destroy_client(client)
    raise RuntimeError(f"No response after two planning-only attempts: {name}; do not execute")

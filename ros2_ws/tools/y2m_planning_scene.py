"""Retry only the side-effect-free planning-scene read after a missing reply."""

import time


def read_planning_scene(node, service, payload, spin_until_complete, *,
                        timeout=10., first_timeout=1., record=None):
    name = "/get_planning_scene"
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
                    raise RuntimeError(f"Empty planning-scene response: {name}")
                if record:
                    record(dict(service=name, attempt=attempt, event="read_complete",
                                elapsed_s=time.monotonic()-started))
                return result
            if record:
                record(dict(service=name, attempt=attempt, event="read_timeout",
                            timeout_s=reply_timeout,
                            elapsed_s=time.monotonic()-started))
            # A late reply must not be mistaken for the replacement request.
            future.cancel()
        finally:
            node.destroy_client(client)
    raise RuntimeError(f"No response after two read-only attempts: {name}; no motion sent")

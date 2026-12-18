"""Validate every saved knot with concurrent read-only service requests."""

from copy import deepcopy
import time


def validate_path_states(node, service, state, names, path, spin_until_complete, *,
                         timeout=8., record=None, group_name="armright_group"):
    client = node.create_client(service, "/check_state_validity")
    futures = []
    started = time.monotonic()
    try:
        if not client.wait_for_service(timeout_sec=4.):
            raise RuntimeError("Service unavailable: /check_state_validity")
        slots = {name: index for index, name in enumerate(state.joint_state.name)}
        # Bound bursts so service history is drained before sending more requests.
        for offset in range(0, len(path), 8):
            batch = []
            for positions in path[offset:offset+8]:
                sample = deepcopy(state)
                for name, value in zip(names, positions):
                    sample.joint_state.position[slots[name]] = float(value)
                future = client.call_async(
                    service.Request(robot_state=sample, group_name=group_name))
                futures.append(future)
                batch.append(future)
            for future in batch:
                if not future.done():
                    spin_until_complete(node, future, timeout_sec=timeout)
                if not future.done():
                    raise RuntimeError("Path validity batch timed out")
                result = future.result()
                if result is None or not result.valid:
                    raise RuntimeError("Saved path is no longer state-valid")
    finally:
        for future in futures:
            if not future.done():
                future.cancel()
        node.destroy_client(client)
        if record:
            record(dict(service="/check_state_validity", requests=len(futures),
                        elapsed_s=time.monotonic()-started, dispatch="batch",
                        max_inflight=8))

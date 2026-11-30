"""Optional fixed-shape CUDA graph for a single alternating CIE update."""

import torch


class StageGraphUnavailable(RuntimeError):
    """The caller can continue with its unchanged eager state."""


class StageGraph:
    """Replay one current step and one material step on stage-owned buffers.

    The supplied callbacks must keep tensor addresses and public operator
    storage fixed. They must share the supplied Counter. Callbacks may not
    synchronize with the CPU, mutate their input state, or perform audits.
    """

    def __init__(self, current_fn, material_fn, state, *, counts, warmup_steps=2):
        state = tuple(state)
        if len(state) != 5 or not all(isinstance(x, torch.Tensor) for x in state):
            raise StageGraphUnavailable("Capture requires J, E, material and established PR gradient/direction")
        self.device = state[0].device
        if self.device.type != "cuda" or not all(x.device == self.device for x in state):
            raise StageGraphUnavailable("A stage graph requires all state tensors on the same CUDA device")
        if warmup_steps < 1:
            raise ValueError("CUDA graph warmup must execute at least one step")
        self.counts = counts
        self.signature = tuple((x.shape, x.dtype, x.device) for x in state)
        current, field, material, gradient, direction = tuple(x.detach().clone() for x in state)
        self._state = (current, field, material, gradient, direction)
        self._current_fn = current_fn
        self._material_fn = material_fn

        def iteration():
            j1, e1, g1, d1, length = current_fn(current, field, material, gradient, direction)
            m1 = material_fn(j1, e1, material)
            return (j1, e1, m1, g1, d1), length

        with torch.cuda.device(self.device), torch.no_grad():
            caller = torch.cuda.current_stream()
            self._capture_stream = torch.cuda.Stream()
            self._capture_stream.wait_stream(caller)
            try:
                with torch.cuda.stream(self._capture_stream):
                    for _ in range(warmup_steps):
                        iteration()
                        counts["cuda_graph_warmup_steps"] += 1
            except RuntimeError as error:
                counts["cuda_graph_capture_failures"] += 1
                raise StageGraphUnavailable(f"CUDA graph warmup failed: {error}") from error
            finally:
                caller.wait_stream(self._capture_stream)

            previous_counts = counts.copy()
            try:
                self._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graph, stream=self._capture_stream):
                    values, self._length = iteration()
                    for target, value in zip(self._state, values):
                        target.copy_(value)
                self._work = {key: value - previous_counts.get(key, 0)
                              for key, value in counts.items()
                              if value != previous_counts.get(key, 0)}
            except RuntimeError as error:
                counts.clear()
                counts.update(previous_counts)
                counts["cuda_graph_capture_failures"] += 1
                raise StageGraphUnavailable(f"CUDA graph capture failed: {error}") from error
            counts.clear()
            counts.update(previous_counts)
            counts["cuda_graph_captures"] += 1

    @torch.no_grad()
    def reset(self, state):
        """Replace the five iterates without changing the captured storage addresses."""
        state = tuple(state)
        if tuple((x.shape, x.dtype, x.device) for x in state) != self.signature:
            raise ValueError("Stage shape, dtype and device must remain identical")
        for target, value in zip(self._state, state):
            target.copy_(value)

    def replay(self):
        """Return views overwritten by the next replay or reset."""
        self._graph.replay()
        self.counts.update(self._work)
        self.counts["cuda_graph_replay_steps"] += 1
        return (*self._state, self._length)

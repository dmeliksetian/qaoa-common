"""
Executors: run one parametrized QAOA circuit at many parameter points.

An executor gets the measured, unbound template circuit (build_qaoa_circuit +
measure_all) and a list of points (gammas, betas). It compiles the template
ONCE and binds every point to the compiled circuit, so all points share the
same layout, routing and gate sequence: a difference between points cannot come
from compilation. Vendor executors live in the experiment
repositories and follow the same interface; LocalExecutor runs on Aer.

Counts are Qiskit-order bitstrings with one classical register, as everywhere in
qaoa_common.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import numpy as np
from qiskit import QuantumCircuit

from .circuit import bind_params

Point = tuple[Sequence[float], Sequence[float]]     # (gammas, betas)


@dataclass
class ExecResult:
    counts: list[dict]                               # one per point, in order
    job_ids: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)         # backend, layout, seeds, options, timings


class Executor(Protocol):
    def run(self, template: QuantumCircuit, points: Sequence[Point], shots: int) -> ExecResult: ...


class ResumableExecutor(Executor, Protocol):
    """A vendor executor whose jobs outlive the process. run() is submit()
    followed by collect(); calling them separately lets a run that stopped after
    submitting be finished from the saved job IDs.

    submit: compile, split the points into jobs deterministically, skip the first
      len(done) jobs (already submitted), submit the rest, and call
      on_job(job_id, meta) right after each submission; meta is JSON-serializable
      (backend, layout, 2Q count, compiled hash, the job split, ...).
    collect: wait for the jobs, in order, and return their counts (one per point).
      Raise if a job failed or was cancelled.
    """
    def submit(self, template: QuantumCircuit, points: Sequence[Point], shots: int,
               done: Sequence[str] = (), on_job: Callable[[str, dict], None] | None = None) -> list[str]: ...

    def collect(self, job_ids: Sequence[str], meta: dict) -> ExecResult: ...


def check_template(template: QuantumCircuit) -> None:
    """The template must be parametrized and measured into one register."""
    if not template.num_parameters:
        raise ValueError("the template must be the unbound circuit (build_qaoa_circuit)")
    if len(template.cregs) != 1 or template.num_clbits != template.num_qubits:
        raise ValueError("the template must be measured into one register (measure_all())")


def bind_points(compiled: QuantumCircuit, points: Sequence[Point]) -> list[QuantumCircuit]:
    """Bind each (gammas, betas) point to an already-compiled template."""
    return [bind_params(compiled, list(np.atleast_1d(g)), list(np.atleast_1d(b)))
            for g, b in points]


def circuit_hash(qc: QuantumCircuit) -> str:
    """Short hash of a (compiled, possibly parametrized) circuit, to show that every
    stage ran the same compilation."""
    import hashlib
    from qiskit import qasm3
    return hashlib.sha256(qasm3.dumps(qc).encode()).hexdigest()[:16]


def two_qubit_count(qc: QuantumCircuit) -> int:
    return sum(1 for inst in qc.data if inst.operation.num_qubits == 2
               and inst.operation.name not in ("barrier", "measure"))


def physical_layout(compiled: QuantumCircuit) -> list[int] | None:
    """Initial physical qubit of each virtual qubit (the layout to pass as
    initial_layout to reproduce the compilation); None if the circuit was not laid out."""
    lay = getattr(compiled, "layout", None)
    if lay is None:
        return None
    return [int(q) for q in lay.initial_index_layout(filter_ancillas=True)]


class LocalExecutor:
    """Aer simulation, ideal or with a noise model, seeded for reproducibility.

    method "auto" uses the density matrix while it fits in memory (it computes the
    noisy channel once and samples cheaply) and the statevector otherwise; for an
    ideal run Aer's automatic choice is used. Errors from the simulator propagate.

    device "auto" runs on the GPU when the installed qiskit-aer has one, else on the
    CPU; "GPU" raises if there is none. memory_budget (bytes) bounds the density
    matrix; by default 24e9 on the GPU and 8e9 on the CPU. On one GPU, a noisy n=12
    circuit at 8192 shots took 4.3 s with the density matrix and 43.5 s with the
    statevector.
    """

    DEFAULT_BUDGET = {"GPU": 24e9, "CPU": 8e9}

    def __init__(self, noise_model=None, seed: int | None = None, method: str = "auto",
                 optimization_level: int = 1, memory_budget: float | None = None, backend=None,
                 device: str = "auto"):
        if device not in ("auto", "CPU", "GPU"):
            raise ValueError("device must be 'auto', 'CPU' or 'GPU'")
        self.noise_model, self.seed, self.method = noise_model, seed, method
        self.optimization_level, self.memory_budget = optimization_level, memory_budget
        self.backend = backend          # optional device (e.g. FakeFez) to compile for
        self.device = device

    @staticmethod
    def available_devices() -> tuple[str, ...]:
        from qiskit_aer import AerSimulator
        return tuple(AerSimulator().available_devices())

    def _device(self) -> str:
        if self.device == "CPU":
            return "CPU"
        has_gpu = "GPU" in self.available_devices()
        if self.device == "GPU" and not has_gpu:
            raise RuntimeError("device='GPU' but this qiskit-aer has no GPU "
                               f"(available: {self.available_devices()})")
        return "GPU" if has_gpu else "CPU"

    def _simulator(self, n: int):
        from qiskit_aer import AerSimulator
        if self.backend is not None:
            sim = AerSimulator.from_backend(self.backend)
        else:
            sim = AerSimulator(noise_model=self.noise_model)
        device = self._device()
        budget = self.memory_budget if self.memory_budget is not None else self.DEFAULT_BUDGET[device]
        method = self.method
        if method == "auto":
            noisy = self.noise_model is not None or self.backend is not None
            method = ("density_matrix" if (2 ** n) ** 2 * 16 < budget else "statevector") \
                if noisy else "automatic"
        sim.set_options(method=method, device=device)
        if self.seed is not None:
            sim.set_options(seed_simulator=self.seed)
        return sim, method, device

    def run(self, template: QuantumCircuit, points: Sequence[Point], shots: int) -> ExecResult:
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        check_template(template)
        sim, method, device = self._simulator(template.num_qubits)
        pm = generate_preset_pass_manager(backend=sim, optimization_level=self.optimization_level,
                                          seed_transpiler=self.seed)
        t0 = time.time()
        compiled = pm.run(template)
        circuits = bind_points(compiled, points)
        result = sim.run(circuits, shots=shots).result()
        counts = [dict(result.get_counts(i)) for i in range(len(circuits))]
        return ExecResult(counts=counts, meta=dict(
            executor="LocalExecutor", backend=getattr(self.backend, "name", None) or "aer_simulator",
            noise_model=self.noise_model is not None or self.backend is not None, method=method,
            device=device, seed=self.seed, optimization_level=self.optimization_level,
            layout=physical_layout(compiled), two_qubit_gates=two_qubit_count(compiled),
            compiled_hash=circuit_hash(compiled), seconds=round(time.time() - t0, 3)))

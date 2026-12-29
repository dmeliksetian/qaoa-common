"""Executors: template checks, compile once, LocalExecutor counts and seeding."""
import numpy as np
import pytest

from qaoa_common import QAOASimulator, build_portfolio, build_qaoa_circuit, synthetic_instance
from qaoa_common.executor import (LocalExecutor, bind_points, check_template, physical_layout,
                                  two_qubit_count)

pytest.importorskip("qiskit_aer")


@pytest.fixture
def pf6():
    _, mu, sigma, _ = synthetic_instance(seed=3, n=6, k=3)
    return build_portfolio(mu, sigma, 0.5, 3)


def xy_template(pf, p=1):
    qc = build_qaoa_circuit(pf, p=p, mixer="xy_ring")
    qc.measure_all()
    return qc


def test_template_checks(pf6):
    from qaoa_common import bind_params
    qc = build_qaoa_circuit(pf6, p=1, mixer="xy_ring")
    with pytest.raises(ValueError, match="measured"):
        check_template(qc)
    bound = bind_params(qc, [0.1], [0.2])
    bound.measure_all()
    with pytest.raises(ValueError, match="unbound"):
        check_template(bound)
    qc.measure_all()
    check_template(qc)


def test_local_ideal_counts_match_exact_distribution(pf6):
    tmpl, sim = xy_template(pf6, p=2), QAOASimulator.from_problem(pf6, "xy_ring")
    pts = [([0.4, 0.9], [0.7, 0.3]), ([1.1, 0.2], [0.5, 1.2])]
    res = LocalExecutor(seed=7).run(tmpl, pts, 40000)
    assert len(res.counts) == 2 and res.meta["executor"] == "LocalExecutor"
    for (g, b), c in zip(pts, res.counts):
        emp = np.zeros(64)
        for k, v in c.items():
            emp[int(k, 2)] = v / 40000
        assert 0.5 * np.abs(emp - sim.probs(g, b)).sum() < 0.02          # total variation


def test_local_executor_is_seeded(pf6):
    tmpl = xy_template(pf6)
    a = LocalExecutor(seed=11).run(tmpl, [([0.5], [0.6])], 2000).counts
    b = LocalExecutor(seed=11).run(tmpl, [([0.5], [0.6])], 2000).counts
    c = LocalExecutor(seed=12).run(tmpl, [([0.5], [0.6])], 2000).counts
    assert a == b and a != c


def test_compile_once_on_a_device(pf6):
    """On a coupling-limited device every point shares the compiled layout and 2Q count."""
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    dev = GenericBackendV2(num_qubits=10, seed=5)
    tmpl = xy_template(pf6)
    compiled = generate_preset_pass_manager(backend=dev, optimization_level=3,
                                            seed_transpiler=4).run(tmpl)
    pts = [([g], [b]) for g in (0.3, 1.0, 2.0) for b in (0.4, 1.1)]
    bound = bind_points(compiled, pts)
    lay = physical_layout(compiled)
    assert lay is not None and len(lay) == 6
    assert {two_qubit_count(c) for c in bound} == {two_qubit_count(compiled)}
    assert all(physical_layout(c) == lay for c in bound)
    res = LocalExecutor(seed=1, backend=dev).run(tmpl, pts[:2], 256)
    assert res.meta["noise_model"] and res.meta["method"] == "density_matrix"
    assert len(res.meta["layout"]) == 6


def test_local_device_choice(monkeypatch):
    with pytest.raises(ValueError, match="device"):
        LocalExecutor(device="TPU")
    assert LocalExecutor(device="CPU")._device() == "CPU"
    monkeypatch.setattr(LocalExecutor, "available_devices", staticmethod(lambda: ("CPU",)))
    assert LocalExecutor()._device() == "CPU"
    with pytest.raises(RuntimeError, match="no GPU"):
        LocalExecutor(device="GPU")._device()
    monkeypatch.setattr(LocalExecutor, "available_devices", staticmethod(lambda: ("CPU", "GPU")))
    assert LocalExecutor()._device() == "GPU"
    assert LocalExecutor(device="CPU")._device() == "CPU"


def test_local_meta_device_and_budget(pf6):
    from qiskit_aer.noise import NoiseModel, depolarizing_error
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.01, 2), ["cx"])
    tmpl = xy_template(pf6)
    res = LocalExecutor(noise_model=nm, seed=3, device="CPU").run(tmpl, [([0.5], [0.6])], 256)
    assert res.meta["device"] == "CPU" and res.meta["method"] == "density_matrix"
    # a 6-qubit density matrix needs 65 kB; a smaller budget switches to the statevector
    res = LocalExecutor(noise_model=nm, seed=3, device="CPU", memory_budget=1e4).run(
        tmpl, [([0.5], [0.6])], 256)
    assert res.meta["method"] == "statevector"

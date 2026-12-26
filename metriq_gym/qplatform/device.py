import logging
from functools import singledispatch
from typing import cast

import networkx as nx
import rustworkx as rx
from qbraid import QuantumDevice
from qbraid.runtime import AzureQuantumDevice, BraketDevice, IonQDevice, QbraidDevice, QiskitBackend
from qiskit.transpiler import CouplingMap
from qiskit_ibm_runtime import IBMBackend
from pytket.architecture import FullyConnected

from metriq_gym.local.device import LocalAerDevice
from metriq_gym.exceptions import DeviceCapacityError
from qbraid.runtime.origin import OriginDevice
from qbraid.runtime.quantinuum import QuantinuumDevice

logger = logging.getLogger(__name__)


# Version of a device backend (e.g. ibm_sherbrooke --> '1.6.73').
@singledispatch
def version(device: QuantumDevice) -> str:
    raise NotImplementedError(f"Device version not implemented for device of type {type(device)}")


@version.register
def _(device: QuantinuumDevice) -> str:
    return device.backend_info.version


@version.register
def _(device: QiskitBackend) -> str:
    return device._backend.backend_version


@version.register
def _(device: LocalAerDevice) -> str:
    return device._backend.configuration().backend_version


def coupling_map_to_graph(coupling_map: CouplingMap) -> rx.PyGraph:
    return coupling_map.graph.to_undirected(multigraph=False)


def _complete_graph_for_device(device: QuantumDevice, device_type: str) -> rx.PyGraph:
    num_qubits = device.num_qubits
    if not isinstance(num_qubits, int):
        raise NotImplementedError(
            f"{device_type} device {device.id} does not report a qubit count for connectivity graph"
        )
    return rx.generators.complete_graph(num_qubits)


def validate_qubit_capacity(device: QuantumDevice, required_qubits: int) -> None:
    """Reject workloads that exceed a device's reported qubit capacity."""
    try:
        available_qubits = device.num_qubits
    except AttributeError:
        return

    if not isinstance(available_qubits, int):
        return

    if required_qubits > available_qubits:
        raise DeviceCapacityError(
            f"Requested {required_qubits} qubits, but device {device.id} supports "
            f"only {available_qubits}."
        )


def _braket_metadata_is_fully_connected(device: BraketDevice) -> bool:
    try:
        connectivity = device._device.properties.paradigm.connectivity
    except AttributeError:
        return False
    return connectivity.fullyConnected is True


def _is_braket_all_to_all_device(device: BraketDevice) -> bool:
    provider_name = (device._provider_name or "").lower()

    if device.simulator is True or provider_name == "amazon braket":
        return True

    if provider_name == "ionq" or "/ionq/" in device.id.lower():
        return True

    return _braket_metadata_is_fully_connected(device)


def _braket_topology_graph(device: BraketDevice) -> nx.Graph | None:
    try:
        return device._device.topology_graph
    except AttributeError:
        return None


@singledispatch
def prepare_device_for_dispatch(device: QuantumDevice) -> None:
    """Apply provider-specific runtime workarounds before submitting benchmarks."""


@prepare_device_for_dispatch.register
def _(device: BraketDevice) -> None:
    if device._device.properties is not None:
        return

    logger.warning(
        "Amazon Braket capabilities for device %s could not be parsed; "
        "disabling qBraid runtime validation for dispatch.",
        device.id,
    )
    device.set_options(validate=False)


@singledispatch
def max_shots_per_task(device: QuantumDevice) -> int | None:
    """Return the device's per-task shot limit when the provider exposes one."""
    return None


@max_shots_per_task.register
def _(device: BraketDevice) -> int | None:
    """Read the upper bound of Braket's per-task service ``shotsRange``."""
    try:
        shots_range = device._device.properties.service.shotsRange
    except AttributeError:
        return None

    if not isinstance(shots_range, (tuple, list)) or len(shots_range) != 2:
        return None

    max_shots = shots_range[1]
    if isinstance(max_shots, bool) or not isinstance(max_shots, int) or max_shots <= 0:
        return None
    return max_shots


@singledispatch
def connectivity_graph(device: QuantumDevice) -> rx.PyGraph:
    raise NotImplementedError(
        f"Connectivity graph not implemented for device of type {type(device)}"
    )


@connectivity_graph.register
def _(device: QiskitBackend) -> rx.PyGraph:
    return coupling_map_to_graph(device._backend.coupling_map)


@connectivity_graph.register
def _(device: BraketDevice) -> rx.PyGraph:
    device_topology = _braket_topology_graph(device)

    if device_topology is None:
        if _is_braket_all_to_all_device(device):
            return _complete_graph_for_device(device, "Braket")
        raise NotImplementedError(f"Connectivity graph not available for Braket device {device.id}")

    device_topology = device_topology.to_undirected()

    return cast(
        rx.PyGraph,
        rx.networkx_converter(nx.Graph(device_topology)),
    )


@connectivity_graph.register
def _(device: AzureQuantumDevice) -> rx.PyGraph:
    return rx.generators.complete_graph(device.metadata()["num_qubits"])


@connectivity_graph.register
def _(device: LocalAerDevice) -> rx.PyGraph:
    coupling_list = device._backend.configuration().coupling_map
    if coupling_list is None:
        return rx.generators.complete_graph(device._backend.configuration().n_qubits)
    return coupling_map_to_graph(CouplingMap(coupling_list))


@connectivity_graph.register
def _(device: QuantinuumDevice) -> rx.PyGraph:
    arch = device.backend_info.architecture
    num_qubits = len(arch.nodes)

    is_fc = isinstance(arch, FullyConnected)
    if not is_fc and hasattr(arch, "edges"):
        is_fc = len(arch.edges) == num_qubits * (num_qubits - 1) // 2

    if is_fc:
        # safe to generate a complete graph
        return rx.generators.complete_graph(num_qubits)
    else:
        # build graph from actual connectivity
        g = rx.PyGraph()
        g.add_nodes_from(range(num_qubits))
        # arch.edges contains Node objects; map them to indices
        node_index = {node: i for i, node in enumerate(arch.nodes)}
        g.add_edges_from([(node_index[a], node_index[b], None) for (a, b) in arch.edges])
        return g


@connectivity_graph.register
def _(device: OriginDevice) -> rx.PyGraph:
    num_qubits = device.num_qubits
    if not isinstance(num_qubits, int):
        raise NotImplementedError(
            "Origin device does not report a qubit count for connectivity graph"
        )

    if device.profile.simulator:
        return rx.generators.complete_graph(num_qubits)

    try:
        chip_info = device.backend.chip_info()
        available_qubits = chip_info.available_qubits()
        edges = chip_info.get_chip_topology(available_qubits)
    except (AttributeError, RuntimeError) as exc:
        logger.debug("Failed to retrieve Origin chip info: %s", exc)
        available_qubits, edges = [], []
    graph = rx.PyGraph()
    graph.add_nodes_from(available_qubits)
    node_index = {node: i for i, node in enumerate(available_qubits)}
    graph.add_edges_from([(node_index[a], node_index[b], None) for (a, b) in edges])
    return graph


@singledispatch
def connectivity_graph_for_gate(device: QuantumDevice, gate: str) -> rx.PyGraph | None:
    """Return connectivity graph that works for the given gate, if available for the device."""
    return None


@connectivity_graph_for_gate.register
def _(device: QiskitBackend, gate: str) -> rx.PyGraph | None:
    if gate in device._backend.target:
        return coupling_map_to_graph(device._backend.target.build_coupling_map(two_q_gate=gate))
    return None


@singledispatch
def pruned_connectivity_graph(device: QuantumDevice, graph: rx.PyGraph) -> rx.PyGraph:
    """Return a new graph with faulty qubits and edges removed.

    For devices that don't support faulty qubit/edge reporting, returns
    a copy of the input graph unchanged.

    Args:
        device: The quantum device to check for faulty components.
        graph: The connectivity graph to filter.

    Returns:
        A new PyGraph with faulty qubits (nodes) and faulty gate edges removed.
        Node indices are preserved - removed nodes leave gaps in the index space.
    """
    return graph.copy()


@pruned_connectivity_graph.register
def _(device: QiskitBackend, graph: rx.PyGraph) -> rx.PyGraph:
    backend = device._backend

    if not hasattr(backend, "properties") or backend.properties() is None:
        return graph.copy()

    props = backend.properties()

    faulty_gates = backend.properties().faulty_gates()
    faulty_edges = [tuple(gate.qubits) for gate in faulty_gates if len(gate.qubits) > 1]

    new_graph = graph.copy()
    new_graph.remove_edges_from(faulty_edges)
    new_graph.remove_nodes_from(props.faulty_qubits())

    return new_graph


def _hardware_manufacturer(device: QuantumDevice) -> str | None:
    """Identify the maker of a physical target using metadata already loaded at dispatch."""
    if isinstance(device, QiskitBackend) and isinstance(device._backend, IBMBackend):
        return "ibm"
    if isinstance(device, IonQDevice):
        return "ionq"
    if isinstance(device, OriginDevice):
        return "originq"
    if isinstance(device, QuantinuumDevice):
        # The NEXUS adapter also exposes syntax checkers as non-simulator targets.
        info = getattr(device, "backend_info", None)
        if (getattr(info, "misc", None) or {}).get("system_type") == "hardware":
            return "quantinuum"
    if isinstance(device, (BraketDevice, AzureQuantumDevice, QbraidDevice)):
        partner = getattr(device.profile, "provider_name", None)
        if not isinstance(partner, str) or not partner.strip():
            return None
        partner = partner.strip().lower()
        target = device.id.lower()
        # Match the reported partner to the provider's physical QPU namespace.
        if isinstance(device, BraketDevice) and f":device/qpu/{partner}/" in target:
            return partner
        if isinstance(device, AzureQuantumDevice) and target.startswith(f"{partner}.qpu."):
            return partner
        if isinstance(device, QbraidDevice):
            # A qBraid resource name has the form route:provider:type:name.
            match target.split(":"):
                case [route, provider, "qpu", name] if route and name and provider == partner:
                    return partner
    return None


def normalized_metadata(device: QuantumDevice) -> dict:
    """Return a minimal, normalized subset of device metadata.

    Includes only the following keys when available:
    - simulator: bool
    - version: str
    - num_qubits: int
    - hardware_manufacturer: lowercase identifier for an identified physical device maker
    """
    meta: dict = {}
    try:
        simulator = device.profile.simulator
    except AttributeError:
        pass
    else:
        if isinstance(simulator, bool):
            meta["simulator"] = simulator

    if meta.get("simulator") is False:
        manufacturer = _hardware_manufacturer(device)
        if manufacturer is not None:
            meta["hardware_manufacturer"] = manufacturer

    try:
        num_qubits = device.num_qubits
    except AttributeError:
        pass
    else:
        if isinstance(num_qubits, int):
            meta["num_qubits"] = num_qubits

    try:
        ver = version(device)
        if isinstance(ver, str) and ver:
            meta["version"] = ver
    except Exception:
        pass

    return meta

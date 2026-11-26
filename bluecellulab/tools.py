# Copyright 2023-2024 Blue Brain Project / EPFL

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Module for calculating certain properties of Neurons."""


from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple
import logging

import neuron
import numpy as np

import bluecellulab
from bluecellulab.cell import Cell
from bluecellulab.circuit.circuit_access import EmodelProperties
from bluecellulab.circuit.node_id import CellId
from bluecellulab.exceptions import UnsteadyCellError
from bluecellulab.simulation.neuron_globals import set_neuron_globals
from bluecellulab.simulation.parallel import IsolatedProcess
from bluecellulab.utils import CaptureOutput


logger = logging.getLogger(__name__)


def calculate_input_resistance(
    template_path: str | Path,
    morphology_path: str | Path,
    template_format: str,
    emodel_properties: EmodelProperties | None,
    current_delta: float = -0.02,
    section: str = "soma[0]",
    segx: float = 0.5
) -> float:
    """Calculate the input resistance at rest of the cell."""
    rest_voltage = calculate_SS_voltage(
        template_path, morphology_path, template_format, emodel_properties, 0.0,
        section=section, segx=segx
    )
    step_voltage = calculate_SS_voltage(
        template_path,
        morphology_path,
        template_format,
        emodel_properties,
        current_delta,
        section=section,
        segx=segx
    )

    voltage_delta = step_voltage - rest_voltage

    return voltage_delta / current_delta


def calculate_SS_voltage(
    template_path: str | Path,
    morphology_path: str | Path,
    template_format: str,
    emodel_properties: EmodelProperties | None,
    step_level: float,
    check_for_spiking=False,
    spike_threshold=-20.0,
    section: str = "soma[0]",
    segx: float = 0.5
) -> float:
    """Calculate the steady state voltage at a certain current step."""
    with IsolatedProcess() as runner:
        SS_voltage = runner.apply(
            calculate_SS_voltage_subprocess,
            [
                template_path,
                morphology_path,
                template_format,
                emodel_properties,
                step_level,
                check_for_spiking,
                spike_threshold,
                section,
                segx
            ],
        )
    return SS_voltage


def calculate_SS_voltage_subprocess(
    template_path: str | Path,
    morphology_path: str | Path,
    template_format: str,
    emodel_properties: EmodelProperties | None,
    step_level: float,
    check_for_spiking: bool,
    spike_threshold: float,
    section: str = "soma[0]",
    segx: float = 0.5
) -> float:
    """Subprocess wrapper of calculate_SS_voltage.

    This code should be run in a separate process. If check_for_spiking
    is True, this function will return None if the cell spikes from
    100ms to the end of the simulation indicating no steady state was
    reached.
    """
    cell = bluecellulab.Cell(
        template_path=template_path,
        morphology_path=morphology_path,
        template_format=template_format,
        emodel_properties=emodel_properties,
    )

    sec = cell.get_section(section)
    neuron_section = sec
    cell.add_voltage_recording(cell.sections[section], segx)
    cell.add_ramp(500, 5000, step_level, step_level, section=neuron_section, segx=segx)
    simulation = bluecellulab.Simulation()
    simulation.run(1000, cvode=template_accepts_cvode(template_path))
    time = cell.get_time()
    voltage = cell.get_voltage_recording(section=neuron_section, segx=segx)
    SS_voltage = np.mean(voltage[np.where((time <= 1000) & (time > 800))])
    cell.delete()

    if check_for_spiking:
        # check for voltage crossings
        if len(np.nonzero(voltage[np.where(time > 100.0)] > spike_threshold)[0]) > 0:
            raise UnsteadyCellError(
                "Cell spikes from 100ms to the end of the simulation."
            )

    return SS_voltage


def holding_current_subprocess(v_hold, enable_ttx, cell_kwargs):
    """Subprocess wrapper of holding_current."""
    cell = bluecellulab.Cell(**cell_kwargs)

    if enable_ttx:
        cell.enable_ttx()

    vclamp = neuron.h.SEClamp(0.5, sec=cell.soma)
    vclamp.rs = 0.01
    vclamp.dur1 = 2000
    vclamp.amp1 = v_hold

    simulation = bluecellulab.Simulation()
    simulation.run(1000, cvode=False)

    i_hold = vclamp.i
    v_control = vclamp.vc

    cell.delete()

    return i_hold, v_control


def holding_current(
    v_hold: float,
    cell_id: int | tuple[str, int],
    circuit_path: str | Path,
    enable_ttx=False,
) -> Tuple[float, float]:
    """Calculate the holding current necessary for a given holding voltage."""
    cell_id = bluecellulab.circuit.node_id.create_cell_id(cell_id)
    circuit_sim = bluecellulab.CircuitSimulation(circuit_path)

    cell_kwargs = circuit_sim.fetch_cell_kwargs(cell_id)
    with IsolatedProcess() as runner:
        i_hold, v_control = runner.apply(
            holding_current_subprocess, [v_hold, enable_ttx, cell_kwargs]
        )

    return i_hold, v_control


def template_accepts_cvode(template_name: str | Path) -> bool:
    """Return True if template_name can be run with cvode."""
    with open(template_name, "r") as template_file:
        template_content = template_file.read()
    if "StochKv" in template_content:
        accepts_cvode = False
    else:
        accepts_cvode = True
    return accepts_cvode


def search_hyp_current(
    template_path: str | Path,
    morphology_path: str | Path,
    template_format: str,
    emodel_properties: Optional[EmodelProperties],
    target_voltage: float,
    min_current: float,
    max_current: float,
) -> float:
    """Search current necessary to bring cell to -85 mV."""
    med_current = min_current + abs(min_current - max_current) / 2
    new_target_voltage = calculate_SS_voltage(
        template_path,
        morphology_path,
        template_format,
        emodel_properties,
        med_current,
    )
    logger.info("Detected voltage: %f" % new_target_voltage)
    if abs(new_target_voltage - target_voltage) < 0.5:
        return med_current
    elif new_target_voltage > target_voltage:
        return search_hyp_current(
            template_path=template_path,
            morphology_path=morphology_path,
            template_format=template_format,
            emodel_properties=emodel_properties,
            target_voltage=target_voltage,
            min_current=min_current,
            max_current=med_current,
        )
    else:  # new_target_voltage < target_voltage:
        return search_hyp_current(
            template_path=template_path,
            morphology_path=morphology_path,
            template_format=template_format,
            emodel_properties=emodel_properties,
            target_voltage=target_voltage,
            min_current=med_current,
            max_current=max_current,
        )


def detect_hyp_current(
    template_path: str | Path,
    morphology_path: str | Path,
    template_format: str,
    emodel_properties: EmodelProperties | None,
    target_voltage: float,
) -> float:
    """Search current necessary to bring cell to -85 mV.

    Compared to using NEURON's SEClamp object, the binary search better
    replicates what experimentalists use
    """
    return search_hyp_current(
        template_path=template_path,
        morphology_path=morphology_path,
        template_format=template_format,
        emodel_properties=emodel_properties,
        target_voltage=target_voltage,
        min_current=-1.0,
        max_current=0.0,
    )


def detect_spike_step(
    template_path: str | Path,
    morphology_path: str | Path,
    template_format: str,
    emodel_properties: EmodelProperties | None,
    hyp_level: float,
    inj_start: float,
    inj_stop: float,
    step_level: float,
    section: str = "soma[0]",
    segx: float = 0.5,
    step_thresh: float = -20.
) -> bool:
    """Detect if there is a spike at a certain step level."""
    with IsolatedProcess() as runner:
        spike_detected = runner.apply(
            detect_spike_step_subprocess,
            [
                template_path,
                morphology_path,
                template_format,
                emodel_properties,
                hyp_level,
                inj_start,
                inj_stop,
                step_level,
                section,
                segx,
                step_thresh
            ],
        )
    return spike_detected


def detect_spike_step_subprocess(
    template_path: str | Path,
    morphology_path: str | Path,
    template_format: str,
    emodel_properties: EmodelProperties | None,
    hyp_level: float,
    inj_start: float,
    inj_stop: float,
    step_level: float,
    section: str = "soma[0]",
    segx: float = 0.5,
    step_thresh: float = -20.
) -> bool:
    """Detect if there is a spike at a certain step level."""
    cell = bluecellulab.Cell(
        template_path=template_path,
        morphology_path=morphology_path,
        template_format=template_format,
        emodel_properties=emodel_properties)

    sec = cell.get_section(section)
    cell.add_voltage_recording(cell.sections[section], segx)

    neuron_section = sec
    cell.add_ramp(0, 5000, hyp_level, hyp_level, section=neuron_section, segx=segx)
    cell.add_ramp(inj_start, inj_stop, step_level, step_level, section=neuron_section, segx=segx)
    simulation = bluecellulab.Simulation()
    simulation.run(int(inj_stop), cvode=template_accepts_cvode(template_path))

    time = cell.get_time()
    voltage = cell.get_voltage_recording(section=neuron_section, segx=segx)
    voltage_step = voltage[np.where((time > inj_start) & (time < inj_stop))]
    spike_detected = detect_spike(voltage_step, step_thresh)

    cell.delete()

    return spike_detected


def detect_spike(voltage: np.ndarray, step_thresh: float = -20.) -> bool:
    """Detect if there is a spike in the voltage trace."""
    if len(voltage) == 0:
        return False
    else:
        return bool(np.max(voltage) > step_thresh)  # bool not np.bool_


def search_threshold_current(
    template_name: str | Path,
    morphology_path: str | Path,
    template_format: str,
    emodel_properties: EmodelProperties | None,
    hyp_level: float,
    inj_start: float,
    inj_stop: float,
    min_current: float,
    max_current: float,
    current_precision: float = 0.01,
    section: str = "soma[0]",
    segx: float = 0.5,
    step_thresh: float = -20.
):
    """Search current necessary to reach threshold."""
    if abs(max_current - min_current) < current_precision:
        return max_current
    med_current = min_current + abs(min_current - max_current) / 2
    logger.info("Med current %d" % med_current)

    spike_detected = detect_spike_step(
        template_name, morphology_path, template_format, emodel_properties,
        hyp_level, inj_start, inj_stop, med_current,
        section=section, segx=segx, step_thresh=step_thresh
    )
    logger.info("Spike threshold detection at: %f nA" % med_current)

    if spike_detected:
        return search_threshold_current(template_name, morphology_path,
                                        template_format, emodel_properties,
                                        hyp_level, inj_start, inj_stop,
                                        min_current, med_current,
                                        current_precision,
                                        section=section, segx=segx,
                                        step_thresh=step_thresh)
    else:
        return search_threshold_current(template_name, morphology_path,
                                        template_format, emodel_properties,
                                        hyp_level, inj_start, inj_stop,
                                        med_current, max_current,
                                        current_precision,
                                        section=section, segx=segx,
                                        step_thresh=step_thresh)


def check_empty_topology() -> bool:
    """Return true if NEURON simulator topology command is empty."""
    with CaptureOutput() as stdout:
        neuron.h.topology()

    return stdout == ['', '']


def calculate_max_thresh_current(cell: Cell,
                                 threshold_voltage: float = -20.0,
                                 section: str = "soma[0]",
                                 segx: float = 0.5) -> float:
    """Calculate the upper bound threshold current.

    Args:
        cell (bluecellulab.cell.Cell): The initialized cell model.
        threshold_voltage (float, optional): Voltage threshold for spike detection. Default is -20.0 mV.
        section (str, optional): The section where current is injected.
        segx (float, optional): Fractional location within the section for current injection.

    Returns:
        float: The upper bound threshold current.
    """
    # Calculate resting membrane potential (rmp)
    rmp = calculate_SS_voltage(
        template_path=cell.template_params.template_filepath,
        morphology_path=cell.template_params.morph_filepath,
        template_format=cell.template_params.template_format,
        emodel_properties=cell.template_params.emodel_properties,
        step_level=0.0,
        section=section,
        segx=segx
    )

    # Calculate input resistance (rin)
    rin = calculate_input_resistance(
        template_path=cell.template_params.template_filepath,
        morphology_path=cell.template_params.morph_filepath,
        template_format=cell.template_params.template_format,
        emodel_properties=cell.template_params.emodel_properties,
        section=section,
        segx=segx
    )

    # Calculate upperbound threshold current
    upperbound_threshold_current = (threshold_voltage - rmp) / rin
    upperbound_threshold_current = np.min([upperbound_threshold_current, 2.0])

    return upperbound_threshold_current


def calculate_rheobase(cell: Cell,
                       threshold_voltage: float = -20.0,
                       threshold_search_stim_start: float = 300.0,
                       threshold_search_stim_stop: float = 1000.0,
                       section: str = "soma[0]",
                       segx: float = 0.5) -> float:
    """Calculate the rheobase by first computing the upper bound threshold
    current.

    Args:
        cell (bluecellulab.cell.Cell): The initialized cell model.
        threshold_voltage (float, optional): Voltage threshold for spike detection. Default is -20.0 mV.
        threshold_search_stim_start (float, optional): Start time for threshold search stimulation (in ms). Default is 300.0 ms.
        threshold_search_stim_stop (float, optional): Stop time for threshold search stimulation (in ms). Default is 1000.0 ms.
        section (str, optional): The section where current is injected.
        segx (float, optional): Fractional location within the section for current injection.

    Returns:
        float: The rheobase current.
    """
    if cell.template_params.emodel_properties is None:
        raise ValueError("emodel_properties cannot be None")

    # Calculate upper bound threshold current
    upperbound_threshold_current = calculate_max_thresh_current(
        cell,
        threshold_voltage,
        section,
        segx
    )

    # Compute rheobase
    rheobase = search_threshold_current(
        template_name=cell.template_params.template_filepath,
        morphology_path=cell.template_params.morph_filepath,
        template_format=cell.template_params.template_format,
        emodel_properties=cell.template_params.emodel_properties,
        hyp_level=cell.template_params.emodel_properties.holding_current,
        inj_start=threshold_search_stim_start,
        inj_stop=threshold_search_stim_stop,
        min_current=cell.template_params.emodel_properties.holding_current,
        max_current=upperbound_threshold_current,
        current_precision=0.005,
        section=section,
        segx=segx,
        step_thresh=threshold_voltage
    )

    return rheobase


def validate_section_and_segment(cell: Cell, section_name: str, segment_position: float):
    """Validate a single section and segment position.

    Args:
        cell: The cell model to validate against.
        section_name: The name of the section to validate (e.g., 'soma', 'axon[1]').
        segment_position: The position within the section (e.g., 0.5 for the middle).

    Raises:
        ValueError: If the section or position is invalid.
    """
    # Validate the section
    if section_name not in cell.sections:
        raise ValueError(f"Section '{section_name}' not found in the cell model.")

    # Validate the segment position
    if not (0.0 <= segment_position <= 1.0):
        raise ValueError(f"Segment position must be between 0.0 and 1.0, got {segment_position}.")


def resolve_source_nodes(source, report_type, cells, population):
    if report_type == "compartment_set":
        compartment_nodes = source.get("compartment_set", [])
        # Deduplicate node IDs while preserving first-seen order
        seen: set = set()
        node_ids = []
        for entry in compartment_nodes:
            nid = entry[0]
            if nid not in seen:
                seen.add(nid)
                node_ids.append(nid)
    elif report_type == "compartment":
        node_ids = source.get("node_id")
        if node_ids is None:
            node_ids = [node_id for (pop, node_id) in cells.keys() if pop == population]
        compartment_nodes = None
    else:
        raise NotImplementedError(
            f"Unsupported source type '{report_type}' in configuration for report."
        )
    return node_ids, compartment_nodes


def compute_memodel_properties_subprocess(
    cell_kwargs: dict,
    holding_current: float,
    spike_threshold_voltage: float,
) -> Tuple[float, float]:
    """Compute rheobase and Rin in one process, reusing a single Cell."""
    cell = bluecellulab.Cell(**cell_kwargs)
    try:
        return _probe_rheobase_and_rin(
            cell, holding_current, spike_threshold_voltage, cell_kwargs["template_path"]
        )
    finally:
        cell.delete()


def _probe_rheobase_and_rin(
    cell,
    holding_current: float,
    spike_threshold_voltage: float,
    template_path: str | Path,
) -> Tuple[float, float]:
    """Binary-search rheobase and measure Rin on an existing Cell."""
    section, segx = "soma[0]", 0.5
    current_delta = -0.02
    inj_start, inj_stop = 300.0, 1000.0
    precision = 0.005

    # The Cell is reused across probes. Stochastic channels must restart their RNG
    # stream on each run (StochKv/StochKv3 do this for Random123 in INITIAL).
    # Templates that seed with MCellRan4 Random objects, or older StochKv3 builds
    # without nrnran123_setseq in INITIAL, would see different noise than main.
    cvode = template_accepts_cvode(template_path)

    def clear_stims() -> None:
        cell.persistent.clear()

    def steady_voltage(amp: float) -> float:
        clear_stims()
        sec = cell.get_section(section)
        cell.add_voltage_recording(cell.sections[section], segx)
        cell.add_ramp(500, 5000, amp, amp, section=sec, segx=segx)
        bluecellulab.Simulation().run(1000, cvode=cvode)
        t = cell.get_time()
        v = cell.get_voltage_recording(section=sec, segx=segx)
        return float(np.mean(v[(t <= 1000) & (t > 800)]))

    def spikes(amp: float) -> bool:
        clear_stims()
        sec = cell.get_section(section)
        cell.add_voltage_recording(cell.sections[section], segx)
        cell.add_ramp(0, 5000, holding_current, holding_current, section=sec, segx=segx)
        cell.add_ramp(inj_start, inj_stop, amp, amp, section=sec, segx=segx)
        bluecellulab.Simulation().run(int(inj_stop), cvode=cvode)
        t = cell.get_time()
        v = cell.get_voltage_recording(section=sec, segx=segx)
        return detect_spike(v[(t > inj_start) & (t < inj_stop)], spike_threshold_voltage)

    rmp = steady_voltage(0.0)
    rin = (steady_voltage(current_delta) - rmp) / current_delta

    low, high = holding_current, min((spike_threshold_voltage - rmp) / rin, 2.0)
    while abs(high - low) >= precision:
        mid = low + abs(low - high) / 2
        if spikes(mid):
            high = mid
        else:
            low = mid
    return high, rin


def compute_memodel_properties_from_template_subprocess(
    cell_kwargs: dict,
    holding_current: float,
    spike_threshold_voltage: float,
) -> Tuple[float, float, float]:
    """Worker for from_template: holding from Cell, then rheobase and Rin."""
    # Pin gid so StochKv/StochKv3 noise does not depend on Cell.last_id.
    cell = bluecellulab.Cell(**cell_kwargs, cell_id=CellId("", 0))
    # cell.hypamp can differ from emodel holding for non-v6 templates without getHypAmp().
    cell_holding = cell.hypamp if cell.hypamp else 0.0
    try:
        rheobase, rin = _probe_rheobase_and_rin(
            cell, holding_current, spike_threshold_voltage, cell_kwargs["template_path"]
        )
        return cell_holding, rheobase, rin
    finally:
        cell.delete()


def compute_memodel_properties_from_template(
    template_path: str | Path,
    morphology_path: str | Path,
    template_format: str,
    emodel_properties: EmodelProperties | None,
    spike_threshold_voltage: float = -30,
    v_init: float = -80.0,
    celsius: float = 34.0,
) -> dict:
    """Compute holding current, rheobase and input resistance from template
    inputs.

    Instantiates ``Cell`` only inside an isolated process; callers need not build a cell.
    For cvode models, results can differ from ``compute_memodel_properties(cell)``, mainly
    because steady-state voltage is averaged over the few irregular cvode samples in the
    measurement window (to be fixed separately); otherwise deterministic results agree
    to within solver tolerance.
    StochKv/StochKv3 noise is seeded with fixed gid 0, not with whatever ``Cell.last_id`` would assign after earlier Cell constructions.
    Search holding uses ``emodel_properties.holding_current``.
    Returned ``holding_current`` is the worker cell's ``hypamp`` (or 0.0 when the template has no ``getHypAmp()``).

    Args:
        template_path: Path to the hoc template file.
        morphology_path: Path to the morphology.
        template_format: Cell template format such as 'v5' or 'v6'.
        emodel_properties: Template-specific emodel properties (must not be None).
        spike_threshold_voltage: Voltage threshold for spike detection. Default -30 mV.
        v_init: Initial membrane potential. Default -80 mV.
        celsius: Temperature in Celsius. Default 34.0 C.

    Returns:
        Dict with ``holding_current``, ``rheobase`` and ``rin``.
    """
    if emodel_properties is None:
        raise ValueError("emodel_properties cannot be None")

    set_neuron_globals(temperature=celsius, v_init=v_init)

    # Match calculate_rheobase: search uses emodel holding, which can differ from
    # cell.hypamp for non-v6 templates without getHypAmp().
    search_holding = emodel_properties.holding_current
    cell_kwargs = {
        "template_path": template_path,
        "morphology_path": morphology_path,
        "template_format": template_format,
        "emodel_properties": emodel_properties,
    }
    with IsolatedProcess() as runner:
        holding_current, rheobase, rin = runner.apply(
            compute_memodel_properties_from_template_subprocess,
            [cell_kwargs, search_holding, spike_threshold_voltage],
        )

    return {"holding_current": holding_current, "rheobase": rheobase, "rin": rin}


def compute_memodel_properties(
    cell,
    spike_threshold_voltage=-30,
    v_init=-80.0,
    celsius=34.0,
):
    """Compute the threshold current and the input resistance of the cell.

    Args:
        cell (bluecellulab.cell.Cell): The cell model to compute properties for.
        spike_threshold_voltage (float, optional): Voltage threshold for spike detection. Default is -30 mV.
        v_init (float, optional): Initial membrane potential. Default is -80 mV.
        celsius (float, optional): Temperature in Celsius. Default is 34.0 C.
    """
    set_neuron_globals(temperature=celsius, v_init=v_init)

    holding_current = cell.hypamp if cell.hypamp else 0.0
    params = cell.template_params
    if params.emodel_properties is None:
        raise ValueError("emodel_properties cannot be None")

    # Match calculate_rheobase: search uses emodel holding, which can differ from
    # cell.hypamp for non-v6 templates without getHypAmp().
    search_holding = params.emodel_properties.holding_current

    cell_kwargs = {
        "template_path": params.template_filepath,
        "morphology_path": params.morph_filepath,
        "template_format": params.template_format,
        "emodel_properties": params.emodel_properties,
    }
    with IsolatedProcess() as runner:
        rheobase, rin = runner.apply(
            compute_memodel_properties_subprocess,
            [cell_kwargs, search_holding, spike_threshold_voltage],
        )

    return {"holding_current": holding_current, "rheobase": rheobase, "rin": rin}


def compute_memodel_properties_v2(
    template_path,
    morphology_path,
    template_format,
    holding_voltage,
    emodel_properties,
    spike_threshold_voltage=-30,
    v_init=-80.0,
    celsius=34.0,
):
    """Compute holding and threshold currents, resting membrane potential, and
    input resistance."""
    # set initial voltage and temperature
    set_neuron_globals(temperature=celsius, v_init=v_init)

    cell_kwargs = {
        "template_path": template_path,
        "morphology_path": morphology_path,
        "template_format": template_format,
        "emodel_properties": emodel_properties,
    }

    with IsolatedProcess() as runner:
        i_hold, _ = runner.apply(
            holding_current_subprocess, [holding_voltage, False, cell_kwargs]
        )

    # update holding current in emodel properties because it is used in rheobase computation
    emodel_properties.holding_current = i_hold

    rmp = calculate_SS_voltage(
        template_path, morphology_path, template_format, emodel_properties, 0.0,
    )

    rin = calculate_input_resistance(
        template_path=template_path,
        morphology_path=morphology_path,
        template_format=template_format,
        emodel_properties=emodel_properties,
    )

    cell = Cell(
        template_path=template_path,
        morphology_path=morphology_path,
        template_format=template_format,
        emodel_properties=emodel_properties,
    )
    rheobase = calculate_rheobase(
        cell=cell, section="soma[0]", segx=0.5, threshold_voltage=spike_threshold_voltage
    )
    cell.delete()

    return {"holding_current": i_hold, "resting_potential": rmp, "input_resistance": rin, "threshold_current": rheobase}

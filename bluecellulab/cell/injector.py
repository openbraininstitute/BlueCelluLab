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
"""Contains injection functionality for the cell."""
from __future__ import annotations
import math
import warnings
import logging

import neuron
import numpy as np
from typing_extensions import deprecated

from bluecellulab.cell.stimuli_generator import (
    gen_ornstein_uhlenbeck,
    gen_shotnoise_signal,
    get_relative_shotnoise_params,
)
from bluecellulab.exceptions import BluecellulabError
from bluecellulab.rngsettings import RNGSettings
from bluecellulab.stimulus.circuit_stimulus_definitions import (
    ClampMode,
    Linear,
    RelativeLinear,
    Hyperpolarizing,
    Noise,
    OrnsteinUhlenbeck,
    ShotNoise,
    RelativeOrnsteinUhlenbeck,
    RelativeShotNoise,
    SubThreshold,
)
from bluecellulab.type_aliases import NeuronSection, TStim


logger = logging.getLogger(__name__)


class InjectableMixin:
    """Mixin responsible of injections to the cell.

    Important Usage Note: Adds the instantiated Neuron objects to
     self.persistent to explicitly destroy them when their lifetime ends.
    """

    def relativity_proportion(self, stim_mode: ClampMode) -> float:
        """Relativity proportion used in Relative stimuli e.g. relative
        shotnoise."""
        if stim_mode == ClampMode.CONDUCTANCE:
            input_resistance = self.sonata_proxy.get_input_resistance().iloc[0]  # type: ignore
            return 1.0 / input_resistance
        else:  # Current
            return self.threshold  # type: ignore

    def add_pulse(self, stimulus, section=None, segx=0.5) -> TStim:
        """Inject pulse stimulus for replay."""
        if section is None:
            section = self.soma   # type: ignore
        tstim = neuron.h.TStim(segx, sec=section)  # type: ignore
        tstim.train(stimulus.delay,
                    stimulus.duration,
                    stimulus.amp_start,
                    stimulus.frequency,
                    stimulus.width)
        self.persistent.append(tstim)  # type: ignore
        return tstim

    def add_step(
        self,
        start_time: float,
        stop_time: float,
        level: float,
        section: NeuronSection | None = None,
        segx: float = 0.5,
    ) -> TStim:
        """Add a step current injection.

        Args:
            start_time: Start time of the step injection in seconds.
            stop_time: Stop time of the step injection in seconds.
            level: Current level to inject in nanoamperes (nA).
            section: The section to inject current into.
                Defaults to the soma section.
            segx: The fractional location within the section to inject.
                Defaults to 0.5 (center of the section).

        Returns:
            TStim NEURON object responsible of vectoral injection.
        """
        if section is None:
            section = self.soma  # type: ignore

        tstim = neuron.h.TStim(segx, sec=section)
        duration = stop_time - start_time
        tstim.pulse(start_time, duration, level)
        self.persistent.append(tstim)  # type: ignore
        return tstim

    def add_ramp(
        self,
        start_time: float,
        stop_time: float,
        start_level: float,
        stop_level: float,
        section: NeuronSection | None = None,
        segx: float = 0.5,
    ) -> TStim:
        """Add a ramp current injection.

        Args:
            start_time: Start time of the ramp injection in seconds.
            stop_time: Stop time of the ramp injection in seconds.
            start_level: Current level at the start of the ramp in nanoamperes (nA).
            stop_level: Current level at the end of the ramp in nanoamperes (nA).
            section: The section to inject current into (optional). Defaults to soma.
            segx: The fractional location within the section to inject (optional).

        Returns:
            TStim NEURON object responsible of vectoral injection.
        """
        if section is None:
            section = self.soma  # type: ignore
        tstim = neuron.h.TStim(segx, sec=section)
        tstim.ramp(
            0.0,
            start_time,
            start_level,
            stop_level,
            stop_time - start_time,
            0.0,
            0.0)
        self.persistent.append(tstim)  # type: ignore
        return tstim

    def add_voltage_clamp(
            self, stop_time, level, durations=None, levels=None, rs=None, section=None, segx=0.5,
            current_record_name=None, current_record_dt=None):
        """Add a voltage clamp.

        Parameters
        ----------

        stop_time : float
            Time at which voltage clamp should stop
        level : float
            Voltage level of the vc (in mV)
        durations: list of float
            Durations of each step of the vc (in ms)
        levels : list of float
            Voltage levels of the vc (in mV)
        rs: float
            Series resistance of the vc (in MOhm)
        section: NEURON object
            Object representing the section to place the vc
        segx: float
            Segment x coordinate to place the vc
        current_record_name: str
            Name of the recording that will store the current
        current_record_dt: float
            Timestep to use for the recording of the current

        Returns
        -------

        SEClamp (NEURON) object of the created vc
        """
        from neuron import h  # noqa: PLC0415

        if section is None:
            section = self.soma
        if current_record_dt is None:
            current_record_dt = self.record_dt
        vclamp = neuron.h.SEClamp(segx, sec=section)
        self.persistent.append(vclamp)

        if rs is not None:
            vclamp.rs = rs

        vclamp.dur1 = stop_time
        vclamp.amp1 = level

        if durations is not None and levels is not None:
            if len(levels) != len(durations):
                raise BluecellulabError("Inconsistent durations and levels for seclamp.")

            voltage_vec = h.Vector(levels)
            time_vec = h.Vector(np.cumsum(durations))

            self.persistent.append(time_vec)
            self.persistent.append(voltage_vec)

            voltage_vec.play(
                vclamp._ref_amp1,  # noqa: SLF001
                time_vec,
                0,
                sec=section,
            )

        current = neuron.h.Vector()
        if current_record_dt is None:
            current.record(vclamp._ref_i)
        else:
            current.record(
                vclamp._ref_i,
                self.get_precise_record_dt(current_record_dt))

        self.recordings[current_record_name] = current
        return vclamp

    def _get_noise_step_rand(self, noisestim_count):
        """Return rng for noise step stimulus."""
        rng_settings = RNGSettings.get_instance()
        if rng_settings.mode == "Compatibility":
            rng = neuron.h.Random(self.cell_id.id + noisestim_count)
        elif rng_settings.mode == "UpdatedMCell":
            rng = neuron.h.Random()
            rng.MCellRan4(
                noisestim_count * 10000 + 100,
                rng_settings.base_seed +
                rng_settings.stimulus_seed +
                self.cell_id.id * 1000)
        elif rng_settings.mode == "Random123":
            rng = neuron.h.Random()
            rng.Random123(
                noisestim_count + 100,
                rng_settings.stimulus_seed + 500,
                self.cell_id.id + 300)

        self.persistent.append(rng)
        return rng

    def add_noise_step(self, section,
                       segx,
                       mean, variance,
                       delay,
                       duration, seed=None, noisestim_count=0):
        """Inject a step current with noise on top."""
        if seed is not None:
            rand = neuron.h.Random(seed)
        else:
            rand = self._get_noise_step_rand(noisestim_count)

        tstim = neuron.h.TStim(segx, rand, sec=section)
        tstim.noise(delay, duration, mean, variance)
        self.persistent.append(rand)
        self.persistent.append(tstim)
        return tstim

    def add_replay_noise(
            self,
            stimulus: Noise,
            noise_seed=None,
            noisestim_count=0,
            section=None,
            segx=0.5):
        """Add a replay noise stimulus."""
        if section is None:
            section = self.soma  # type: ignore

        if stimulus.mean is not None:
            mean = stimulus.mean
            variance = stimulus.variance
        else:
            mean = (stimulus.mean_percent * self.threshold) / 100.0  # type: ignore
            variance = (stimulus.variance * self.threshold) / 100.0  # type: ignore

        tstim = self.add_noise_step(
            section,  # type: ignore
            segx,
            mean,
            variance,
            stimulus.delay,
            stimulus.duration,
            seed=noise_seed,
            noisestim_count=noisestim_count)

        return tstim

    def add_replay_hypamp(self, stimulus: Hyperpolarizing, section=None, segx=0.5):
        """Inject hypamp for the replay."""
        if section is None:
            section = self.soma  # type: ignore
        tstim = neuron.h.TStim(segx, sec=section)  # type: ignore
        if self.hypamp is None:  # type: ignore
            raise BluecellulabError("Cell.hypamp must be set for hypamp stimulus")
        amp: float = self.hypamp  # type: ignore
        tstim.pulse(stimulus.delay, stimulus.duration, amp)
        self.persistent.append(tstim)  # type: ignore
        return tstim

    def add_replay_linear(self, stimulus: Linear, section=None, segx=0.5):
        """Add a linear stimulus."""
        if section is None:
            section = self.soma  # type: ignore
        return self.add_ramp(
            stimulus.delay,
            stimulus.delay + stimulus.duration,
            stimulus.amp_start,
            stimulus.amp_end,
            section=section,
            segx=segx,
        )

    def add_replay_relativelinear(self, stimulus: RelativeLinear, section=None, segx=0.5):
        """Add a relative linear stimulus."""
        if section is None:
            section = self.soma  # type: ignore
        tstim = neuron.h.TStim(segx, sec=section)  # type: ignore
        amp_start = stimulus.percent_start / 100.0 * self.threshold  # type: ignore
        amp_end = stimulus.percent_end / 100.0 * self.threshold  # type: ignore

        tstim.ramp(
            0.0,
            stimulus.delay,       # Time when the ramp starts
            amp_start,      # Initial amplitude (amp_start)
            amp_end,       # Final amplitude (amp_end)
            stimulus.duration,    # Duration of the ramp
            0.0,
            0.0
        )
        self.persistent.append(tstim)  # type: ignore

        return tstim

    def add_replay_subthreshold(self, stimulus: SubThreshold, section=None, segx=0.5):
        """Inject a current step at some percent below the cell's threshold.

        The injected amplitude is: threshold * (100 - percent_less) / 100
        This matches the Neurodamus SubThreshold implementation.
        """
        if section is None:
            section = self.soma  # type: ignore
        amp = self.threshold * (100 - stimulus.percent_less) / 100  # type: ignore
        tstim = neuron.h.TStim(segx, sec=section)  # type: ignore
        tstim.pulse(stimulus.delay, stimulus.duration, amp)
        self.persistent.append(tstim)  # type: ignore
        return tstim

    def _get_ornstein_uhlenbeck_rand(self, stim_count, seed):
        """Return rng for ornstein_uhlenbeck simulation."""
        rng_settings = RNGSettings.get_instance()
        if rng_settings.mode == "Random123":
            seed1 = stim_count + 2997  # stimulus block
            seed2 = rng_settings.stimulus_seed + 291204  # stimulus type
            seed3 = self.cell_id.id + 123 if seed is None else seed  # GID
            logger.debug("Using ornstein_uhlenbeck process seeds %d %d %d" %
                         (seed1, seed2, seed3))
            rng = neuron.h.Random()
            rng.Random123(seed1, seed2, seed3)
        else:
            raise BluecellulabError("Ornstein-Uhlenbeck noise stimulus requires Random123")

        self.persistent.append(rng)
        return rng

    def _get_shotnoise_step_rand(self, shotnoise_stim_count, seed=None):
        """Return rng for shot noise step stimulus."""
        rng_settings = RNGSettings.get_instance()
        if rng_settings.mode == "Random123":
            seed1 = shotnoise_stim_count + 2997
            seed2 = rng_settings.stimulus_seed + 19216
            seed3 = self.cell_id.id + 123 if seed is None else seed
            logger.debug("Using shot noise seeds %d %d %d" %
                         (seed1, seed2, seed3))
            rng = neuron.h.Random()
            rng.Random123(seed1, seed2, seed3)
        else:
            raise BluecellulabError("Shot noise stimulus requires Random123")

        self.persistent.append(rng)
        return rng

    def inject_current_clamp_signal(self, section, segx, tvec, svec):
        """Inject any signal via current clamp.

        The clamp is on only from tvec[0] to tvec[-1]: before tvec[0],
        Vector.play would otherwise hold the first value of svec.
        """
        cs = neuron.h.IClamp(segx, sec=section)
        cs.delay = tvec[0]
        cs.dur = tvec[-1] - tvec[0]
        svec.play(cs._ref_amp, tvec, 1)

        self.persistent.append(cs)
        self.persistent.append(tvec)
        self.persistent.append(svec)
        return tvec, svec

    def inject_dynamic_clamp_signal(self, section, segx, tvec, svec, reversal):
        """Injects any signal via a dynamic conductance clamp.

        Args:
            reversal (float): reversal potential of conductance (mV)
        """
        clamp = neuron.h.SEClamp(segx, sec=section)
        clamp.dur1 = tvec[-1]
        clamp.amp1 = reversal
        # support delay with initial zero
        tvec.insrt(0, 0)
        svec.insrt(0, 0)
        # replace svec with inverted and clamped signal
        # rs is in MOhm, so conductance is in uS (micro Siemens)
        svec = neuron.h.Vector(
            [1 / x if x > 1E-9 and x < 1E9 else 1E9 for x in svec])
        svec.play(clamp._ref_rs, tvec, 1)

        self.persistent.append(clamp)
        self.persistent.append(tvec)
        self.persistent.append(svec)
        return tvec, svec

    def add_replay_shotnoise(
            self,
            section,
            segx,
            stimulus: ShotNoise,
            shotnoise_stim_count=0):
        """Add a replay shot noise stimulus."""
        rng = self._get_shotnoise_step_rand(shotnoise_stim_count, stimulus.seed)
        tvec, svec = gen_shotnoise_signal(stimulus.decay_time, stimulus.rise_time, stimulus.rate, stimulus.amp_mean,
                                          stimulus.amp_var, stimulus.duration, stimulus.dt, rng=rng)
        tvec.add(stimulus.delay)  # add delay

        if stimulus.mode == ClampMode.CONDUCTANCE:
            return self.inject_dynamic_clamp_signal(section, segx, tvec, svec, stimulus.reversal)
        else:
            return self.inject_current_clamp_signal(section, segx, tvec, svec)

    def add_replay_relative_shotnoise(
            self,
            section,
            segx,
            stimulus: RelativeShotNoise,
            shotnoise_stim_count=0):
        """Add a replay relative shot noise stimulus."""

        stim_mode = stimulus.mode
        rel_prop = self.relativity_proportion(stim_mode)

        mean = stimulus.mean_percent / 100 * rel_prop
        sd = stimulus.sd_percent / 100 * rel_prop

        rate, amp_mean, amp_var = get_relative_shotnoise_params(
            mean, sd, stimulus.decay_time, stimulus.rise_time, stimulus.relative_skew)

        rng = self._get_shotnoise_step_rand(shotnoise_stim_count, stimulus.seed)
        tvec, svec = gen_shotnoise_signal(stimulus.decay_time, stimulus.rise_time, rate, amp_mean,
                                          amp_var, stimulus.duration, stimulus.dt, rng=rng)
        tvec.add(stimulus.delay)  # add delay

        if stim_mode == ClampMode.CONDUCTANCE:
            return self.inject_dynamic_clamp_signal(section, segx, tvec, svec, stimulus.reversal)
        else:
            return self.inject_current_clamp_signal(section, segx, tvec, svec)

    def add_ornstein_uhlenbeck(
        self, section, segx, stimulus: OrnsteinUhlenbeck, stim_count=0
    ):
        """Add an Ornstein-Uhlenbeck process, injected as current or
        conductance."""
        rng = self._get_ornstein_uhlenbeck_rand(stim_count, stimulus.seed)
        tvec, svec = gen_ornstein_uhlenbeck(
            stimulus.tau,
            stimulus.sigma,
            stimulus.mean,
            stimulus.duration,
            stimulus.dt,
            rng,
        )

        tvec.add(stimulus.delay)  # add delay

        if stimulus.mode == ClampMode.CONDUCTANCE:
            return self.inject_dynamic_clamp_signal(
                section, segx, tvec, svec, stimulus.reversal
            )
        else:
            return self.inject_current_clamp_signal(section, segx, tvec, svec)

    def add_relative_ornstein_uhlenbeck(
        self, section, segx, stimulus: RelativeOrnsteinUhlenbeck, stim_count=0
    ):
        """Add an Ornstein-Uhlenbeck process, injected as current or
        conductance, relative to cell threshold current or inverse input
        resistance."""
        stim_mode = stimulus.mode
        rel_prop = self.relativity_proportion(stim_mode)

        sigma = stimulus.sd_percent / 100 * rel_prop
        if sigma <= 0:
            raise BluecellulabError(f"standard deviation: {sigma}, must be positive.")

        mean = stimulus.mean_percent / 100 * rel_prop
        if mean < 0 and abs(mean) > 2 * sigma:
            warnings.warn("relative ornstein uhlenbeck signal is mostly zero.")

        rng = self._get_ornstein_uhlenbeck_rand(stim_count, stimulus.seed)
        tvec, svec = gen_ornstein_uhlenbeck(
            stimulus.tau, sigma, mean, stimulus.duration, stimulus.dt, rng
        )

        tvec.add(stimulus.delay)  # add delay

        if stim_mode == ClampMode.CONDUCTANCE:
            return self.inject_dynamic_clamp_signal(section, segx, tvec, svec, stimulus.reversal)
        else:
            return self.inject_current_clamp_signal(section, segx, tvec, svec)

    def inject_current_waveform(self, t_content, i_content, section=None, segx=0.5):
        """Inject a custom current waveform into the cell."""
        if section is None:
            section = self.soma

        time_vector = neuron.h.Vector().from_python(t_content)
        current_vector = neuron.h.Vector().from_python(i_content)

        iclamp = neuron.h.IClamp(segx, sec=section)
        self.persistent.extend([iclamp, time_vector, current_vector])

        iclamp.delay = t_content[0]
        iclamp.dur = t_content[-1] - t_content[0]
        current_vector.play(iclamp._ref_amp, time_vector)

        return iclamp, current_vector

    @deprecated("Use add_sin_current instead.")
    def addSineCurrentInject(self, start_time, stop_time, freq,
                             amplitude, mid_level, dt=1.0):
        """Add a sinusoidal current injection.

        Returns
        -------

        (numpy array, numpy array) : time and current data
        """
        t_content = np.arange(start_time, stop_time, dt)
        i_content = [amplitude * math.sin(freq * (x - start_time) * (
            2 * math.pi)) + mid_level for x in t_content]
        self.inject_current_waveform(t_content, i_content)
        return (t_content, i_content)

    def add_sin_current(self, amp, start_time, duration, frequency,
                        section=None, segx=0.5):
        """Add a sinusoidal current to the cell."""
        if section is None:
            section = self.soma
        tstim = neuron.h.TStim(segx, sec=section)
        tstim.sin(amp, start_time, duration, frequency)
        self.persistent.append(tstim)
        return tstim

    def add_alpha_synapse(
        self,
        onset: float,
        tau: float,
        gmax: float,
        e: float,
        section: NeuronSection,
        segx=0.5,
    ) -> NeuronSection:
        """Add an AlphaSynapse NEURON point process stimulus to the cell."""
        syn = neuron.h.AlphaSynapse(segx, sec=section)
        syn.onset = onset
        syn.tau = tau
        syn.gmax = gmax
        syn.e = e
        self.persistent.append(syn)  # type: ignore
        return syn

    def add_sinusoidal(self, stimulus) -> TStim:
        """Inject sinusoidal stimulus for replay."""
        return self.add_sin_current(
            stimulus.amp_start,
            stimulus.delay,
            stimulus.duration,
            stimulus.frequency,
        )

    def add_seclamp(self, stimulus, section=None, segx=0.5):
        """Add a SEClamp stimulus."""
        return self.add_voltage_clamp(
            stimulus.duration,
            stimulus.voltage,
            stimulus.durations,
            stimulus.voltages,
            rs=stimulus.series_resistance,
            section=section,
            segx=segx,
        )

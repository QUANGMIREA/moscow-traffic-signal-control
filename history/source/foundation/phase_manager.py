
class SingleTLSPhaseManager:
    """
    Pilot controller for TLS 267758239 only.

    Actions:
        0 = keep green
        1 = request switch to next yellow
        None = no agent decision at this simulation step

    SUMO advances yellow phases automatically.
    """

    EXPECTED_STATES = [
    "GGGrrrr",
    "yyyrrrr",
    "rrrGGGG",
    "rrryyyy",
    ]

    ALLOWED_TRANSITIONS = {
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
    }

    def __init__(
        self,
        traci,
        tls_id="267758239",
        program_id="rl_pilot_static",
        min_green=10,
        max_green=30,
    ):
        if min_green <= 0 or max_green <= min_green:
            raise ValueError(
                "Require 0 < min_green < max_green"
            )

        self.traci = traci
        self.tls_id = tls_id
        self.program_id = program_id
        self.min_green = float(min_green)
        self.max_green = float(max_green)

        self.last_phase = None
        self.green_start = None

        self.transitions = []
        self.events = []

    def start(self):
        tl = self.traci.trafficlight

        available = set(tl.getIDList())
        if self.tls_id not in available:
            raise RuntimeError(
                f"TLS not found: {self.tls_id}"
            )

        tl.setProgram(self.tls_id, self.program_id)

        if tl.getProgram(self.tls_id) != self.program_id:
            raise RuntimeError(
                "Pilot program was not activated"
            )

        # Verify the program before controlling it.
        programs = tl.getAllProgramLogics(self.tls_id)

        active = next(
            (
                p for p in programs
                if p.programID == self.program_id
            ),
            None,
        )

        if active is None:
            raise RuntimeError(
                "Pilot program definition not found"
            )

        states = [
            p.state for p in active.phases
        ]

        if states != self.EXPECTED_STATES:
            raise RuntimeError(
                f"Unexpected signal states: {states}"
            )

        yellow_durations = [
            active.phases[1].duration,
            active.phases[3].duration,
        ]

        if any(
            abs(float(d) - 4.0) > 1e-6
            for d in yellow_durations
        ):
            raise RuntimeError(
                "Yellow duration is not 4 seconds"
            )

        tl.setPhase(self.tls_id, 0)

        self.last_phase = 0
        self.green_start = (
            self.traci.simulation.getTime()
        )
        self.transitions.clear()
        self.events.clear()

    def phase(self):
        return self.traci.trafficlight.getPhase(
            self.tls_id
        )

    def elapsed_green(self):
        if self.phase() not in (0, 2):
            return 0.0

        return (
            self.traci.simulation.getTime()
            - self.green_start
        )

    def tick(self, action=None):
        """
        Called BEFORE every simulationStep().

        Checks maximum green every second.
        An RL action can be supplied less often.
        """
        if action not in (0, 1, None):
            raise ValueError(
                "Action must be 0, 1, or None"
            )

        now = self.traci.simulation.getTime()
        current = self.phase()

        if current != self.last_phase:
            raise RuntimeError(
                "Phase changed without observation"
            )

        if current in (1, 3):
            # Do not interfere with yellow phases.
            return "yellow_auto"

        if current not in (0, 2):
            raise RuntimeError(
                f"Unsupported phase {current}"
            )

        elapsed = self.elapsed_green()

        # Hard upper bound: applies every second,
        # including steps without a PPO decision.
        if elapsed >= self.max_green:
            reason = "forced_max_green"

        elif action == 1:
            if elapsed < self.min_green:
                self.events.append(
                    (now, "rejected_min_green", current)
                )
                return "rejected_min_green"

            reason = "agent_switch"

        else:
            return "keep"

        yellow_phase = (
            1 if current == 0 else 3
        )

        # Never jump directly green -> green.
        self.traci.trafficlight.setPhase(
            self.tls_id,
            yellow_phase
        )

        self.events.append(
            (now, reason, current)
        )

        return reason

    def observe_after_step(self):
        """
        Called AFTER simulationStep().

        Validate the observed phase and its state.
        """
        now = self.traci.simulation.getTime()
        current = self.phase()

        signal_state = (
            self.traci.trafficlight
            .getRedYellowGreenState(self.tls_id)
        )

        expected = self.EXPECTED_STATES[current]

        if signal_state != expected:
            raise RuntimeError(
                f"t={now}: expected {expected}, "
                f"got {signal_state}"
            )

        if current != self.last_phase:
            pair = (self.last_phase, current)

            if pair not in self.ALLOWED_TRANSITIONS:
                raise RuntimeError(
                    f"Forbidden phase transition: {pair}"
                )

            self.transitions.append(
                (now, self.last_phase, current)
            )

            if current in (0, 2):
                self.green_start = now

            self.last_phase = current

        return {
            "time": now,
            "phase": current,
            "state": signal_state,
            "elapsed_green": self.elapsed_green(),
        }

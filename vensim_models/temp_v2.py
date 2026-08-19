"""
Python model 'temp_v2.py'
Translated using PySD
"""

from pathlib import Path
import numpy as np

from pysd.py_backend.statefuls import Integ
from pysd import Component

__pysd_version__ = "3.14.3"

__data = {"scope": None, "time": lambda: 0}

_root = Path(__file__).parent


component = Component()

#######################################################################
#                          CONTROL VARIABLES                          #
#######################################################################

_control_vars = {
    "initial_time": lambda: 0,
    "final_time": lambda: 100,
    "time_step": lambda: 0.125,
    "saveper": lambda: 1,
}


def _init_outer_references(data):
    for key in data:
        __data[key] = data[key]


@component.add(name="Time")
def time():
    """
    Current time of the model.
    """
    return __data["time"]()


@component.add(
    name="FINAL TIME", units="Month", comp_type="Constant", comp_subtype="Normal"
)
def final_time():
    """
    The final time for the simulation.
    """
    return __data["time"].final_time()


@component.add(
    name="INITIAL TIME", units="Month", comp_type="Constant", comp_subtype="Normal"
)
def initial_time():
    """
    The initial time for the simulation.
    """
    return __data["time"].initial_time()


@component.add(
    name="SAVEPER",
    units="Month",
    limits=(0.0, np.nan),
    comp_type="Constant",
    comp_subtype="Normal",
)
def saveper():
    """
    The frequency with which output is stored.
    """
    return __data["time"].saveper()


@component.add(
    name="TIME STEP",
    units="Month",
    limits=(0.0, np.nan),
    comp_type="Constant",
    comp_subtype="Normal",
)
def time_step():
    """
    The time step for the simulation.
    """
    return __data["time"].time_step()


#######################################################################
#                           MODEL VARIABLES                           #
#######################################################################


@component.add(
    name="Actual Room Temperature",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_actual_room_temperature": 1},
    other_deps={
        "_integ_actual_room_temperature": {
            "initial": {},
            "step": {"temperature_adjustment": 1},
        }
    },
)
def actual_room_temperature():
    return _integ_actual_room_temperature()


_integ_actual_room_temperature = Integ(
    lambda: temperature_adjustment(), lambda: -5, "_integ_actual_room_temperature"
)


@component.add(
    name="Desired Room Temperature", comp_type="Constant", comp_subtype="Normal"
)
def desired_room_temperature():
    return 0


@component.add(
    name="Perception Change",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "actual_room_temperature": 1,
        "perceived_room_temperature": 1,
        "perception_delay": 1,
    },
)
def perception_change():
    return (
        actual_room_temperature() - perceived_room_temperature()
    ) / perception_delay()


@component.add(name="Perception Delay", comp_type="Constant", comp_subtype="Normal")
def perception_delay():
    return 10


@component.add(
    name="Perceived Room Temperature",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_perceived_room_temperature": 1},
    other_deps={
        "_integ_perceived_room_temperature": {
            "initial": {},
            "step": {"perception_change": 1},
        }
    },
)
def perceived_room_temperature():
    return _integ_perceived_room_temperature()


_integ_perceived_room_temperature = Integ(
    lambda: perception_change(), lambda: -10, "_integ_perceived_room_temperature"
)


@component.add(
    name="Temperature Adjustment",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "desired_room_temperature": 1,
        "perceived_room_temperature": 1,
        "temperature_adjustment_delay": 1,
    },
)
def temperature_adjustment():
    return (
        desired_room_temperature() - perceived_room_temperature()
    ) / temperature_adjustment_delay()


@component.add(
    name="Temperature Adjustment Delay", comp_type="Constant", comp_subtype="Normal"
)
def temperature_adjustment_delay():
    return 10

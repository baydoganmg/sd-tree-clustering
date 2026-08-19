"""
Python model 'sterman_ch19_inventory_workforce__WIDGETS1.py'
Translated using PySD
"""

from pathlib import Path
import numpy as np

from pysd.py_backend.functions import step, pulse, ramp
from pysd.py_backend.statefuls import Integ, Delay
from pysd.py_backend.lookups import HardcodedLookups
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
    "final_time": lambda: 500,
    "time_step": lambda: 0.125,
    "saveper": lambda: time_step(),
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
    name="FINAL TIME", units="Week", comp_type="Constant", comp_subtype="Normal"
)
def final_time():
    """
    The final time for the simulation.
    """
    return __data["time"].final_time()


@component.add(
    name="INITIAL TIME", units="Week", comp_type="Constant", comp_subtype="Normal"
)
def initial_time():
    """
    The initial time for the simulation.
    """
    return __data["time"].initial_time()


@component.add(
    name="SAVEPER",
    units="Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"time_step": 1},
)
def saveper():
    """
    The frequency with which output is stored.
    """
    return __data["time"].saveper()


@component.add(
    name="TIME STEP", units="Week", comp_type="Constant", comp_subtype="Normal"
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
    name="Production Start Rate",
    units="Widgets/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "switch_for_labor_in_production": 2,
        "labor": 1,
        "workweek": 1,
        "productivity": 1,
        "desired_production_start_rate": 1,
    },
)
def production_start_rate():
    """
    The production start rate is determined by the labor force, productivity, and the workweek.
    """
    return (
        switch_for_labor_in_production() * labor() * workweek() * productivity()
        + (1 - switch_for_labor_in_production()) * desired_production_start_rate()
    )


@component.add(
    name="Switch for Labor in Production",
    units="Dimensionless",
    comp_type="Constant",
    comp_subtype="Normal",
)
def switch_for_labor_in_production():
    """
    Switch = 1 implies production starts are determined by the labor force. When Switch = 0, production starts equal desired production starts.
    """
    return 1


@component.add(
    name="Adjustment for Labor",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"desired_labor": 1, "labor": 1, "labor_adjustment_time": 1},
)
def adjustment_for_labor():
    """
    Adjusts the desired hiring rate to bring labor in line with the desired level.
    """
    return (desired_labor() - labor()) / labor_adjustment_time()


@component.add(
    name="Adjustment for Vacancies",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"desired_vacancies": 1, "vacancies": 1, "vacancy_adjustment_time": 1},
)
def adjustment_for_vacancies():
    """
    Adjusts vacancy creation so the firm has the desired number of vacancies.
    """
    return (desired_vacancies() - vacancies()) / vacancy_adjustment_time()


@component.add(
    name="Expected Attrition Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"quit_rate": 1},
)
def expected_attrition_rate():
    """
    In this simple model expected attrition is set to the actual voluntary quit rate.
    """
    return quit_rate()


@component.add(
    name="Average Duration of Employment",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def average_duration_of_employment():
    """
    The average duration of employment is constant in this simple model, but in general depends on labor market and economic conditions, as well as employee satisfaction and other factors internal to the firm.
    """
    return 100


@component.add(
    name="Average Layoff Time",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def average_layoff_time():
    """
    The average time required to lay off a worker.
    """
    return 8


@component.add(
    name="Average Time to Fill Vacancies",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def average_time_to_fill_vacancies():
    """
    The average time required to fill a vacancy and bring a new employee into the workforce.
    """
    return 8


@component.add(
    name="Hiring Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"vacancies": 1, "average_time_to_fill_vacancies": 1},
)
def hiring_rate():
    """
    Hiring depends on the number of open vacancies and the average time required to fill a vacancy.
    """
    return vacancies() / average_time_to_fill_vacancies()


@component.add(
    name="Standard Workweek",
    units="Hours/Week",
    comp_type="Constant",
    comp_subtype="Normal",
)
def standard_workweek():
    """
    The firm's target for the workweek.
    """
    return 40


@component.add(
    name="Vacancies",
    units="People",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_vacancies": 1},
    other_deps={
        "_integ_vacancies": {
            "initial": {"desired_vacancies": 1},
            "step": {
                "vacancy_creation_rate": 1,
                "vacancy_closure_rate": 1,
                "vacancy_cancellation_rate": 1,
            },
        }
    },
)
def vacancies():
    """
    The number of open positions the firm seeks to fill.
    """
    return _integ_vacancies()


_integ_vacancies = Integ(
    lambda: vacancy_creation_rate()
    - vacancy_closure_rate()
    - vacancy_cancellation_rate(),
    lambda: desired_vacancies(),
    "_integ_vacancies",
)


@component.add(
    name="Desired Hiring Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"expected_attrition_rate": 1, "adjustment_for_labor": 1},
)
def desired_hiring_rate():
    """
    The firm seeks to hire enough people to replace expected attrition and adjust the labor force to the desired level.
    """
    return expected_attrition_rate() + adjustment_for_labor()


@component.add(
    name="Productivity",
    units="Widgets/Hour/Person",
    comp_type="Constant",
    comp_subtype="Normal",
)
def productivity():
    """
    Average productivity of the labor force
    """
    return 0.25


@component.add(
    name="Desired Labor",
    units="People",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "desired_production_start_rate": 1,
        "standard_workweek": 1,
        "expected_productivity": 1,
    },
)
def desired_labor():
    """
    Desired labor is given by the desired production start rate, expected productivity per hour, and the planned workweek.
    """
    return desired_production_start_rate() / (
        standard_workweek() * expected_productivity()
    )


@component.add(
    name="Desired Lay Off Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"willingness_to_lay_off": 1, "desired_hiring_rate": 1},
)
def desired_lay_off_rate():
    """
    The firm desires to lay people off whenever the desired hiring rate is negative, modified by their willingness to lay off. Willingness to Lay Off = 0 implies a no layoff policy.
    """
    return willingness_to_lay_off() * float(np.maximum(0, -desired_hiring_rate()))


@component.add(
    name="Quit Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"labor": 1, "average_duration_of_employment": 1},
)
def quit_rate():
    """
    The rate at which employees voluntarily leave the firm. Determined by the average duration of employment.
    """
    return labor() / average_duration_of_employment()


@component.add(
    name="Desired Production Start Rate",
    units="Widgets/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"desired_production": 1, "adjustment_for_wip": 1},
)
def desired_production_start_rate():
    """
    The desired rate of production starts, equal to the desired production rate adjusted by the adequacy of the WIP inventory.
    """
    return desired_production() + adjustment_for_wip()


@component.add(
    name="Maximum Layoff Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"labor": 1, "average_layoff_time": 1},
)
def maximum_layoff_rate():
    """
    The maximum layoff rate is determined by the number of workers and the layoff time.
    """
    return labor() / average_layoff_time()


@component.add(
    name="Desired Vacancies",
    units="People",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"expected_time_to_fill_vacancies": 1, "desired_hiring_rate": 1},
)
def desired_vacancies():
    """
    The number of vacancies needed to generate the desired hiring rate, given the expected time required to fill a vacancy.
    """
    return float(
        np.maximum(0, expected_time_to_fill_vacancies() * desired_hiring_rate())
    )


@component.add(
    name="Desired Vacancy Cancellation Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"desired_vacancy_creation_rate": 1},
)
def desired_vacancy_cancellation_rate():
    """
    The desired rate of vacancy cancellation, given by the desired vacancy creation rate whenever that rate is negative.
    """
    return float(np.maximum(0, -desired_vacancy_creation_rate()))


@component.add(
    name="Desired Vacancy Creation Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"desired_hiring_rate": 1, "adjustment_for_vacancies": 1},
)
def desired_vacancy_creation_rate():
    """
    The firm seeks to create enough vacancies to yield the desired hiring rate, adjusted to bring the stock of vacancies in line with the desired stock.
    """
    return desired_hiring_rate() + adjustment_for_vacancies()


@component.add(
    name="Vacancy Cancellation Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "desired_vacancy_cancellation_rate": 1,
        "maximum_vacancy_cancellation_rate": 1,
    },
)
def vacancy_cancellation_rate():
    """
    The rate at which the firm cancels existing vacancies prior to filling them.
    """
    return float(
        np.minimum(
            desired_vacancy_cancellation_rate(), maximum_vacancy_cancellation_rate()
        )
    )


@component.add(
    name="Vacancy Cancellation Time",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def vacancy_cancellation_time():
    """
    The average time required to cancel a vacancy.
    """
    return 2


@component.add(
    name="Labor",
    units="People",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_labor": 1},
    other_deps={
        "_integ_labor": {
            "initial": {"desired_labor": 1},
            "step": {"hiring_rate": 1, "quit_rate": 1, "layoff_rate": 1},
        }
    },
)
def labor():
    """
    The labor force of the firm.
    """
    return _integ_labor()


_integ_labor = Integ(
    lambda: hiring_rate() - quit_rate() - layoff_rate(),
    lambda: desired_labor(),
    "_integ_labor",
)


@component.add(
    name="Expected Productivity",
    units="Widgets/(Person*Hour)",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"productivity": 1},
)
def expected_productivity():
    """
    Expected productivity is the firm's belief about the productivity of the labor force. Assumed here to equal actual productivity.
    """
    return productivity()


@component.add(
    name="Expected Time to Fill Vacancies",
    units="Weeks",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"average_time_to_fill_vacancies": 1},
)
def expected_time_to_fill_vacancies():
    """
    The expected time required to fill vacancies. In this simple model, set to the actual time. A better formulation would use an information delay to represent the delay in gathering information about hiring delays and changing procedures.
    """
    return average_time_to_fill_vacancies()


@component.add(
    name="Willingness to Lay Off",
    units="Dimensionless",
    comp_type="Constant",
    comp_subtype="Normal",
)
def willingness_to_lay_off():
    """
    The willingness to layoff employees. Zero = no layoff policy; 1 implies the firm is just as willing to layoff employees when there are too many as to hire when there are too few.
    """
    return 1


@component.add(
    name="Vacancy Creation Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"desired_vacancy_creation_rate": 1},
)
def vacancy_creation_rate():
    """
    The rate at which the firm authorizes new positions and begins to recruit for them.
    """
    return float(np.maximum(0, desired_vacancy_creation_rate()))


@component.add(
    name="Workweek", units="Hours/Week", comp_type="Constant", comp_subtype="Normal"
)
def workweek():
    """
    The average workweek.
    """
    return 40


@component.add(
    name="Vacancy Adjustment Time",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def vacancy_adjustment_time():
    """
    The average time over which the firm attempts to adjust the actual number of vacancies to the desired level.
    """
    return 4


@component.add(
    name="Layoff Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"desired_lay_off_rate": 1, "maximum_layoff_rate": 1},
)
def layoff_rate():
    """
    The layoff rate is the lesser of the desired or maximum rate.
    """
    return float(np.minimum(desired_lay_off_rate(), maximum_layoff_rate()))


@component.add(
    name="Labor Adjustment Time",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def labor_adjustment_time():
    """
    The time period over which the firm seeks to bring the labor force in line with the desired level.
    """
    return 13


@component.add(
    name="Maximum Vacancy Cancellation Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"vacancies": 1, "vacancy_cancellation_time": 1},
)
def maximum_vacancy_cancellation_rate():
    """
    The maximum vacancy cancellation rate is determined by the numer of vacancies outstanding and the minimum cancellation time.
    """
    return vacancies() / vacancy_cancellation_time()


@component.add(
    name="Vacancy Closure Rate",
    units="People/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"hiring_rate": 1},
)
def vacancy_closure_rate():
    """
    Hiring a new employee fills a vacancy.
    """
    return hiring_rate()


@component.add(
    name="Ratio of Maximum to Desired Shipments",
    units="Dimensionless",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"maximum_shipment_rate": 1, "desired_shipment_rate": 1},
)
def ratio_of_maximum_to_desired_shipments():
    """
    The ratio of the maximum to desired shipment rate. Ratios less than one indicate shipments are constrained below the desired level.
    """
    return maximum_shipment_rate() / desired_shipment_rate()


@component.add(
    name="Order Fulfillment Ratio",
    units="Dimensionless",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "maximum_shipment_rate": 1,
        "desired_shipment_rate": 1,
        "table_for_order_fulfillment": 1,
    },
)
def order_fulfillment_ratio():
    """
    The Fraction of customer orders filled is determined by the ratio of the normal shipment rate to the desired rate. The normal rate is the rate current inventory permits under normal circumstances. Low inventory availability reduces shipments below customer orders. Unfilled customer orders are lost.
    """
    return table_for_order_fulfillment(
        maximum_shipment_rate() / desired_shipment_rate()
    )


@component.add(
    name="Shipment Rate",
    units="Widgets/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"desired_shipment_rate": 1, "order_fulfillment_ratio": 1},
)
def shipment_rate():
    """
    The shipment rate is the desired shipment rate multiplied by the fraction of orders filled (the order fulfillment ratio. Shipments fall below desired shipments when the feasible shipment rate falls below the desired rate, indicating that some products are unavailable.
    """
    return desired_shipment_rate() * order_fulfillment_ratio()


@component.add(
    name="Desired Shipment Rate",
    units="Widgets/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"customer_order_rate": 1},
)
def desired_shipment_rate():
    """
    The desired shipment rate equals the customer order rate. In this model there is no backlog of unfilled orders: unfilled orders are lost as customers seek alternate sources of supply.
    """
    return customer_order_rate()


@component.add(
    name="Inventory Coverage",
    units="Weeks",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"inventory": 1, "shipment_rate": 1},
)
def inventory_coverage():
    """
    Inventory coverage is given by the ratio of inventory to shipments.
    """
    return inventory() / shipment_rate()


@component.add(
    name="Desired Inventory Coverage",
    units="Weeks",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"minimum_order_processing_time": 1, "safety_stock_coverage": 1},
)
def desired_inventory_coverage():
    """
    Desired inventory coverage is the number of weeks of the demand forecast the plant seeks to maintain in inventory. This inventory coverage is required to maintain delivery reliability by buffering the plant against unforeseen variations in demand or production. It consists of the normal order processing time plus an additional term representing the coverage desired to maintain safety stocks.
    """
    return minimum_order_processing_time() + safety_stock_coverage()


@component.add(
    name="Maximum Shipment Rate",
    units="Widgets/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"inventory": 1, "minimum_order_processing_time": 1},
)
def maximum_shipment_rate():
    """
    The maximum rate of shipments the firm can achieve given their current inventory level and the minimum order processing time.
    """
    return inventory() / minimum_order_processing_time()


@component.add(
    name="Minimum Order Processing Time",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def minimum_order_processing_time():
    """
    The minimum time required to process and ship an order.
    """
    return 2


@component.add(
    name="Safety Stock Coverage",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def safety_stock_coverage():
    """
    Safety stock coverage is the number of weeks of the expected order rate the firm would like to maintain in inventory over and above the normal order processing time. The safety stock provides a buffer against the possibility that unforeseen variations in demand will cause shipments to fall below orders.
    """
    return 2


@component.add(
    name="Inventory",
    units="Widgets",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_inventory": 1},
    other_deps={
        "_integ_inventory": {
            "initial": {"desired_inventory": 1},
            "step": {"production_rate": 1, "shipment_rate": 1},
        }
    },
)
def inventory():
    """
    The level of finished goods inventory in the plant. Increased by production and decreased by shipments. Initially set to the desired inventory level.
    """
    return _integ_inventory()


_integ_inventory = Integ(
    lambda: production_rate() - shipment_rate(),
    lambda: desired_inventory(),
    "_integ_inventory",
)


@component.add(
    name="Table for Order Fulfillment",
    units="Dimensionless",
    comp_type="Lookup",
    comp_subtype="Normal",
    depends_on={"__lookup__": "_hardcodedlookup_table_for_order_fulfillment"},
)
def table_for_order_fulfillment(x, final_subs=None):
    """
    The ability to ship is constrained by inventory availability. As the inventory level drops, the fraction of customer orders that can be filled decreases. When inventory is zero, shipments cease. Unfilled customer orders are lost.
    !
    !
    !
    """
    return _hardcodedlookup_table_for_order_fulfillment(x, final_subs)


_hardcodedlookup_table_for_order_fulfillment = HardcodedLookups(
    [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.0],
    [0.0, 0.2, 0.4, 0.58, 0.73, 0.85, 0.93, 0.97, 0.99, 1.0, 1.0, 1.0],
    {},
    "interpolate",
    {},
    "_hardcodedlookup_table_for_order_fulfillment",
)


@component.add(
    name="Desired Inventory",
    units="Widgets",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"desired_inventory_coverage": 1, "expected_order_rate": 1},
)
def desired_inventory():
    """
    The desired inventory level sought by the plant. Experience suggests that to maintain customer service by providing full and reliable deliveries, the plant must maintain a certain coverage of throughput (demand), estimated by the demand forecast.
    """
    return desired_inventory_coverage() * expected_order_rate()


@component.add(
    name="Expected Order Rate",
    units="Widgets/Week",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_expected_order_rate": 1},
    other_deps={
        "_integ_expected_order_rate": {
            "initial": {"customer_order_rate": 1},
            "step": {"change_in_exp_orders": 1},
        }
    },
)
def expected_order_rate():
    """
    The demand forecast is formed by adaptive expectations, using exponential smoothing, a common forecasting technique. The initial forecast is equal to the initial customer order rate.
    """
    return _integ_expected_order_rate()


_integ_expected_order_rate = Integ(
    lambda: change_in_exp_orders(),
    lambda: customer_order_rate(),
    "_integ_expected_order_rate",
)


@component.add(
    name="Change in Exp Orders",
    units="(Widgets/Week)/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "customer_order_rate": 1,
        "expected_order_rate": 1,
        "time_to_average_order_rate": 1,
    },
)
def change_in_exp_orders():
    """
    The demand forecast adjusts to the actual order rate over a time period determined by the Time to Average Order Rate. The demand forecast is formed by first-order exponential smoothing, a widely used forecasting technique.
    """
    return (
        customer_order_rate() - expected_order_rate()
    ) / time_to_average_order_rate()


@component.add(
    name="Time to Average Order Rate",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def time_to_average_order_rate():
    """
    The demand forecast adjusts to actual customer orders over this time period.
    """
    return 8


@component.add(
    name="Production Rate",
    units="Widgets/Week",
    comp_type="Stateful",
    comp_subtype="Delay",
    depends_on={"_delay_production_rate": 1},
    other_deps={
        "_delay_production_rate": {
            "initial": {"production_start_rate": 1, "manufacturing_cycle_time": 1},
            "step": {"production_start_rate": 1, "manufacturing_cycle_time": 1},
        }
    },
)
def production_rate():
    """
    Production is a third order delay of the production start rate, with the delay time determined by the manufacturing cycle time.
    """
    return _delay_production_rate()


_delay_production_rate = Delay(
    lambda: production_start_rate(),
    lambda: manufacturing_cycle_time(),
    lambda: production_start_rate(),
    lambda: 3,
    time_step,
    "_delay_production_rate",
)


@component.add(
    name="Manufacturing Cycle Time",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def manufacturing_cycle_time():
    """
    The average delay between the start and completion of production
    """
    return 8


@component.add(
    name="Adjustment for WIP",
    units="Widgets/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "desired_wip": 1,
        "work_in_process_inventory": 1,
        "wip_adjustment_time": 1,
    },
)
def adjustment_for_wip():
    """
    The adjustment to the production start rate from the adequacy of WIP inventory.
    """
    return (desired_wip() - work_in_process_inventory()) / wip_adjustment_time()


@component.add(
    name="WIP Adjustment Time",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def wip_adjustment_time():
    """
    The time required to adjust the WIP inventory to the desired level.
    """
    return 6


@component.add(
    name="Work in Process Inventory",
    units="Widgets",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_work_in_process_inventory": 1},
    other_deps={
        "_integ_work_in_process_inventory": {
            "initial": {"desired_wip": 1},
            "step": {"production_start_rate": 1, "production_rate": 1},
        }
    },
)
def work_in_process_inventory():
    """
    WIP inventory accumulates the difference between production starts and completions.
    """
    return _integ_work_in_process_inventory()


_integ_work_in_process_inventory = Integ(
    lambda: production_start_rate() - production_rate(),
    lambda: desired_wip(),
    "_integ_work_in_process_inventory",
)


@component.add(
    name="Desired WIP",
    units="Widgets",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"manufacturing_cycle_time": 1, "desired_production": 1},
)
def desired_wip():
    """
    The desired quantity of work in process inventory. Proportional to the manufacturing cycle time and the desired rate of production.
    """
    return manufacturing_cycle_time() * desired_production()


@component.add(
    name="Desired Production",
    units="Widgets/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"expected_order_rate": 1, "production_adjustment_from_inventory": 1},
)
def desired_production():
    """
    Desired Production is the demand forecast (Expected Order Rate) adjusted to bring the inventory position in line with the target inventory level.
    """
    return float(
        np.maximum(0, expected_order_rate() + production_adjustment_from_inventory())
    )


@component.add(
    name="Production Adjustment from Inventory",
    units="Widgets/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"desired_inventory": 1, "inventory": 1, "inventory_adjustment_time": 1},
)
def production_adjustment_from_inventory():
    """
    The desired production rate is adjusted above or below the forecast based on the inventory position of the plant. When desired inventory > inventory, desired production is increased (and vice-versa). Inventory gaps are corrected over the inv. adj. time.
    """
    return (desired_inventory() - inventory()) / inventory_adjustment_time()


@component.add(
    name="Inventory Adjustment Time",
    units="Weeks",
    comp_type="Constant",
    comp_subtype="Normal",
)
def inventory_adjustment_time():
    """
    The inventory adjustment time is the time period over which the plant seeks to bring inventory in balance with the desired level. Initially set to 12 weeks.
    """
    return 12


@component.add(
    name="Customer Order Rate",
    units="Widgets/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"initial_customer_order_rate": 1, "input_1": 1},
)
def customer_order_rate():
    """
    Customer order rate is exogenous. A variety of test inputs allow users to try different patterns, including a step, pulse, sine wave, and random noise.
    """
    return initial_customer_order_rate() * input_1()


@component.add(
    name="Initial Customer Order Rate",
    units="Widgets/Week",
    comp_type="Constant",
    comp_subtype="Normal",
)
def initial_customer_order_rate():
    """
    Initial value of customer orders, set to 10,000 widgets per week.
    """
    return 10000


@component.add(
    name="Input",
    units="Dimensionless",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "step_height": 1,
        "step_time": 1,
        "time": 5,
        "pulse_quantity": 1,
        "time_step": 2,
        "pulse_time": 1,
        "ramp_end_time": 1,
        "ramp_slope": 1,
        "ramp_start_time": 1,
        "sine_period": 1,
        "sine_amplitude": 1,
        "noise_start_time": 1,
        "pink_noise": 1,
    },
)
def input_1():
    """
    Input is a dimensionless variable which provides a variety of test input patterns, including a step, pulse, sine wave, and random noise.
    """
    return (
        1
        + step(__data["time"], step_height(), step_time())
        + (pulse_quantity() / time_step())
        * pulse(__data["time"], pulse_time(), width=time_step())
        + ramp(__data["time"], ramp_slope(), ramp_start_time(), ramp_end_time())
        + sine_amplitude() * float(np.sin(2 * 3.14159 * time() / sine_period()))
        + step(__data["time"], 1, noise_start_time()) * pink_noise()
    )


@component.add(
    name="Step Height",
    units="Dimensionless",
    comp_type="Constant",
    comp_subtype="Normal",
)
def step_height():
    """
    Height of step input to customer orders, as fraction of initial value.
    """
    return 0.2


@component.add(
    name="Step Time", units="Week", comp_type="Constant", comp_subtype="Normal"
)
def step_time():
    """
    Time for the step input.
    """
    return 5


@component.add(
    name="Pulse Quantity",
    units="Dimensionless*Week",
    comp_type="Constant",
    comp_subtype="Normal",
)
def pulse_quantity():
    """
    The quantity to be injected to customer orders, as a fraction of the base value of Input. For example, to pulse in a quantity equal to 50% of the current value of input, set to .50.
    """
    return 0


@component.add(
    name="Pulse Time", units="Week", comp_type="Constant", comp_subtype="Normal"
)
def pulse_time():
    """
    Time at which the pulse in Input occurs.
    """
    return 5


@component.add(
    name="Ramp Slope", units="1/Week", comp_type="Constant", comp_subtype="Normal"
)
def ramp_slope():
    """
    Slope of the ramp input, as a fraction of the base value (per week).
    """
    return 0


@component.add(
    name="Ramp Start Time", units="Week", comp_type="Constant", comp_subtype="Normal"
)
def ramp_start_time():
    """
    Start time for the ramp input.
    """
    return 5


@component.add(
    name="Ramp End Time", units="Week", comp_type="Constant", comp_subtype="Normal"
)
def ramp_end_time():
    """
    End time for the ramp input.
    """
    return 1000000000.0


@component.add(
    name="Sine Amplitude",
    units="Dimensionless",
    comp_type="Constant",
    comp_subtype="Normal",
)
def sine_amplitude():
    """
    Amplitude of sine wave in customer orders (fraction of mean).
    """
    return 0


@component.add(
    name="Sine Period", units="Weeks", comp_type="Constant", comp_subtype="Normal"
)
def sine_period():
    """
    Period of sine wave in customer demand. Set initially to 50 weeks (1 year).
    """
    return 50


@component.add(
    name="Noise Start Time", units="Week", comp_type="Constant", comp_subtype="Normal"
)
def noise_start_time():
    """
    Start time for the random input.
    """
    return 5


@component.add(
    name="Pink Noise",
    units="Dimensionless",
    comp_type="Stateful",
    comp_subtype="Integ",
    depends_on={"_integ_pink_noise": 1},
    other_deps={
        "_integ_pink_noise": {"initial": {}, "step": {"change_in_pink_noise": 1}}
    },
)
def pink_noise():
    """
    Pink Noise is first-order autocorrelated noise. Pink noise provides a realistic noise input to models in which the next random shock depends in part on the previous shocks. The user can specify the correlation time. The mean is 0 and the standard deviation is specified by the user.
    """
    return _integ_pink_noise()


_integ_pink_noise = Integ(
    lambda: change_in_pink_noise(), lambda: 0, "_integ_pink_noise"
)


@component.add(
    name="Change in Pink Noise",
    units="1/Week",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={"white_noise": 1, "pink_noise": 1, "noise_correlation_time": 1},
)
def change_in_pink_noise():
    """
    Change in the pink noise value; Pink noise is a first order exponential smoothing delay of the white noise input.
    """
    return (white_noise() - pink_noise()) / noise_correlation_time()


@component.add(
    name="Noise Correlation Time",
    units="Week",
    comp_type="Constant",
    comp_subtype="Normal",
)
def noise_correlation_time():
    """
    The correlation time constant for Pink Noise.
    """
    return 4


@component.add(
    name="White Noise",
    units="Dimensionless",
    comp_type="Auxiliary",
    comp_subtype="Normal",
    depends_on={
        "noise_standard_deviation": 1,
        "time_step": 1,
        "time": 1,
        "noise_correlation_time": 1,
    },
)
def white_noise():
    """
    White noise input to the pink noise process.
    """
    return noise_standard_deviation() * (
        (24 * noise_correlation_time() / time_step()) ** 0.5
        * (float(np.random.uniform(0, 1, size=())) - 0.5)
    )


@component.add(
    name="Noise Standard Deviation",
    units="Dimensionless",
    comp_type="Constant",
    comp_subtype="Normal",
)
def noise_standard_deviation():
    """
    The standard deviation of the pink noise process.
    """
    return 0


@component.add(
    name="Noise Seed",
    units="Dimensionless",
    comp_type="Constant",
    comp_subtype="Normal",
)
def noise_seed():
    """
    Random number generator seed. Vary to generate a different sequence of random numbers.
    """
    return 1

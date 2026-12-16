# How the numbers in the thesis are calculated

This explains the numbers in the section "Presentation of the 3 networks". All of them
are calculated by `scripts/thesis_numbers.py`, directly from the solved networks.

## Run it

From the repository root, on your own computer (about a minute, it only reads the networks):

```powershell
python scripts/thesis_numbers.py
```

Results are saved in `results/thesis_numbers/`:

| File | Content |
|---|---|
| `thesis_numbers.csv` | Every number: as written in the text, as calculated, and whether they match |
| `capacities.csv` | All installed capacities per network |
| `annual_balance.csv` | Annual supply and use (TWh) per technology and network |

In the script, each number is one `c.add(...)` line. If a number in the text changes,
change the written number there too.

## Input

| Network | File |
|---|---|
| 2025 | `results/solved_networks/base_weather/network_solved.nc` |
| 2035 without V2G | `results/solved_networks/base2035wov2g/network_solved.nc` |
| 2035 with V2G | `results/solved_networks/base2035wV2G/network_solved.nc` |

Each file is the result of the rolling dispatch for the weather year July 2013 to June 2014,
without any disruption. It holds the capacities and the power of every unit in all 8,760 hours.

**Note:** DK2 (Zealand) is called `DK0 0AC` in the model. `DK2 0AC` is western Denmark (DK1).

## Scripts

| Script | What it does |
|---|---|
| `scripts/thesis_numbers.py` | Loads the networks, calculates the numbers and compares them with the text |
| `scripts/plot_base_capacities.py` | `collect_capacities`: finds the installed capacities in DK2. Also draws the capacity figures |
| `scripts/outage_helpers.py` | `region_balance`: the hourly power or heat balance of DK2, per technology |
| `scripts/plot_outage_dispatch.py` | `demand_shares` and `production_shares`: the annual shares. Also draws the dispatch and share figures |

The text and the figures therefore use the same calculations.

## How each type of number is calculated

### Capacities (MW, GWh)

`collect_capacities` goes through everything that can deliver power or heat to DK2's
electricity, urban central, urban decentral and rural heat buses, and adds up the
capacity per technology.

- Capacities are **output**: a CHP unit counts with its power output on the electricity
  bus and its heat output on the heat bus.
- **Total capacity** of a bus is the sum of all technologies except storage discharge.
- **Thermal capacity** is the total electricity capacity minus wind and solar.
- **Storage** has two numbers: how fast it can discharge (MW) and how much it can hold (GWh).
- Interconnectors, load shedding and heat vents are not included.
- **Share of potential** is the built capacity divided by the upper limit in the model (`p_nom_max`).

### Annual energy (TWh)

`region_balance` adds up, for each hour, what every technology delivers to or takes from
DK2's power buses (or heat buses). Supply is positive and use is negative, so each hour
sums to zero. The annual number is the sum over all hours.

- **Power-to-heat** is the power used by heat pumps and resistive heaters.
- **Hydrogen production** is the power used by electrolysis.
- **Electricity demand** includes the losses in the distribution grid.
- **Heat** is the sum of the three heat systems.
- Load shedding below 1 MW in an hour is treated as solver noise and set to zero.

### Import and export

The same hourly balance has one column per interconnector: positive is import, negative is export.

- **Total import / export** is the sum of all import hours / all export hours.
- **Net import** is import minus export over the year. Negative means net export.
- Flows are measured at DK2's end of the cable.

### Share of demand (%)

`demand_shares` divides the annual generation of each technology by the annual demand,
where demand = DK2's own generation + net imports. Batteries, heat storage and V2G are
not counted as sources, because they only move energy in time. The result is an annual
balance and does not show where the consumed power comes from.

For heat, the demand is the total heat supply. It includes storage losses and, in 2035,
the heat vented from the water pits.

### Share of generation (%)

`production_shares` divides the annual generation of each technology by DK2's total own
generation. Imports are not included, so the shares always sum to 100 %.

### Share of hours (%)

The number of hours where a condition is true, divided by 8,760:

| Number | Condition |
|---|---|
| DK2 is a net importer / exporter | The sum of the three interconnectors is above / below zero |
| An interconnector imports / exports | Its flow is above 1 MW / below -1 MW |
| Øresund is at its import limit | Its import is above 99 % of its highest import |
| V2G is used | V2G supplies more than 1 MW |
| Price below 60 EUR/MWh | The electricity price in DK2 is at or below 60 EUR/MWh |

### Averages (GW)

- **Winter** is December to February and **summer** is June to August. The average is over all hours in those months.
- **Wind generation in hours with export to / import from Sweden** is the average onshore
  plus offshore wind generation in the hours where Øresund exports / imports.

### Other numbers

| Number | Calculation |
|---|---|
| Curtailed onshore wind | Wind that could have been generated minus what was generated, divided by what could have been generated |
| Waste disposed of without energy recovery | Waste sent to the link `HVC to air`, divided by all waste arriving |
| CO2 price | The price of emitting CO2 in the dispatch. 2025: the price set in the config. 2035: derived from the CO2 budget in the capacity optimisation |
| CO2 budget | Read from the settings stored in the 2035 network |
| Electrolysis use | Power used by electrolysis divided by its capacity, averaged over the hours in the price range |
| Fischer-Tropsch minimum load | Read from the network (`p_min_pu`) |
| Vented heat | Heat released through the heat vent, divided by the annual heat demand |
| V2G energy loss | 1 - charging efficiency x discharging efficiency = 1 - 0.9 x 0.9 |
| V2G investment cost | Read from the network (`capital_cost`) |

## How the comparison works

The calculated value is rounded to as many decimals as the number in the text, and they
must then be equal. Numbers written as "about" are allowed a small difference instead,
shown in the `rule` column.

## Not covered

- Descriptions read from the zoom figures, for example "wind generation is low".
- Explanations of *why* something happens. These are interpretations, not calculations.
- The number list comes from drafts of the text, so compare it with the final version.

#!/usr/bin/env bash
# Make every plot of the duration campaign from EXISTING solved results. Solves nothing.
#
# Run from the repository root on a compute node (sbatch run_duration_plots.sbatch, or
# inside an salloc session), with the project's Python environment active:
#     bash scripts/run_duration_plots.sh                 all steps
#     bash scripts/run_duration_plots.sh table boxes     only the named steps
#     bash scripts/run_duration_plots.sh --dry-run       print the commands only
# Steps (in this order):
#   timeline     plot_disruption_timeline.py  2025, 2013-2014: fuel red / interconnectors blue;
#                                             monthly start/end timeline (PNG/SVG/CSV), no headings or footer
#   capacities   plot_base_capacities.py      one DK2 2x2 capacity figure per investment
#                                             base network: electricity + three heat sectors;
#                                             output GW + storage GWh (PNG/SVG/CSV)
#   table        plot_shedding_table.py       cases x weather years, ALL variants/durations;
#                                             electricity + urban-central heat, grey/red
#                                             peak, ENS, hours, event-mean price (PNG/SVG)
#   durtable     plot_shedding_duration_table.py  cases x durations, per variant, 2013-2014:
#                                             electricity AND urban-central heat: grey/red
#                                             peak MW, ENS, hours, event-mean price; + focus row
#                                             (PNG and SVG, no titles)
#   spread       plot_duration_spread.py      per variant, all weather years; + reference vs all 3 out;
#                                             price panel: the first run loads every network
#   refspread    plot_reference_duration.py   2025, 2013-2014 only, all interconnector cases/durations;
#                                             linear axes, grey zero-to-value bars, right-hand %
#   fuelrefspread plot_reference_duration.py  same for every fuel cut; electricity + district heat
#   comparison   plot_duration_comparison.py  2025 vs 2035 vs 2035 + V2G
#   weathercompare plot_weather_comparison.py all networks: paired weather-year dots;
#                                             linear duration plots: electricity/urban-central
#                                             heat shedding (%), event-mean prices (EUR/MWh)
#                                             isolation (fuelweathercompare: -100% fuels)
#   boxes        plot_duration_boxes.py       2025, every case, duration and weather year; + reference vs all 3 out
#   events       plot_shedding_events.py      2025, worst case only: all 3 cables out, 90 days
#   eventcapacity plot_shedding_event_capacity.py  minimum ideal firm MW to limit
#                                             consecutive shedding, per weather year
#   fueleventcapacity plot_shedding_event_capacity.py  same for fuel electricity and heat
#   compensation plot_compensation.py         ALL variants, compensation + electricity
#                                             shift (GWh) + heat shift per year/duration
#   spare        plot_spare_capacity.py       ALL variants, all 3 cables out for 90 days, per year
#   setter       plot_price_setter.py         2025, 30/90 days, per year: price-setter on DK2's
#                                             AC and LV bus (8 cases); + no outage vs all 3 out
#   profit       plot_generator_profit.py     ALL variants, 30/90 days, per year: whole-year profit after capex per
#                                             MW per technology and case (heatmap)
#   fuelprofit   plot_generator_profit.py    fuel campaign, ALL variants, reference weather,
#                                             30/90 days: whole-year profit after capex per MW
#   fuelsetter   plot_price_setter.py        fuel campaign, 2025, reference weather,
#                                             30/90 days: AC/LV price setters, all fuel cases;
#                                             + whole-year baseline vs each 100% fuel cut
#   sector       plot_sector_fuel_heatmap.py  fuel campaign, every variant, 2013-2014
#   sectorcompare plot_sector_comparison.py  interconnector sector dots: 2025 vs both 2035,
#                                             all cables out, 90 days, ALL weather years;
#                                             + combined dots (network colour, weather shape)
#   fuelsectorcompare plot_sector_comparison.py  same comparison for gas/oil/biomass -100%
#   fueltable    plot_fuel_shedding_table.py  fuel campaign, fuel cases x durations, per
#                                             variant/year: electricity + urban-central heat;
#                                             grey/red peak, ENS, hours, event-mean price
#                                             + cases x weather years for every duration
#   fuelcomp     plot_fuel_compensation.py    fuel campaign, ALL variants, 90 days, per year: what
#                                             covers the cut plants' lost electricity and
#                                             district heat (9 fuel cases) + power_shift
#                                             and heat_shift (GWh up/down per technology)
#   fuelspare    plot_fuel_spare_capacity.py  fuel campaign, ALL variants, each fuel -100 % for 90
#                                             days, per year: spare electricity and district
#                                             heat capacity, same worst 14 days for all fuels
#   fuelspread   plot_fuel_duration_spread.py fuel campaign, every variant: shedding spread
#                                             over weather years and durations, electricity
#                                             and district heat (9 fuel cases)
#   fuelcomparison plot_fuel_duration_comparison.py all networks together, all weather
#                                             years/durations; electricity + urban-central
#                                             heat; all cases and 100% cuts; linear/symlog
#   fuelboxes    plot_fuel_duration_boxes.py  fuel campaign, 2025: boxes of shedding in hours
#                                             with shedding per fuel case, duration and year,
#                                             electricity and district heat
#   fuelevents   plot_fuel_shedding_events.py fuel campaign, 2025, each fuel -100 % for 90
#                                             days: shedding event lengths, all years
#                                             pooled, electricity and district heat
#   dispatch    plot_outage_dispatch.py      base cases (all variants, 2013-2014): all four
#                                             figures; 2025 2013-2014 outage cases: dispatch
#                                             year + zoom; 2025 worst case (all 3 cables
#                                             out, 90 days) in every weather year: same two
# Environment variables: PLOT_PYTHON (default python), DISPATCH_YEAR (default 2013-2014),
# DISPATCH_VARIANT (default 2025), WORST_CASE (default se_de_dk1_2160h),
# LOG_DIR (default logs/duration_plots).
# A failing step is reported and the others still run; the exit code is non-zero then.
set -uo pipefail

PY=${PLOT_PYTHON:-python}
LOG_DIR=${LOG_DIR:-logs/duration_plots}
DISPATCH_YEAR=${DISPATCH_YEAR:-2013-2014}
DISPATCH_VARIANT=${DISPATCH_VARIANT:-2025}
WORST_CASE=${WORST_CASE:-se_de_dk1_2160h}
COMMON=config/config.disruption_common.yaml
IC=(config/config.disruption_common.yaml config/config.interconnector_disruption.yaml)
FUEL=(config/config.disruption_common.yaml config/config.fuel_disruption.yaml)
ALL_STEPS=(timeline capacities table durtable spread refspread comparison weathercompare boxes events eventcapacity compensation spare setter profit fuelsetter fuelprofit sector sectorcompare fuelsectorcompare fueltable fuelcomp fuelspare fuelspread fuelrefspread fuelcomparison fuelweathercompare fuelboxes fuelevents fueleventcapacity dispatch)

dry_run=false
steps=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry_run=true ;;
    -h|--help) sed -n '2,/^set -/{ /^set -/!p; }' "$0"; exit 0 ;;
    *) if [[ " ${ALL_STEPS[*]} " == *" $arg "* ]]; then steps+=("$arg");
       else echo "Unknown step: $arg (steps: ${ALL_STEPS[*]})" >&2; exit 2; fi ;;
  esac
done
[[ ${#steps[@]} -eq 0 ]] && steps=("${ALL_STEPS[@]}")
[[ -f Snakefile && -d scripts ]] || { echo "Run from the repository root." >&2; exit 2; }
mkdir -p "$LOG_DIR"
export MPLBACKEND=Agg

failed=()
run() {   # run <step> <command...>: log to $LOG_DIR/<step>.log, keep going on failure
  local step=$1; shift
  echo "[$(date '+%F %T')] $step: $*"
  if $dry_run; then return 0; fi
  if ! "$@" >>"$LOG_DIR/$step.log" 2>&1; then
    echo "  FAILED (see $LOG_DIR/$step.log)" >&2
    failed+=("$step")
  fi
}

root=$("$PY" -c "from scripts.disruption_plot_helpers import load_config; print(load_config(['$COMMON'])['disruption']['output_root'])") \
  || { echo "Could not read output_root from $COMMON (is the environment active?)" >&2; exit 2; }
variants=$("$PY" -c "from scripts.disruption_plot_helpers import load_config; print(' '.join(load_config(['$COMMON'])['disruption']['variants']))")

for step in "${steps[@]}"; do
  case "$step" in
    timeline)     run timeline "$PY" scripts/plot_disruption_timeline.py "$COMMON" ;;
    capacities)   run capacities "$PY" scripts/plot_base_capacities.py "$COMMON" ;;
    table)        run table "$PY" scripts/plot_shedding_table.py "${IC[@]}" ;;
    durtable)     run durtable "$PY" scripts/plot_shedding_duration_table.py "${IC[@]}" ;;
    spread)       run spread "$PY" scripts/plot_duration_spread.py "${IC[@]}" ;;
    refspread)    run refspread "$PY" scripts/plot_reference_duration.py "${IC[@]}" ;;
    fuelrefspread) run fuelrefspread "$PY" scripts/plot_reference_duration.py "${FUEL[@]}" ;;
    comparison)   run comparison "$PY" scripts/plot_duration_comparison.py "${IC[@]}" ;;
    weathercompare) run weathercompare "$PY" scripts/plot_weather_comparison.py "${IC[@]}" ;;
    fuelweathercompare) run fuelweathercompare "$PY" scripts/plot_weather_comparison.py "${FUEL[@]}" ;;
    boxes)        run boxes "$PY" scripts/plot_duration_boxes.py "${IC[@]}" ;;
    events)       run events "$PY" scripts/plot_shedding_events.py "${IC[@]}" ;;
    eventcapacity) run eventcapacity "$PY" scripts/plot_shedding_event_capacity.py "${IC[@]}" ;;
    fueleventcapacity) run fueleventcapacity "$PY" scripts/plot_shedding_event_capacity.py "${FUEL[@]}" ;;
    compensation)
      for v in $variants; do
        run compensation "$PY" scripts/plot_compensation.py "${IC[@]}" --variant "$v"
      done ;;
    spare)
      for v in $variants; do
        run spare "$PY" scripts/plot_spare_capacity.py "${IC[@]}" --variant "$v"
      done ;;
    setter)       run setter "$PY" scripts/plot_price_setter.py "${IC[@]}" ;;
    profit)
      for v in $variants; do
        run profit "$PY" scripts/plot_generator_profit.py "${IC[@]}" --variant "$v"
      done ;;
    fuelprofit)
      for v in $variants; do
        run fuelprofit "$PY" scripts/plot_generator_profit.py "${FUEL[@]}" --variant "$v" --reference-year
      done ;;
    fuelsetter)   run fuelsetter "$PY" scripts/plot_price_setter.py "${FUEL[@]}" --variant 2025 --reference-year ;;
    sectorcompare) run sectorcompare "$PY" scripts/plot_sector_comparison.py "${IC[@]}" --all-weather-years ;;
    fuelsectorcompare) run fuelsectorcompare "$PY" scripts/plot_sector_comparison.py "${FUEL[@]}" --all-weather-years ;;
    sector)
      for v in $variants; do
        run sector "$PY" scripts/plot_sector_fuel_heatmap.py "${FUEL[@]}" --variant "$v" --year "$DISPATCH_YEAR"
      done ;;
    fueltable)    run fueltable "$PY" scripts/plot_fuel_shedding_table.py "${FUEL[@]}" ;;
    fuelcomp)
      for v in $variants; do
        run fuelcomp "$PY" scripts/plot_fuel_compensation.py "${FUEL[@]}" --variant "$v"
      done ;;
    fuelspare)
      for v in $variants; do
        run fuelspare "$PY" scripts/plot_fuel_spare_capacity.py "${FUEL[@]}" --variant "$v"
      done ;;
    fuelspread)   run fuelspread "$PY" scripts/plot_fuel_duration_spread.py "${FUEL[@]}" ;;
    fuelcomparison) run fuelcomparison "$PY" scripts/plot_fuel_duration_comparison.py "${FUEL[@]}" ;;
    fuelboxes)    run fuelboxes "$PY" scripts/plot_fuel_duration_boxes.py "${FUEL[@]}" ;;
    fuelevents)   run fuelevents "$PY" scripts/plot_fuel_shedding_events.py "${FUEL[@]}" ;;
    dispatch)
      for v in $variants; do   # no-outage base case: all four figures
        net="$root/base_cases/$v/$DISPATCH_YEAR/base_weather/network_solved.nc"
        if [[ -f $net || $dry_run == true ]]; then
          run dispatch "$PY" scripts/plot_outage_dispatch.py "$net" "$(dirname "$net")/plots" \
            dispatch_year dispatch_zoom demand_shares production_shares
        else echo "  dispatch: not solved yet: $net"; fi
      done
      shopt -s nullglob   # outage cases: dispatch year + zoom only
      for net in "$root/interconnector/$DISPATCH_VARIANT/$DISPATCH_YEAR"/*/network_solved.nc; do
        run dispatch "$PY" scripts/plot_outage_dispatch.py "$net" "$(dirname "$net")/plots" \
          dispatch_year dispatch_zoom
      done
      # worst case (default: all 3 cables out, 90 days): every other weather year too
      for net in "$root/interconnector/$DISPATCH_VARIANT"/*/"$WORST_CASE"/network_solved.nc; do
        [[ $net == */$DISPATCH_YEAR/* ]] && continue   # already done by the loop above
        run dispatch "$PY" scripts/plot_outage_dispatch.py "$net" "$(dirname "$net")/plots" \
          dispatch_year dispatch_zoom
      done
      shopt -u nullglob ;;
  esac
done

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "Done with failures in: ${failed[*]}" >&2
  exit 1
fi
echo "Done: ${steps[*]}"

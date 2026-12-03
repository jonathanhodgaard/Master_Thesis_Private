#!/usr/bin/env bash
# Make every plot of the duration campaign from EXISTING solved results. Solves nothing.
#
# Run from the repository root on a compute node (sbatch run_duration_plots.sbatch, or
# inside an salloc session), with the project's Python environment active:
#     bash scripts/run_duration_plots.sh                 all steps
#     bash scripts/run_duration_plots.sh table boxes     only the named steps
#     bash scripts/run_duration_plots.sh --dry-run       print the commands only
# Steps (in this order):
#   table        plot_shedding_table.py       3-month outages, cases x weather years, per variant
#   durtable     plot_shedding_duration_table.py  cases x durations, per variant, 2013-2014:
#                                             shedding yes/no; + all 3 cables out with ENS,
#                                             peak MW and hours with shedding
#   spread       plot_duration_spread.py      per variant, all weather years; + reference vs all 3 out
#   comparison   plot_duration_comparison.py  2025 vs 2035 vs 2035 + V2G
#   boxes        plot_duration_boxes.py       2025, every case, duration and weather year; + reference vs all 3 out
#   events       plot_shedding_events.py      2025, worst case only: all 3 cables out, 90 days
#   compensation plot_compensation.py         2025, compensation + heat shift per year/duration
#   spare        plot_spare_capacity.py       2025, all 3 cables out for 90 days, per year
#   setter       plot_price_setter.py         2025, 30/90 days, per year: price-setter on DK2's
#                                             AC and LV bus (8 cases); + no outage vs all 3 out
#   profit       plot_generator_profit.py     2025, 30/90 days, per year: change in profit per
#                                             MW per technology and case (heatmap)
#   sector       plot_sector_fuel_heatmap.py  fuel campaign, every variant, 2013-2014
#   fueltable    plot_fuel_shedding_table.py  fuel campaign, fuel cases x durations, per
#                                             variant and weather year: electricity and
#                                             district heat shedding over the whole year
#   fuelcomp     plot_fuel_compensation.py    fuel campaign, 2025, 90 days, per year: what
#                                             covers the cut plants' lost electricity and
#                                             district heat (9 fuel cases) + power_shift
#                                             and heat_shift (GWh up/down per technology)
#   fuelspare    plot_fuel_spare_capacity.py  fuel campaign, 2025, each fuel -100 % for 90
#                                             days, per year: spare electricity and district
#                                             heat capacity, same worst 14 days for all fuels
#   fuelspread   plot_fuel_duration_spread.py fuel campaign, every variant: shedding spread
#                                             over weather years and durations, electricity
#                                             and district heat (9 fuel cases)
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
ALL_STEPS=(table durtable spread comparison boxes events compensation spare setter profit sector fueltable fuelcomp fuelspare fuelspread fuelboxes fuelevents dispatch)

dry_run=false
steps=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry_run=true ;;
    -h|--help) sed -n '2,51p' "$0"; exit 0 ;;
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
    table)        run table "$PY" scripts/plot_shedding_table.py "${IC[@]}" ;;
    durtable)     run durtable "$PY" scripts/plot_shedding_duration_table.py "${IC[@]}" ;;
    spread)       run spread "$PY" scripts/plot_duration_spread.py "${IC[@]}" ;;
    comparison)   run comparison "$PY" scripts/plot_duration_comparison.py "${IC[@]}" ;;
    boxes)        run boxes "$PY" scripts/plot_duration_boxes.py "${IC[@]}" ;;
    events)       run events "$PY" scripts/plot_shedding_events.py "${IC[@]}" ;;
    compensation) run compensation "$PY" scripts/plot_compensation.py "${IC[@]}" ;;
    spare)        run spare "$PY" scripts/plot_spare_capacity.py "${IC[@]}" ;;
    setter)       run setter "$PY" scripts/plot_price_setter.py "${IC[@]}" ;;
    profit)       run profit "$PY" scripts/plot_generator_profit.py "${IC[@]}" ;;
    sector)
      for v in $variants; do
        run sector "$PY" scripts/plot_sector_fuel_heatmap.py "${FUEL[@]}" --variant "$v" --year "$DISPATCH_YEAR"
      done ;;
    fueltable)    run fueltable "$PY" scripts/plot_fuel_shedding_table.py "${FUEL[@]}" ;;
    fuelcomp)     run fuelcomp "$PY" scripts/plot_fuel_compensation.py "${FUEL[@]}" ;;
    fuelspare)    run fuelspare "$PY" scripts/plot_fuel_spare_capacity.py "${FUEL[@]}" ;;
    fuelspread)   run fuelspread "$PY" scripts/plot_fuel_duration_spread.py "${FUEL[@]}" ;;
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

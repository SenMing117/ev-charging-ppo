# Fast-Charging Station Power Scheduling with Demand-Based References and LLM-Generated Action Priors

This research code implements event-based station simulation, masked PPO, offline candidate selection and fixed-reference ablations. The only session data here are five invented sessions. Reproducing the paper's numerical results requires the restricted station data.

## Quick start

Use Python 3.12 in an isolated environment. The dependency file records the versions used locally. A compatible PyTorch build is required for your platform.

```sh
python -m pip install -r requirements.txt
python experiment.py demo
python -m unittest -v test_public
```

The demo uses full power and requires no training or network calls. Expect 240 kW peak and approximately 2.7333 kWh cumulative shortfall. The trained policy uses CUDA, MPS or CPU in that order.

## Inputs and runs

Supply one UTF-8 CSV per calendar month, in chronological order. Columns are arrival_s and departure_s in seconds from local month start and energy_kwh in kWh at the vehicle. Filter nonpositive energy or duration and sessions crossing month-end before export. A departure exactly at month-end is valid. Include a departure on the last day as file duration is inferred from the latest departure. The simulator supports 14 simultaneous sessions and assigns the first free charger. Forecasts use completed training days and remain fixed during evaluation.

Examples below require your own CSVs. Each output directory must be new. Files under runs may contain session data and should stay local.

```sh
python experiment.py joint --months jan.csv feb.csv --evaluation mar.csv --output runs/joint
python experiment.py reselect --months jan.csv feb.csv --evaluation mar.csv --output runs/reselect
python experiment.py fit --months jan.csv feb.csv mar.csv apr.csv --evaluation may.csv jun.csv --method proposed --seed 10 --output runs/proposed10
```

- Joint screening uses the shared first four candidates, eight additional proposals without feedback and two further feedback rounds of four. Each branch ranks 12 candidates against baseline PPO. Reselection compares the archived G and L bias libraries against demand-reference PPO. Both use eight updates with seeds 101 and 202. The score maximizes the smaller reduction, then the sum. The baseline must have positive peak and shortfall.
- The main comparison uses full, baseline, manual, no-feedback, feedback, reference and proposed. Repeat the learning methods with seeds 10, 20, 30, 40 and 50. The final policy uses 16 monthly updates. The proposed method uses the archived joint winner's biases at half strength. Running screening does not overwrite the archived selections.
- For April comparisons use January through March for fitting. Select a G or L identifier from selection.json, omit-budget, omit-allocation or omit-preset as the method. For sensitivity use proposed and --alpha with 0, 0.25, 0.5, 0.75 or 1.
- The metrics file lists results by evaluation month. Average daily peaks across all days and sum shortfalls across months. experiment.paired accepts two aligned arrays shaped [runs, days, 2] containing daily peak and shortfall attributed to departure day. It uses 5000 paired resamples and seven-day circular blocks. Use seed 411 for the main comparison or 4201 for April.

## Candidate design

prompt.txt contains the original static Chinese instructions. The offline helper builds prompts from local aggregate diagnostics and optionally a JSON pair of baseline metrics and previous candidate records. The historical model identifier was deepseek-flash with temperature 0.7 and JSON output. No service connection or credentials are needed. For an independent search, supply your own model response in a JSON object with a candidates list. The validator checks indices, coefficients and duplicate expressions within a batch. Review duplicates across batches separately.

```sh
python candidates.py prompt diagnostics.json --previous previous.json
python candidates.py validate response.json
```

candidates.json includes the original numeric designs, the two joint winners E and F, the transferred biases H and reward normalization constants. The offline screening commands use those archived candidate libraries. No private diagnostics, raw model responses or trained weights are distributed.

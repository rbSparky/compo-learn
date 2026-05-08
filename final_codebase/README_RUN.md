# Run Guide (Short)

## 1) Environment

- Python 3.10+ recommended.
- Install core dependencies:

```bash
pip install torch transformers datasets huggingface_hub pandas numpy matplotlib
```

## 2) Build benchmark cases

From `final_codebase/`:

```bash
python experiments/build_ccl_bench.py --out ../final_benchmark_data/ccl_bench_main_v2
```

## 3) Run main experiment

```bash
python experiments/run_real_qwen_ccl.py --out outputs/real_qwen_ccl_main --seed 23
```

Outputs per run:

- `run.log`
- `summary.csv`
- `progress.md`
- `trajectories.csv`

## 4) Build paper tables and figures

```bash
python experiments/make_paper_tables_3seed_std.py --in outputs --out ../final_benchmark_data/tables_real_v10_3seed_std
python capsplit_ib_academic_package/make_figures_real.py
```

## 5) Compile paper PDF

```bash
cd capsplit_ib_academic_package
latexmk -pdf -interaction=nonstopmode capsplit_ib_paper.tex
```

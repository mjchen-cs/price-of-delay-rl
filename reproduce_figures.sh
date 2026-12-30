#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"; mkdir -p figures; cd figures; R=../results; P=../plots
python $P/make_figures.py $R $R/curves $R/ablation
python $P/make_figure5.py $R
python $P/main_table.py $R $R/curves table_main.tex > /dev/null
python $P/appendix_tables.py $R $R/ablation appendix_tables.tex > summary.txt
python $P/size_table.py $R > size_table.tex
python $P/fastmem_tables.py $R > fastmem_tables.txt
python $P/openmem_tables.py $R > openmem_tables.txt
python $P/vehicle_tables.py $R > vehicle_tables.txt
echo "done, see figures/"

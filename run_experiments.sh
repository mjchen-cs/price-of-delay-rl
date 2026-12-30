#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"; mkdir -p new_results; O=$PWD/new_results; cd experiments
export OPENBLAS_NUM_THREADS=1
python separation.py $O/separation.json 100000 40
python separation_adaptive.py $O/separation_adaptive.json
python random_mdp.py $O/random_mdp_rho01.json 30 0.1 union,ada1,ada2,trunc
python random_mdp.py $O/random_mdp_rho05.json 30 0.5 union,ada2,trunc
python tracking.py $O/tracking.json 200 30 .125,.25,.5,1,2 1e5,1e6,1e7,1e8,1e9
python certificate.py $O/certificate.json
python ablation.py $O/ablation .
python curves.py $O/curves .
python longrun.py $O/longrun .
python fastmem.py exact $O/fastmem_exact.json
python fastmem.py long $O/fastmem_long.json
python fastmem_time.py . $O/fastmem_time.json
python fastmem_adaptive.py $O/fastmem_adaptive.json
python openmem.py $O/openmem.json
python openmem.py $O/openmem_c2.json c2
python openmem.py time
python openmem_auto.py $O/openmem_auto.json
python openmem_auto.py $O/openmem_auto_c2.json c2
for K in 1e7 1e8; do   # about 5 hours on 4 cores
  python vehicle.py $O/vehicle_$K.json 2000 10 $K union,ada,open4,open3 .125,.25,.5,1,2
  python vehicle.py $O/vehicle_fast_$K.json 2000 10 $K union,ada,open4,open3 .125,.25,.5,1,2 fast
done

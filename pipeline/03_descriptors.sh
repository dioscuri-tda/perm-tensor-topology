#!/bin/bash
# Step 3 (flat version): all descriptors of the synthetic dataset, as a plain sequence of commands.
#
#   bash pipeline/03_descriptors_flat.sh
#
# Same computations and parameters as pipeline/03_descriptors.sh, without functions,
# loops or chunking: every command is written out. Not resumable: if it stops,
# delete the partial output of the failed step and rerun (or run the remaining
# commands by hand).
#
# Disk: the cone filtration of one direction is ~6 MB per structure (~30 GB for
# 5000 structures) and is deleted as soon as its ECP and persistence images are
# computed; the throat filtration is ~2 MB per structure.
#
# Output DESC/aniso3d/
#   baselines.csv  Stats: porosity profile, two-point correlation, fabric tensor, fabric profile
#   phys.csv       Phys: tensorial Kozeny-Carman and directional critical path
#   cone.csv       TDA: cone filtration -> Euler characteristic profiles (ecp_) + persistence images (ph_)
#   throat.csv     THR: throat-scale filtration -> persistence images (thr_)
set -euo pipefail
cd "$(dirname "$0")/.."

WORKERS=$(nproc)
DS=DATA/aniso3d                    # unpacked structures (pipeline/01_data.sh)
OUT=DESC/aniso3d                   # descriptor tables
NPY=/tmp/ptt_scratch/aniso3d/npy   # per-structure descriptor vectors (.npy)
FILT=/tmp/ptt_scratch/aniso3d/filt # per-structure filtrations (large, deleted after use)
JLENV=julia                        # Julia project with the Ecp package (README)
mkdir -p $OUT $NPY $FILT

# Parameters of the paper ---------------------------------------------------------
# Stats: porosity profile on 80 planes, two-point correlation resampled to 41 lags
# Phys: no parameters
# TDA (cone): PCA ball radius 4, double cone base radius 3 and height 6;
#             ECP on a grid of 6+1 = 7 thresholds per channel (7^3 = 343 values)
# THR (throat): R_cap = 10 voxels, walk length H = 6 steps, pore phase ("void")
# Persistence images: linear weight, 10x10 pixels; per homology dimension
#   --im_range_hK  birth_min birth_max persistence_min persistence_max,  --bandwidth_hK
#   TDA:  H0  0 1.25 0 1.25  0.125 | H1  0 1.25 0 0.80  0.100 | H2  0.2 1.0 0 0.06  0.019
#   THR:  H0  0 0.9  0 0.40  0.060 | H1  0 0.9  0 0.75  0.082 | H2  0   0.9 0 0.50  0.067  (SI Table S8.1)

echo "=== Stats  $(date -Is) ==="
python scripts/baselines3d.py --dataset $DS --output $OUT/baselines.csv --n_por 80 --n_tpc 41 --workers $WORKERS

echo "=== Phys  $(date -Is) ==="
python scripts/physbaselines3d.py --dataset $DS --output $OUT/phys.csv --workers $WORKERS

# ===================================== direction [1 0 0] =====================================
echo "=== TDA (cone) [1 0 0]  $(date -Is) ==="
python scripts/filtration3d.py --dataset $DS --outputdir $FILT/cone_a1_0_0 --direction 1 0 0 \
    --radius 4 --cone-radius 3 --cone-height 6 --workers $WORKERS
julia --project=$JLENV --threads $WORKERS scripts/ecp3d.jl $FILT/cone_a1_0_0 $NPY/cone/ecp/a1_0_0 --grid-res 6
python scripts/ph3d.py --inputdir $FILT/cone_a1_0_0 --outputdir $NPY/cone/ph/a1_0_0 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 1.25 0 1.25 --bandwidth_h0 0.125 \
    --im_range_h1 0 1.25 0 0.80 --bandwidth_h1 0.100 \
    --im_range_h2 0.2 1.0 0 0.06 --bandwidth_h2 0.019 --workers $WORKERS
rm -rf $FILT/cone_a1_0_0

echo "=== THR (throat) [1 0 0]  $(date -Is) ==="
python scripts/filtration_throat3d.py --dataset $DS --outputdir $FILT/throat_a1_0_0 --mode dir --direction 1 0 0 \
    --rcap 10 --horizon 6 --phase void --workers $WORKERS
python scripts/ph3d.py --inputdir $FILT/throat_a1_0_0 --outputdir $NPY/throat/thr/a1_0_0 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 0.9 0 0.40 --bandwidth_h0 0.060 \
    --im_range_h1 0 0.9 0 0.75 --bandwidth_h1 0.082 \
    --im_range_h2 0 0.9 0 0.50 --bandwidth_h2 0.067 --workers $WORKERS
rm -rf $FILT/throat_a1_0_0

# ===================================== direction [0 1 0] =====================================
echo "=== TDA (cone) [0 1 0]  $(date -Is) ==="
python scripts/filtration3d.py --dataset $DS --outputdir $FILT/cone_a0_1_0 --direction 0 1 0 \
    --radius 4 --cone-radius 3 --cone-height 6 --workers $WORKERS
julia --project=$JLENV --threads $WORKERS scripts/ecp3d.jl $FILT/cone_a0_1_0 $NPY/cone/ecp/a0_1_0 --grid-res 6
python scripts/ph3d.py --inputdir $FILT/cone_a0_1_0 --outputdir $NPY/cone/ph/a0_1_0 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 1.25 0 1.25 --bandwidth_h0 0.125 \
    --im_range_h1 0 1.25 0 0.80 --bandwidth_h1 0.100 \
    --im_range_h2 0.2 1.0 0 0.06 --bandwidth_h2 0.019 --workers $WORKERS
rm -rf $FILT/cone_a0_1_0

echo "=== THR (throat) [0 1 0]  $(date -Is) ==="
python scripts/filtration_throat3d.py --dataset $DS --outputdir $FILT/throat_a0_1_0 --mode dir --direction 0 1 0 \
    --rcap 10 --horizon 6 --phase void --workers $WORKERS
python scripts/ph3d.py --inputdir $FILT/throat_a0_1_0 --outputdir $NPY/throat/thr/a0_1_0 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 0.9 0 0.40 --bandwidth_h0 0.060 \
    --im_range_h1 0 0.9 0 0.75 --bandwidth_h1 0.082 \
    --im_range_h2 0 0.9 0 0.50 --bandwidth_h2 0.067 --workers $WORKERS
rm -rf $FILT/throat_a0_1_0

# ===================================== direction [0 0 1] =====================================
echo "=== TDA (cone) [0 0 1]  $(date -Is) ==="
python scripts/filtration3d.py --dataset $DS --outputdir $FILT/cone_a0_0_1 --direction 0 0 1 \
    --radius 4 --cone-radius 3 --cone-height 6 --workers $WORKERS
julia --project=$JLENV --threads $WORKERS scripts/ecp3d.jl $FILT/cone_a0_0_1 $NPY/cone/ecp/a0_0_1 --grid-res 6
python scripts/ph3d.py --inputdir $FILT/cone_a0_0_1 --outputdir $NPY/cone/ph/a0_0_1 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 1.25 0 1.25 --bandwidth_h0 0.125 \
    --im_range_h1 0 1.25 0 0.80 --bandwidth_h1 0.100 \
    --im_range_h2 0.2 1.0 0 0.06 --bandwidth_h2 0.019 --workers $WORKERS
rm -rf $FILT/cone_a0_0_1

echo "=== THR (throat) [0 0 1]  $(date -Is) ==="
python scripts/filtration_throat3d.py --dataset $DS --outputdir $FILT/throat_a0_0_1 --mode dir --direction 0 0 1 \
    --rcap 10 --horizon 6 --phase void --workers $WORKERS
python scripts/ph3d.py --inputdir $FILT/throat_a0_0_1 --outputdir $NPY/throat/thr/a0_0_1 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 0.9 0 0.40 --bandwidth_h0 0.060 \
    --im_range_h1 0 0.9 0 0.75 --bandwidth_h1 0.082 \
    --im_range_h2 0 0.9 0 0.50 --bandwidth_h2 0.067 --workers $WORKERS
rm -rf $FILT/throat_a0_0_1

# ===================================== direction [1 1 0] =====================================
echo "=== TDA (cone) [1 1 0]  $(date -Is) ==="
python scripts/filtration3d.py --dataset $DS --outputdir $FILT/cone_a1_1_0 --direction 1 1 0 \
    --radius 4 --cone-radius 3 --cone-height 6 --workers $WORKERS
julia --project=$JLENV --threads $WORKERS scripts/ecp3d.jl $FILT/cone_a1_1_0 $NPY/cone/ecp/a1_1_0 --grid-res 6
python scripts/ph3d.py --inputdir $FILT/cone_a1_1_0 --outputdir $NPY/cone/ph/a1_1_0 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 1.25 0 1.25 --bandwidth_h0 0.125 \
    --im_range_h1 0 1.25 0 0.80 --bandwidth_h1 0.100 \
    --im_range_h2 0.2 1.0 0 0.06 --bandwidth_h2 0.019 --workers $WORKERS
rm -rf $FILT/cone_a1_1_0

echo "=== THR (throat) [1 1 0]  $(date -Is) ==="
python scripts/filtration_throat3d.py --dataset $DS --outputdir $FILT/throat_a1_1_0 --mode dir --direction 1 1 0 \
    --rcap 10 --horizon 6 --phase void --workers $WORKERS
python scripts/ph3d.py --inputdir $FILT/throat_a1_1_0 --outputdir $NPY/throat/thr/a1_1_0 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 0.9 0 0.40 --bandwidth_h0 0.060 \
    --im_range_h1 0 0.9 0 0.75 --bandwidth_h1 0.082 \
    --im_range_h2 0 0.9 0 0.50 --bandwidth_h2 0.067 --workers $WORKERS
rm -rf $FILT/throat_a1_1_0

# ===================================== direction [1 -1 0] =====================================
echo "=== TDA (cone) [1 -1 0]  $(date -Is) ==="
python scripts/filtration3d.py --dataset $DS --outputdir $FILT/cone_a1_-1_0 --direction 1 -1 0 \
    --radius 4 --cone-radius 3 --cone-height 6 --workers $WORKERS
julia --project=$JLENV --threads $WORKERS scripts/ecp3d.jl $FILT/cone_a1_-1_0 $NPY/cone/ecp/a1_-1_0 --grid-res 6
python scripts/ph3d.py --inputdir $FILT/cone_a1_-1_0 --outputdir $NPY/cone/ph/a1_-1_0 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 1.25 0 1.25 --bandwidth_h0 0.125 \
    --im_range_h1 0 1.25 0 0.80 --bandwidth_h1 0.100 \
    --im_range_h2 0.2 1.0 0 0.06 --bandwidth_h2 0.019 --workers $WORKERS
rm -rf $FILT/cone_a1_-1_0

echo "=== THR (throat) [1 -1 0]  $(date -Is) ==="
python scripts/filtration_throat3d.py --dataset $DS --outputdir $FILT/throat_a1_-1_0 --mode dir --direction 1 -1 0 \
    --rcap 10 --horizon 6 --phase void --workers $WORKERS
python scripts/ph3d.py --inputdir $FILT/throat_a1_-1_0 --outputdir $NPY/throat/thr/a1_-1_0 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 0.9 0 0.40 --bandwidth_h0 0.060 \
    --im_range_h1 0 0.9 0 0.75 --bandwidth_h1 0.082 \
    --im_range_h2 0 0.9 0 0.50 --bandwidth_h2 0.067 --workers $WORKERS
rm -rf $FILT/throat_a1_-1_0

# ===================================== direction [1 0 1] =====================================
echo "=== TDA (cone) [1 0 1]  $(date -Is) ==="
python scripts/filtration3d.py --dataset $DS --outputdir $FILT/cone_a1_0_1 --direction 1 0 1 \
    --radius 4 --cone-radius 3 --cone-height 6 --workers $WORKERS
julia --project=$JLENV --threads $WORKERS scripts/ecp3d.jl $FILT/cone_a1_0_1 $NPY/cone/ecp/a1_0_1 --grid-res 6
python scripts/ph3d.py --inputdir $FILT/cone_a1_0_1 --outputdir $NPY/cone/ph/a1_0_1 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 1.25 0 1.25 --bandwidth_h0 0.125 \
    --im_range_h1 0 1.25 0 0.80 --bandwidth_h1 0.100 \
    --im_range_h2 0.2 1.0 0 0.06 --bandwidth_h2 0.019 --workers $WORKERS
rm -rf $FILT/cone_a1_0_1

echo "=== THR (throat) [1 0 1]  $(date -Is) ==="
python scripts/filtration_throat3d.py --dataset $DS --outputdir $FILT/throat_a1_0_1 --mode dir --direction 1 0 1 \
    --rcap 10 --horizon 6 --phase void --workers $WORKERS
python scripts/ph3d.py --inputdir $FILT/throat_a1_0_1 --outputdir $NPY/throat/thr/a1_0_1 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 0.9 0 0.40 --bandwidth_h0 0.060 \
    --im_range_h1 0 0.9 0 0.75 --bandwidth_h1 0.082 \
    --im_range_h2 0 0.9 0 0.50 --bandwidth_h2 0.067 --workers $WORKERS
rm -rf $FILT/throat_a1_0_1

# ===================================== direction [1 0 -1] =====================================
echo "=== TDA (cone) [1 0 -1]  $(date -Is) ==="
python scripts/filtration3d.py --dataset $DS --outputdir $FILT/cone_a1_0_-1 --direction 1 0 -1 \
    --radius 4 --cone-radius 3 --cone-height 6 --workers $WORKERS
julia --project=$JLENV --threads $WORKERS scripts/ecp3d.jl $FILT/cone_a1_0_-1 $NPY/cone/ecp/a1_0_-1 --grid-res 6
python scripts/ph3d.py --inputdir $FILT/cone_a1_0_-1 --outputdir $NPY/cone/ph/a1_0_-1 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 1.25 0 1.25 --bandwidth_h0 0.125 \
    --im_range_h1 0 1.25 0 0.80 --bandwidth_h1 0.100 \
    --im_range_h2 0.2 1.0 0 0.06 --bandwidth_h2 0.019 --workers $WORKERS
rm -rf $FILT/cone_a1_0_-1

echo "=== THR (throat) [1 0 -1]  $(date -Is) ==="
python scripts/filtration_throat3d.py --dataset $DS --outputdir $FILT/throat_a1_0_-1 --mode dir --direction 1 0 -1 \
    --rcap 10 --horizon 6 --phase void --workers $WORKERS
python scripts/ph3d.py --inputdir $FILT/throat_a1_0_-1 --outputdir $NPY/throat/thr/a1_0_-1 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 0.9 0 0.40 --bandwidth_h0 0.060 \
    --im_range_h1 0 0.9 0 0.75 --bandwidth_h1 0.082 \
    --im_range_h2 0 0.9 0 0.50 --bandwidth_h2 0.067 --workers $WORKERS
rm -rf $FILT/throat_a1_0_-1

# ===================================== direction [0 1 1] =====================================
echo "=== TDA (cone) [0 1 1]  $(date -Is) ==="
python scripts/filtration3d.py --dataset $DS --outputdir $FILT/cone_a0_1_1 --direction 0 1 1 \
    --radius 4 --cone-radius 3 --cone-height 6 --workers $WORKERS
julia --project=$JLENV --threads $WORKERS scripts/ecp3d.jl $FILT/cone_a0_1_1 $NPY/cone/ecp/a0_1_1 --grid-res 6
python scripts/ph3d.py --inputdir $FILT/cone_a0_1_1 --outputdir $NPY/cone/ph/a0_1_1 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 1.25 0 1.25 --bandwidth_h0 0.125 \
    --im_range_h1 0 1.25 0 0.80 --bandwidth_h1 0.100 \
    --im_range_h2 0.2 1.0 0 0.06 --bandwidth_h2 0.019 --workers $WORKERS
rm -rf $FILT/cone_a0_1_1

echo "=== THR (throat) [0 1 1]  $(date -Is) ==="
python scripts/filtration_throat3d.py --dataset $DS --outputdir $FILT/throat_a0_1_1 --mode dir --direction 0 1 1 \
    --rcap 10 --horizon 6 --phase void --workers $WORKERS
python scripts/ph3d.py --inputdir $FILT/throat_a0_1_1 --outputdir $NPY/throat/thr/a0_1_1 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 0.9 0 0.40 --bandwidth_h0 0.060 \
    --im_range_h1 0 0.9 0 0.75 --bandwidth_h1 0.082 \
    --im_range_h2 0 0.9 0 0.50 --bandwidth_h2 0.067 --workers $WORKERS
rm -rf $FILT/throat_a0_1_1

# ===================================== direction [0 1 -1] =====================================
echo "=== TDA (cone) [0 1 -1]  $(date -Is) ==="
python scripts/filtration3d.py --dataset $DS --outputdir $FILT/cone_a0_1_-1 --direction 0 1 -1 \
    --radius 4 --cone-radius 3 --cone-height 6 --workers $WORKERS
julia --project=$JLENV --threads $WORKERS scripts/ecp3d.jl $FILT/cone_a0_1_-1 $NPY/cone/ecp/a0_1_-1 --grid-res 6
python scripts/ph3d.py --inputdir $FILT/cone_a0_1_-1 --outputdir $NPY/cone/ph/a0_1_-1 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 1.25 0 1.25 --bandwidth_h0 0.125 \
    --im_range_h1 0 1.25 0 0.80 --bandwidth_h1 0.100 \
    --im_range_h2 0.2 1.0 0 0.06 --bandwidth_h2 0.019 --workers $WORKERS
rm -rf $FILT/cone_a0_1_-1

echo "=== THR (throat) [0 1 -1]  $(date -Is) ==="
python scripts/filtration_throat3d.py --dataset $DS --outputdir $FILT/throat_a0_1_-1 --mode dir --direction 0 1 -1 \
    --rcap 10 --horizon 6 --phase void --workers $WORKERS
python scripts/ph3d.py --inputdir $FILT/throat_a0_1_-1 --outputdir $NPY/throat/thr/a0_1_-1 \
    --weight linear --resolution 10 10 \
    --im_range_h0 0 0.9 0 0.40 --bandwidth_h0 0.060 \
    --im_range_h1 0 0.9 0 0.75 --bandwidth_h1 0.082 \
    --im_range_h2 0 0.9 0 0.50 --bandwidth_h2 0.067 --workers $WORKERS
rm -rf $FILT/throat_a0_1_-1

# ============================== tables of the TDA and THR descriptors ==============================
echo "=== collect  $(date -Is) ==="
python scripts/collect_descriptors.py --dataset $DS --descroot $NPY/cone   --output $OUT/cone.csv   --kinds ecp ph
python scripts/collect_descriptors.py --dataset $DS --descroot $NPY/throat --output $OUT/throat.csv --kinds thr

# every table must have one row per structure (5000) plus the header
wc -l $DS/structures.csv $OUT/baselines.csv $OUT/phys.csv $OUT/cone.csv $OUT/throat.csv
echo "DESCRIPTORS DONE  $(date -Is)"

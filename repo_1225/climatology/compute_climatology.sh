#!/bin/bash

DATA_ROOT="/scratch1/era5_data/13level_global"
OUTPUT_DIR="/scratch1/byron/repo/climatology"
START_YEAR=2023
END_YEAR=2023
BATCH_SIZE=30

echo "  Data Root: $DATA_ROOT"
echo "  Output Dir: $OUTPUT_DIR"
echo "  Year Range: $START_YEAR - $END_YEAR"
echo "  Batch Size: $BATCH_SIZE"
echo ""

rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

# echo ""
# echo "Starting computing climatology for 2013 - 2022 daily average..."
# echo ""
python compute_climatology.py \
    --mode compute \
    --data_root "$DATA_ROOT" \
    --output_dir "$OUTPUT_DIR" \
    --start_year $START_YEAR \
    --end_year $END_YEAR \
    --batch_size $BATCH_SIZE

echo ""
echo "Done."
echo "📁 : $OUTPUT_DIR/climatology_daily_global-2023.npz"

if [ -f "$OUTPUT_DIR/climatology_daily_global-2023.npz" ]; then
    FILE_SIZE=$(du -h "$OUTPUT_DIR/climatology_daily_global-2023.npz" | cut -f1)
    echo "File size: $FILE_SIZE"
else
    echo "[Error] Can't find the staffs"
fi
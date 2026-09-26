```bash
# Train from scratch on dataset_001 without loading pretrained weights.
python main.py --mode train --init scratch --data_regions dataset_001

# Load the checkpoint to reproduce 6-hour cross-site zero-shot evaluation on dataset_002.
python main.py --mode test --checkpoint checkpoint.pt --horizons 6 --ZS_data_regions dataset_002
```

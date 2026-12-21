"""Retain requested NCU raw columns, excluding machine identifiers."""
import csv
from pathlib import Path
import sys

root = Path(sys.argv[1] if len(sys.argv)>1 else 'data')
metrics = ['launch__registers_per_thread', 'gpu__time_duration.sum',
           'sm__throughput.avg.pct_of_peak_sustained_elapsed', 'lts__t_sector_hit_rate.pct',
           'dram__bytes_read.sum', 'dram__bytes_write.sum',
           'l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum',
           'l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum']
units = ['register/thread','ns','%','%','byte','byte','sector','sector']
captures = sorted(root.glob('roof-*.csv')) + sorted(root.glob('radix-*.csv'))
assert len(captures) == 27
with (root / 'counters.csv').open('w') as out:
    w = csv.writer(out, lineterminator='\n')
    w.writerow(['capture','id','kernel','regs','ns','sm_pct','l2_pct','read_B','write_B',
                'local_load_sectors','local_store_sectors'])
    for file in captures:
        with file.open() as f:
            reader = csv.DictReader(line for line in f if line.startswith('"'))
            unit = next(reader)
            assert [unit[m] for m in metrics] == units, file
            rows = list(reader)
            assert len(rows)>1, file
            for row in rows:
                values = [row[m].replace(',','') for m in metrics]
                assert all(float(x)>=0 for x in values), file
                w.writerow([file.stem,row['ID'],row['Kernel Name'],*values])

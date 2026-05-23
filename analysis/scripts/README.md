# Scripts

Paper-specific table and figure generation scripts live here.

Recommended convention:

- scripts should read from frozen analysis artifacts under `outputs/analysis/`;
- scripts that rebuild tables from raw predictions require the external `outputs/runs/` archive;
- scripts may write LaTeX tables to `paper_new/tables/` and figures to `paper_new/figures/` when run inside the private manuscript workspace;
- scripts should not launch training or inference.

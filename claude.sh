srun -A xy-drive -t 5-00:00:00 -c 2 --mem-per-cpu 8G -J claude-$(date +"%F-%H:%M:%S") --pty walls --slurm -- pixi run claude --resume 2efc8fcc-8510-4108-b170-43fb27565698

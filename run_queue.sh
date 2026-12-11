#!/bin/bash
cd "$(dirname "$0")"
cat jobs.txt | xargs -P 2 -I{} sh -c 'python3 train.py {} --steps 100000 >> logs/run_$(echo "{}" | tr -d " -" ).log 2>&1'
echo ALLDONE > logs/queue_done
